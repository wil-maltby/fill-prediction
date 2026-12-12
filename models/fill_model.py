"""Fill probability on public.log_reg_features: logistic regression vs XGBoost.

The label and predictors are the ones written by transform_db.py. Both models
share one chronological split at train_end_ts. Training rows whose 5s label
window would reach into the test period are dropped. The test set is every
row after train_end_ts and before test_end_ts. The table read stops there, so
later book history is never loaded. XGBoost's tree count is chosen on the last
10% of the training timestamps, then the booster is refit on the full training
set and written to models/fill_xgb.joblib with the scaler the design matrix
used. FillScorer loads that file and scores live quotes.
"""

import os
import time
from collections import deque

import joblib
import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


# Brier Score Loss measures the accuracy of predicted probabilities. 
# It is essentially the Mean Squared Error (MSE) applied to probabilities.

# Log Loss measures how close a model's predicted probabilities are to the true labels, 
# heavily penalizing confident wrong answers.


from fill_model import HORIZON_MS, queue_ahead

# Same 5s order life as FillModel and the backtest.
# train_start_ts = 1785542400569  # 2026-07-31
# do not run back test on overlapping data with train data

train_end_ts = 1785974394869
# Backtest in main.py starts at this instant. Keep it out of the trainer.
test_end_ts = 1787202000169

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "fill_xgb.joblib")

# Feature construction below matches transform_db.feature_row / orient_features.
TRAIN_ORDER_SIZE = 1.0
TICK_SIZE = 0.01
DEPTH_LEVELS = 5
VOL_WINDOW = 50
LOOKBACK_1S_MS = 1000
LOOKBACK_5S_MS = 5000
TRADE_STALE_MS = 60_000
HIST_MAXLEN = 10_000

# Last 10% of training timestamps pick XGBoost's tree count. The test set is not used.
EARLY_STOP_FRACTION = 0.90
TARGET = "filled_5s"

XGB_PARAMS = {
    "n_estimators": 800,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "early_stopping_rounds": 40,
    "random_state": 0,
    "n_jobs": 4,
}

# Rows between database progress lines, and trees between XGBoost progress lines.
LOAD_REPORT_EVERY = 100_000
XGB_PROGRESS_EVERY = 25

# Known at decision time. Identifiers, absolute prices, and the label are excluded.
# touch_hit_rate_1s duplicates trade_count_1s. ticks_from_touch and inside_spread
# duplicate quote_type. order_size and tick_size are constants in this build.
# ticks_from_mid is half-spread in ticks minus ticks_from_touch, and it correlates
# 0.997 with spread_bps here, so the spread is represented once.
NUMERIC_FEATURES = [
    "spread_bps",
    "queue_ahead",
    "queue_ahead_frac",
    "same_side_imbalance",
    "same_side_touch_sz",
    "opp_side_touch_sz",
    "same_side_depth_5",
    "opp_side_depth_5",
    "micro_toward_fill",
    "mid_drift_toward_1s",
    "abs_mid_chg_1s",
    "realized_vol",
    "updates_1s",
    "trade_count_1s",
    "trade_count_5s",
    "flow_toward_fill_5s",
    "time_since_trade_ms",
    "seconds_of_day",
]

# Reference levels: side=buy, quote_type=join. Coefficients are log-odds vs those.
DUMMY_SPECS = (
    ("side_sell", "side", "sell"),
    ("quote_improve", "quote_type", "improve"),
    ("quote_behind", "quote_type", "behind"),
)


def log_progress(message):
    now = time.perf_counter()
    started = getattr(log_progress, "started", None)
    if started is None:
        log_progress.started = now
        started = now
    print(f"[{now - started:8.1f}s] {message}", flush=True)


def pg_connect():
    load_dotenv()
    url = os.environ["DB_URL"]
    prefix = "jdbc:postgresql://"
    if not url.startswith(prefix):
        raise ValueError("DB_URL must be a jdbc postgresql URL")
    hostport, dbname = url[len(prefix):].split("/", 1)
    host, port = hostport.split(":")
    return psycopg.connect(
        host=host,
        port=int(port),
        dbname=dbname,
        user=os.environ["USERNAME"],
        password=os.environ["PASSWORD"],
    )


def load_features(conn):
    sql = """
        SELECT
            ts,
            side,
            quote_type,
            spread_bps,
            queue_ahead,
            queue_ahead_frac,
            same_side_imbalance,
            same_side_touch_sz,
            opp_side_touch_sz,
            same_side_depth_5,
            opp_side_depth_5,
            micro_minus_mid,
            mid_chg_1s,
            abs_mid_chg_1s,
            realized_vol,
            updates_1s,
            trade_count_1s,
            trade_count_5s,
            aggressor_imbalance_5s,
            time_since_trade_ms,
            seconds_of_day,
            filled_5s
        FROM public.log_reg_features
        WHERE ts < %s
    """
    log_progress(f"reading public.log_reg_features where ts < {test_end_ts}")
    rows = []
    # A named cursor fetches LOAD_REPORT_EVERY rows at a time instead of buffering the table.
    with conn.cursor(name="log_reg_features_load") as cur:
        cur.itersize = LOAD_REPORT_EVERY
        cur.execute(sql, (test_end_ts,))
        columns = [desc.name for desc in cur.description]
        while True:
            chunk = cur.fetchmany(LOAD_REPORT_EVERY)
            if not chunk:
                break
            rows.extend(chunk)
            log_progress(f"loaded {len(rows):,} feature rows")
    log_progress(f"building dataframe from {len(rows):,} rows")
    frame = pd.DataFrame(rows, columns=columns)
    log_progress(f"dataframe ready: {len(frame):,} rows, {frame.shape[1]} columns")
    return frame


def orient_features(df):
    # Same idea as same_side_imbalance in transform_db: positive means the
    # signed quantity points toward this quote filling.
    # Aggressor sells hit resting bids; aggressor buys hit resting asks.
    # A falling mid moves toward a bid; a rising mid moves toward an ask.
    # Positive micro_minus_mid is buy pressure, which lifts asks.
    buy = df["side"].eq("buy")
    df["flow_toward_fill_5s"] = np.where(buy, -df["aggressor_imbalance_5s"], df["aggressor_imbalance_5s"])
    df["mid_drift_toward_1s"] = np.where(buy, -df["mid_chg_1s"], df["mid_chg_1s"])
    df["micro_toward_fill"] = np.where(buy, -df["micro_minus_mid"], df["micro_minus_mid"])
    return df


def time_split(df):

    train = df[df["ts"] + HORIZON_MS <= train_end_ts].copy()
    test = df[(df["ts"] > train_end_ts) & (df["ts"] < test_end_ts)].copy()

    return train, test, train_end_ts


def design_matrices(train, test):
    scaler = StandardScaler()
    x_train_num = scaler.fit_transform(train[NUMERIC_FEATURES])
    x_test_num = scaler.transform(test[NUMERIC_FEATURES])

    dummy_names = []
    dummy_train = []
    dummy_test = []
    for name, column, level in DUMMY_SPECS:
        dummy_names.append(name)
        dummy_train.append(train[column].eq(level).astype(float).to_numpy())
        dummy_test.append(test[column].eq(level).astype(float).to_numpy())

    x_train = np.column_stack([x_train_num, *dummy_train])
    x_test = np.column_stack([x_test_num, *dummy_test])
    names = list(NUMERIC_FEATURES) + dummy_names
    y_train = train[TARGET].to_numpy(dtype=int)
    y_test = test[TARGET].to_numpy(dtype=int)
    return x_train, y_train, x_test, y_test, names, scaler


def performance(y, proba, train_rate):
    pred = (proba >= 0.5).astype(int)
    majority = int(train_rate >= 0.5)
    majority_pred = np.full(y.shape, majority, dtype=int)
    constant = np.full(proba.shape, train_rate, dtype=float)
    ll = log_loss(y, proba, labels=[0, 1])
    ll_null = log_loss(y, constant, labels=[0, 1])
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "fill_rate": float(y.mean()),
        "mean_predicted": float(proba.mean()),
        "log_loss": float(ll),
        "log_loss_baseline": float(ll_null),
        "pseudo_r2": float(1.0 - ll / ll_null),
        "brier": float(brier_score_loss(y, proba)),
        "brier_baseline": float(brier_score_loss(y, constant)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "avg_precision": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "majority_accuracy": float(accuracy_score(y, majority_pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calibration_rows(y, proba, bins=10):
    frame = pd.DataFrame({"y": y, "p": proba})
    frame["bin"] = pd.qcut(frame["p"], bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True)
    return pd.DataFrame({
        "n": grouped.size(),
        "mean_predicted": grouped["p"].mean(),
        "fill_rate": grouped["y"].mean(),
    }).reset_index(drop=True)


def fmt_calibration(title, table):
    lines = [title, f"{'bin':>4}{'n':>10}{'mean_predicted':>16}{'fill_rate':>12}"]
    for i, row in table.iterrows():
        lines.append(
            f"{i + 1:4d}{int(row['n']):10,d}{row['mean_predicted']:16.4f}{row['fill_rate']:12.4f}"
        )
    return "\n".join(lines)


def early_stop_masks(train):
    times = np.sort(train["ts"].unique())
    cut_i = int(len(times) * EARLY_STOP_FRACTION)
    cut_i = min(max(cut_i, 1), len(times) - 1)
    cut_ts = int(times[cut_i])
    ts = train["ts"].to_numpy()
    fit_mask = (ts + HORIZON_MS) <= cut_ts
    val_mask = ts >= cut_ts
    if not fit_mask.any() or not val_mask.any():
        raise ValueError("early-stopping split produced an empty fit or validation set")
    return fit_mask, val_mask, cut_ts


def fit_xgboost(x_train, y_train, fit_mask, val_mask):
    fit_rows = int(fit_mask.sum())
    val_rows = int(val_mask.sum())
    log_progress(
        f"xgboost search: up to {XGB_PARAMS['n_estimators']} trees "
        f"on {fit_rows:,} fit rows, watching {val_rows:,} validation rows"
    )
    search = XGBClassifier(**XGB_PARAMS)
    eval_set = [(x_train[val_mask], y_train[val_mask])]
    search.fit(
        x_train[fit_mask],
        y_train[fit_mask],
        eval_set=eval_set,
        verbose=XGB_PROGRESS_EVERY,
    )
    n_trees = int(search.best_iteration) + 1
    log_progress(
        f"xgboost search stopped at {n_trees} trees "
        f"(validation log loss {float(search.best_score):.4f}); "
        f"refitting on {len(y_train):,} rows"
    )
    params = {key: value for key, value in XGB_PARAMS.items() if key != "early_stopping_rounds"}
    params["n_estimators"] = n_trees
    model = XGBClassifier(**params)
    model.fit(
        x_train,
        y_train,
        eval_set=eval_set,
        verbose=XGB_PROGRESS_EVERY,
    )
    log_progress(f"xgboost refit complete ({n_trees} trees)")
    return model, n_trees, float(search.best_score)


def fmt_comparison(logit_train, logit_test, xgb_train, xgb_test):
    rows = [
        ("n", "n", "{:,.0f}"),
        ("fill rate", "fill_rate", "{:.4f}"),
        ("mean predicted", "mean_predicted", "{:.4f}"),
        ("log loss", "log_loss", "{:.4f}"),
        ("log loss, train base rate", "log_loss_baseline", "{:.4f}"),
        ("pseudo-R2 vs train base rate", "pseudo_r2", "{:.4f}"),
        ("brier", "brier", "{:.4f}"),
        ("brier, train base rate", "brier_baseline", "{:.4f}"),
        ("ROC AUC", "roc_auc", "{:.4f}"),
        ("average precision", "avg_precision", "{:.4f}"),
        ("accuracy @ 0.5", "accuracy", "{:.4f}"),
        ("majority-class accuracy", "majority_accuracy", "{:.4f}"),
        ("precision @ 0.5", "precision", "{:.4f}"),
        ("recall @ 0.5", "recall", "{:.4f}"),
        ("f1 @ 0.5", "f1", "{:.4f}"),
        ("true negatives", "tn", "{:,.0f}"),
        ("false positives", "fp", "{:,.0f}"),
        ("false negatives", "fn", "{:,.0f}"),
        ("true positives", "tp", "{:,.0f}"),
    ]
    lines = [
        f"{'metric':<32}{'logit in':>12}{'xgb in':>12}{'logit out':>12}{'xgb out':>12}",
    ]
    for label, key, spec in rows:
        lines.append(
            f"{label:<32}"
            f"{spec.format(logit_train[key]):>12}"
            f"{spec.format(xgb_train[key]):>12}"
            f"{spec.format(logit_test[key]):>12}"
            f"{spec.format(xgb_test[key]):>12}"
        )
    return "\n".join(lines)


def fmt_oos_delta(logit_test, xgb_test):
    # Positive ROC AUC, average precision, and pseudo-R2 favor XGBoost.
    # Negative log loss and Brier favor XGBoost.
    rows = [
        ("log loss", "log_loss", "{:+.4f}"),
        ("pseudo-R2 vs train base rate", "pseudo_r2", "{:+.4f}"),
        ("brier", "brier", "{:+.4f}"),
        ("ROC AUC", "roc_auc", "{:+.4f}"),
        ("average precision", "avg_precision", "{:+.4f}"),
        ("mean predicted", "mean_predicted", "{:+.4f}"),
        ("recall @ 0.5", "recall", "{:+.4f}"),
        ("precision @ 0.5", "precision", "{:+.4f}"),
    ]
    lines = [
        "Out-of-sample change (xgboost - logistic). Lower log loss and Brier favor XGBoost.",
        f"{'metric':<32}{'delta':>12}",
    ]
    for label, key, spec in rows:
        lines.append(f"{label:<32}{spec.format(xgb_test[key] - logit_test[key]):>12}")
    return "\n".join(lines)


def fmt_importance(names, scores):
    order = np.argsort(scores)[::-1]
    lines = [
        "XGBoost gain share (sums to 1). Numeric features are on the training-set scale.",
        f"{'feature':<28}{'gain_share':>12}",
    ]
    for i in order:
        lines.append(f"{names[i]:<28}{scores[i]:12.4f}")
    return "\n".join(lines)


def save_fill_model(model, scaler, path=None, n_trees=None):
    path = path or MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "numeric_features": list(NUMERIC_FEATURES),
            "dummy_specs": list(DUMMY_SPECS),
            "n_trees": n_trees,
            "train_end_ts": train_end_ts,
            "order_size": TRAIN_ORDER_SIZE,
        },
        path,
    )
    return path


def _count_since(times, now, lookback_ms):
    cutoff = now - lookback_ms
    n = 0
    for t in reversed(times):
        if t <= cutoff:
            break
        if t <= now:
            n += 1
    return n


def _flow_since(trades, now, lookback_ms):
    cutoff = now - lookback_ms
    count = 0
    buy_vol = 0.0
    sell_vol = 0.0
    for trade in reversed(trades):
        t = trade["t"]
        if t <= cutoff:
            break
        if t > now:
            continue
        count += 1
        if trade["side"] == "buy":
            buy_vol += trade["size"]
        else:
            sell_vol += trade["size"]
    return count, buy_vol, sell_vol


def _mid_at_or_before(mid_hist, target_t):
    for t, mid in reversed(mid_hist):
        if t <= target_t:
            return mid
    return None


def _last_trade_t(trades, now):
    for trade in reversed(trades):
        if trade["t"] <= now:
            return trade["t"]
    return None


def _diff_stdev(values):
    # Population stdev of successive differences. Same definition as maker.realized_vol.
    if len(values) < 2:
        return 0.0
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    mean = sum(diffs) / len(diffs)
    var = sum((diff - mean) ** 2 for diff in diffs) / len(diffs)
    return var ** 0.5


class FillScorer:
    """P(fill within 5s) for the join / improve / behind quotes the model was trained on.

    History follows transform_db: the current book is included, and lookbacks use only
    updates already observed. Call note_decision_book before probabilities, then
    observe_update for each later book update.
    """

    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler
        self.mids = deque(maxlen=HIST_MAXLEN)
        self.mid_values = deque(maxlen=VOL_WINDOW)
        self.update_times = deque(maxlen=HIST_MAXLEN)
        self.trades = deque(maxlen=HIST_MAXLEN)

    @classmethod
    def load(cls, path=None):
        path = path or MODEL_PATH
        if not path or not os.path.exists(path):
            return None
        bundle = joblib.load(path)
        if list(bundle["numeric_features"]) != list(NUMERIC_FEATURES):
            raise ValueError("saved fill model features do not match NUMERIC_FEATURES")
        if list(map(tuple, bundle["dummy_specs"])) != list(DUMMY_SPECS):
            raise ValueError("saved fill model dummies do not match DUMMY_SPECS")
        return cls(bundle["model"], bundle["scaler"])

    def observe_update(self, t, mid, trades):
        
        t = int(t)
        
        for trade in trades or []:
            self.trades.append(trade)
        
        if mid is None or mid <= 0:
            return
        
        self.mids.append((t, float(mid)))
        self.mid_values.append(float(mid))
        self.update_times.append(t)

    def note_decision_book(self, t, mid):
        # The decision book is the last update already applied. A second append would
        # double-count it in realized vol and updates_1s.
        t = int(t)
        mid = float(mid)
        if mid <= 0:
            return
        if self.mids and self.mids[-1][0] == t and self.mids[-1][1] == mid:
            return
        self.observe_update(t, mid, [])

    def probabilities(self, market_data, quotes):
        if not quotes:
            return np.array([], dtype=float)
        shared = self._shared(market_data)
        rows = [self._vector(shared, market_data, quote) for quote in quotes]
        return self.model.predict_proba(np.vstack(rows))[:, 1]

    def _shared(self, market_data):
        clock = market_data.get("clock", market_data.get("ts"))
        t = int(clock)
        mid = float(market_data["mid_price"])
        micro = float(market_data.get("microprice") or mid)
        spread = float(market_data.get("spread") or 0.0)
        bids = market_data.get("bids") or []
        asks = market_data.get("asks") or []
        best_bid_sz = float(bids[0][1]) if bids else 0.0
        best_ask_sz = float(asks[0][1]) if asks else 0.0
        depth = best_bid_sz + best_ask_sz
        imbalance = (best_bid_sz - best_ask_sz) / depth if depth > 0 else 0.0
        mid_1s = _mid_at_or_before(self.mids, t - LOOKBACK_1S_MS)
        mid_chg_1s = (mid - mid_1s) if mid_1s is not None else 0.0
        trade_count_1s, _, _ = _flow_since(self.trades, t, LOOKBACK_1S_MS)
        trade_count_5s, buy_vol_5s, sell_vol_5s = _flow_since(self.trades, t, LOOKBACK_5S_MS)
        flow_den = buy_vol_5s + sell_vol_5s
        aggressor = (buy_vol_5s - sell_vol_5s) / flow_den if flow_den > 0 else 0.0
        last_trade_t = _last_trade_t(self.trades, t)
        if last_trade_t is None:
            time_since_trade_ms = TRADE_STALE_MS
        else:
            time_since_trade_ms = int(min(t - last_trade_t, TRADE_STALE_MS))
        return {
            "t": t,
            "mid": mid,
            "micro_minus_mid": micro - mid,
            "spread_bps": float(1e4 * spread / mid) if mid else 0.0,
            "imbalance": float(imbalance),
            "bid_sz": best_bid_sz,
            "ask_sz": best_ask_sz,
            "bid_depth_5": float(sum(sz for _, sz in bids[:DEPTH_LEVELS])),
            "ask_depth_5": float(sum(sz for _, sz in asks[:DEPTH_LEVELS])),
            "mid_chg_1s": float(mid_chg_1s),
            "abs_mid_chg_1s": float(abs(mid_chg_1s)),
            "realized_vol": float(_diff_stdev(self.mid_values)),
            "updates_1s": int(_count_since(self.update_times, t, LOOKBACK_1S_MS)),
            "trade_count_1s": int(trade_count_1s),
            "trade_count_5s": int(trade_count_5s),
            "aggressor_imbalance_5s": float(aggressor),
            "time_since_trade_ms": int(time_since_trade_ms),
            "seconds_of_day": float((t / 1000.0) % 86400.0),
        }

    def _vector(self, shared, market_data, quote):
        side = quote["side"]
        buy = side == "buy"
        price = float(quote["price"])
        queue = float(queue_ahead(side, price, market_data.get("bids"), market_data.get("asks")))
        if quote.get("quote_type") == "improve":
            queue = 0.0
        size = TRAIN_ORDER_SIZE
        raw = {
            "spread_bps": shared["spread_bps"],
            "queue_ahead": queue,
            "queue_ahead_frac": queue / (queue + size),
            "same_side_imbalance": shared["imbalance"] if buy else -shared["imbalance"],
            "same_side_touch_sz": shared["bid_sz"] if buy else shared["ask_sz"],
            "opp_side_touch_sz": shared["ask_sz"] if buy else shared["bid_sz"],
            "same_side_depth_5": shared["bid_depth_5"] if buy else shared["ask_depth_5"],
            "opp_side_depth_5": shared["ask_depth_5"] if buy else shared["bid_depth_5"],
            "micro_toward_fill": -shared["micro_minus_mid"] if buy else shared["micro_minus_mid"],
            "mid_drift_toward_1s": -shared["mid_chg_1s"] if buy else shared["mid_chg_1s"],
            "abs_mid_chg_1s": shared["abs_mid_chg_1s"],
            "realized_vol": shared["realized_vol"],
            "updates_1s": shared["updates_1s"],
            "trade_count_1s": shared["trade_count_1s"],
            "trade_count_5s": shared["trade_count_5s"],
            "flow_toward_fill_5s": (
                -shared["aggressor_imbalance_5s"] if buy else shared["aggressor_imbalance_5s"]
            ),
            "time_since_trade_ms": shared["time_since_trade_ms"],
            "seconds_of_day": shared["seconds_of_day"],
        }
        numeric = pd.DataFrame(
            [[raw[name] for name in NUMERIC_FEATURES]],
            columns=NUMERIC_FEATURES,
        )
        scaled = self.scaler.transform(numeric)[0]
        dummies = []
        for _name, column, level in DUMMY_SPECS:
            value = side if column == "side" else quote.get("quote_type")
            dummies.append(1.0 if value == level else 0.0)
        return np.concatenate([scaled, np.array(dummies, dtype=float)])


def fmt_coefficients(names, coef, intercept):
    order = np.argsort(np.abs(coef))[::-1]
    lines = [
        "Coefficients are log-odds. Numeric features are standardized on the training set.",
        "Dummies are vs side=buy and quote_type=join.",
        f"{'feature':<28}{'coef':>12}{'odds_mult':>12}",
        f"{'intercept':<28}{intercept:12.4f}{np.exp(intercept):12.4f}",
    ]
    for i in order:
        lines.append(f"{names[i]:<28}{coef[i]:12.4f}{np.exp(coef[i]):12.4f}")
    return "\n".join(lines)


def main():
    log_progress("connecting to postgres")
    with pg_connect() as conn:
        df = load_features(conn)

    before = len(df)
    log_progress(f"orienting {before:,} rows")
    df = orient_features(df)
    needed = NUMERIC_FEATURES + ["ts", "side", "quote_type", TARGET]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    dropped = before - len(df)
    log_progress(f"dropped {dropped:,} non-finite rows; {len(df):,} remain")

    train, test, cut_ts = time_split(df)
    log_progress(f"split train={len(train):,} test={len(test):,} cutoff={cut_ts}")
    fit_mask, val_mask, stop_ts = early_stop_masks(train)
    log_progress(
        f"early-stop fit={int(fit_mask.sum()):,} validation={int(val_mask.sum()):,} cut={stop_ts}"
    )
    log_progress("building design matrices")
    x_train, y_train, x_test, y_test, names, scaler = design_matrices(train, test)
    log_progress(f"design matrices ready: train {x_train.shape}, test {x_test.shape}")

    log_progress(f"fitting logistic regression on {len(y_train):,} rows")
    logit = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, verbose=1)
    logit.fit(x_train, y_train)
    log_progress(f"logistic regression finished in {int(np.max(logit.n_iter_))} iterations")
    xgb_model, n_trees, val_logloss = fit_xgboost(x_train, y_train, fit_mask, val_mask)

    log_progress("scoring train and test sets")
    train_rate = float(y_train.mean())
    logit_train_p = logit.predict_proba(x_train)[:, 1]
    logit_test_p = logit.predict_proba(x_test)[:, 1]
    xgb_train_p = xgb_model.predict_proba(x_train)[:, 1]
    xgb_test_p = xgb_model.predict_proba(x_test)[:, 1]

    logit_train = performance(y_train, logit_train_p, train_rate)
    logit_test = performance(y_test, logit_test_p, train_rate)
    xgb_train = performance(y_train, xgb_train_p, train_rate)
    xgb_test = performance(y_test, xgb_test_p, train_rate)

    print("P(filled within 5 seconds): logistic regression vs XGBoost")
    print(f"rows loaded: {before:,}   dropped non-finite: {dropped:,}")
    print(
        f"split: train rows with ts + {HORIZON_MS} ms <= {cut_ts}, "
        f"test rows with {cut_ts} < ts < {test_end_ts}"
    )
    print(f"cutoff ts: {cut_ts}")
    print(f"train rows: {len(train):,}   test rows: {len(test):,}")
    print(f"train ts: {int(train['ts'].min())} .. {int(train['ts'].max())}")
    print(f"test ts:  {int(test['ts'].min())} .. {int(test['ts'].max())}")
    print(
        f"xgboost trees: {n_trees} "
        f"(cap {XGB_PARAMS['n_estimators']}, early stop on train ts >= {stop_ts}, "
        f"validation log loss {val_logloss:.4f}, "
        f"fit rows {int(fit_mask.sum()):,}, validation rows {int(val_mask.sum()):,})"
    )
    print(
        f"xgboost params: max_depth={XGB_PARAMS['max_depth']} "
        f"learning_rate={XGB_PARAMS['learning_rate']} "
        f"min_child_weight={XGB_PARAMS['min_child_weight']} "
        f"subsample={XGB_PARAMS['subsample']} "
        f"colsample_bytree={XGB_PARAMS['colsample_bytree']}"
    )
    print()
    print(fmt_comparison(logit_train, logit_test, xgb_train, xgb_test))
    print()
    print(fmt_oos_delta(logit_test, xgb_test))
    print()
    print(fmt_calibration("Logistic out-of-sample calibration", calibration_rows(y_test, logit_test_p)))
    print()
    print(fmt_calibration("XGBoost out-of-sample calibration", calibration_rows(y_test, xgb_test_p)))
    print()
    print(fmt_calibration("Logistic in-sample calibration", calibration_rows(y_train, logit_train_p)))
    print()
    print(fmt_calibration("XGBoost in-sample calibration", calibration_rows(y_train, xgb_train_p)))
    print()
    print(fmt_importance(names, xgb_model.feature_importances_))
    print()
    print(fmt_coefficients(names, logit.coef_.ravel(), float(logit.intercept_[0])))
    log_progress(f"saving model to {MODEL_PATH}")
    saved = save_fill_model(xgb_model, scaler, n_trees=n_trees)
    print()
    print(f"saved xgboost model ({n_trees} trees) to {saved}")
    log_progress("done")


if __name__ == "__main__":
    main()
