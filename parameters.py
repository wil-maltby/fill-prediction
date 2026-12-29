
# ====================================================================================================
#    Market Maker
# ====================================================================================================

# q* is the inventory at which you want the reservation to lean by about a half-spread.
# The point where you stop being a two-way maker and start working out of the position.
# One way is to set it to a third of desired max inventory.

# spread is the minimum full quote width and the reference width for alpha/kappa.
# Live quotes track spread_mult * market BBO, plus a vol addon, floored by
# max(spread, 2 * fee * mid) and capped at max(max_spread, floor).

spread = 0.27
spread_mult = 0.85
max_spread = 1.5
vol_window = 50
vol_mult = 3.0
order_size = 1.0
q_max = 15.0

q_star = q_max / 2
alpha = (spread / 2) / q_max
kappa = (spread / 2) / q_star - alpha

start_ts = 1787202000169 # testing window start "2026-08-20"
# end_ts = 1787633945669 # testing window end "2026-08-24"
end_ts = 1788220800869 # testing window end "2026-08-31"

# start_ts = 1787270400770 # short testing window start
# end_ts = 1787356800771 # short testing window end


# ====================================================================================================
#    ML Model Training
# ====================================================================================================

HORIZON_MS = 5000

# Same 5s order life as FillModel and the backtest.
# train_start_ts = 1785542400569  # 2026-07-31
# do not run back test on overlapping data with train data

train_end_ts = 1785974394869
# Backtest in main.py starts at this instant. Keep it out of the trainer.
test_end_ts = 1787202000169

# Loaded by the market maker. Training does not write this file.
MODEL_PATH = "fill-prediction/models/fill_xgb_v1.0.joblib"

# Written by fill_score_model.py. Keep this different from MODEL_PATH.
SAVE_MODEL_PATH = "fill-prediction/models/fill_xgb_v2.0.joblib"

# Feature construction below matches transform_db.feature_row / orient_features.
TICK_SIZE = 0.01
DEPTH_LEVELS = 5
VOL_WINDOW = 50
LOOKBACK_1S_MS = 1000
LOOKBACK_5S_MS = 5000
TRADE_STALE_MS = 60_000
HIST_MAXLEN = 10_000 # the deque used for our lookback time series never holds more than 10K items
WRITE_BATCH = 3_000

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


