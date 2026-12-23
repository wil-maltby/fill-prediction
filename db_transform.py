from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType, TimestampType
from fill_model import HORIZON_MS, FillModel, queue_ahead, trades_in_horizon
from datetime import datetime, timezone
from pyspark.sql import SparkSession
from dotenv import load_dotenv
from maker import realized_vol
from itertools import groupby
from collections import deque
from pyspark.sql import Row
from utils import *
import json
import os

def trades_in_horizon(trades, t0, horizon_ms):
    
    """
    Trades with t0 < t <= t0 + horizon_ms. Trades must be in time order.
    """
    
    # define time period
    
    t0 = int(t0)
    t1 = t0 + int(horizon_ms)

    # keep trades within the time period

    kept = []

    # iterate over the trades

    for trade in trades:

        # get the trade timestamp

        ts = int(trade.get("t"))
        
        if ts <= t0:
            continue
        
        if ts > t1:
            break
        
        kept.append(trade)
    
    return kept

# Hypothetical maker size. Queue features are relative to this; matches main.py.
ORDER_SIZE = 1.0

# AAVEUSDC prints to cents. Quotes and tick distances are rounded to this grid.
TICK_SIZE = 0.01

# Top-of-book levels summed into depth_5 features.
DEPTH_LEVELS = 5

# Same window as BasicMarketMaker.realized_vol: stdev of successive mid changes.
VOL_WINDOW = 50

# Lookbacks for short-horizon flow / return features, in milliseconds.
LOOKBACK_1S_MS = 1000
LOOKBACK_5S_MS = 5000

WRITE_BATCH = 3_000

# Establish full feature schema here for the dataframe that will be created

FEATURE_SCHEMA = StructType(
    [
        StructField("ts", LongType(), False),
        StructField("cts", LongType(), True),
        StructField("event_time", TimestampType(), True),
        StructField("symbol", StringType(), True),
        StructField("source_file", StringType(), True),
        StructField("update_id", LongType(), True),
        StructField("side", StringType(), False),
        StructField("quote_type", StringType(), False),
        StructField("quote_price", DoubleType(), False),
        StructField("order_size", DoubleType(), False),
        StructField("tick_size", DoubleType(), False),
        StructField("mid", DoubleType(), True),
        StructField("microprice", DoubleType(), True),
        StructField("spread", DoubleType(), True),
        StructField("spread_bps", DoubleType(), True),
        StructField("best_bid", DoubleType(), True),
        StructField("best_ask", DoubleType(), True),
        StructField("best_bid_sz", DoubleType(), True),
        StructField("best_ask_sz", DoubleType(), True),
        # Distance of the hypothetical quote from the current same-side touch, in ticks.
        # +1 = improve (inside the spread), 0 = join the touch, -1 = sit one tick behind.
        StructField("ticks_from_touch", IntegerType(), False),
        # How many ticks the quote sits from mid, signed so larger => more passive.
        # Buy: (mid - quote) / tick. Sell: (quote - mid) / tick.
        StructField("ticks_from_mid", DoubleType(), True),
        # Standing size already at the quote price when we would arrive. Improve => 0
        # (new price). Join => displayed touch size (we assume back of queue). Behind =>
        # size already resting one tick off the touch.
        StructField("queue_ahead", DoubleType(), False),
        # queue_ahead / (queue_ahead + order_size). Closer to 1 means more size to burn
        # before a FIFO fill.
        StructField("queue_ahead_frac", DoubleType(), False),
        StructField("inside_spread", IntegerType(), False),
        # Touch imbalance (bid_sz - ask_sz) / (bid_sz + ask_sz). Positive => bid-heavy,
        # so a resting bid is less likely to be hit and a resting ask more likely.
        StructField("imbalance", DoubleType(), True),
        # Same quantity flipped so +1 always means more size on our side of the touch.
        StructField("same_side_imbalance", DoubleType(), True),
        StructField("same_side_touch_sz", DoubleType(), True),
        StructField("opp_side_touch_sz", DoubleType(), True),
        # Sum of displayed size over the nearest DEPTH_LEVELS levels on each side.
        StructField("same_side_depth_5", DoubleType(), True),
        StructField("opp_side_depth_5", DoubleType(), True),
        # microprice - mid. Positive => ask is thinner, buy pressure; negative => sell pressure.
        StructField("micro_minus_mid", DoubleType(), True),
        # Mid change over the past 1s (no lookahead). 0 if we do not yet have 1s of history.
        StructField("mid_chg_1s", DoubleType(), False),
        StructField("abs_mid_chg_1s", DoubleType(), False),
        # Stdev of successive mid diffs over the last VOL_WINDOW reconstructed states.
        StructField("realized_vol", DoubleType(), False),
        # Book-update intensity: how many L2 messages arrived in the last 1s.
        StructField("updates_1s", IntegerType(), False),
        # Inferred BBO "trades" in the last 1s / 5s. These are touch shrinks, not a public tape.
        StructField("trade_count_1s", IntegerType(), False),
        StructField("trade_count_5s", IntegerType(), False),
        StructField("touch_hit_rate_1s", DoubleType(), False),
        # Signed inferred flow over 5s: (buy_vol - sell_vol) / (buy_vol + sell_vol).
        # Aggressor buy volume lifts asks; that should raise P(fill) for a resting bid.
        StructField("aggressor_imbalance_5s", DoubleType(), False),
        StructField("time_since_trade_ms", LongType(), False),
        StructField("seconds_of_day", DoubleType(), True),
        # 1 if FillModel would fill any size within HORIZON_MS.
        StructField("filled_5s", IntegerType(), False),
    ]
)


def count_since(times, now, lookback_ms):
    
    cutoff = now - lookback_ms
    n = 0
    
    for t in reversed(times):

        if t <= cutoff:
            break
        
        if t <= now:
            n += 1
    
    return n


def flow_since(trades, now, lookback_ms):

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


def mid_at_or_before(mid_hist, target_t):

    for t, mid in reversed(mid_hist):

        if t <= target_t:

            return mid

    return None


def quote_candidates(state):

    # Only resting quotes. A buy at or through the ask is a take, not a 5s maker fill.

    best_bid = state["best_bid"]
    best_ask = state["best_ask"]
    tick = TICK_SIZE
    quotes = []

    placements = (
        ("join", 0),
        ("improve", 1),
        ("behind", -1),
    )

    for quote_type, ticks_from_touch in placements:
        buy_px = round(best_bid + ticks_from_touch * tick, 2)
        sell_px = round(best_ask - ticks_from_touch * tick, 2)

        if buy_px < best_ask:
            if quote_type == "join":
                queue = state["best_bid_sz"]
            elif quote_type == "improve":
                queue = 0.0
            else:
                queue = state["behind_bid_sz"]
            quotes.append(
                {
                    "side": "buy",
                    "quote_type": quote_type,
                    "quote_price": buy_px,
                    "ticks_from_touch": ticks_from_touch,
                    "queue_ahead": queue,
                }
            )

        if sell_px > best_bid:
            if quote_type == "join":
                queue = state["best_ask_sz"]
            elif quote_type == "improve":
                queue = 0.0
            else:
                queue = state["behind_ask_sz"]
            quotes.append(
                {
                    "side": "sell",
                    "quote_type": quote_type,
                    "quote_price": sell_px,
                    "ticks_from_touch": ticks_from_touch,
                    "queue_ahead": queue,
                }
            )

    return quotes


def feature_row(state, quote, past, future_trades, fill_model):

    side = quote["side"]
    mid = state["mid"]
    spread = state["spread"]
    bid_sz = state["best_bid_sz"]
    ask_sz = state["best_ask_sz"]
    depth = bid_sz + ask_sz
    imbalance = (bid_sz - ask_sz) / depth if depth > 0 else 0.0
    same_side_imbalance = imbalance if side == "buy" else -imbalance
    queue = float(quote["queue_ahead"])
    t = state["t"]

    if side == "buy":
        ticks_from_mid = (mid - quote["quote_price"]) / TICK_SIZE if TICK_SIZE else 0.0
        same_touch = bid_sz
        opp_touch = ask_sz
        same_depth = state["bid_depth_5"]
        opp_depth = state["ask_depth_5"]
    else:
        ticks_from_mid = (quote["quote_price"] - mid) / TICK_SIZE if TICK_SIZE else 0.0
        same_touch = ask_sz
        opp_touch = bid_sz
        same_depth = state["ask_depth_5"]
        opp_depth = state["bid_depth_5"]

    mid_1s = mid_at_or_before(past["mids"], t - LOOKBACK_1S_MS)
    mid_chg_1s = (mid - mid_1s) if mid_1s is not None else 0.0
    trade_count_1s, _, _ = flow_since(past["trades"], t, LOOKBACK_1S_MS)
    trade_count_5s, buy_vol_5s, sell_vol_5s = flow_since(past["trades"], t, LOOKBACK_5S_MS)
    flow_den = buy_vol_5s + sell_vol_5s
    aggressor_imbalance_5s = (buy_vol_5s - sell_vol_5s) / flow_den if flow_den > 0 else 0.0
    last_trade_t = past["trades"][-1]["t"] if past["trades"] else None
    time_since_trade_ms = int(min(t - last_trade_t, 60_000)) if last_trade_t is not None else 60_000

    # One hypothetical quote per call so alternative placements do not share the tape.
    fills = fill_model.match(
        [{
            "side": side,
            "price": quote["quote_price"],
            "size": ORDER_SIZE,
            "queue_ahead": queue,
        }],
        future_trades,
        t0=t,
        best_bid=state["best_bid"],
        best_ask=state["best_ask"],
        best_bid_sz=bid_sz,
        best_ask_sz=ask_sz,
    )
    label = int(any(fill["size"] > 0 for fill in fills))

    event_time = None
    if t is not None:
        event_time = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).replace(tzinfo=None)

    return {
        "ts": int(state["ts"]),
        "cts": int(state["cts"]) if state["cts"] is not None else None,
        "event_time": event_time,
        "symbol": state["symbol"],
        "source_file": state["source_file"],
        "update_id": int(state["update_id"]) if state["update_id"] is not None else None,
        "side": side,
        "quote_type": quote["quote_type"],
        "quote_price": float(quote["quote_price"]),
        "order_size": float(ORDER_SIZE),
        "tick_size": float(TICK_SIZE),
        "mid": float(mid),
        "microprice": float(state["microprice"]),
        "spread": float(spread),
        "spread_bps": float(1e4 * spread / mid) if mid else None,
        "best_bid": float(state["best_bid"]),
        "best_ask": float(state["best_ask"]),
        "best_bid_sz": float(bid_sz),
        "best_ask_sz": float(ask_sz),
        "ticks_from_touch": int(quote["ticks_from_touch"]),
        "ticks_from_mid": float(ticks_from_mid),
        "queue_ahead": queue,
        "queue_ahead_frac": queue / (queue + ORDER_SIZE),
        "inside_spread": int(quote["ticks_from_touch"] > 0),
        "imbalance": float(imbalance),
        "same_side_imbalance": float(same_side_imbalance),
        "same_side_touch_sz": float(same_touch),
        "opp_side_touch_sz": float(opp_touch),
        "same_side_depth_5": float(same_depth),
        "opp_side_depth_5": float(opp_depth),
        "micro_minus_mid": float(state["microprice"] - mid),
        "mid_chg_1s": float(mid_chg_1s),
        "abs_mid_chg_1s": float(abs(mid_chg_1s)),
        "realized_vol": float(realized_vol(past["mid_values"])),
        "updates_1s": int(count_since(past["update_times"], t, LOOKBACK_1S_MS)),
        "trade_count_1s": int(trade_count_1s),
        "trade_count_5s": int(trade_count_5s),
        "touch_hit_rate_1s": float(trade_count_1s / (LOOKBACK_1S_MS / 1000.0)),
        "aggressor_imbalance_5s": float(aggressor_imbalance_5s),
        "time_since_trade_ms": int(time_since_trade_ms),
        "seconds_of_day": float((t / 1000.0) % 86400.0),
        "filled_5s": int(label),
    }


def snapshot_state(bids, asks, ts, cts, symbol, source_file, update_id):

    bid_lvls = top_levels(bids, "bid", DEPTH_LEVELS)
    ask_lvls = top_levels(asks, "ask", DEPTH_LEVELS)
    if not bid_lvls or not ask_lvls:
        return None

    best_bid, best_bid_sz = bid_lvls[0]
    best_ask, best_ask_sz = ask_lvls[0]
    if best_ask <= best_bid:
        return None

    mid = (best_bid + best_ask) / 2.0
    depth = best_bid_sz + best_ask_sz
    micro = (best_ask * best_bid_sz + best_bid * best_ask_sz) / depth if depth > 0 else mid
    behind_bid = round(best_bid - TICK_SIZE, 2)
    behind_ask = round(best_ask + TICK_SIZE, 2)
    clock = cts if cts is not None else ts

    return {
        "t": int(clock),
        "ts": int(ts) if ts is not None else int(clock),
        "cts": int(cts) if cts is not None else None,
        "symbol": symbol,
        "source_file": source_file,
        "update_id": update_id,
        "mid": mid,
        "microprice": micro,
        "spread": best_ask - best_bid,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "best_bid_sz": best_bid_sz,
        "best_ask_sz": best_ask_sz,
        "behind_bid_sz": queue_ahead("buy", behind_bid, bids, asks),
        "behind_ask_sz": queue_ahead("sell", behind_ask, bids, asks),
        "bid_depth_5": float(sum(sz for _, sz in bid_lvls)),
        "ask_depth_5": float(sum(sz for _, sz in ask_lvls)),
    }


def reconstruct_group(rows):

    bids = {}
    asks = {}
    last_u = None
    states = []
    trades = []

    for row in rows:

        msg_type = row["type"]
        update_id = row["update_id"]
        if last_u is not None and update_id is not None and update_id <= last_u:
            continue

        bid_updates = json.loads(row["bids"]) # if row["bids"] else []
        ask_updates = json.loads(row["asks"]) # if row["asks"] else []

        ts = row["ts"]
        cts = row["cts"] if "cts" in row else None
        clock = cts if cts is not None else ts

        if msg_type != "snapshot":

            inferred = infer_trades(bids, asks, bid_updates, ask_updates)

            for trade in inferred:

                trade["t"] = int(clock)
                trades.append(trade)

        apply_side(bids, bid_updates, replace=(msg_type == "snapshot"))
        apply_side(asks, ask_updates, replace=(msg_type == "snapshot"))

        if update_id is not None:
            last_u = update_id

        state = snapshot_state(
            bids,
            asks,
            ts,
            cts,
            row["symbol"],
            row["source_file"],
            update_id,
        )

        if state is not None:
            states.append(state)

    return states, trades


def emit_group_features(states, trades):

    if not states:
        return

    max_t = states[-1]["t"]

    # maxlen=10_000 means the deque never holds more than 10,000 items. 
    # Each append adds a new mid, trade, or timestamp on the right.
    # Once it is full, the oldest item on the left is dropped automatically. 
    # That keeps the lookbacks (past["mids"], past["trades"], and so on) bounded 
    # without you having to delete old rows yourself.
    
    past = {
        "mids": deque(maxlen=10_000),
        "mid_values": deque(maxlen=VOL_WINDOW),
        "update_times": deque(maxlen=10_000),
        "trades": deque(maxlen=10_000),
    }

    trade_idx = 0
    fill_model = FillModel()

    for i, state in enumerate(states):

        t = state["t"]

        # Need a full 5s of subsequent book to label; drop the tail of each file.

        if t + HORIZON_MS > max_t:
            break

        # add all trades that occur before the current state time to the past["trades"] deque

        while trade_idx < len(trades) and trades[trade_idx]["t"] <= t:
            
            past["trades"].append(trades[trade_idx])
            trade_idx += 1

        # append mids, mid_values, and update_times to the past deques

        past["mids"].append((t, state["mid"]))
        past["mid_values"].append(state["mid"])
        past["update_times"].append(t)

        # Same 5s window FillModel uses. The slice is already past t; match applies the horizon.
        future_trades = trades_in_horizon(trades[trade_idx:], t, HORIZON_MS)

        for quote in quote_candidates(state):

            yield feature_row(state, quote, past, future_trades, fill_model)



def write_batch(spark, batch, mode):

    if not batch:
        return

    df = spark.createDataFrame([Row(**row) for row in batch], schema=FEATURE_SCHEMA)

    # One partition so the JDBC save uses a single connection. Local[*] otherwise
    # fans the batch out to one task per core, and those parallel sockets exhaust
    # the kernel buffer (ENOBUFS: "No buffer space available").

    df = df.coalesce(1)

    (
        df
        .write
        .format("jdbc")
        .option("url", os.getenv("DB_URL"))
        .option("driver", os.getenv("DB_DRIVER"))
        .option("user", os.getenv("USERNAME"))
        .option("password", os.getenv("PASSWORD"))
        .option("dbtable", os.getenv('FEATURES'))
        .option("batchsize", "10000")
        .mode(mode)
        .save()
    )

def row_from_spark(spark_row):

    # convert the spark row to a dictionary

    data = spark_row.asDict() if hasattr(spark_row, "asDict") else dict(spark_row)

    return {
        "ts": data.get("ts"),
        "cts": data.get("cts"),
        "type": data.get("type"),
        "symbol": data.get("symbol"),
        "update_id": data.get("update_id"),
        "seq": data.get("seq"),
        "bids": data.get("bids"),
        "asks": data.get("asks"),
        "source_file": data.get("source_file"),
    }


def main():

    load_dotenv()

    spark = (
        SparkSession
        .builder
        .appName("FillFeatures")
        .config("spark.jars", os.getenv("JAR_PATH"))
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .getOrCreate()
    )

    # read in orderbook data from DB

    query = (
        "(SELECT ts, cts, type, symbol, update_id, seq, bids, asks, source_file FROM public.orderbook "
        "ORDER BY source_file, ts, update_id, seq) AS orderbook_src"
    )
    
    raw = (
        spark
        .read
        .format("jdbc")
        .option("url", os.getenv("DB_URL"))
        .option("driver", os.getenv("DB_DRIVER"))
        .option("user", os.getenv("USERNAME"))
        .option("password", os.getenv("PASSWORD"))
        .option("dbtable", query)
        .option("fetchsize", "50000")
        .load()
    )

    # coalesce to 1 partition so toLocalIterator walks the SQL ORDER BY sequentially
    
    raw = raw.coalesce(1)

    # initialize variables for batch and writing

    batch = []
    mode = "overwrite"

    # groupby yields each consecutive (symbol, source_file) run, including the last one

    rows = (row_from_spark(spark_row) for spark_row in raw.toLocalIterator())
    row_count = 0

    for _key, group in groupby(rows, key=lambda row: (row["symbol"], row["source_file"])):

        # group_rows are the rows being processed in the current group
        # turns the grouped messages into a time series of current books plus inferred trades.
        # Snapshots reset the book; later rows are diffs

        states, trades = reconstruct_group(list(group))

        # For each reconstructed state, invent a few resting quotes (join / improve / behind) x (buy / sell) = 6 total quotes
        # Predictors come from the past book. filled_5s comes from FillModel over the next 5 seconds.
        # New columns are calculated here, inside feature_row()

        for feature_row in emit_group_features(states, trades):

            batch.append(feature_row)

            if len(batch) >= WRITE_BATCH:

                write_batch(spark, batch, mode)

                row_count += len(batch)
                if row_count % 30_000 == 0: print(f"completed writing {row_count} rows to features table")

                batch = []
                mode = "append"
    
    # write any remaining rows to the database

    if batch:

        write_batch(spark, batch, mode)

    spark.stop()


if __name__ == "__main__":
    
    main()
