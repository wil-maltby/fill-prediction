from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType, TimestampType
from fill_simulator import FillSimulator
from datetime import datetime, timezone
from pyspark.sql import SparkSession
from dotenv import load_dotenv
from itertools import groupby
from collections import deque
from pyspark.sql import Row
from parameters import *
from utils import *
import json
import os

# ====================================================================================================
#    Feature Schema
# ====================================================================================================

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
        StructField("microprice", DoubleType(), True), # weighted average of best bid and best ask
        StructField("spread", DoubleType(), True),
        StructField("spread_bps", DoubleType(), True),
        StructField("best_bid", DoubleType(), True),
        StructField("best_ask", DoubleType(), True),
        StructField("best_bid_sz", DoubleType(), True),
        StructField("best_ask_sz", DoubleType(), True),
        StructField("ticks_from_touch", IntegerType(), False), # distance of the hypothetical quote from the current same-side touch, in ticks
        StructField("ticks_from_mid", DoubleType(), True), # number of ticks the quote sits from mid, signed so larger => more passive.
        StructField("queue_ahead", DoubleType(), False), # standing size already at the quote price when we would arrive. Improve => 0 (new price). Join => displayed touch size (we assume back of queue). Behind => size already resting one tick off the touch.
        StructField("queue_ahead_frac", DoubleType(), False), # queue_ahead / (queue_ahead + order_size). Closer to 1 means more size to burn before a FIFO fill.
        StructField("inside_spread", IntegerType(), False), # 1 if the quote is inside the spread, 0 otherwise
        StructField("imbalance", DoubleType(), True), # touch imbalance (bid_sz - ask_sz) / (bid_sz + ask_sz). Positive => bid-heavy, so a resting bid is less likely to be hit and a resting ask more likely.
        StructField("same_side_imbalance", DoubleType(), True), # same_side_imbalance = imbalance if side == "buy" else -imbalance
        StructField("same_side_touch_sz", DoubleType(), True),
        StructField("opp_side_touch_sz", DoubleType(), True),
        StructField("same_side_depth_5", DoubleType(), True), # sum of displayed size over the nearest DEPTH_LEVELS levels on each side.
        StructField("opp_side_depth_5", DoubleType(), True), # sum of displayed size over the nearest DEPTH_LEVELS levels on the opposite side.
        StructField("micro_minus_mid", DoubleType(), True), # microprice - mid. Positive => ask is thinner, buy pressure; negative => sell pressure.
        StructField("mid_chg_1s", DoubleType(), False), # mid change over the past 1s (no lookahead). 0 if we do not yet have 1s of history.
        StructField("abs_mid_chg_1s", DoubleType(), False), # absolute value of mid change over the past 1s
        StructField("realized_vol", DoubleType(), False), # stdev of successive mid diffs over the last VOL_WINDOW reconstructed states.
        StructField("updates_1s", IntegerType(), False), # book-update intensity: how many L2 messages arrived in the last 1s.
        StructField("trade_count_1s", IntegerType(), False), # inferred BBO "trades" in the last 1s / 5s. These are touch shrinks, not a public tape.
        StructField("trade_count_5s", IntegerType(), False),
        StructField("touch_hit_rate_1s", DoubleType(), False), # signed inferred flow over 5s: (buy_vol - sell_vol) / (buy_vol + sell_vol). Aggressor buy volume lifts asks; that should raise P(fill) for a resting bid.
        StructField("aggressor_imbalance_5s", DoubleType(), False),
        StructField("time_since_trade_ms", LongType(), False), # time since the last trade
        StructField("seconds_of_day", DoubleType(), True), # seconds of the day
        StructField("filled_5s", IntegerType(), False), # 1 if FillSimulator would fill any size within HORIZON_MS.
    ]
)

# ====================================================================================================
#    Helper Functions
# ====================================================================================================

def count_since(times, now, lookback_ms):

    """
    Count number of timestamps within the lookback window.
    """
    
    cutoff = now - lookback_ms
    n = 0
    
    for t in reversed(times):

        if t <= cutoff:
            break
        
        if t <= now:
            n += 1
    
    return n


def flow_since(trades, now, lookback_ms):

    """
    Count number of trades within the lookback window.
    """

    cutoff = now - lookback_ms
    count = 0
    buy_volume = 0.0
    sell_volume = 0.0
    
    for trade in reversed(trades):
        
        t = trade["t"]
        
        if t <= cutoff:
            break
        
        if t > now:
            continue
        
        count += 1
        
        if trade["side"] == "buy":
            buy_volume += trade["size"]
        
        else:
            sell_volume += trade["size"]
    
    return count, buy_volume, sell_volume


def mid_at_or_before(mid_hist, target_t):

    """
    Find the mid at or before the target timestamp.
    """

    for t, mid in reversed(mid_hist):

        if t <= target_t:

            return mid

    return None


def quote_candidates(state):

    """
    Generate two-sided (buy and sell) quote candidates for a given state.
    """

    best_bid = state["best_bid"]
    best_ask = state["best_ask"]
    quotes = []

    # quote placements we will consider relative to the current best bid and ask

    placements = (
        ("join", 0),
        ("improve", 1),
        ("behind", -1),
    )

    # iterate over the potential quote placements

    for quote_type, ticks_from_touch in placements:

        # calculate the quote price for the current placement

        buy_px = round(best_bid + ticks_from_touch * TICK_SIZE, 2)
        sell_px = round(best_ask - ticks_from_touch * TICK_SIZE, 2)

        # if the buy quote price is less than the best ask, keep it

        if buy_px < best_ask:

            # set queue ahead based on the quote type

            if quote_type == "join": queue = state["best_bid_sz"]
            elif quote_type == "improve": queue = 0.0
            else: queue = state["behind_bid_sz"]
            
            # append the buy quote

            quotes.append(
                {
                    "side": "buy",
                    "quote_type": quote_type,
                    "quote_price": buy_px,
                    "ticks_from_touch": ticks_from_touch,
                    "queue_ahead": queue,
                }
            )
        
        # if the sell quote price is greater than the best bid, keep it

        if sell_px > best_bid:

            # set queue ahead based on the quote type

            if quote_type == "join": queue = state["best_ask_sz"]
            elif quote_type == "improve": queue = 0.0
            else: queue = state["behind_ask_sz"]
            
            # append the sell quote
            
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

    """
    Generate a feature row for a given state and quote.
    Uses the FillSimulator to determine if the quote would be filled within time horizon.
    """

    # base cols

    t = state["t"]
    side = quote["side"]
    mid = state["mid"]
    spread = state["spread"]
    bid_sz = state["best_bid_sz"]
    ask_sz = state["best_ask_sz"]
    queue = float(quote["queue_ahead"])
    depth = bid_sz + ask_sz
    imbalance = (bid_sz - ask_sz) / depth if depth > 0 else 0.0
    
    # side-dependent cols
    
    same_side_imbalance = imbalance if side == "buy" else -imbalance
    ticks_from_mid = (mid - quote["quote_price"]) / TICK_SIZE if side == "buy" else (quote["quote_price"] - mid) / TICK_SIZE
    same_touch = bid_sz if side == "buy" else ask_sz
    opp_touch = ask_sz if side == "buy" else bid_sz
    same_depth = state["bid_depth_5"] if side == "buy" else state["ask_depth_5"]
    opp_depth = state["ask_depth_5"] if side == "buy" else state["bid_depth_5"]

    # time-dependent cols
    
    mid_1s = mid_at_or_before(past["mids"], t - LOOKBACK_1S_MS)                                         # mid at or before 1s ago
    mid_chg_1s = (mid - mid_1s) if mid_1s is not None else 0.0                                          # mid change over the past 1s
    trade_count_1s, _, _ = flow_since(past["trades"], t, LOOKBACK_1S_MS)                                # trade count over the past 1s
    trade_count_5s, buy_vol_5s, sell_vol_5s = flow_since(past["trades"], t, LOOKBACK_5S_MS)             # trade count over the past 5s
    flow_den = buy_vol_5s + sell_vol_5s                                                                 # denominator for aggressor imbalance
    aggressor_imbalance_5s = (buy_vol_5s - sell_vol_5s) / flow_den if flow_den > 0 else 0.0             # aggressor imbalance over the past 5s
    last_trade_t = past["trades"][-1]["t"] if past["trades"] else None                                  # timestamp of the last trade
    time_since_trade_ms = int(min(t - last_trade_t, 60_000)) if last_trade_t is not None else 60_000    # time since the last trade in milliseconds

    # Bring in the FillSimulator to determine if the quote would be filled within the time horizon.

    fills = fill_model.match(
        [{
            "side": side,
            "price": quote["quote_price"],
            "size": order_size,
            "queue_ahead": queue,
        }],
        future_trades,
        t0=t,
        best_bid=state["best_bid"],
        best_ask=state["best_ask"],
        best_bid_sz=bid_sz,
        best_ask_sz=ask_sz,
    )
    
    # label is 1 if the quote would be filled within the time horizon, 0 otherwise

    label = int(any(fill["size"] > 0 for fill in fills))
    
    # convert the timestamp to a datetime object

    event_time = None
    if t is not None:
        event_time = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).replace(tzinfo=None)

    # return the feature row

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
        "order_size": float(order_size),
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
        "queue_ahead_frac": queue / (queue + order_size),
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

    """
    Generate a snapshot state from the bids and asks.
    """

    # get the top n levels of the bid and ask books if not empty []

    bid_lvls = top_levels(bids, "bid", DEPTH_LEVELS)
    ask_lvls = top_levels(asks, "ask", DEPTH_LEVELS)
    if not bid_lvls or not ask_lvls:
        return None

    # get the best bid and ask levels and the size

    best_bid, best_bid_sz = bid_lvls[0]
    best_ask, best_ask_sz = ask_lvls[0]
    if best_ask <= best_bid:
        return None

    # calculate other values to explain the book

    mid = (best_bid + best_ask) / 2.0
    depth = best_bid_sz + best_ask_sz
    micro = (best_ask * best_bid_sz + best_bid * best_ask_sz) / depth if depth > 0 else mid
    behind_bid = round(best_bid - TICK_SIZE, 2)
    behind_ask = round(best_ask + TICK_SIZE, 2)

    return {
        "t": int(cts),
        "ts": int(ts),
        "cts": int(cts),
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


def create_time_series(rows):

    """
    Create a time series of states and trades from a set of rows.
    """

    bids = {}
    asks = {}
    last_u = None
    states = []
    trades = []

    for row in rows:

        # get basic row info
        # skip for overlapping update ids when switching files

        msg_type = row["type"]
        update_id = row["update_id"]
        if last_u is not None and update_id <= last_u:
            continue

        bid_updates = json.loads(row["bids"])
        ask_updates = json.loads(row["asks"])

        ts = row["ts"]
        cts = row["cts"]

        # if message is a delta, infer trades and add to the trades list

        if msg_type != "snapshot":

            inferred = infer_trades(bids, asks, bid_updates, ask_updates)

            for trade in inferred:

                trade["t"] = int(cts)
                trades.append(trade)

        # apply the new levels to the book

        apply_side(bids, bid_updates, replace=(msg_type == "snapshot"))
        apply_side(asks, ask_updates, replace=(msg_type == "snapshot"))

        # update the last update id

        last_u = update_id

        # generate a snapshot state

        state = snapshot_state(
            bids,
            asks,
            ts,
            cts,
            row["symbol"],
            row["source_file"],
            update_id,
        )

        # if not None, add to the states list

        if state is not None:
            states.append(state)

    return states, trades


def emit_group_features(states, trades):

    """
    Emit features for a set of states and trades.
    """

    # if no states, do nothing

    if not states:
        return

    # Each append adds a new mid, trade, or timestamp on the right.
    # Once full, deque drops the oldest item on the left.
    
    past = {
        "mids": deque(maxlen=HIST_MAXLEN),
        "mid_values": deque(maxlen=VOL_WINDOW),
        "update_times": deque(maxlen=HIST_MAXLEN),
        "trades": deque(maxlen=HIST_MAXLEN),
    }

    # initialize the trade index, final timestamp, and fill simulator

    trade_idx = 0
    max_t = states[-1]["t"]
    fill_model = FillSimulator()

    # iterate over the states

    for state in states:

        # check there's enough time left

        t = state["t"]
        t1 = t + HORIZON_MS
        if t1 > max_t:
            break

        # add all trades that occur before the current state time to the deque

        while trade_idx < len(trades) and trades[trade_idx]["t"] <= t:
            
            past["trades"].append(trades[trade_idx])
            trade_idx += 1

        # append mids, mid_values, and update_times to the past deques

        past["mids"].append((t, state["mid"]))
        past["mid_values"].append(state["mid"])
        past["update_times"].append(t)

        # keep only those within the horizon

        future_trades = []

        for trade in trades[trade_idx:]:

            if trade["t"] > t1:
                break

            future_trades.append(trade)

        # iterate over the quote candidates
        # yielding a feature row for each so we can use an iterator

        for quote in quote_candidates(state):

            yield feature_row(state, quote, past, future_trades, fill_model)


def write_batch(spark, batch, mode):

    """
    Write a batch of feature rows to the database using Spark.
    """

    df = spark.createDataFrame(
        [Row(**row) for row in batch],  # unpack dict into row object
        schema=FEATURE_SCHEMA
    )

    df = df.coalesce(1)   # avoid crashing while writing in parallel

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

    """
    convert the spark row to a dictionary
    """

    data = spark_row.asDict()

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

    # start the spark session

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
        "(SELECT ts, cts, type, symbol, update_id, seq, bids, asks, source_file "
        "FROM public.orderbook "
        "ORDER BY source_file, ts, update_id, seq) "
        "AS orderbook_src"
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

    # grouped rows are the rows being processed in the current group

    for _, group in groupby(rows, key=lambda row: (row["symbol"], row["source_file"])):

        # turns the grouped messages into a time series of current books plus inferred trades

        states, trades = create_time_series(list(group))

        # for each reconstructed state, invent a few resting quotes (join / improve / behind) x (buy / sell) = 6 total quotes
        # calculate features for each quote and write in batches

        for feature_row in emit_group_features(states, trades):

            batch.append(feature_row)

            if len(batch) >= WRITE_BATCH:

                write_batch(spark, batch, mode)

                row_count += len(batch)
                if row_count % 30_000 == 0: print(f"completed writing {row_count} rows to features table")

                batch = []
                mode = "append"
    
    # write any remaining rows to the database (didn't hit batch limit on last group)

    if batch:

        write_batch(spark, batch, mode)

    spark.stop()


if __name__ == "__main__":
    
    main()
