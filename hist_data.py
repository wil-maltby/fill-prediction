import json
import os

from dotenv import load_dotenv
from pyspark.sql import SparkSession


def parse_levels(raw):
    if raw is None:
        return []
    if isinstance(raw, str):
        return json.loads(raw) if raw else []
    return list(raw)


def apply_side(book, levels, replace):
    # Snapshot replaces the side; a delta patches sizes in place (0 removes the level).
    if replace:
        book.clear()
    for price_s, size_s in levels:
        price = float(price_s)
        size = float(size_s)
        if size == 0:
            book.pop(price, None)
        else:
            book[price] = size


def infer_trades(bids, asks, bid_updates, ask_updates):

    # Infer other people's trades from an L2 delta. Size shrinks on a cancel or a trade;
    # those cannot be told apart from the delta alone. Only treat a shrink as a trade if
    # it happened at the current best bid or best ask. Deeper shrinks are assumed cancels.
    # Require a two-sided book: false fills are worse than missed fills.

    trades = []
    if not bids or not asks:
        return trades

    best_bid = max(bids)
    best_ask = min(asks)

    for price_s, size_s in bid_updates:
        price = float(price_s)
        new_size = float(size_s)
        old_size = bids.get(price, 0.0)
        if price == best_bid and new_size < old_size:
            trades.append({
                "price": price,
                "size": round(old_size - new_size, 8),
                "side": "sell",
            })

    for price_s, size_s in ask_updates:
        price = float(price_s)
        new_size = float(size_s)
        old_size = asks.get(price, 0.0)
        if price == best_ask and new_size < old_size:
            trades.append({
                "price": price,
                "size": round(old_size - new_size, 8),
                "side": "buy",
            })

    return trades


def top_levels(book, side, n=None):
    prices = sorted(book, reverse=(side == "bid"))
    if n is not None:
        prices = prices[:n]
    return [(px, book[px]) for px in prices]


def create_spark(app_name):
    load_dotenv()
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.jars", os.getenv("JAR_PATH"))
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .getOrCreate()
    )


def jdbc_options(spark_reader_or_writer):
    return (
        spark_reader_or_writer.format("jdbc")
        .option("url", os.getenv("DB_URL"))
        .option("driver", os.getenv("DB_DRIVER"))
        .option("user", os.getenv("USERNAME"))
        .option("password", os.getenv("PASSWORD"))
    )


class OrderBook:

    def __init__(self, depth_levels=None, start_ts=None, end_ts=None):

        self.depth_levels = depth_levels
        self.bids = {}
        self.asks = {}
        self.ts = None
        self.clock = None
        self.last_clock = None
        self.symbol = None
        self.exhausted = False

        self._last_u = None
        self._pending = None
        self._spark = None
        self._rows = None

        self._spark = create_spark("PostgreSQLConnection")

        table = os.getenv("ORDERBOOK", "public.orderbook")

        # One JDBC query using the .env driver; collect once so the replay loop is local.
        query = (
            "(SELECT ts, cts, type, symbol, update_id, bids, asks "
            f"FROM {table} "
            f"WHERE ts BETWEEN '{start_ts}' AND '{end_ts}' "
            f"ORDER BY source_file, ts, update_id, seq) AS orderbook_replay"
        )

        df = (
            jdbc_options(self._spark.read)
            .option("dbtable", query)
            .option("fetchsize", "50000")
            .load()
        )

        rows = df.collect()
        if rows:
            last = rows[-1]
            cts = getattr(last, "cts", None)
            self.last_clock = int(cts if cts is not None else last.ts)
        self._rows = iter(rows)
        self._spark.stop()
        self._spark = None

        # Initialize the order book to skip forward to the first snapshot message (not a delta update)
        # A delta is only the level changes, not the entire order book.

        while True:

            msg = self._read_message()

            if msg is None:

                raise ValueError("No order book messages found")

            if msg.get("type") == "snapshot":

                self._apply(msg)
                break


    # read the next message from the single orderbook query

    def _read_message(self):

        try:

            row = next(self._rows)

        except StopIteration:

            self.exhausted = True
            return None

        ts = row.ts
        cts = getattr(row, "cts", None)
        # Same clock as transform_db: cts when it is present, otherwise ts.
        clock = cts if cts is not None else ts

        return {
            "ts": ts,
            "clock": int(clock) if clock is not None else None,
            "type": row.type,
            "data": {
                "s": row.symbol,
                "u": row.update_id,
                "b": parse_levels(row.bids),
                "a": parse_levels(row.asks),
            },
        }


    # checks the next message is applicable to the order book
    # get the u value (incrementing message ID) for the next message & check its after last message
    # if consume is True, remove the message from the queue

    def _next_applicable(self, consume=False):

        while True:

            if self._pending is None and not self.exhausted:

                self._pending = self._read_message()

            msg = self._pending

            if msg is None:

                return None
                
            u = (msg.get("data") or {}).get("u")

            if self._last_u is not None and u is not None and u <= self._last_u:

                self._pending = None
                continue

            if consume:

                self._pending = None

            return msg


    # apply the new message to the order book
    # bids and asks are applied separately using apply_side

    def _apply(self, msg):
        
        data = msg.get("data") or {}
        is_snapshot = msg.get("type") == "snapshot"
        
        apply_side(self.bids, data.get("b") or [], replace=is_snapshot)
        apply_side(self.asks, data.get("a") or [], replace=is_snapshot)
        
        self.ts = msg.get("ts")
        self.clock = msg.get("clock", self.ts)
        self.symbol = data.get("s", self.symbol)
        
        u = data.get("u")

        if u is not None:
            self._last_u = u


    @property
    def mid_price(self):

        if not self.bids or not self.asks:

            return 0.0

        return (max(self.bids) + min(self.asks)) / 2.0


    @property
    def spread(self):

        if not self.bids or not self.asks:

            return 0.0

        return min(self.asks) - max(self.bids)


    # update the order book with the next applicable message using _apply
    # consume=True removes the message from the queue

    def update(self):

        msg = self._next_applicable(consume=True)

        if msg is None:
            return False

        self._apply(msg)

        return True


    def collect_trades(self, t0, horizon_ms):

        # Apply every message with clock <= t0 + horizon_ms. Trades inferred
        # from those messages are stamped with that clock. A message past the
        # horizon stays pending. covered is False when the replay ends first,
        # which is the same tail drop the training label uses.

        t1 = int(t0) + int(horizon_ms)
        trades = []
        events = []
        covered = False

        while True:

            msg = self._next_applicable(consume=False)

            if msg is None:
                break

            clock = msg.get("clock")

            if clock is None:
                if not self.update():
                    break
                continue

            clock = int(clock)

            if clock > t1:
                covered = True
                break

            msg_trades = []
            for trade in self.generate_tape():
                stamped = dict(trade)
                stamped["t"] = clock
                msg_trades.append(stamped)
            trades.extend(msg_trades)

            if not self.update():
                events.append({"t": clock, "mid": None, "trades": msg_trades})
                break

            events.append({"t": clock, "mid": self._feature_mid(), "trades": msg_trades})

            if clock >= t1:
                covered = True

        return trades, covered, events

    def _feature_mid(self):
        # Training drops a one-sided or crossed book. Those updates still carry trades.
        if not self.bids or not self.asks or self.spread <= 0:
            return None
        return self.mid_price


    # Trades implied by the next message. Leaves that message pending.
    # Snapshots replace the book and do not imply trades.

    def generate_tape(self):

        msg = self._next_applicable(consume=False)

        if msg is None or msg.get("type") == "snapshot":

            return []
        
        data = msg.get("data") or {}

        return infer_trades(self.bids, self.asks, data.get("b") or [], data.get("a") or [])


    # return the current order book as a snapshot
    # sorted by price and depth levels are optional
    # mid is the BBO midpoint; microprice size-weights that midpoint toward the thinner side

    def snapshot(self):

        bids = top_levels(self.bids, "bid", self.depth_levels)
        asks = top_levels(self.asks, "ask", self.depth_levels)

        mid = (bids[0][0] + asks[0][0]) / 2.0 if bids and asks else 0.0
        spread = (asks[0][0] - bids[0][0]) if bids and asks else 0.0
        if bids and asks:
            bid_px, bid_sz = bids[0]
            ask_px, ask_sz = asks[0]
            depth = bid_sz + ask_sz
            micro = (ask_px * bid_sz + bid_px * ask_sz) / depth if depth > 0 else mid
        else:
            micro = 0.0

        return {
            "mid_price": mid,
            "microprice": micro,
            "spread": spread,
            "bids": bids,
            "asks": asks,
            "ts": self.ts,
            "clock": self.clock,
        }


    def close(self):

        self._rows = None

        if self._spark is not None:

            self._spark.stop()
            self._spark = None

