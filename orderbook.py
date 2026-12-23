from pyspark.sql import SparkSession
from dotenv import load_dotenv
from utils import *
import json
import os


class OrderBook:

    def __init__(self, depth_levels=None, start_ts=None, end_ts=None):

        self.depth_levels = depth_levels
        self.bids = {}
        self.asks = {}
        self.ts = None
        self.clock = None
        self.symbol = None
        self.exhausted = False

        self._last_u = None
        self._pending = None
        self._rows = None

        # connect to local database

        load_dotenv()
        self._spark = (
            SparkSession.builder
            .appName("PostgreSQLConnection")
            .config("spark.jars", os.getenv("JAR_PATH"))
            .config("spark.driver.memory", "4g")
            .config("spark.driver.maxResultSize", "2g")
            .getOrCreate()
        )

        # query once so the replay loop is local

        query = (
            "(SELECT ts, cts, type, symbol, update_id, bids, asks "
            f"FROM {os.getenv("ORDERBOOK")} "
            f"WHERE ts BETWEEN '{start_ts}' AND '{end_ts}' "
            f"ORDER BY source_file, ts, update_id, seq) AS orderbook_replay"
        )

        # fetch 50k rows per batch

        df = (
            self._spark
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
        
        self._rows = iter(df.collect())
        self._spark.stop()
        self._spark = None

        # initialize order book to skip forward to the first snapshot message (not a delta update)

        while True:

            msg = self._read_message()

            if msg.get("type") == "snapshot":

                self._apply(msg)
                break


    def _read_message(self):
    
        """
        read the next message from the single orderbook query
        """
        
        try:

            row = next(self._rows)

        except StopIteration:

            self.exhausted = True
            return None

        return {
            "ts": row.ts,
            "clock": int(row.cts),
            "type": row.type,
            "data": {
                "s": row.symbol,
                "u": row.update_id,
                "b": json.loads(row.bids),
                "a": json.loads(row.asks),
            },
        }

    
    def _next_applicable(self, consume=False):

        """
        checks the next message is applicable to the order book
        get the u value (incrementing message ID) for the next message & check it is after last message
        if consume is True, remove the message from the queue
        """
    
        while True:

            # if there are messages left, we have a pending message

            if self._pending is None and not self.exhausted:

                self._pending = self._read_message()

            msg = self._pending

            # return None when we've exhausted the replay and nothing is left pending

            if msg is None:

                return None
                
            u = msg.get("data").get("u")

            # avoid processing duplicate messages from overlapping data files

            if u <= self._last_u:

                self._pending = None
                continue

            # remove message from the queue if consume is True

            if consume:

                self._pending = None

            # return the message

            return msg


    def _apply(self, msg):

        """
        apply the new message to the order book
        bids and asks are applied separately using apply_side
        """
        
        # get bids/asks from message and whether it is a snapshot

        data = msg.get("data")
        snpsht_bool = msg.get("type") == "snapshot"

        # update the bids and asks individually using apply_side
        
        apply_side(self.bids, data.get("b"), replace=snpsht_bool)
        apply_side(self.asks, data.get("a"), replace=snpsht_bool)
        
        # update other info from message

        self.ts = msg.get("ts")
        self.clock = msg.get("clock", self.ts)
        self.symbol = data.get("s", self.symbol)
        self._last_u = data.get("u")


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


    def update(self):
        
        """
        update the order book with the next applicable message using _apply
        consume=True removes the message from the queue
        """
        
        msg = self._next_applicable(consume=True)

        if msg is None:
            return False

        self._apply(msg)

        return True


    def collect_trades(self, t0, horizon_ms):

        """
        Apply every message with clock <= t0 + horizon_ms.
        Returned trades are those with t0 < clock <= t0 + horizon_ms.
        Same-timestamp trades still update the book and the event tape.
        Covered is False when the replay ends first
        """
    
        # calculate the end time and initialize tracker variables

        t0 = int(t0)
        t1 = t0 + int(horizon_ms)
        trades = []
        events = []
        covered = False

        # loop through messages until end time is reached OR replay ends first (covered stays False)

        while True:

            # get the next applicable message

            msg = self._next_applicable(consume=False)

            # end the loop if there are no more messages, covered stays False

            if msg is None:
                break
        
            # check the clock value from the message

            clock = int(msg.get("clock"))

            # end the loop if clock is past the end time

            if clock > t1:
                covered = True
                break

            # generate trades implied by the message

            msg_trades = []

            for trade in self.generate_tape():
                
                stamped = dict(trade)
                stamped["t"] = clock
                msg_trades.append(stamped)
            
            # add the msg_trades list to the trades list to continuously build list of trades over horizon
            # Quotes placed at t0 can only be filled by later trades.
            # Messages at clock <= t0 still have to be applied so the book
            # and the fill-score events stay current.

            if clock > t0:
                trades.extend(msg_trades)

            # if there's no next message, update this iteration's events and break

            if not self.update():

                events.append({"t": clock, "mid": None, "trades": msg_trades})
                break

            # add the current iteration's events to the events list

            events.append({"t": clock, "mid": self.mid_price, "trades": msg_trades})

            # set covered to True if we made it the full horizon

            if clock >= t1:
                covered = True

        return trades, covered, events


    def generate_tape(self):
    
        """
        Trades implied by the next message. Leaves that message pending.
        These trades are what do or do not fill our order.
        Snapshots replace the book and do not imply trades.
        """

        # get the next applicable message BUT do not consume it yet

        msg = self._next_applicable(consume=False)

        if msg is None or msg.get("type") == "snapshot":

            return []
        
        # get bids and asks then infer trades

        data = msg.get("data")
        trades = infer_trades(self.bids, self.asks, data.get("b"), data.get("a"))

        return trades


    def snapshot(self):

        """
        return the current order book as a snapshot
        """

        # get the top levels of the bids and asks
    
        bids = top_levels(self.bids, "bid", self.depth_levels)
        asks = top_levels(self.asks, "ask", self.depth_levels)

        # we protect against a one-sided book here

        mid = (bids[0][0] + asks[0][0]) / 2.0 if bids and asks else 0.0
        spread = (asks[0][0] - bids[0][0]) if bids and asks else 0.0
        
        # calculate the microprice (weighted average of the best bid and ask)

        if bids and asks:
            bid_px, bid_sz = bids[0]
            ask_px, ask_sz = asks[0]
            depth = bid_sz + ask_sz
            micro = (ask_px * bid_sz + bid_px * ask_sz) / depth if depth > 0 else mid
        else:
            micro = 0.0

        # return the snapshot

        return {
            "mid_price": mid,
            "microprice": micro,
            "spread": spread,
            "bids": bids,
            "asks": asks,
            "ts": self.ts,
            "clock": self.clock,
        }

