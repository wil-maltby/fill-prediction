from collections import deque
from fill_score import FillScorer

# Placements the fill model was trained on, in ticks from the same-side touch.
# +1 improves inside the spread, 0 joins the touch, -1 sits one tick behind.
TOUCH_PLACEMENTS = (
    ("join", 0),
    ("improve", 1),
    ("behind", -1),
)
TICK_SIZE = 0.01


def realized_vol(mids):
    if len(mids) < 2:
        return 0.0
    diffs = [mids[i] - mids[i - 1] for i in range(1, len(mids))]
    mean = sum(diffs) / len(diffs)
    var = sum((diff - mean) ** 2 for diff in diffs) / len(diffs)
    return var ** 0.5


class BasicMarketMaker:

    def __init__(
        self,
        order_size=1,
        spread=0.1,
        kappa=0.02,
        alpha=0.01,
        start_ts=None,
        end_ts=None,
        fee=0.001,
        spread_mult=0.85,
        max_spread=1.5,
        vol_window=50,
        vol_mult=3.0,
        fill_model_path=None,
    ):

        self.order_size = order_size
        self.spread = spread
        self.kappa = kappa
        self.alpha = alpha
        self.start_ts = start_ts
        self.end_ts = end_ts
        if start_ts is None or end_ts is None:
            self.span = 0
        else:
            self.span = end_ts - start_ts
        self.fee = fee
        self.spread_mult = spread_mult
        self.max_spread = max_spread
        self.vol_mult = vol_mult
        self.position = 0
        self.cash = 0.0
        self.orders = []
        self.last_spread = spread
        self._mids = deque(maxlen=vol_window)
        self.fill_scorer = None
        if fill_model_path:
            
            self.fill_scorer = FillScorer.load(fill_model_path)
        self.model_quotes = 0
        self.legacy_quotes = 0
        self.model_p_fill_sum = 0.0

    def get_fair_price(self, market_data):
        micro = market_data.get("microprice")
        if micro is not None and micro > 0:
            return micro

        bids = market_data.get("bids") or []
        asks = market_data.get("asks") or []
        if bids and asks:
            bid_px, bid_sz = bids[0]
            ask_px, ask_sz = asks[0]
            depth = bid_sz + ask_sz
            if depth > 0:
                return (ask_px * bid_sz + bid_px * ask_sz) / depth

        return market_data.get("mid_price", 100.0)

    # The reservation price is the "private valuation" at which the market maker is indifferent to buying or selling an additional unit,
    # taking into account their current inventory, risk aversion, and how much time is left to trade.
    #
    # In this implementation, reservation price = fair - position * (kappa * tau + alpha):
    #   - fair: microprice when the BBO has size, otherwise raw mid.
    #   - position: current inventory held by the maker.
    #   - kappa: parameter controlling risk aversion to inventory (higher = more sensitive).
    #   - tau: fraction of the [start_ts, end_ts] window still ahead.
    #   - alpha: static penalty for inventory (encourages makers to stay closer to flat).
    #
    # The term (kappa * tau + alpha) is the effective penalty per unit inventory.
    # When the maker holds a positive position, this lowers their reservation price (they'll only buy at a discount).
    # When the position is negative, it raises their reservation price (they'll only sell at a premium).
    # As time runs out (tau → 0), risk aversion drops, and reservation price approaches fair - position * alpha.

    def time_remaining(self, ts):
        # Missing or zero-length window keeps the full inventory penalty.
        if self.span <= 0 or ts is None:
            return 1.0
        return min(1.0, max((self.end_ts - ts) / self.span, 0.0))

    def reservation_price(self, mid, ts):
        tau = self.time_remaining(ts)
        return mid - self.position * (self.kappa * tau + self.alpha)

    def marked_wealth(self, mid):
        
        return self.cash + self.position * mid

    # Quoted width is no longer a constant. Reservation still sets the quote *center*;
    # this sets how far bid/ask sit from that center.
    #
    # quote_spread = clamp(max(floor, book * spread_mult) + vol_mult * sigma, floor, max)
    #   - floor: max(self.spread, 2 * fee * mid). Covers a round-trip fee and a
    #     minimum half-spread so we never sit inside a tight book for free.
    #   - book * spread_mult: track live BBO width (spread_mult=0.85 sits just inside).
    #   - vol_mult * sigma: widen when the mid has been jumping over the last vol_window
    #     snapshots. sigma is the stdev of successive mid changes, in price units.
    #   - max_spread: cap so a one-sided / gapped book does not send quotes to the moon.

    def _update_vol(self, mid):
        if mid > 0:
            self._mids.append(mid)

    def realized_vol(self):
        return realized_vol(self._mids)

    def quote_spread(self, market_data):
        mid = market_data.get("mid_price", 0.0)
        bids = market_data.get("bids") or []
        asks = market_data.get("asks") or []

        if mid <= 0 or not bids or not asks:
            return self.spread

        market_spread = market_data.get("spread")
        if market_spread is None:
            market_spread = asks[0][0] - bids[0][0]

        fee_floor = 2.0 * self.fee * mid
        floor = max(self.spread, fee_floor)
        book_target = self.spread_mult * market_spread
        vol_addon = self.vol_mult * self.realized_vol()

        return min(self.max_spread, max(floor, book_target) + vol_addon)

    def observe_events(self, events):
        
        # Book updates inside the 5s horizon. They are past data for the next decision.
        
        if self.fill_scorer is None:
            return
        
        for event in events:
            self.fill_scorer.observe_update(event["t"], event["mid"], event["trades"])

    def _edge(self, side, price, reserved):
        # Fee-adjusted distance from the reservation. Positive means the fill
        # still improves the maker's indifference price after the fee.
        if side == "buy":
            return reserved - price * (1.0 + self.fee)
        return price * (1.0 - self.fee) - reserved

    def _legacy_order(self, side, reserved, spread):
        if side == "buy":
            price = round(reserved - spread / 2, 2)
        else:
            price = round(reserved + spread / 2, 2)
        self.legacy_quotes += 1
        return {
            "side": side,
            "price": price,
            "size": self.order_size,
            "quote_type": "legacy",
            "p_fill": None,
        }

    def _touch_candidates(self, side, market_data):
        # The booster only knows these three prices. A quote many ticks back is
        # outside that support, so it is not scored as "behind".
        bids = market_data.get("bids") or []
        asks = market_data.get("asks") or []
        if not bids or not asks:
            return []
        best_bid = bids[0][0]
        best_ask = asks[0][0]
        candidates = []
        for quote_type, ticks in TOUCH_PLACEMENTS:
            if side == "buy":
                price = round(best_bid + ticks * TICK_SIZE, 2)
                if price >= best_ask:
                    continue
            else:
                price = round(best_ask - ticks * TICK_SIZE, 2)
                if price <= best_bid:
                    continue
            candidates.append({
                "side": side,
                "price": price,
                "quote_type": quote_type,
            })
        return candidates

    def _choose_side(self, side, market_data, reserved, spread):
        # Among join / improve / behind, take the quote with the highest
        # P(fill) * edge. A non-positive expected edge falls back to the
        # reservation spread, which the fill model was not trained to score.
        candidates = self._touch_candidates(side, market_data)
        if not candidates:
            return self._legacy_order(side, reserved, spread)

        probabilities = self.fill_scorer.probabilities(market_data, candidates)
        best = None
        best_ev = 0.0
        best_p = None
        for quote, probability in zip(candidates, probabilities):
            p_fill = float(probability)
            edge = self._edge(side, quote["price"], reserved)
            ev = p_fill * edge
            if ev > best_ev:
                best = quote
                best_ev = ev
                best_p = p_fill
        if best is None:
            return self._legacy_order(side, reserved, spread)

        self.model_quotes += 1
        self.model_p_fill_sum += best_p
        return {
            "side": side,
            "price": best["price"],
            "size": self.order_size,
            "quote_type": best["quote_type"],
            "p_fill": best_p,
        }

    def place_orders(self, market_data):
        mid = self.get_fair_price(market_data)
        if mid <= 0:
            self.last_spread = self.spread
            return []

        self._update_vol(mid)
        spread = self.quote_spread(market_data)
        self.last_spread = spread

        reserved = self.reservation_price(mid, market_data.get("ts"))
        book_mid = market_data.get("mid_price")
        clock = market_data.get("clock", market_data.get("ts"))
        if self.fill_scorer is None or clock is None or book_mid is None or book_mid <= 0:
            bid = round(reserved - spread / 2, 2)
            ask = round(reserved + spread / 2, 2)
            return [
                {'side': 'buy', 'price': bid, 'size': self.order_size},
                {'side': 'sell', 'price': ask, 'size': self.order_size}
            ]

        self.fill_scorer.note_decision_book(clock, book_mid)

        orders = [
            self._choose_side(side, market_data, reserved, spread)
            for side in ("buy", "sell")
        ]
        buy = orders[0]["price"]
        ask = orders[1]["price"]
        self.last_spread = round(ask - buy, 2)
        return orders

    def on_trade(self, trade):
        price = trade['price']
        size = trade['size']
        if trade['side'] == 'buy':
            self.position += size
            self.cash -= price * size * (1 + self.fee)
        elif trade['side'] == 'sell':
            self.position -= size
            self.cash += price * size * (1 - self.fee)
