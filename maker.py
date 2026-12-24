from fill_score_model import FillScorer
from parameters import TICK_SIZE
from utils import realized_vol
from collections import deque


class MarketMaker:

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

        """
        Get fair price = microprice if available, otherwise mid price
        """

        micro = market_data.get("microprice")

        if micro > 0:
            return micro
        else:
            return market_data.get("mid_price", 100.0)

    def time_remaining(self, ts):

        """
        Calculate the fraction of the time remaining in the trading window
        """

        time_remaining = min(1.0, max((self.end_ts - ts) / self.span, 0.0))
        
        return time_remaining

    def reservation_price(self, fair_price, ts):

        """
        The reservation price is the "private valuation" at which the market maker is indifferent to buying or selling an additional unit,
        taking into account their current inventory, risk aversion, and how much time is left to trade.
        The term (kappa * tau + alpha) is the effective penalty per unit inventory.
        When the maker holds a positive position, this lowers their reservation price (they'll only buy at a discount).
        """

        tau = self.time_remaining(ts)

        # fair_price: microprice when the BBO has size, otherwise raw mid.
        # position: current inventory held by the maker.
        # kappa: parameter controlling risk aversion to inventory (higher = more sensitive).
        # tau: fraction of the [start_ts, end_ts] window still ahead.
        # alpha: static penalty for inventory (encourages makers to stay closer to flat).

        reservation_price = fair_price - self.position * (self.kappa * tau + self.alpha)
        
        return reservation_price

    def marked_wealth(self, mid):

        """"
        Calculate the marked wealth of the market maker
        """
        
        return self.cash + self.position * mid

    def quote_spread(self, market_data):
        
        """
        quote_spread chooses how wide the makers two-sided quote 
        should be: full distance from bid to ask, in price units.
        The reservation price decides where the quote is centered, 
        after inventory skew.
        """

        mid = market_data.get("mid_price", 0.0)
        bids = market_data.get("bids")
        asks = market_data.get("asks")

        if mid <= 0:
            return self.spread

        # floor is round-trip fee plus a minimum width

        floor = max(self.spread, 2.0 * self.fee * mid)

        # get actual best bid and offer (BBO) width

        book_spread = market_data.get("spread")
        if book_spread is None:
            book_spread = asks[0][0] - bids[0][0]

        # spread_mult is the multiplier for the book_spread

        book_target = self.spread_mult * book_spread        
        sigma = realized_vol(self._mids)

        # width is target width plus a volatility addon

        width = max(floor, book_target) + self.vol_mult * sigma

        # cap by max_spread or floor

        cap = max(self.max_spread, floor)
        
        # return width, unless it is greater than the cap

        return min(cap, width)

    def observe_events(self, events):
        
        """
        Book updates inside the 5s horizon. They are past data for the next decision.
        """

        if self.fill_scorer is None:
            return
        
        for event in events:
            self.fill_scorer.observe_update(event["t"], event["mid"], event["trades"])

    def _edge(self, side, price, reserved):

        """
        Fee-adjusted distance from reservation to quote price
        Positive means the fill improves the maker's indifference price after the fee
        """

        if side == "buy":
            edge = reserved - price * (1.0 + self.fee)
        else:
            edge = price * (1.0 - self.fee) - reserved
        
        return edge
    
    def _legacy_order(self, side, reserved, spread):

        """
        Place a legacy order if the fill scoring model is not available
        """
        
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

        """
        The scoring model only knows these three prices, so this function returns 
        the three possible quotes.
        """

        bids = market_data.get("bids")
        asks = market_data.get("asks")

        best_bid = bids[0][0]
        best_ask = asks[0][0]
        candidates = []

        # touch placements are the three possible placements of a quote
        # relative to the best bid and offer

        touch_placements = (
            ("join", 0),
            ("improve", 1),
            ("behind", -1),
        )

        for quote_type, ticks in touch_placements:

            # if the side is buy, the price is the best bid plus the ticks
            # if the side is sell, the price is the best ask minus the ticks

            if side == "buy":

                price = round(best_bid + ticks * TICK_SIZE, 2)
                if price >= best_ask:
                    continue
            
            else:
                
                price = round(best_ask - ticks * TICK_SIZE, 2)
                if price <= best_bid:
                    continue

            # add the candidate to the list of candidates

            candidates.append({
                "side": side,
                "price": price,
                "quote_type": quote_type,
            })
        
        return candidates

    def _choose_side(self, side, market_data, reserved, spread):

        """
        Among join / improve / behind, take the quote with the highest
        P(fill) * edge. A non-positive expected edge falls back to the
        reservation spread, which the fill model was not trained to score.
        """

        # get the three possible quotes if using the scoring model

        candidates = self._touch_candidates(side, market_data)
        
        # if there are no candidates (no scoring model), use the legacy order

        if not candidates:
            return self._legacy_order(side, reserved, spread)

        # get the probabilities of filling the quotes

        probabilities = self.fill_scorer.probabilities(market_data, candidates)

        # find the quote with the highest expected value, which is P(Fill) * Edge

        best = None
        best_ev = 0.0
        best_p = None
        
        # iterate over the quotes and probabilities side by side using zip (they're in same order)

        for quote, probability in zip(candidates, probabilities):

            p_fill = float(probability)
            edge = self._edge(side, quote["price"], reserved)
            ev = p_fill * edge
            
            # update the best quote if the expected value is higher

            if ev > best_ev:

                best = quote
                best_ev = ev
                best_p = p_fill
        
        # if no quote has a positive expected value, use the legacy order

        if best is None:
            
            return self._legacy_order(side, reserved, spread)

        # update the model quotes and p_fill sum

        self.model_quotes += 1
        self.model_p_fill_sum += best_p
        
        # return the best quote

        return {
            "side": side,
            "price": best["price"],
            "size": self.order_size,
            "quote_type": best["quote_type"],
            "p_fill": best_p,
        }

    def place_orders(self, market_data):

        """
        Place orders based on the market data
        """

        # get fair price (either mid or microprice)

        mid = self.get_fair_price(market_data)

        # if the mid <= 0, place no orders

        if mid <= 0:
            self.last_spread = self.spread
            return []

        # append the mid to the mids deque

        if mid > 0:
            self._mids.append(mid)

        # get the spread for our quotes

        spread = self.quote_spread(market_data)
        self.last_spread = spread

        # get necessary market data

        reserved = self.reservation_price(mid, market_data.get("ts"))
        book_mid = market_data.get("mid_price")
        clock = market_data.get("clock", market_data.get("ts"))

        # if the fill scorer is not available, or the book mid <= 0, place legacy orders

        if self.fill_scorer is None or book_mid <= 0:
            
            return [
                self._legacy_order("buy", reserved, spread),
                self._legacy_order("sell", reserved, spread),
            ]

        # note the decision book

        self.fill_scorer.note_decision_book(clock, book_mid)

        # choose the best candidate for each side using the scoring model

        orders = [
            self._choose_side("buy", market_data, reserved, spread),
            self._choose_side("sell", market_data, reserved, spread)
        ]

        # update the last spread

        buy = orders[0]["price"]
        ask = orders[1]["price"]
        self.last_spread = round(ask - buy, 2)
        
        # return the orders

        return orders

    def on_trade(self, trade):
        
        """
        Update the maker's position and cash based on the trade
        """

        price = trade['price']
        size = trade['size']
        
        if trade['side'] == 'buy':

            self.position += size
            self.cash -= price * size * (1 + self.fee)

        elif trade['side'] == 'sell':

            self.position -= size
            self.cash += price * size * (1 - self.fee)
