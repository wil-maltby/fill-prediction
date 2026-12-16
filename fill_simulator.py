from utils import trades_in_horizon, cents


class FillSimulator:

    def __init__(self, horizon_ms):
        self.horizon_ms = horizon_ms

    def match(
        self,
        quotes,
        trades,
        t0=None,
        best_bid=None,
        best_ask=None,
        best_bid_sz=None,
        best_ask_sz=None,
    ):
        window = trades if t0 is None else trades_in_horizon(trades, t0, self.horizon_ms)
        remaining = [float(quote["size"]) for quote in quotes]
        queues = [float(quote.get("queue_ahead") or 0.0) for quote in quotes]
        fills = []

        if best_bid is not None and best_ask is not None:
            self._take_crossed(
                quotes,
                remaining,
                queues,
                fills,
                float(best_bid),
                float(best_ask),
                float(best_bid_sz or 0.0),
                float(best_ask_sz or 0.0),
            )

        for trade in window:
            trade_left = float(trade.get("size") or 0.0)
            if trade_left <= 0:
                continue
            trade_px = cents(trade["price"])
            trade_side = trade.get("side")
            for i in self._hit_order(quotes, remaining, trade_px, trade_side):
                if trade_left <= 0:
                    break
                trade_left, remaining[i], queues[i], fill = self._apply_hit(
                    quotes[i], trade_px, trade_left, remaining[i], queues[i]
                )
                if fill is not None:
                    fills.append(fill)

        return fills

    def _take_crossed(self, quotes, remaining, queues, fills, best_bid, best_ask, best_bid_sz, best_ask_sz):
        # A quote that is already marketable takes the touch before the tape.
        # Leftover size rests at the limit with nothing ahead of it.
        for i, quote in enumerate(quotes):
            if remaining[i] <= 0:
                continue
            side = quote["side"]
            price = cents(quote["price"])
            if side == "buy" and price >= cents(best_ask):
                fill_sz = round(min(remaining[i], best_ask_sz), 8)
                touch = best_ask
            elif side == "sell" and price <= cents(best_bid):
                fill_sz = round(min(remaining[i], best_bid_sz), 8)
                touch = best_bid
            else:
                continue
            if fill_sz <= 0:
                continue
            remaining[i] = round(remaining[i] - fill_sz, 8)
            queues[i] = 0.0
            fills.append({"side": side, "price": touch, "size": fill_sz})

    def _hit_order(self, quotes, remaining, trade_px, trade_side):
        # More aggressive quote first. Buys: higher price. Sells: lower price.
        ranked = []
        for i, quote in enumerate(quotes):
            if remaining[i] <= 0:
                continue
            side = quote["side"]
            quote_px = cents(quote["price"])
            if side == "buy" and trade_side == "sell" and trade_px <= quote_px:
                ranked.append((-quote_px, i))
            elif side == "sell" and trade_side == "buy" and trade_px >= quote_px:
                ranked.append((quote_px, i))
        ranked.sort()
        return [i for _, i in ranked]

    def _apply_hit(self, quote, trade_px, trade_left, remaining, queue):
        quote_px = cents(quote["price"])
        side = quote["side"]
        through = trade_px < quote_px if side == "buy" else trade_px > quote_px

        # A print strictly through our price did not trade our level. It can
        # fill us only after the size that was ahead of us is already gone.
        # A print at our price consumes that queue first, then our size.
        if through:
            if queue > 0:
                return trade_left, remaining, queue, None
        else:
            burned = min(queue, trade_left)
            queue = round(queue - burned, 8)
            trade_left = round(trade_left - burned, 8)
            if queue < 0:
                queue = 0.0
            if trade_left < 0:
                trade_left = 0.0

        if trade_left <= 0 or remaining <= 0:
            return trade_left, remaining, queue, None

        fill_sz = round(min(remaining, trade_left), 8)
        if fill_sz <= 0:
            return trade_left, remaining, queue, None
        remaining = round(remaining - fill_sz, 8)
        trade_left = round(trade_left - fill_sz, 8)
        return trade_left, remaining, queue, {
            "side": side,
            "price": float(quote["price"]),
            "size": fill_sz,
        }
