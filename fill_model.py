"""One fill rule for the training label and the backtest.

A resting order works for HORIZON_MS. It fills only when an inferred trade
prints at or through its price, and only after queue_ahead at that price has
been consumed. A touch move with no trade is not a fill. A marketable order
takes the displayed touch immediately; any leftover size then rests for the
same horizon.

Pass one quote per call when the quotes are alternatives (training rows).
Pass the live bid and ask together when both can trade against one tape.
"""

HORIZON_MS = 5000


def _cents(price):
    return round(float(price), 2)


def _levels(book):
    if isinstance(book, dict):
        return book.items()
    return book or []


def queue_ahead(side, price, bids, asks):
    """Displayed size already at this price. A buy joins the bids, a sell the asks."""
    book = bids if side == "buy" else asks
    target = _cents(price)
    for px, sz in _levels(book):
        if _cents(px) == target:
            return float(sz)
    return 0.0


def trades_in_horizon(trades, t0, horizon_ms=HORIZON_MS):
    """Trades with t0 < t <= t0 + horizon_ms. trades must be in time order."""
    t0 = int(t0)
    t1 = t0 + int(horizon_ms)
    kept = []
    for trade in trades:
        ts = trade.get("t")
        if ts is None:
            continue
        ts = int(ts)
        if ts <= t0:
            continue
        if ts > t1:
            break
        kept.append(trade)
    return kept


class FillModel:

    def __init__(self, horizon_ms=HORIZON_MS):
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
            trade_px = _cents(trade["price"])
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
            price = _cents(quote["price"])
            if side == "buy" and price >= _cents(best_ask):
                fill_sz = round(min(remaining[i], best_ask_sz), 8)
                touch = best_ask
            elif side == "sell" and price <= _cents(best_bid):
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
            quote_px = _cents(quote["price"])
            if side == "buy" and trade_side == "sell" and trade_px <= quote_px:
                ranked.append((-quote_px, i))
            elif side == "sell" and trade_side == "buy" and trade_px >= quote_px:
                ranked.append((quote_px, i))
        ranked.sort()
        return [i for _, i in ranked]

    def _apply_hit(self, quote, trade_px, trade_left, remaining, queue):
        quote_px = _cents(quote["price"])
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
