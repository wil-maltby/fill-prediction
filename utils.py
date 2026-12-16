

def cents(price):
    return round(float(price), 2)


def queue_ahead(side, price, bids, asks):
    
    """
    Return the size at a given price and direction (buy / sell)
    """

    book = bids if side == "buy" else asks
    target = cents(price)

    if isinstance(book, dict):
        levels = book.items()
    else:
        levels = book or []

    for px, sz in levels:
        if cents(px) == target:
            return float(sz)
    
    return 0.0


def trades_in_horizon(trades, t0, horizon_ms):
    
    """
    Trades with t0 < t <= t0 + horizon_ms. trades must be in time order
    """
    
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


def apply_side(book, levels, replace):

    """
    Snapshot replaces the side; a delta patches sizes in place (0 removes the level)
    """
    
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
    
    """
    Infer other people's trades AND whether they fill your order. Size shrinks on a cancel or a trade;
    those cannot be told apart from the delta alone. Only treat a shrink as a trade if
    it happened at the current best bid or best ask. Deeper shrinks are assumed cancels.
    Require a two-sided book: false fills are worse than missed fills.

    Example: You place a buy at $100 for size 1. The book already shows size 5 sitting at $100, 
    and that size is stored as queue_ahead. You are treated as last in line. 
    Then infer_trades says someone sold 3 at $100. That sale eats the line in front of you, 
    so queue_ahead drops from 5 to 2 and you still have nothing. 
    A later sale of 4 at $100 finishes the 2 ahead of you and fills 1 of your order. 
    on_trade then adds 1 to your position and subtracts the cost from your cash. 
    A sell order works the same way against inferred buys.
    """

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


def fmt_duration(seconds):

    seconds = max(int(round(seconds)), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)

    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"

    if minutes:
        return f"{minutes}m {secs:02d}s"
        
    return f"{secs}s"

