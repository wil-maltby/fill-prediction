from utils import cents


class FillSimulator:

    def match(self, quotes, trades, best_bid=None, best_ask=None, best_bid_sz=None, best_ask_sz=None):
        
        """
        Match quotes against inferred trades to determine fills.
        """
        
        # get remaining sizes and queues from quotes

        remaining = [float(quote["size"]) for quote in quotes]

        # The queue is the size already sitting at your price when you place the quote. 
        # You are treated as last in line, so that size has to disappear before a trade 
        # at your price can fill you.

        queues = [float(quote["queue_ahead"]) for quote in quotes]

        # initialize list of fills

        fills = []

        # if the book is crossed, take the crossed fill

        if best_bid is not None and best_ask is not None:

            # take the crossed fill (already marketable ... past best bid or ask)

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

        # iterate over the trades that may have filled our quotes

        for trade in trades:

            trade_left = float(trade.get("size"))
            trade_px = cents(trade["price"])
            trade_side = trade.get("side")

            # skip if none left

            if trade_left <= 0:
                continue
            
            # iterate over the quotes that are fillable (in order of aggressiveness)
            # apply the fill if there is still trade left

            for _, i in self._hit_order(quotes, remaining, trade_px, trade_side):
                
                if trade_left <= 0:
                    break
                
                trade_left, remaining[i], queues[i], fill = self._apply_hit(quotes[i], trade_px, trade_left, remaining[i], queues[i])
                
                if fill is not None:
                    fills.append(fill)

        return fills


    def _take_crossed(self, quotes, remaining, queues, fills, best_bid, best_ask, best_bid_sz, best_ask_sz):
        
        """
        A quote that is already marketable takes the touch before the tape.
        Leftover size rests at the limit with nothing ahead of it.
        """
        
        for i, quote in enumerate(quotes):
            
            # skip if the quote is already filled (none remaining)

            if remaining[i] <= 0:
                continue
            
            # get the side and price of the quote

            side = quote["side"]
            price = cents(quote["price"])

            # Take fill if quote price was crossed by best bid or ask
            # Example: if the quote is a buy and the price is greater than or equal to the best ask, take the fill
            
            if side == "buy" and price >= cents(best_ask):
                fill_sz = round(min(remaining[i], best_ask_sz), 8)
                touch = best_ask
            elif side == "sell" and price <= cents(best_bid):
                fill_sz = round(min(remaining[i], best_bid_sz), 8)
                touch = best_bid
            else:
                continue
            
            # skip if the fill size is 0

            if fill_sz <= 0:
                continue

            # update remaining size and queue

            remaining[i] = round(remaining[i] - fill_sz, 8)
            queues[i] = 0.0
            fills.append({"side": side, "price": touch, "size": fill_sz})


    def _hit_order(self, quotes, remaining, trade_px, trade_side):

        """
        Of quotes that are fillable, rank them by aggressiveness.
        """

        ranked = []
        
        for i, quote in enumerate(quotes):
            
            # skip if quote is already filled

            if remaining[i] <= 0:
                continue
            
            side = quote["side"]
            quote_px = cents(quote["price"])

            # add to ranked list if the trade side and price match the quote side and price

            if side == "buy" and trade_side == "sell" and trade_px <= quote_px:
                ranked.append((-quote_px, i))
            elif side == "sell" and trade_side == "buy" and trade_px >= quote_px:
                ranked.append((quote_px, i))
        
        # sort the ranked list by price

        ranked.sort()
        
        return ranked


    def _apply_hit(self, quote, trade_px, trade_left, remaining, queue):
        
        """
        A print strictly through our price would have hit a live better quote
        first, so size ahead of us is treated as gone and leftover trade size
        can fill us. A print at our price consumes that queue first, then our size.
        """
        
        quote_px = cents(quote["price"])
        side = quote["side"]

        # if-else conditional below handles changes to the queue

        # a trade through our price = sell BELOW our bid, or buy ABOVE our ask

        through = trade_px < quote_px if side == "buy" else trade_px > quote_px

        if through:

            # price priority: anyone ahead of us at our price is gone

            queue = 0.0
        
        # otherwise, we are at the SAME PRICE so we need to check the queue

        else:
            
            # example:
            # you buy 1 at $100
            # queue is size already sitting at $100, say 5
            # infer_trades tells us someone sells 3 at $100
            # burned = 3, queue becomes 2, trade_left becomes 0
            # you still have 1 left to fill
            # burned is what we have to give up to the queue

            burned = min(queue, trade_left)
            queue = round(queue - burned, 8)
            trade_left = round(trade_left - burned, 8)
            
            # queue can't be negative

            if queue < 0:
                queue = 0.0
            
            # trade left can't be negative
            
            if trade_left < 0:
                trade_left = 0.0

        # if there is no trade left or remaining size on your quote, return None

        if trade_left <= 0 or remaining <= 0:

            return trade_left, remaining, queue, None

        # otherwise, fill the trade

        fill_sz = round(min(remaining, trade_left), 8)

        # if the fill size is 0, return None
        
        if fill_sz <= 0:

            return trade_left, remaining, queue, None
        
        # update the remaining size and trade left
        
        remaining = round(remaining - fill_sz, 8)
        trade_left = round(trade_left - fill_sz, 8)

        # return the trade left size, remaining size of your quote, queue, and the fill
        
        return trade_left, remaining, queue, {
            "side": side,
            "price": float(quote["price"]),
            "size": fill_sz,
        }

