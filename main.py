from fill_simulator import FillSimulator
from orderbook import OrderBook
from maker import MarketMaker

from parameters import *
from utils import *

import matplotlib.pyplot as plt
import time
import csv

if __name__ == "__main__":

    # =============================================================================================
    #   Market Maker Simulation
    # =============================================================================================

    # order book provides us with historical data to replay

    order_book = OrderBook(
        start_ts=start_ts, 
        end_ts=end_ts
    )

    # market maker interprets the data and makes trading decisions

    maker = MarketMaker(
        order_size=order_size,
        spread=spread,
        kappa=kappa,
        alpha=alpha,
        start_ts=start_ts,
        end_ts=end_ts,
        fee=0.0005,
        spread_mult=spread_mult,
        max_spread=max_spread,
        vol_window=vol_window,
        vol_mult=vol_mult,
        fill_model_path=None #MODEL_PATH,
    )

    # fill model decides which orders get filled

    fill_simulator = FillSimulator()

    # variables for progress & results tracking

    steps = []
    mids = []
    reservations = []
    positions = []
    cash = []
    wealth = []
    quoted_spreads = []
    market_spreads = []
    buy_orders_x, buy_orders_y = [], []
    sell_orders_x, sell_orders_y = [], []
    buy_fills_x, buy_fills_y = [], []
    sell_fills_x, sell_fills_y = [], []

    span = max(end_ts - start_ts, 1)
    total_steps = max(span // HORIZON_MS, 1)
    report_every = max(total_steps // 100, 1)
    next_report_step = 0
    last_report = -1e9
    loop_started = time.perf_counter()
    step = 0
    t0 = int(order_book.clock)
    
    # Initiate simulation loop

    while True:

        # Progress reporting

        done_steps = max((int(t0) - start_ts) // HORIZON_MS, 0)
        elapsed = time.perf_counter() - loop_started
        due_step = done_steps >= next_report_step
        due_time = elapsed - last_report >= 15.0
        
        if due_step and due_time:
        
            next_report_step = done_steps + report_every
            last_report = elapsed
            frac = min(max((int(t0) - start_ts) / span, 0.0), 1.0)
            
            if 0.0 < frac < 1.0:

                seconds = elapsed * (1.0 - frac) / frac
                seconds = max(int(round(seconds)), 0)
                hours, rem = divmod(seconds, 3600)
                minutes, secs = divmod(rem, 60)
                eta = f"{hours}h {minutes:02d}m {secs:02d}s"
            
            elif frac >= 1.0:
                eta = "0s"
            else:
                eta = "—"
            
            fills = len(buy_fills_x) + len(sell_fills_x)

            print(
                f"{frac * 100:5.1f}%  "
                f"step {min(done_steps, total_steps):,}/{total_steps:,}  "
                f"fills={fills:,}  eta {eta}"
            )

        # get snapshot of the order book

        snapshot = order_book.snapshot()

        bids = snapshot["bids"]
        asks = snapshot["asks"]
        
        # we consider placing orders every 5 seconds, and skip entirely if no bids or asks
        
        if not bids or not asks:
            
            # skip and fast forward orderbook by 5 seconds
            # trades variable is ignored

            trades, covered, events = order_book.collect_trades(t0, HORIZON_MS)
            
            # feed to maker to allow scoring with fill probability model

            maker.observe_events(events)
            
            # end loop if historical tape runs out of data

            if not covered:
                break
            
            # skip and fast forward 5 seconds because there are no bids or no asks

            t0 += HORIZON_MS
            continue

        # Feed the snapshot to the maker for decision making

        quotes = maker.place_orders(snapshot)
        maker.orders = quotes
        
        # retrieve the existing size in the book at the price of the ask or bid quote, for all quotes

        for quote in quotes:

            quote["queue_ahead"] = queue_ahead(
                quote["side"], 
                quote["price"], 
                order_book.bids, 
                order_book.asks
            )

        # retrieve the best bid and ask prices and sizes

        best_bid_px, best_bid_sz = bids[0]
        best_ask_px, best_ask_sz = asks[0]

        # collect orderbook activity within the time horizon

        trades, covered, events = order_book.collect_trades(t0, HORIZON_MS)

        # feed the proposed trades to the ml model for fill probability scoring

        maker.observe_events(events)

        # end the loop if the historical tape runs out of data

        if not covered:
            break

        # determine which orders get filled using the fill simulator

        fills = fill_simulator.match(
            quotes,
            trades,
            best_bid=best_bid_px,
            best_ask=best_ask_px,
            best_bid_sz=best_bid_sz,
            best_ask_sz=best_ask_sz,
        )

        # update the maker's position and cash based on the fills

        for fill in fills:
            maker.on_trade(fill)

        # update variables for progress & results tracking

        mid = snapshot["mid_price"]
        fair = maker.get_fair_price(snapshot)
        steps.append(step)
        mids.append(mid)
        reservations.append(maker.reservation_price(fair, snapshot.get("ts")))
        positions.append(maker.position)
        cash.append(maker.cash)
        wealth.append(maker.marked_wealth(mid))
        quoted_spreads.append(maker.last_spread)
        market_spreads.append(snapshot.get("spread", 0.0))

        for quote in quotes:
            
            if quote["side"] == "buy":

                buy_orders_x.append(step)
                buy_orders_y.append(quote["price"])

            elif quote["side"] == "sell":

                sell_orders_x.append(step)
                sell_orders_y.append(quote["price"])

        for fill in fills:

            if fill["side"] == "buy":
                
                buy_fills_x.append(step)
                buy_fills_y.append(fill["price"])

            elif fill["side"] == "sell":

                sell_fills_x.append(step)
                sell_fills_y.append(fill["price"])

        # increment time and step counter

        t0 += HORIZON_MS
        step += 1

    # =============================================================================================
    #   Results Summary File
    # =============================================================================================

    # results are saved to a new csv in the results folder each run

    avg_quoted = sum(quoted_spreads) / len(quoted_spreads) if quoted_spreads else 0.0
    avg_market = sum(market_spreads) / len(market_spreads) if market_spreads else 0.0

    if maker.fill_scorer is None:
        model_quotes = ""
        legacy_quotes = ""
        avg_model_p_fill = ""
    else:
        model_quotes = maker.model_quotes
        legacy_quotes = maker.legacy_quotes
        if maker.model_quotes:
            avg_model_p_fill = maker.model_p_fill_sum / maker.model_quotes
        else:
            avg_model_p_fill = ""

    row = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "horizon_ms": HORIZON_MS,
        "order_size": order_size,
        "spread": spread,
        "spread_mult": spread_mult,
        "max_spread": max_spread,
        "vol_window": vol_window,
        "vol_mult": vol_mult,
        "q_max": q_max,
        "q_star": q_star,
        "alpha": alpha,
        "kappa": kappa,
        "fee": maker.fee,
        "model_path": MODEL_PATH if maker.fill_scorer is not None else "",
        "steps": len(steps),
        "orders": len(buy_orders_x) + len(sell_orders_x),
        "fills": len(buy_fills_x) + len(sell_fills_x),
        "position": maker.position,
        "wealth": maker.marked_wealth(mids[-1]) if mids else 0.0,
        "avg_quoted": avg_quoted,
        "avg_market": avg_market,
        "model_quotes": model_quotes,
        "legacy_quotes": legacy_quotes,
        "avg_model_p_fill": avg_model_p_fill,
    }

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    results_path = f"fill-prediction/results/results_{stamp}.csv"

    with open(results_path, "w", newline="") as results_file:
        
        writer = csv.DictWriter(results_file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    # =============================================================================================
    #   Results Charting
    # =============================================================================================

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, mids, color="black", linewidth=1.4, label="Mid")
    ax.plot(steps, reservations, color="purple", linewidth=1.0, linestyle="--", label="Reservation")
    ax.scatter(buy_orders_x, buy_orders_y, s=10, alpha=0.35, color="green", label="Buy orders")
    ax.scatter(sell_orders_x, sell_orders_y, s=10, alpha=0.35, color="red", label="Sell orders")
    ax.scatter(
        buy_fills_x, buy_fills_y, s=36, marker="^", color="green",
        edgecolors="black", linewidths=0.4, zorder=5, label="Buy fills",
    )
    ax.scatter(
        sell_fills_x, sell_fills_y, s=36, marker="v", color="red",
        edgecolors="black", linewidths=0.4, zorder=5, label="Sell fills",
    )
    ax.set_xlabel("Step")
    ax.set_ylabel("Price")
    ax.set_title("Market price, reservation, and maker orders")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("fill-prediction/results/market_price.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, positions, color="steelblue", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Inventory")
    ax.set_title("Inventory")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("fill-prediction/results/inventory.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, wealth, color="black", linewidth=1.2)
    ax.set_xlabel("Step")
    ax.set_ylabel("PnL")
    ax.set_title("Marked wealth")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("fill-prediction/results/wealth.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, cash, color="gray", linewidth=1.2)
    ax.set_xlabel("Step")
    ax.set_ylabel("PnL")
    ax.set_title("Cash")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("fill-prediction/results/cash.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, market_spreads, color="gray", linewidth=1.0, label="Market spread")
    ax.plot(steps, quoted_spreads, color="darkorange", linewidth=1.2, label="Quoted spread")
    ax.set_xlabel("Step")
    ax.set_ylabel("Spread")
    ax.set_title("Spread")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig("fill-prediction/results/spread.png")
    plt.close(fig)
