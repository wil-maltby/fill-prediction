from fill_model import HORIZON_MS, FillModel, queue_ahead
from orderbook import OrderBook
from maker import BasicMarketMaker
from fill_score import MODEL_PATH
import matplotlib.pyplot as plt
from utils import fmt_duration
from parameters import *
import time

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

    maker = BasicMarketMaker(
        order_size=order_size,
        spread=spread,
        kappa=kappa,
        alpha=alpha,
        start_ts=start_ts,
        end_ts=end_ts,
        fee=0.0004, #0.001,
        spread_mult=spread_mult,
        max_spread=max_spread,
        vol_window=vol_window,
        vol_mult=vol_mult,
        fill_model_path=MODEL_PATH,
    )

    # fill model decides which orders get filled

    fill_model = FillModel()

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
                eta = fmt_duration(elapsed * (1.0 - frac) / frac)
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






        mid = snapshot["mid_price"]
        fair = maker.get_fair_price(snapshot)
        quotes = maker.place_orders(snapshot)
        maker.orders = quotes
        
        for quote in quotes:

            quote["queue_ahead"] = queue_ahead(
                quote["side"], 
                quote["price"], 
                order_book.bids, 
                order_book.asks
            )

        best_bid_px, best_bid_sz = bids[0]
        best_ask_px, best_ask_sz = asks[0]
        trades, covered, events = order_book.collect_trades(t0, HORIZON_MS)
        maker.observe_events(events)
        if not covered:
            break

        fills = fill_model.match(
            quotes,
            trades,
            t0=t0,
            best_bid=best_bid_px,
            best_ask=best_ask_px,
            best_bid_sz=best_bid_sz,
            best_ask_sz=best_ask_sz,
        )
        for fill in fills:
            maker.on_trade(fill)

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

        t0 += HORIZON_MS
        step += 1

    order_book.close()

    # =============================================================================================
    #   Results summary
    # =============================================================================================

    avg_quoted = sum(quoted_spreads) / len(quoted_spreads) if quoted_spreads else 0.0
    avg_market = sum(market_spreads) / len(market_spreads) if market_spreads else 0.0
    summary = (
        f"steps={len(steps)} orders={len(buy_orders_x) + len(sell_orders_x)} "
        f"fills={len(buy_fills_x) + len(sell_fills_x)} "
        f"position={maker.position:.4f} wealth={maker.marked_wealth(mids[-1]) if mids else 0:.4f} "
        f"avg_quoted={avg_quoted:.4f} avg_market={avg_market:.4f}"
    )
    if maker.fill_scorer is not None:
        summary += f" model_quotes={maker.model_quotes} legacy_quotes={maker.legacy_quotes}"
        if maker.model_quotes:
            summary += f" avg_model_p_fill={maker.model_p_fill_sum / maker.model_quotes:.4f}"
    print(summary)

    print("writing plots", flush=True)
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    ax = axes[0]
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
    ax.set_ylabel("Price")
    ax.set_title("Market price, reservation, and maker orders")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    axes[1].plot(steps, positions, color="steelblue", linewidth=1.2)
    axes[1].axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].set_ylabel("Inventory")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, wealth, color="black", linewidth=1.2, label="Marked wealth")
    axes[2].plot(steps, cash, color="gray", linewidth=1.0, linestyle="--", label="Cash")
    axes[2].set_ylabel("PnL")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(steps, market_spreads, color="gray", linewidth=1.0, label="Market spread")
    axes[3].plot(steps, quoted_spreads, color="darkorange", linewidth=1.2, label="Quoted spread")
    axes[3].set_xlabel("Step")
    axes[3].set_ylabel("Spread")
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("market_maker_output.png")

    # adding wealth only pnl plot

    fig_wealth, ax_wealth = plt.subplots(figsize=(12, 4))
    ax_wealth.plot(steps, wealth, color="gray", linewidth=1.2)
    ax_wealth.set_xlabel("Step")
    ax_wealth.set_ylabel("wealth")
    ax_wealth.set_title("wealth")
    ax_wealth.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_wealth.savefig("wealth_pnl.png")
    print("wrote market_maker_output.png and wealth_pnl.png", flush=True)
