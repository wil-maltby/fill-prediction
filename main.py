import time

from hist_data import OrderBook
from maker import BasicMarketMaker
from fill_model import HORIZON_MS, FillModel, queue_ahead
from fill_score import MODEL_PATH
import matplotlib.pyplot as plt

# result with model off: steps=72709 orders=145418 fills=16261 position=120.4078 wealth=450.2923 avg_quoted=1.1145 avg_market=0.9405
# result with model on: steps=72709 orders=145418 fills=50104 position=184.9507 wealth=2399.6844 avg_quoted=1.5575 avg_market=0.9405 model_quotes=97420 legacy_quotes=48000 avg_model_p_fill=0.2826

def fmt_duration(seconds):
    seconds = max(int(round(seconds)), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"

if __name__ == "__main__":

    # ==== Parameters ====================================================================================================

    # q* is the inventory at which you want the reservation to lean by about a half-spread.
    # The point where you stop being a two-way maker and start working out of the position.
    # One way is to set it to a third of desired max inventory.
    
    # spread is now the quote floor and the reference width for alpha/kappa.
    # Live quotes track spread_mult * market BBO, plus a vol addon, capped at max_spread.

    spread = 0.27
    spread_mult = 0.85
    max_spread = 1.5
    vol_window = 50
    vol_mult = 3.0
    order_size = 1.0
    q_max = 15.0

    q_star = q_max / 2
    alpha = (spread / 2) / q_max
    kappa = (spread / 2) / q_star - alpha

    start_ts = 1787202000169
    end_ts = 1787633945669

    # "2026-08-20"	1787202000169	1787288399970
    # "2026-08-21"	1787288400069	1787374799568
    # "2026-08-22"	1787374804069	1787461198269
    # "2026-08-23"	1787461200169	1787547599970
    # "2026-08-24"	1787547600369	1787633945669
    # "2026-08-25"	1787634001269	1787720398269
    # "2026-08-26"	1787720402469	1787806797669
    # "2026-08-27"	1787806800069	1787893196869
    # "2026-08-28"	1787893200869	1787979599669
    # "2026-08-29"	1787979603469	1788065997869
    # "2026-08-30"	1788066001769	1788152396770
    # "2026-08-31"	1788152400469	1788220800869

    # ====================================================================================================================

    # pull in orderbook data from start_date to end_date

    print(f"loading order book {start_ts} .. {end_ts}", flush=True)
    load_started = time.perf_counter()
    order_book = OrderBook(start_ts=start_ts, end_ts=end_ts)
    print(f"order book loaded in {fmt_duration(time.perf_counter() - load_started)}", flush=True)

    # 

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

    if maker.fill_scorer is None:
        print(f"fill model not found at {MODEL_PATH}; quoting with the spread policy")
    else:
        print(f"fill model loaded from {MODEL_PATH}")

    fill_model = FillModel()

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

    # Each quote works for HORIZON_MS, the same life the training label uses.
    # Progress is the share of [start_ts, end_ts] the replay clock has covered.
    span = max(end_ts - start_ts, 1)
    total_steps = max(span // HORIZON_MS, 1)
    report_every = max(total_steps // 100, 1)
    next_report_step = 0
    last_report = -1e9
    loop_started = time.perf_counter()

    def report_progress(now_ts, force=False):
        global next_report_step, last_report
        done_steps = max((int(now_ts) - start_ts) // HORIZON_MS, 0)
        elapsed = time.perf_counter() - loop_started
        due_step = done_steps >= next_report_step
        due_time = elapsed - last_report >= 15.0
        if not force and not due_step and not due_time:
            return
        if not force and elapsed - last_report < 1.0:
            return
        next_report_step = done_steps + report_every
        last_report = elapsed
        frac = min(max((int(now_ts) - start_ts) / span, 0.0), 1.0)
        if 0.0 < frac < 1.0:
            eta = fmt_duration(elapsed * (1.0 - frac) / frac)
        elif frac >= 1.0:
            eta = "0s"
        else:
            eta = "—"
        fills = len(buy_fills_x) + len(sell_fills_x)
        print(
            f"[{fmt_duration(elapsed):>10}] {frac * 100:5.1f}%  "
            f"step {min(done_steps, total_steps):,}/{total_steps:,}  "
            f"fills={fills:,}  eta {eta}",
            flush=True,
        )

    step = 0
    t0 = int(order_book.clock)
    while True:
        report_progress(t0)

        snapshot = order_book.snapshot()
        bids = snapshot["bids"]
        asks = snapshot["asks"]
        if not bids or not asks:
            _trades, covered, events = order_book.collect_trades(t0, HORIZON_MS)
            maker.observe_events(events)
            if not covered:
                break
            t0 += HORIZON_MS
            continue

        mid = snapshot["mid_price"]
        fair = maker.get_fair_price(snapshot)
        quotes = maker.place_orders(snapshot)
        maker.orders = quotes
        for quote in quotes:
            quote["queue_ahead"] = queue_ahead(
                quote["side"], quote["price"], order_book.bids, order_book.asks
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

    report_progress(t0, force=True)
    print(
        f"replay finished in {fmt_duration(time.perf_counter() - loop_started)} "
        f"({step:,} quoted steps)",
        flush=True,
    )

    order_book.close()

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
