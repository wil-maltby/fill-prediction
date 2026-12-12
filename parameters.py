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

# start_ts = 1787202000169 # testing window start "2026-08-20"
# end_ts = 1787633945669 # testing window end "2026-08-24"

start_ts = 1787270400770 # short testing window start
end_ts = 1787356800771 # short testing window end
