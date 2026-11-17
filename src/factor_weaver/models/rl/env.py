"""Gymnasium trading environment. Placeholder (todo.md).

A thin loop over the shared accounting, so training pays exactly what evaluation pays: one
step is engine.backtest.rebalance at today's close, then mark and net of the next day.
Daily steps on the dynamic top-50 universe; a holding that leaves the universe or is
delisted is sold to zero-interest cash at its last price. Observation: Market.x of today's
members, the weights held, the member mask. Action: weights on the simplex, capped at
<weight_cap>. Reward: Sharpe-oriented, net of costs (todo.md).
"""
