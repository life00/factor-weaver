"""Shared simulated market: the panel as arrays (market) and the accounting (backtest).

Training and evaluation both run on these two modules, so every model, the RL policy
included, sees the same data and pays the same costs.
"""
