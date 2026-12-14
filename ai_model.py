"""Mani AI: a small neural network (numpy only) that learns from past visits and predicts coming days.
Used by app.py. Same idea and same inputs as the BranchPulse.html page."""
import numpy as np
import pandas as pd

HOURS = range(10, 17)
DESKS = ["Cash", "Service", "Loan"]


def features(d):
    """What the AI knows about a date: weekday, salary week, early-month effect, month end, position in month."""
    wd, a = d.weekday(), 2 * np.pi * d.day / 30.5
    f = [1.0 if wd == k else 0.0 for k in range(6)]          # Monday..Saturday
    return f + [1.0 if d.day <= 5 else 0.0, np.exp(-(d.day - 1) / 6), 1.0 if d.day >= 27 else 0.0, np.sin(a), np.cos(a)]


class MiniNet:
    def __init__(self, n_in, hidden=10, seed=7):
        r = np.random.default_rng(seed)
        self.p = {"W1": r.normal(0, .5, (n_in, hidden)), "b1": np.zeros(hidden), "W2": r.normal(0, .5, hidden), "b2": np.zeros(1)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def predict(self, X):
        return np.tanh(X @ self.p["W1"] + self.p["b1"]) @ self.p["W2"] + self.p["b2"]

    def train(self, X, y, epochs=400, lr=0.02):
        n = len(X)
        for _ in range(epochs):
            h = np.tanh(X @ self.p["W1"] + self.p["b1"])
            err = h @ self.p["W2"] + self.p["b2"] - y
            d = 2 * err / n
            dh = np.outer(d, self.p["W2"]) * (1 - h ** 2)
            g = {"W2": h.T @ d, "b2": np.array([d.sum()]), "W1": X.T @ dh, "b1": dh.sum(0)}
            self.t += 1
            for k in self.p:                                   # Adam optimiser
                self.m[k] = .9 * self.m[k] + .1 * g[k]
                self.v[k] = .999 * self.v[k] + .001 * g[k] ** 2
                self.p[k] -= lr * (self.m[k] / (1 - .9 ** self.t)) / (np.sqrt(self.v[k] / (1 - .999 ** self.t)) + 1e-8)


class Forecaster:
    """Learns daily customer totals with the network, and the hour/desk split from past days."""

    def fit(self, history, epochs=400):
        days = history.groupby("date").size()
        dates = [pd.Timestamp(x).date() for x in days.index]
        self.mean = days.mean()
        X = np.array([features(d) for d in dates])
        self.net = MiniNet(X.shape[1])
        self.net.train(X, days.values / self.mean, epochs)
        # share of the day's customers in each (hour, desk), separately for salary week and normal weeks
        h = history.assign(sal=history.date.map(lambda x: pd.Timestamp(x).day <= 5))
        self.shape = {}
        for sal, g in h.groupby("sal"):
            c = g.groupby(["hour", "desk"]).size()
            self.shape[sal] = c / c.sum()
        return self

    def total(self, d):
        return max(0.5, float(self.net.predict(np.array([features(d)]))[0])) * self.mean

    def vector(self, d):
        """Expected customers for every (hour, desk) on date d, same format the app's forecast() uses."""
        return self.shape[d.day <= 5] * self.total(d)


def evaluate(history, epochs=400):
    """Train on the first 80% of days, test on the last 20%. Returns average % miss for three methods."""
    dates = sorted(history.date.unique())
    cut = int(len(dates) * .8)
    train, test = history[history.date.isin(dates[:cut])], dates[cut:]
    model = Forecaster().fit(train, epochs)
    real = history[history.date.isin(test)].groupby("date").size()
    ai = np.array([model.total(pd.Timestamp(x).date()) for x in real.index])
    tr = train.groupby("date").size()
    flat = tr.mean()
    key = lambda x: (pd.Timestamp(x).weekday(), pd.Timestamp(x).day <= 5)
    groups = {}
    for x, v in tr.items():
        groups.setdefault(key(x), []).append(v)
    sim = np.array([np.mean(groups.get(key(x), [flat])) for x in real.index])
    miss = lambda p: float(np.mean(np.abs(p - real.values) / real.values) * 100)
    return {"Mani AI": miss(ai), "Similar-day average": miss(sim), "Typical-day guess": miss(np.full(len(real), flat)),
            "test_days": len(real), "real": real.values, "ai": ai}
