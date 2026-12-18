import numpy as np


class Month:
    def __init__(self, data, forecast, random_seed=None):
        self.data = data
        self.forecast = forecast
        self.ticks = len(forecast)
        self.a, self.b, self.q = np.array(data).T
        self.events = [[] for _ in range(self.ticks + 1)]
        until = np.zeros(14)
        rng = np.random.default_rng(random_seed)
        self.swap = np.zeros(len(data), bool)
        busy = set()
        prev = -1
        for i, (a, b, q) in enumerate(data):
            k = int(a // 900)
            available = np.flatnonzero(until <= a)
            assert len(available)
            j = int(available[0] if random_seed is None else rng.choice(available))
            if k != prev:
                busy = set(np.flatnonzero(until > k * 900))
                prev = k
            if a == k * 900:
                busy.add(j)
            else:
                self.swap[i] = j in busy
            until[j] = b
            for t, kind in [(a, 1), (b, 0)]:
                self.events[int(t // 900)].append((t, kind, j, i))
        # At equal timestamps, departures (0) free chargers before arrivals (1).
        for e in self.events:
            e.sort()


class Env:
    def __init__(self, m, trace=False):
        self.m = m
        self.rem = m.q.copy()
        self.ids = np.full(14, -1)
        self.p = np.zeros(14)
        self.daily = np.zeros(m.ticks // 96)
        self.trace = [] if trace else None
        self.nextcar = np.zeros(14, bool)
        self.newpeak = np.zeros_like(self.daily)
        self.sat = self.used = self.calls = 0

    def event(self, event, cmd=None, mask=None):
        t, arr, j, i = event
        if arr:
            self.ids[j] = i
            self.p[j] = 0 if cmd is None else cmd[j]
            if cmd is not None:
                # A preset affects the policy update only if a vehicle arrives.
                mask[15 + j] = 1
                self.nextcar[j] = True
            return 0.0
        assert self.ids[j] == i
        self.ids[j] = -1
        self.p[j] = 0
        self.nextcar[j] = False
        return self.rem[i]

    def obs(self, k):
        # Only events at the dispatch boundary are visible to the policy.
        t = k * 900
        self.nextcar[:] = False
        for e in self.m.events[k]:
            if e[0] == t:
                self.event(e)
        on = self.ids >= 0
        q = np.where(on, self.rem[self.ids], 0)
        h = np.where(on, (self.m.b[self.ids] - t) / 3600, 0)
        self.ok = on & (q > 1e-9)
        self.count = int(self.ok.sum())
        v = np.stack([on, q / 120, h, self.p / 120], 1)
        x = k % 96 * np.pi / 48
        s = np.array(
            [
                np.sin(x),
                np.cos(x),
                self.p.sum() / 1680,
                self.daily[k // 96] / 1680,
                on.mean(),
                q.sum() / 1680,
                self.m.forecast[k] / 14,
            ]
        )
        return v, s

    def advance(self, a, b, d):
        # Between events, power can only fall as vehicles reach their targets.
        # The left endpoint therefore gives the instantaneous peak.
        if b <= a:
            return
        total = self.p.sum()
        assert self.p.min() >= 0 and self.p.max() <= 120 + 1e-7 and total <= 1680 + 1e-6
        if total > self.daily[d]:
            self.daily[d] = total
            self.newpeak[d] = self.p[self.nextcar].sum()
        ix = np.flatnonzero(self.p > 0)
        sid = self.ids[ix]
        assert np.all(sid >= 0)
        if self.trace is not None:
            self.trace.append([a, self.budget, total, *self.p, *self.cmd])
        self.rem[sid] = np.maximum(
            0, self.rem[sid] - 0.95 * self.p[ix] * (b - a) / 3600
        )
        self.p[ix[self.rem[sid] < 1e-9]] = 0

    def step(self, k, z, full=False):
        # The 29 actions encode one budget, 14 allocation logits and 14 presets.
        d = k // 96
        t = k * 900
        end = t + 900
        before = self.daily[d]
        mask = np.zeros(29)
        ratio = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        self.p[:] = 0
        self.cmd = np.full(14, 120.0) if full else 120 * ratio[15:]
        self.budget = self.count * 120 * (1 if full else ratio[0])
        left = self.budget
        idx = np.flatnonzero(self.ok)
        mask[0] = self.count > 0
        if self.count > 1:
            mask[1:15] = self.ok
        if self.count:
            self.used += 1
            self.sat += int(self.budget >= self.count * 120 * 0.99)
        # Cap saturated chargers and redistribute the balance among the rest.
        while len(idx):
            w = np.exp(np.clip(z[1:15][idx], -30, 30))
            p = left * w / w.sum()
            hit = p >= 120
            if not hit.any():
                self.p[idx] = p
                break
            self.p[idx[hit]] = 120
            left -= 120 * hit.sum()
            idx = idx[~hit]
        gap = 0.0
        cur = t
        for e in self.m.events[k]:
            if e[0] == t:
                continue
            self.advance(cur, e[0], d)
            cur = e[0]
            gap += self.event(e, self.cmd, mask)
        self.advance(cur, end, d)
        # Count departures at the interval end here, then free chargers in obs().
        for e in self.m.events[k + 1]:
            if e[0] == end and not e[1]:
                gap += self.rem[e[3]]
        self.calls += mask[15:].sum()
        return mask, np.array([self.daily[d] - before, gap])

    def summary(self):
        assert np.all(self.rem + 1e-7 >= self.m.q - 114 * (self.m.b - self.m.a) / 3600)
        return dict(
            peak=self.daily.mean(),
            gap=self.rem.sum(),
            gap_rate=self.rem.sum() / self.m.q.sum(),
            count=int((self.rem > 1e-6).sum()),
            max_gap=self.rem.max(),
            max_peak=self.daily.max(),
            swap_gap=self.rem[self.m.swap].sum(),
            new_at_peak=self.newpeak.mean(),
            near_full=self.sat / max(self.used, 1),
            triggers=float(self.calls),
        )
