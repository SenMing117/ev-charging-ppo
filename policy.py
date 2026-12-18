import hashlib, json, time, torch
from pathlib import Path
import numpy as np
from torch import nn
from station import Env

config = json.loads(
    Path(__file__).with_name("candidates.json").read_text(encoding="utf-8")
)
scale = config["scale"]


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()

        def block(n):
            return nn.Sequential(
                nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
            )

        self.v = block(8)
        self.s = block(11)
        self.g = block(192)
        self.local = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 2))
        self.head = nn.Linear(64, 2)
        self.ls = nn.Parameter(torch.full((29,), -0.5))

    def forward(self, x):
        # Each charger sees pooled station context, even when it is empty.
        v = self.v(x[:, :112].reshape(-1, 14, 8))
        s = self.s(x[:, 112:])
        g = self.g(torch.cat([s, v.mean(1), v.amax(1)], 1))
        a = self.local(torch.cat([v, g[:, None].expand(-1, 14, -1)], 2))
        h = self.head(g)
        return torch.cat([h[:, :1], a[:, :, 0], a[:, :, 1]], 1), h[:, 1]


# Candidate indices refer to the ordered vehicle and station feature lists below.
def features(v, s, spec):
    on, q, h, p = v.T
    ok = (q > 0) & (on > 0)
    n = max(1, ok.sum())
    need = np.minimum(1, q / (0.95 * np.maximum(h, 1e-8)))
    u = need.sum() / n
    room = s[3] - s[2]
    vf = np.zeros((14, 4))
    sf = np.zeros(4)
    bias = np.zeros(29)
    if spec == "B":
        vf[:, 0] = need
        vf[:, 1] = h - q / 0.95
        sf[:2] = [need.sum() / 14, room]
        r = np.clip(u, 0.05, 0.95)
        bias[0] = np.log(r / (1 - r))
        bias[1:15] = np.log(1 + 120 * need)
    elif isinstance(spec, dict):
        vs = [
            need,
            h - q / 0.95,
            need - p,
            q - 0.95 * h,
            need**2,
            need * room,
            need * (1 - p),
            on / (1 + h),
        ]
        ss = [
            u,
            room,
            need.max(),
            need.sum() / 14,
            s[2] * s[4],
            s[6] - s[4],
            s[3] - u,
            u - s[2],
        ]
        vf = np.stack([vs[i] for i in spec["v"]], 1)
        sf = np.array([ss[i] for i in spec["s"]])
        for target, (j, c), bank in zip(
            [0, slice(1, 15), slice(15, 29)], spec["bias"], [ss, vs, ss]
        ):
            bias[target] = np.clip(c * bank[j], -2, 2)
    return np.concatenate([np.c_[v, vf].ravel(), s, sf]).astype("f"), bias


def run(m, model, spec, rng=None, path=None):
    env = Env(m, path is not None)
    batch = []
    cost = []
    full = model is None
    with torch.no_grad():
        if not full:
            std = model.ls.exp().cpu().numpy()
        for k in range(m.ticks):
            v, s = env.obs(k)
            z = np.zeros(29)
            if not full:
                x, bias = design(v, s, spec)
                mean, val = model(torch.from_numpy(x[None]).to(device))
                out = torch.cat([mean[0], val]).cpu().numpy()
                z = out[:29].copy()
                if rng is not None:
                    z += std * rng.standard_normal(29)
            # PPO scores the sampled action z. Only the simulator receives the bias.
            mask, c = env.step(k, z if full else z + bias, full)
            cost.append(c)
            if rng is not None:
                batch.append((x, z, mask, out))
    info = env.summary()
    assert np.allclose(np.sum(cost, 0), [env.daily.sum(), env.rem.sum()], atol=1e-6)
    if path is not None:
        np.savez_compressed(
            path,
            daily=env.daily,
            gap=env.rem,
            swap=m.swap,
            trace=env.trace,
            peak_next=env.newpeak,
            session=m.data,
        )
    return info, batch, np.array(cost)


def update(model, opt, batch, cost, scale, rng):
    x, z, mask, out = map(np.stack, zip(*batch))
    reward = -(cost / scale).sum(1)
    v = out[:, 29]
    adv = np.empty_like(v)
    last = 0
    # Advantages carry across days and reset at the end of the month.
    for i in reversed(range(len(v))):
        last = (
            reward[i]
            + 0.995 * (v[i + 1] if i + 1 < len(v) else 0)
            - v[i]
            + 0.995 * 0.95 * last
        )
        adv[i] = last

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x, z, mask, mu, target, adv = map(
        tensor,
        [x, z, mask, out[:, :29], adv + v, (adv - adv.mean()) / (adv.std() + 1e-7)],
    )

    # Use the same active actions for both log probabilities and the entropy bonus.
    def logp(m, i):
        return (
            (-0.5 * ((z[i] - m) * (-model.ls).exp()).square() - model.ls) * mask[i]
        ).sum(1)

    old = logp(mu, slice(None)).detach()
    losses = []
    for _ in range(4):
        perm = rng.permutation(len(batch))
        for a in range(0, len(batch), 256):
            i = torch.as_tensor(perm[a : a + 256], device=device)
            m, val = model(x[i])
            ratio = (logp(m, i) - old[i]).exp()
            policy = -torch.minimum(
                ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]
            ).mean()
            loss = (
                policy
                + 0.5 * (val - target[i]).square().mean()
                - 0.005 * (mask[i] * model.ls).sum(1).mean()
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            losses.append(loss.detach())
    meanloss = torch.stack(losses).mean().item()
    assert np.isfinite(meanloss)
    return meanloss, reward.sum()


def train(folder, months, seed, spec, scale, updates=8):
    folder.mkdir()
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Policy().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    curve = []
    for k in range(updates):
        m = k % len(months) + 1
        info, b, c = run(months[m], model, spec, rng)
        loss, reward = update(model, opt, b, c, scale, rng)
        curve.append(dict(update=k + 1, month=m, loss=loss, reward=reward, **info))
    save(folder / "curve.json", curve)
    torch.save(model.state_dict(), folder / "last.pt")
    save(
        folder / "record.json",
        dict(
            seed=seed,
            spec=spec,
            scale=list(scale),
            seconds=time.monotonic() - start,
            sha=sha(folder / "last.pt"),
        ),
    )
    return model


def bias(v, s, spec):
    # Recover kWh from normalized demand before computing the reference in kW.
    x, b = features(v, s, "B")
    on, q, h, p = v.T
    ref = np.clip(120 * q / (0.95 * np.maximum(h, 1 / 3600)), 0, 120) * (on > 0)
    rho = np.clip(ref.sum() / (120 * max(1, (ref > 0).sum())), 0.05, 0.95)
    b[0] = np.clip(np.log(rho / (1 - rho)), -2, 2)
    b[1:15] = np.log1p(ref)
    # Keep the reference observations and transfer only the three action biases.
    _, extra = features(v, s, dict(v=[0, 1, 2, 3], s=[0, 1, 2, 3], bias=spec["bias"]))
    return x, b + np.repeat(spec["weights"], [1, 14, 14]) * extra


def design(v, s, spec):
    if isinstance(spec, dict) and "weights" in spec:
        return bias(v, s, spec)
    return features(v, s, spec)


def reference(alpha=0.5, omit=None, prior=None):
    return dict(
        bias=config["H"] if prior is None else prior,
        weights=[0 if i == omit else alpha for i in range(3)],
    )


methods = {
    "baseline": "A",
    "manual": "B",
    "reference": reference(0),
    "proposed": reference(),
    "feedback": config["selected"]["F"],
    "no-feedback": config["selected"]["E"],
    **{
        f"omit-{k}": reference(omit=i)
        for i, k in enumerate(["budget", "allocation", "preset"])
    },
}
