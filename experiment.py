"""Offline experiments on user-supplied monthly session files."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from station import Month
from policy import config, methods, reference, run, scale, train, save


def load(path, history, fit):
    with path.open(encoding="utf-8-sig") as stream:
        rows = sorted(
            [
                (float(r["arrival_s"]), float(r["departure_s"]), float(r["energy_kwh"]))
                for r in csv.DictReader(stream)
            ],
            key=lambda row: row[:2],
        )
    if (
        not rows
        or not np.isfinite(rows).all()
        or any(a < 0 or a >= b or q <= 0 for a, b, q in rows)
    ):
        raise ValueError("Expected positive sessions in seconds and kWh")
    days = int(np.ceil(max(b for a, b, q in rows) / 86400))
    if days > 31:
        raise ValueError("Each file covers at most one month")
    counts = np.zeros((days, 96))
    for a, _, _ in rows:
        counts[int(a // 86400), int(a // 900) % 96] += 1
    forecast = []
    # Forecast from completed training days. Evaluation leaves history frozen.
    for day in counts:
        forecast.extend(np.mean(history, 0) if history else np.zeros(96))
        if fit:
            history.append(day)
    return Month(rows, forecast)


def paired(first, second, seed=411):
    """Return paired mean and percentile limits for peak (kW) and shortfall (kWh)."""
    if np.shape(first) != np.shape(second):
        raise ValueError("Unpaired arrays")
    diff = np.asarray(first) - np.asarray(second)
    n, days, _ = diff.shape
    rng = np.random.default_rng(seed)
    # Resample paired runs and share circular seven-day blocks across runs.
    i = rng.integers(n, size=(5000, n, 1))
    j = (
        (rng.integers(days, size=(5000, (days + 6) // 7, 1)) + np.arange(7)) % days
    ).reshape(5000, 1, -1)[:, :, :days]
    # Report the mean daily peak difference and cumulative shortfall difference.
    return diff.mean((0, 1)) * [1, days], np.percentile(
        diff[i, j].mean((1, 2)) * [1, days], [2.5, 97.5], axis=0
    )


def screen(scores, baseline):
    ref = np.asarray(scores[baseline])
    if np.any(ref <= 0):
        raise ValueError("Screening requires positive baseline peak and shortfall")

    def key(name):
        gains = 1 - np.asarray(scores[name]) / ref
        # Rank by the smaller relative gain, breaking ties by their sum.
        return min(gains), sum(gains)

    return max((name for name in scores if name != baseline), key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo", "fit", "joint", "reselect"])
    parser.add_argument("--months", type=Path, nargs="+")
    parser.add_argument("--evaluation", type=Path, nargs="+")
    parser.add_argument(
        "--method", choices=[*methods, "full", *config["pool"]], default="proposed"
    )
    parser.add_argument("--alpha", type=float, choices=[0, 0.25, 0.5, 0.75, 1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "demo":
        m = load(Path(__file__).with_name("synthetic.csv"), [], False)
        print(json.dumps(run(m, None, None)[0], indent=2))
        return
    if not args.months or not args.evaluation or not args.output:
        parser.error("Supply --months, --evaluation and a new --output directory")
    if set(p.resolve() for p in args.months) & set(
        p.resolve() for p in args.evaluation
    ):
        parser.error("Repeated training/evaluation file")
    history = []
    ms = {i + 1: load(p, history, True) for i, p in enumerate(args.months)}
    val = [load(p, history, False) for p in args.evaluation]
    out = args.output
    if args.mode == "fit":
        spec = (
            reference(prior=config["pool"][args.method])
            if args.method in config["pool"]
            else methods.get(args.method)
        )
        if args.alpha is not None:
            if args.method != "proposed":
                parser.error("--alpha applies to proposed only")
            spec = reference(args.alpha)
        if args.method == "full":
            out.mkdir()
            net = None
        else:
            net = train(out, ms, args.seed, spec, scale, updates=16)
        results = []
        for i, m in enumerate(val):
            results.append(run(m, net, spec, path=out / f"events_{i}.npz")[0])
        save(out / "metrics.json", results)
        return
    if len(ms) != 2 or len(val) != 1:
        parser.error("Screen with two training months and one validation month")
    out.mkdir()
    if args.mode == "joint":
        base = "baseline"
        sets = {base: methods[base]}
        for group, items in config["rounds"].items():
            sets.update({group + str(j): v for j, v in enumerate(items)})
        # Both searches start from the same first round.
        branches = [("shared", "single"), ("shared", "feedback")]
    else:
        base = "reference"
        sets = {
            base: methods[base],
            **{k: reference(prior=v) for k, v in config["pool"].items()},
        }
        branches = [("G",), ("L",)]
    scores = {}
    for name, spec in sets.items():
        metrics = []
        for seed in (101, 202):
            net = train(out / f"{name}_{seed}", ms, seed, spec, scale)
            info = run(val[0], net, spec)[0]
            metrics.append([info["peak"], info["gap"]])
        scores[name] = np.mean(metrics, axis=0).tolist()
    save(out / "scores.json", scores)
    save(
        out / "selection.json",
        {
            b[-1]: screen(
                {k: v for k, v in scores.items() if k == base or k.startswith(b)}, base
            )
            for b in branches
        },
    )


if __name__ == "__main__":
    main()
