"""Prepare a prompt offline and validate candidate expressions from a local JSON response."""

import argparse, json
from pathlib import Path


def prompt(diagnostics, previous, count):
    template = Path(__file__).with_name("prompt.txt").read_text(encoding="utf8")
    result = (
        template + "\n1—2月纯PPO诊断：" + json.dumps(diagnostics, ensure_ascii=False)
    )
    # Only the feedback branch receives earlier screening results.
    if previous:
        result += (
            "\n三月A组峰值、欠充均值及历轮候选汇总，针对失败场景改进："
            + json.dumps(previous, ensure_ascii=False)
        )
    return result + f"\n本次生成{count}个。"


def validate(items):
    seen = set()
    for item in items:
        for name in ("v", "s"):
            indices = item[name]
            if (
                len(indices) != 4
                or len(set(indices)) != 4
                or any(type(i) != int or i not in range(8) for i in indices)
            ):
                raise ValueError(name)
        if len(item["bias"]) != 3 or any(
            type(i) != int
            or i not in range(8)
            or type(c) not in (float, int)
            or c not in (-2, -1, -0.5, 0.5, 1, 2)
            for i, c in item["bias"]
        ):
            raise ValueError("bias")
        # Feature order is irrelevant for duplicates, but each bias has a fixed role.
        sig = (
            tuple(sorted(item["v"])),
            tuple(sorted(item["s"])),
            tuple(map(tuple, item["bias"])),
        )
        if sig in seen:
            raise ValueError("duplicate")
        seen.add(sig)
    return [{k: x[k] for k in ("v", "s", "bias")} for x in items]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prompt", "validate"])
    p.add_argument("file", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--count", type=int, default=4)
    args = p.parse_args()
    data = json.loads(args.file.read_text(encoding="utf8"))
    if args.mode == "validate":
        print(json.dumps(validate(data["candidates"])))
    else:
        print(
            prompt(
                data,
                json.loads(args.previous.read_text(encoding="utf8"))
                if args.previous
                else None,
                args.count,
            )
        )
