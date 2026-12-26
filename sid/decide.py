#!/usr/bin/env python3
"""KCPath 决策。先在整个 val 上选定遮挡、路径与分类器权重和回退阈值。
再由 Frozen Verifier 比较两名候选，在 val 选定调用阈值和分数权重，冻结后才评测 test。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402

VIEW, LEVEL, MIX, GAP = (
    (0.0, 0.25, 0.5, 0.75, 1.0),
    (0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5),
    (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0),
    (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
)
ASK, LAM = (
    (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 1e9),
    (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
)
INITIAL = dict(cut=0.5, view=0.5, level=[1.0] * 4, mix=0.0, gap=0.0)


def score(d, base, p):
    """d：full [n, C, 层]，clean {阈值: [n, C, 层]}；base [n, C] 底座对数概率。"""
    x = d["full"] if p["view"] == 0 else (1 - p["view"]) * d["full"] + p["view"] * d["clean"][p["cut"]]
    return x @ np.asarray(p["level"], x.dtype) + np.float32(p["mix"]) * base


def decide(d, base, p):
    s = score(d, base, p)
    top = s.argmax(1)
    b = base.argmax(1)
    n = np.arange(len(s))
    return np.where(s[n, top] - s[n, b] < p["gap"], b, top)


def smooth(d, base, y, p):
    s = score(d, base, p)
    n = np.arange(len(s))
    t = s[n, y]
    s = s.copy()
    s[n, y] = -np.inf
    return float((1 / (1 + np.exp(np.clip(s.max(1) - t, -50, 50)))).mean())


def tune(d, base, y):
    """从默认值出发，一次改一项，直到平滑准确率不再提高；第 4 层权重固定为 1。最后按 ACC、Weighted-F1 选 gap，并列取较小值。"""
    best = dict(INITIAL)
    top = smooth(d, base, y, best)
    moves = (
        [lambda p: [dict(p, cut=c, view=v) for c in d["clean"] for v in VIEW]]
        + [
            lambda p, l=l: [dict(p, level=[*p["level"][:l], a, *p["level"][l + 1 :]]) for a in LEVEL]
            for l in range(3)
        ]
        + [lambda p: [dict(p, mix=m) for m in MIX]]
    )
    for _ in range(12):
        old = top
        for f in moves:
            for q in f(best):
                v = smooth(d, base, y, q)
                if v > top + 1e-5:
                    best, top = q, v
        if top <= old:
            break
    key = lambda p: (lambda m: (round(m["accuracy"], 6), round(m["weighted_f1"], 6), -p["gap"]))(
        D.metric(y, decide(d, base, p))
    )
    return max([dict(best, gap=g) for g in GAP], key=key)


def top2(d, base, p):
    """按已定参数的第一名、第二名和两者的分差。"""
    s = score(d, base, p)
    top = decide(d, base, p)
    n = np.arange(len(s))
    t = s.copy()
    t[n, top] = -np.inf
    sec = t.argmax(1)
    return top, sec, s[n, top] - s[n, sec]


def verified(top, sec, gap, lo, q):
    """lo 为 nan 表示没有问。"""
    return np.where((gap <= q["ask"]) & ~np.isnan(lo) & (gap + q["lam"] * np.nan_to_num(lo) < 0), sec, top)


def tune_ask(top, sec, gap, lo, y):
    """并列时取问得更少、权重更小的。"""
    key = lambda q: (lambda m: (round(m["accuracy"], 6), round(m["weighted_f1"], 6)))(
        D.metric(y, verified(top, sec, gap, lo, q))
    )
    return max(
        [dict(ask=0.0, lam=0.0)] + [dict(ask=t, lam=l) for t in ASK[1:] for l in LAM],
        key=lambda q: (*key(q), -q["ask"], -q["lam"]),
    )


class Data:
    """按相同题号顺序关联两个模型的输出，核对冻结记录。"""

    def __init__(self, subject, seed, split):
        self.out = ROOT / "runs/sid" / subject / f"seed{seed}"
        classifier = ROOT / "runs/qwenvl_mlp" / subject / f"seed{seed}"
        self.lock = D.read_json(self.out / ("frozen.json" if split == "test" else "picked.json"))
        if self.lock and (self.lock["dataset"], self.lock["seed"]) != (subject, seed):
            raise ValueError("决策参数与数据集或种子不匹配")
        if split == "test":
            self.rows = D.load_test(subject, self.out / "frozen.json")
        else:
            self.rows = D.load_train_val(subject)[1]
        self.ids = [r["row_id"] for r in self.rows]
        self.y = np.array([r["label"] for r in self.rows])
        record = D.read_json(classifier / "frozen.json")
        if not record or not record["frozen"] or (record["dataset"], record["seed"]) != (subject, seed):
            raise ValueError("缺少匹配的分类器冻结记录")
        path = classifier / ("val.pt" if split == "val" else "test_predictions.pt")
        if split == "val" and D.sha256_file(path) != record["val_sha256"]:
            raise ValueError("分类器验证集输出发生变化")
        b = torch.load(path, map_location="cpu", weights_only=True)
        d = torch.load(self.out / f"{split}_rl.pt", map_location="cpu", weights_only=True)
        if b["signature"] != record["signature"] or b["row_ids"] != self.ids or d["row_ids"] != self.ids:
            raise ValueError("预测与当前分类器或题号不匹配")
        self.classifier_sha = record["checkpoint_sha256"]
        self.sha = d["sha256"]
        if self.lock and (
            self.sha != self.lock["checkpoint_sha256"]
            or self.classifier_sha != self.lock["classifier_sha256"]
        ):
            raise ValueError("预测使用的模型与冻结记录不符")
        self.base = b["logits"].float().log_softmax(-1).numpy()

        def to_array(x):
            return np.nan_to_num(x.float().numpy(), neginf=-60.0)

        self.lp = dict(full=to_array(d["full"]), clean={c: to_array(x) for c, x in d["clean"].items()})

    def candidates(self):
        if not self.lock:
            raise RuntimeError("请先锁定模型与决策参数")
        return top2(self.lp, self.base, self.lock["params"])

    def answers(self, split, top, sec, gap):
        result = D.read_json(self.out / f"verify_{split}.json")
        if not result or result["status"] != "COMPLETED":
            raise RuntimeError("请先运行 sid/verify.py")
        answers = result["answers"]
        lo = np.full(len(self.ids), np.nan)
        for i, row_id in enumerate(self.ids):
            if split == "test" and gap[i] > self.lock["verifier"]["ask"]:
                continue
            row = answers.get(row_id)
            if not row or (row["top"], row["second"]) != (top[i], sec[i]):
                raise ValueError("核验结果缺失或与当前候选不一致")
            lo[i] = row["lo"]
        return lo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pick", "freeze", "test"))
    parser.add_argument("subject", choices=D.SUBJECTS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    split = "test" if args.action == "test" else "val"
    out = ROOT / "runs/sid" / args.subject / f"seed{args.seed}"
    target = out / {"pick": "picked.json", "freeze": "frozen.json", "test": "tested.json"}[args.action]
    if target.exists():
        print("已完成", target)
        return
    d = Data(args.subject, args.seed, split)
    if args.action == "pick":
        params = tune(d.lp, d.base, d.y)
        D.write_json(
            target,
            dict(
                dataset=args.subject,
                seed=args.seed,
                params=params,
                checkpoint_sha256=d.sha,
                classifier_sha256=d.classifier_sha,
                at=D.now(),
            ),
        )
        return

    top, sec, gap = d.candidates()
    lo = d.answers(split, top, sec, gap)
    if args.action == "freeze":
        q = tune_ask(top, sec, gap, lo, d.y)
    else:
        q = d.lock["verifier"]
    pred = verified(top, sec, gap, lo, q)
    metrics = dict(method="KCPath", dataset=args.subject, seed=args.seed, split=split, **D.metric(d.y, pred))
    D.write_json(out / f"pred_{split}.json", dict(row_ids=d.ids, pred=pred.tolist()))
    D.write_json(out / f"metrics_{split}.json", metrics)
    print(
        f"KCPath {args.subject} {split} ACC (%) {100 * metrics['accuracy']:.2f}  Weighted-F1 (%) {100 * metrics['weighted_f1']:.2f}"
    )
    if args.action == "freeze":
        D.write_json(target, dict(d.lock, frozen=True, verifier=q, at=D.now()))
    else:
        D.write_json(target, dict(status="TESTED", metrics=metrics, at=D.now()))


if __name__ == "__main__":
    main()
