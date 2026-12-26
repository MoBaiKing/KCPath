#!/usr/bin/env python3
"""导出 KCPath 最佳模型对原题和遮挡题的逐层对数概率。test 只使用冻结的遮挡阈值。"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from sid import train as R
from sid import tree as S  # noqa: E402
from sid import views as V

CUTS = (0.3, 0.5, 0.7, 0.9)


def build(subject, folder):
    from sid.model import Duo

    return Duo(subject, S.load(subject), D.labels(subject), "cuda:0", weights=folder)


def answer(m, rows, cuts, dev="cuda:0"):
    r = R.Run.__new__(R.Run)
    r.m, r.dev, r.a, r.rank, r.world = m, dev, argparse.Namespace(scan_budget=12000), 0, 1
    U = [V.units(x) for x in rows]
    z = r.mine([dict(x, units=u) for x, u in zip(rows, U)], "mask")
    prob = [z[i][: len(U[i])].sigmoid().tolist() for i in range(len(rows))]
    full = r.everywhere(rows)
    masks = {c: [R.choose(p, u, c) for p, u in zip(prob, U)] for c in cuts}
    need = sorted({(i, m) for c in cuts for i, m in enumerate(masks[c]) if m})
    lp = r.everywhere([V.render(rows[i], U[i], m) for i, m in need]) if need else None
    at = {k: j for j, k in enumerate(need)}
    clean = {}
    for c in cuts:
        x = full.clone()
        k = [i for i, m in enumerate(masks[c]) if m]
        if k:
            x[k] = lp[[at[i, masks[c][i]] for i in k]]
        clean[c] = x
    return dict(row_ids=[x["row_id"] for x in rows], prob=prob, masks=masks, full=full, clean=clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("subject", choices=D.SUBJECTS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    out = ROOT / "runs/sid" / args.subject / f"seed{args.seed}"
    folder = out / "rl/best"
    if not (out / "rl/complete.json").is_file():
        raise RuntimeError("请先完成联合训练")
    sha = D.sha256_file(folder / "weights.pt")
    if args.split == "val":
        if (out / "picked.json").exists():
            raise RuntimeError("验证集概率已经锁定")
        rows = D.load_train_val(args.subject)[1]
        cuts = CUTS
    else:
        lock = D.read_json(out / "frozen.json")
        if not lock or lock["seed"] != args.seed or sha != lock["checkpoint_sha256"]:
            raise RuntimeError("未冻结或模型与冻结记录不符")
        rows = D.load_test(args.subject, out / "frozen.json")
        cuts = (lock["params"]["cut"],)

    path = out / f"{args.split}_rl.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["sha256"] == sha
            and tuple(saved["cuts"]) == cuts
            and saved["row_ids"] == [r["row_id"] for r in rows]
        ):
            return
        raise ValueError("已有概率与模型、阈值或题目不匹配")
    model = build(args.subject, folder).eval()
    result = answer(model, rows, cuts, str(model.device))
    tmp = path.with_suffix(".tmp")
    torch.save(dict(result, sha256=sha, cuts=cuts), tmp)
    tmp.replace(path)
    print(args.subject, args.split, "逐层概率", tuple(result["full"].shape))


if __name__ == "__main__":
    main()
