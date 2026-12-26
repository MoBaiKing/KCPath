#!/usr/bin/env python3
"""MASKED 大模型：把题遮住一部分，让冻结的 35B 看遮挡后的题，判断“还看得出是哪个知识点吗、看得出到编码的第几层”。
做法：每层找一个最容易混的知识点（前几层编码相同、这一层不同），让它在两个名称里二选一，两种顺序取平均。
从最后一层往前试：最后一层分得清，这个遮挡版本就能考到最后一层；分不清就退到上一层；第一层都分不清，这个版本不用。
只处理 train。结果 runs/sid/<科目>/judge.jsonl，每题一行，重跑自动续。"""

import argparse
import json
import math
import signal
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from rtc import prompts as T
from rtc.pools import index  # noqa: E402
from rtc.reader import Client  # noqa: E402
from sid import tree as S  # noqa: E402
from sid import views as V

STOP = []


def ask(reader, names, items):
    """items: [(遮挡后的题, 正确知识点, 易混知识点)]，返回支持正确知识点的对数几率。"""
    q = [
        dict(text=T.direct_name_text(r, names[p], names[n]), images=r["image_paths"][:2])
        for r, y, b in items
        for p, n in ((y, b), (b, y))
    ]
    p = reader.pick(q, ["A", "B"])
    lo = lambda a, b: math.log(max(a, 1e-6) / max(b, 1e-6))
    return [(lo(*p[2 * i]) - lo(*p[2 * i + 1])) / 2 for i in range(len(items))]


def judge(reader, names, tree, ix, rows):
    """每题返回 [{mask, depth, lo}]；mask 为空的是原题，只作参考。"""
    out, open_ = [], []
    for r in rows:
        us = V.units(r)
        s = ix.class_scores(r["text"])
        rival = {l: tree.rival(r["label"], l, s) for l in range(1, tree.depth + 1)}
        levels = [l for l in range(tree.depth, 0, -1) if rival[l] is not None]
        vs = [dict(mask=list(m), depth=0, lo=[]) for m in [()] + V.masks(r, us)]
        out.append(dict(row_id=r["row_id"], units=len(us), rivals=rival, views=vs))
        open_ += [(r, us, rival, levels, v, 0) for v in vs if levels]
    while open_:
        lo = ask(
            reader,
            names,
            [
                (V.render(r, us, v["mask"]), r["label"], rival[levels[k]])
                for r, us, rival, levels, v, k in open_
            ],
        )
        nxt = []
        for (r, us, rival, levels, v, k), x in zip(open_, lo):
            v["lo"].append([levels[k], round(x, 3)])
            if x > 0:
                v["depth"] = tree.depth if k == 0 else levels[k]  # 没有易混对手的更深层由前缀唯一确定
            elif k + 1 < len(levels):
                nxt.append((r, us, rival, levels, v, k + 1))
        open_ = nxt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", choices=D.SUBJECTS)
    ap.add_argument("--ready", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=160)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    out = ROOT / "runs/sid" / a.subject
    out.mkdir(parents=True, exist_ok=True)
    tree, names, ix = S.load(a.subject), D.labels(a.subject), index(a.subject)
    path = out / "judge.jsonl"
    done = (
        {json.loads(l)["row_id"] for l in path.read_text(encoding="utf-8").splitlines()}
        if path.exists()
        else set()
    )
    rows = [r for r in (ix.train[: a.limit] if a.limit else ix.train) if r["row_id"] not in done]
    reader = Client(a.ready, wait=5400, stop=lambda: bool(STOP), chunk=128)
    print(f"{D.now()} {a.subject} 待判 {len(rows)} 题", flush=True)
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(judge, reader, names, tree, ix, rows[s : s + a.batch])
            for s in range(0, len(rows), a.batch)
        ]
        n = 0
        try:
            for k, j in enumerate(as_completed(jobs), 1):
                res = j.result()
                n += len(res)
                f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res))
                f.flush()
                if k % 5 == 0 or n == len(rows):
                    v = [x for r in res for x in r["views"] if x["mask"]]
                    print(
                        f"{D.now()} {n}/{len(rows)}；本批遮挡版本 {len(v)}，能判到各层的比例 {[round(sum(x['depth'] == d for x in v) / max(1, len(v)), 2) for d in range(tree.depth + 1)]}",
                        flush=True,
                    )
        except InterruptedError:
            [j.cancel() for j in jobs]
            return 75
    if not a.limit:
        D.write_json(
            out / "judge.json",
            dict(status="COMPLETED", subject=a.subject, rows=len(done) + len(rows), at=D.now()),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
