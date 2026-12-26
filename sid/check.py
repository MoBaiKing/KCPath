#!/usr/bin/env python3
"""35B 核验遮挡：对每道 train 题的每种允许遮法，看遮住以后它还支不支持正确知识点（对最易混的另一个知识点，两种顺序取平均的对数几率）。
支持没有下降，遮掉的就是无效信息；明显下降，说明误遮了有效信息。给遮挡模型的 GRPO 提供加分和扣分的依据。
judge.py 已判过的遮法直接复用；没跑过 judge.py 的科目（DeepVision）在这里直接定易混知识点，全部遮法一次问完。结果 runs/sid/<科目>/check.jsonl：row_id、rival、pool=[[遮法, 对数几率], ...]，第一个是原题。"""

import argparse
import json
import signal
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from rtc.reader import Client  # noqa: E402
from sid import judge as J  # noqa: E402
from sid import tree as S
from sid import views as V


def rivals(subject):
    """每道题最深一层的易混知识点（与 judge.py 的定法相同）；views 里只占位，不带已判过的遮法。"""
    from rtc.pools import index

    tree, ix = S.load(subject), index(subject)
    score = ix.train_scores()
    out = {}
    for r, s in zip(ix.train, score):
        hit = next(
            ((l, b) for l in range(tree.depth, 0, -1) if (b := tree.rival(r["label"], l, s)) is not None),
            None,
        )
        if hit:
            out[r["row_id"]] = dict(
                rivals={str(hit[0]): hit[1]}, views=[dict(mask=None, lo=[[hit[0], None]])]
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", choices=D.SUBJECTS)
    ap.add_argument("--ready", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=160)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: J.STOP.append(1))
    out = ROOT / "runs/sid" / a.subject
    names = D.labels(a.subject)
    old = out / "judge.jsonl"
    if old.exists() and not (out / "judge.json").is_file():
        raise RuntimeError("预核验尚未完成，请先续跑 sid/judge.py")
    S.load(a.subject)  # 校验已缓存的前缀树和当前数据
    known = (
        {r["row_id"]: r for r in map(json.loads, old.read_text(encoding="utf-8").splitlines())}
        if old.exists()
        else rivals(a.subject)
    )
    path = out / "check.jsonl"
    done = (
        {json.loads(l)["row_id"] for l in path.read_text(encoding="utf-8").splitlines()}
        if path.exists()
        else set()
    )
    train, _ = D.load_train_val(a.subject)
    expected = {r["row_id"] for r in train}
    if set(known) != expected or not done <= expected:
        raise ValueError("遮法核验记录与训练集题号不一致")
    rows = []
    for r in train:
        if r["row_id"] in done:
            continue
        k = known[r["row_id"]]
        if not k["views"][0]["lo"]:
            raise ValueError(f"缺少易混知识点核验记录 {r['row_id']}")
        level = k["views"][0]["lo"][0][0]
        had = {
            tuple(v["mask"]): v["lo"][0][1]
            for v in k["views"]
            if v["mask"] is not None and v["lo"] and v["lo"][0][0] == level
        }
        us = V.units(r)
        ps = V.pool(us)
        rows.append((r, us, k["rivals"][str(level)], ps, had))
    reader = Client(a.ready, wait=5400, stop=lambda: bool(J.STOP), chunk=128)
    need = sum(m not in had for _, _, _, ps, had in rows for m in ps)
    print(
        f"{D.now()} {a.subject} 待核验 {len(rows)} 题，遮法 {sum(len(x[3]) for x in rows)}，其中要新问 {need}",
        flush=True,
    )

    def work(part):
        ask = [(k, m) for k, (_, _, _, ps, had) in enumerate(part) for m in ps if m not in had]
        lo = (
            J.ask(
                reader,
                names,
                [(V.render(part[k][0], part[k][1], m), part[k][0]["label"], part[k][2]) for k, m in ask],
            )
            if ask
            else []
        )
        new = {q: round(v, 3) for q, v in zip(ask, lo)}
        return [
            dict(
                row_id=r["row_id"],
                rival=b,
                units=len(us),
                pool=[[list(m), had[m] if m in had else new[k, m]] for m in ps],
            )
            for k, (r, us, b, ps, had) in enumerate(part)
        ]

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(work, rows[s : s + a.batch]) for s in range(0, len(rows), a.batch)]
        n = 0
        try:
            for k, j in enumerate(as_completed(jobs), 1):
                res = j.result()
                n += len(res)
                f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res))
                f.flush()
                if k % 8 == 0 or n == len(rows):
                    x = [lo - r["pool"][0][1] for r in res for m, lo in r["pool"][1:]]
                    print(
                        f"{D.now()} {n}/{len(rows)}；本批遮法 {len(x)}，无效信息 {sum(v >= -0.5 for v in x) / max(1, len(x)):.2f}",
                        flush=True,
                    )
        except InterruptedError:
            [j.cancel() for j in jobs]
            return 75
    if len(done) + n != len(train):
        raise RuntimeError("尚未核验全部训练题")
    D.write_json(out / "check.json", dict(status="COMPLETED", rows=len(train), at=D.now()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
