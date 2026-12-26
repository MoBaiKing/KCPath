#!/usr/bin/env python3
"""在两个候选名称之间核验。val 询问全部题，test 只询问冻结阈值内的题。"""

import argparse
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from rtc.reader import Client  # noqa: E402
from sid import decide, judge  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("subject", choices=D.SUBJECTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--ready", nargs="+", required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: judge.STOP.append(1))
    d = decide.Data(args.subject, args.seed, args.split)
    path = d.out / f"verify_{args.split}.json"
    if path.exists():
        return
    top, sec, gap = d.candidates()
    cap = float("inf") if args.split == "val" else d.lock["verifier"]["ask"]
    todo = [i for i in range(len(d.ids)) if gap[i] <= cap]
    reader = Client(args.ready, wait=5400, stop=lambda: bool(judge.STOP), chunk=0)
    items = [(d.rows[i], int(top[i]), int(sec[i])) for i in todo]
    lo = judge.ask(reader, D.labels(args.subject), items) if items else []
    answers = {
        d.ids[i]: dict(top=int(top[i]), second=int(sec[i]), gap=float(gap[i]), lo=v) for i, v in zip(todo, lo)
    }
    D.write_json(path, dict(status="COMPLETED", answers=answers, at=D.now()))
    print(args.subject, args.split, "核验题数", len(answers))


if __name__ == "__main__":
    try:
        main()
    except InterruptedError:
        sys.exit(75)
