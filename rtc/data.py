"""KC-Clean-20261222 数据读取（位于本项目 data/）。train/val 随时可读；test 只能在冻结文件写好以后经 load_test 读取。"""

from __future__ import annotations

import collections
import csv
import functools
import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSET = Path(os.environ.get("KCPATH_DATA", str(ROOT / "data"))).expanduser().resolve()
SUBJECTS = ("Math", "Biology", "DeepVision")
TZ = ZoneInfo("Asia/Shanghai")


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def render_white(path):
    """将透明图像在白底上合成，保留透明度通道中的线条。"""
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    page = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    out = Image.alpha_composite(page, rgba).convert("RGB")
    out.load()
    return out


@functools.lru_cache(maxsize=None)
def _image_index(subject):
    index = collections.defaultdict(list)
    for p in sorted((ASSET / subject / "images").iterdir()):
        stem = p.stem
        if "_" in stem:
            key, k = stem.rsplit("_", 1)
            if k.isdigit():
                index[key].append((int(k), str(p)))
    return {k: [p for _, p in sorted(v)] for k, v in index.items()}


@functools.lru_cache(maxsize=None)
def labels(subject):
    with open(ASSET / subject / "label_mapping.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    id_key = "kn_id" if "kn_id" in rows[0] else "id"
    pairs = sorted((int(r[id_key]), r["label"]) for r in rows)
    ids = [i for i, _ in pairs]
    if ids != list(range(len(ids))):
        raise ValueError("标签编号不是从 0 开始的连续整数")
    return [name for _, name in pairs]


def _load(subject, split):
    names, index = labels(subject), _image_index(subject)
    out = []
    with open(ASSET / subject / f"{split}.csv", encoding="utf-8-sig", newline="") as f:
        for k, r in enumerate(csv.DictReader(f)):
            y = int(r["kn_id"])
            if not 0 <= y < len(names) or names[y] != r["label"]:
                raise ValueError(f"{subject}/{split} 第 {k} 行标签与编号不一致")
            paths = index.get(r["index"], [])
            out.append(
                dict(
                    row_id=f"{subject}:{split}:{r['index']}",
                    index=r["index"],
                    source_row=k,
                    text=r["content"],
                    label=y,
                    image_paths=paths,
                    image_available=bool(paths),
                    split=split,
                )
            )
    if len({r["row_id"] for r in out}) != len(out):
        raise ValueError("题号重复")
    return out


def load_train_val(subject):
    return _load(subject, "train"), _load(subject, "val")


def load_test(subject, frozen_path):
    """冻结后才可读取 test：冻结文件必须存在且 frozen=true。"""
    frozen = read_json(frozen_path)
    if not frozen or frozen.get("frozen") is not True or frozen.get("dataset") != subject:
        raise PermissionError("尚未冻结，禁止读取 test")
    return _load(subject, "test")


def data_fingerprint(subject):
    """train/val/标签表的哈希（只从 SHA256SUMS 获取 test 的登记值）。"""
    sums = (ASSET / subject / "SHA256SUMS").read_text(encoding="utf-8")
    hashes = {
        name.lstrip("*"): digest
        for line in sums.splitlines()
        if line.strip()
        for digest, name in [line.split(None, 1)]
    }
    for name in ("train.csv", "val.csv", "label_mapping.csv"):
        if sha256_file(ASSET / subject / name) != hashes.get(name):
            raise ValueError(f"{subject}/{name} 与登记的哈希不一致")
    return hashlib.sha256(sums.encode()).hexdigest()


def stable_rng(*parts):
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def metric(y, p):
    """ACC、Weighted-F1、Macro-F1（0–1）。"""
    y, p = list(map(int, y)), list(map(int, p))
    n = len(y)
    if not n:
        return dict(n=0, accuracy=None, weighted_f1=None, macro_f1=None)
    scores, weighted = [], 0.0
    for c in sorted(set(y) | set(p)):
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        scores.append(f1)
        weighted += sum(a == c for a in y) * f1
    return dict(
        n=n,
        accuracy=sum(a == b for a, b in zip(y, p)) / n,
        weighted_f1=weighted / n,
        macro_f1=sum(scores) / len(scores),
    )
