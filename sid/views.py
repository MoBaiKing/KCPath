"""把一道题切成可遮的单位（分句、选项、解析的每一步、每张图），并生成遮挡版本。"""

from __future__ import annotations

import re

from rtc.data import stable_rng

HIDE, MOST, VIEWS = "［遮住］", 8, 7


def fit(out):
    """最多 MOST 个单位，多了就把最短的相邻两个并起来。"""
    while len(out) > MOST:
        k = min(range(len(out) - 1), key=lambda i: len(out[i]) + len(out[i + 1]))
        out[k : k + 2] = [out[k] + out[k + 1]]
    return [("text", p) for p in out]


def english(text):
    """英文题：按换行、句末和选项切开；整题只有一句时按逗号切。公式里面不切，太短的并到前一个。"""
    t = re.sub(
        r"\n+", "\n", re.sub(r"[^\S\n]+", " ", str(text)).replace(" \n", "\n").replace("\n ", "\n")
    ).strip()
    math = lambda i: t.count("\\(", 0, i) > t.count("\\)", 0, i) or t.count("$", 0, i) % 2 == 1
    mark = [
        (m.start(1), m.group(2), m.end(1) + 1)
        for m in re.finditer(r"(?:^|(?<=\s))(\(?([A-F])\s*[.)、:：])(?=\s)", t)
    ]
    opt, want = [], "A"
    for i, c, _ in mark:  # 选项要按 A、B、C 依次出现，免得把“点 A. 求……”当成选项
        opt, want = (
            ([i], "B") if c == "A" else (opt + [i], chr(ord(c) + 1)) if c == want and opt else (opt, want)
        )
    opt = (
        opt if len(opt) > 2 or len(opt) == 2 and all(i == 0 or t[i - 1] == "\n" for i in opt) else []
    )  # 至少到 C；只有 A、B 时要都在行首
    at = (
        {m.end() for m in re.finditer(r"\n", t)}
        | {m.end() for m in re.finditer(r"(?<=[.;?!。；？！]) (?=[A-Z(\\$\[∠△⊙①-⑳])", t)}
        | set(opt)
    )
    at -= {e for i, _, e in mark if i in opt}  # “A. ”和它后面的内容是一体的
    cut = lambda at: [t[i:j] for i, j in zip([0, *sorted(at)], [*sorted(at), len(t)]) if j > i]
    at = {i for i in at if 0 < i < len(t) and not math(i)}
    parts = cut(at)
    if len(parts) == 1 and len(t) > 80:
        parts = cut({m.end() for m in re.finditer(r", (?=[A-Za-z\\$∠△⊙])", t) if not math(m.end())})
    out = []
    for p in parts:
        if out and (len(out[-1].strip()) < 12 or len(p.strip()) < 8):
            out[-1] += p
        else:
            out.append(p)
    return [p.replace("\n", " ") for p in out]


def units(row):
    """返回 [(类型, 内容)]；文字单位按原顺序拼起来就是原题。"""
    if str(row["row_id"]).startswith("DeepVision:"):  # 只有这个数据集是英文
        return fit(english(row["text"])) + [("image", p) for p in row["image_paths"][:2]]
    t = re.sub(r"\s+", " ", str(row["text"])).strip()
    parts = [
        p
        for p in re.split(
            r"(?<=[。．；;！？!?])|(?=解析\s*[:：])|(?<![A-Za-z{(（])(?=[A-DＡ-Ｄ]\s*[．.、：:])", t
        )
        if p
    ]
    if len(parts) == 1 and len(t) > 40:
        parts = [p for p in re.split(r"(?<=[，,])", t) if p]
    out = []
    for p in parts:  # 太短的并到前一个，免得遮一个标点
        if out and (len(out[-1].strip()) < 8 or len(p.strip()) < 6):
            out[-1] += p
        else:
            out.append(p)
    return fit(out) + [("image", p) for p in row["image_paths"][:2]]


def masks(row, us):
    """候选遮法：先逐个遮，再补几种两处同遮；不遮掉超过六成的文字，也不把题遮空。"""
    n, total = len(us), sum(len(p) for k, p in us if k == "text") or 1
    size = lambda m: sum(len(us[i][1]) for i in m if us[i][0] == "text") / total
    if n < 2:
        return []
    ok = [(i,) for i in range(n) if size((i,)) <= 0.6]
    rng = stable_rng("mask", row["row_id"])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if n >= 4 and size((i, j)) <= 0.5]
    rng.shuffle(ok)
    rng.shuffle(pairs)
    return sorted((ok + pairs)[:VIEWS] if len(ok) >= VIEWS else ok + pairs[: max(0, min(3, VIEWS - len(ok)))])


def pool(us, most=14):
    """一道题允许的全部遮法（第一个是不遮）：最多遮掉六成文字，至少留一处；太多时先保留单处，再两处、三处。"""
    from itertools import combinations

    n, total = len(us), sum(len(p) for k, p in us if k == "text") or 1
    size = lambda m: sum(len(us[i][1]) for i in m if us[i][0] == "text") / total
    return ([()] + [m for k in range(1, n) for m in combinations(range(n), k) if size(m) <= 0.6])[: most + 1]


def render(row, us, mask):
    """遮挡后的题；mask 为空就是原题。"""
    if not mask:
        return row
    text, hidden, images = "", False, []
    for i, (k, p) in enumerate(us):
        if k == "image":
            images += [] if i in mask else [p]
            hidden |= i in mask
        elif i in mask:
            text += "" if text.endswith(HIDE) else HIDE
        else:
            text += p
    return dict(row, text=text + ("（图被遮住）" if hidden else ""), image_paths=images)
