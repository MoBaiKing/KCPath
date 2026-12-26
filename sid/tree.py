"""知识点的语义残差编码与前缀树。
每个知识点用“训练题中心 + 名称”作语义向量，逐层做残差聚类：共 4 层：第一层分大类，第二、三层在减掉上层中心后再分，第四层把同一前缀下的知识点一一区分。
各层码本在不同前缀之间共享，所以同一个编码表示同一种“剩下的差别”。只用 train 和标签名称。"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402

SHAPE = dict(
    Math=(6, 5, 4), Biology=(4, 3, 3), DeepVision=(8, 7, 6)
)  # 前三层每层的编码数；第四层由同一前缀下最多几个知识点决定


def vectors(subject):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    from rtc.pools import index

    ix, names = index(subject), D.labels(subject)
    k = min(64, len(names) - 1)
    unit = lambda Z: (Z - Z.mean(0)) / (np.linalg.norm(Z - Z.mean(0), axis=1, keepdims=True) + 1e-9)
    cen = TruncatedSVD(k, random_state=0).fit_transform(ix.cen)
    nm = TruncatedSVD(k, random_state=0).fit_transform(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True).fit_transform(names)
    )
    return np.c_[unit(cen), 0.7 * unit(nm)]


def kmeans(Z, k, cap, seed):
    """容量受限的 k 均值，避免某一类过大。"""
    rng, best = np.random.default_rng(seed), None
    for _ in range(12):
        M = Z[rng.choice(len(Z), k, replace=False)]
        for _ in range(40):
            d = ((Z[:, None] - M[None]) ** 2).sum(-1)
            s = np.sort(d, 1)
            a, left = -np.ones(len(Z), int), np.full(k, cap)
            for i in np.argsort(s[:, 0] - s[:, 1]):
                a[i] = next(c for c in np.argsort(d[i]) if left[c])
                left[a[i]] -= 1
            N = np.stack([Z[a == c].mean(0) if (a == c).any() else M[c] for c in range(k)])
            if np.allclose(M, N):
                break
            M = N
        cost = ((Z - M[a]) ** 2).sum()
        if best is None or cost < best[0]:
            best = cost, a, M
    return best[1], best[2]


def build(subject, shape=None):
    from scipy.optimize import linear_sum_assignment

    Z = vectors(subject)
    C, shape = len(Z), shape or SHAPE[subject]
    code, R = [], Z
    for l, k in enumerate(shape):
        a, M = kmeans(R, k, int(np.ceil(C / k * (1.4 + 0.2 * l))), l)
        code.append(a)
        R = R - M[a]
    group = collections.defaultdict(list)
    for y, p in enumerate(zip(*code)):
        group[p].append(y)
    k = max(map(len, group.values()))
    _, M = kmeans(R, k, C, len(shape)) if k > 1 else (None, R.mean(0, keepdims=True))
    last = np.zeros(C, int)
    for ys in group.values():  # 最后一层：同一前缀下不重复，尽量用共享码本里最近的编码
        r, c = linear_sum_assignment(((R[ys][:, None] - M[None]) ** 2).sum(-1))
        last[np.array(ys)[r]] = c
    return [tuple(int(v) for v in t) for t in zip(*code, last)]


class Tree:
    def __init__(self, codes):
        self.codes = [tuple(c) for c in codes]
        self.C, self.depth = len(codes), len(codes[0])
        assert len(set(self.codes)) == self.C, "编码重复"
        self.sizes = [max(c[l] for c in codes) + 1 for l in range(self.depth)]
        self.offset = np.r_[0, np.cumsum(self.sizes)].tolist()
        self.n_tokens = self.offset[-1]
        self.prefixes = sorted(
            {c[:k] for c in self.codes for k in range(1, self.depth)}, key=lambda p: (len(p), p)
        )
        self.nodes = [()] + self.prefixes
        at = {p: i for i, p in enumerate(self.nodes)}
        self.path = np.array(
            [[at[c[:l]] for l in range(self.depth)] for c in self.codes]
        )  # [C, 层] 每层所在的父节点
        self.token = np.array(
            [[self.offset[l] + c[l] for l in range(self.depth)] for c in self.codes]
        )  # [C, 层] 每层要生成的编码
        self.node_token = np.array([self.offset[len(p) - 1] + p[-1] for p in self.prefixes])
        self.node_depth = np.array([len(p) for p in self.prefixes])
        self.anc = np.array(
            [[p[: len(q)] == q for q in self.prefixes] for p in self.prefixes]
        )  # 节点之间的祖先关系（含自己）
        self.allow = np.zeros((len(self.nodes), self.n_tokens), bool)
        self.allow[self.path.ravel(), self.token.ravel()] = True
        self.same = np.array(
            [[[a[: l + 1] == b[: l + 1] for l in range(self.depth)] for b in self.codes] for a in self.codes]
        )  # [C, C, 层] 前 l+1 层是否相同

    def rival(self, y, level, score):
        """与 y 前 level-1 层相同、第 level 层不同的知识点里，和这道题最像的一个；没有则为 None。"""
        ok = (self.same[y, :, level - 2] if level > 1 else np.ones(self.C, bool)) & ~self.same[
            y, :, level - 1
        ]
        return int(np.where(ok, score, -np.inf).argmax()) if ok.any() else None


def load(subject):
    f = ROOT / "runs/sid" / subject / "codes4.json"
    fingerprint = D.data_fingerprint(subject)
    names = D.labels(subject)
    saved = D.read_json(f)
    if saved is None:
        saved = dict(
            subject=subject,
            shape=SHAPE[subject],
            codes=build(subject),
            names=names,
            data_sha256=fingerprint,
            at=D.now(),
        )
        D.write_json(f, saved)
    if (
        saved["data_sha256"] != fingerprint
        or saved["names"] != names
        or tuple(saved["shape"]) != SHAPE[subject]
    ):
        raise ValueError("数据或编码配置已更改，请使用新的运行目录")
    return Tree(saved["codes"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", choices=D.SUBJECTS)
    subject = parser.parse_args().subject
    t = load(subject)
    print(subject, "知识点", t.C, "每层编码数", t.sizes, "前缀节点", len(t.prefixes))
