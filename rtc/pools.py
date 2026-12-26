"""用训练题的 TF-IDF 类中心构造语义编码，选择易混知识点。"""

from __future__ import annotations

import functools

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import data as D


class Index:
    def __init__(self, subject):
        self.subject = subject
        self.train, _ = D.load_train_val(subject)
        self.y = np.array([r["label"] for r in self.train])
        self.n = len(D.labels(subject))
        self.vec = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 3), min_df=2, sublinear_tf=True, dtype=np.float32
        )
        self.X = self.vec.fit_transform([r["text"] for r in self.train])
        cen = np.zeros((self.n, self.X.shape[1]), np.float32)
        for c in range(self.n):
            cen[c] = np.asarray(self.X[self.y == c].mean(0)).ravel()
        self.cen = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9)

    def class_scores(self, text):
        return np.asarray(self.vec.transform([text]) @ self.cen.T).ravel()

    def train_scores(self):
        return np.asarray(self.X @ self.cen.T)


@functools.lru_cache(maxsize=None)
def index(subject):
    return Index(subject)
