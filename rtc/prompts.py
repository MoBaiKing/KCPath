"""KCPath 的学科名称、题干截断与知识点二选一提示词。"""

import re

SUBJECT_CN = dict(Math="初中数学", Biology="高中生物", DeepVision="数学")


def clip(text, n=420):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[: n * 2 // 3] + " …… " + text[-n // 3 :]


def direct_name_text(x, first, second):
    return (
        f"【题目】{clip(x['text'], 600)}\n这道题主要考查下面哪个知识点？\n"
        f"A. {first}\nB. {second}\n只回答 A 或 B。"
    )
