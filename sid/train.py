#!/usr/bin/env python3
"""两个 8B 模型一起训练（同一主干、两套 LoRA）。总轮数最多 10，验证集 ACC 连续 4 轮不涨就停。
--stage sft：监督。生成模型学会沿前缀树生成编码（一半题用原题，一半用 35B 核验过的“只遮无效信息”的版本）；遮挡模型先学 35B 认可的遮法。
--stage rl ：GRPO，两个模型同时强化。
  遮挡模型：对每道题采一组遮法。遮掉的是无效信息、生成模型因此答得更准或不变差，加分；35B 核验发现遮掉了有效信息、或生成模型变差，扣分。
  生成模型：在原题和可用遮法中最难的版本上采一组编码。每一层都有奖励，由粗到细递增（0.1/0.2/0.3/0.4）；同一前缀下互相比较，算到这一层及更深层的奖励和。
  误遮了有效信息的版本不拿来训练生成模型，保证有效信息完整传给它。
多卡同步经 CPU 用 gloo；收到 SIGTERM 在步边界存盘退出（75），可换不同卡数续跑。只用 train 训练、val 选模型，不读 test。"""

import argparse
import gc
import json
import math
import os
import queue
import random
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from sid import tree as S  # noqa: E402
from sid import views as V
from sid.model import IMAGES  # noqa: E402

STOP, WEIGHT = [], (0.1, 0.2, 0.3, 0.4)  # 逐层奖励，由粗到细递增
DECAY = 0.995  # 强化阶段用权重的滑动平均（约 200 步）做验证和最终模型，减少单步噪声
DROP, GOOD, BAD, SHARE = (
    0.5,
    0.3,
    0.5,
    0.6,
)  # 35B 支持下降超过 DROP 算误遮；把能安全遮的都遮掉时的加分；误遮的扣分；最多遮掉六成文字


# ------------------------------------------------------------------ 数据
def split(sizes, budget, extra, over=500):
    """按长度排序后切成小批，让“补齐后的总 token 数 + 每批约 500 token 的固定开销”最小（动态规划）；每批补齐后不超过 budget（单题超过时自成一批）。返回下标列表，短的在前。"""
    o = sorted(range(len(sizes)), key=lambda i: sizes[i])
    z = [sizes[i] + extra for i in o]
    n = len(z)
    f, cut = [0.0] + [math.inf] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            c = (j - i) * z[j - 1]
            if c > budget and j - i > 1:
                break
            if f[i] + c + over < f[j]:
                f[j], cut[j] = f[i] + c + over, i
    out, j = [], n
    while j:
        out.append(o[cut[j] : j])
        j = cut[j]
    return out[::-1]


def weigh(r):
    """这道题大约多少 token（按实测拟合，相关 0.96），只用来给各卡均分活儿。"""
    from PIL import Image

    px = 0
    for p in r["image_paths"][:4]:
        with Image.open(p) as im:
            px += im.size[0] * im.size[1]
    return 46 + 0.83 * min(len(r["text"]), 2000) + 1.05 * min(px, 786432) / 1024


def deal(cost, world):
    """把一步里的题分给各卡，让各卡的计算量尽量一样；返回每张卡的下标。各卡算出的分法相同。"""
    load, out = [0.0] * world, [[] for _ in range(world)]
    for i in sorted(range(len(cost)), key=lambda i: (-cost[i], i)):
        k = min(range(world), key=lambda k: (load[k], k))
        load[k] += cost[i]
        out[k].append(i)
    return [sorted(x) for x in out]


class Ahead:
    """后台线程按顺序提前准备数据。"""

    def __init__(self, make, items, depth=6):
        self.q, self.end = queue.Queue(depth), False

        def run():
            for x in items:
                if self.end:
                    return
                try:
                    v = make(x)
                except Exception as e:
                    v = e
                self.q.put(v)
            self.q.put(None)

        threading.Thread(target=run, daemon=True).start()

    def __iter__(self):
        while (v := self.q.get()) is not None:
            if isinstance(v, Exception):
                raise v
            yield v

    def close(self):
        self.end = True
        while not self.q.empty():
            self.q.get_nowait()


def sync(tensors, op=dist.ReduceOp.SUM):
    if dist.is_initialized():
        flat = torch.cat([t.detach().reshape(-1).float() for t in tensors]).cpu()
        dist.all_reduce(flat, op=op)
        k = 0
        with torch.no_grad():
            for t in tensors:
                t.copy_(flat[k : k + t.numel()].view_as(t))
                k += t.numel()


def choose(prob, us, cut):
    """推理时的遮法：遮掉把握超过 cut 的部分；从最有把握的开始，最多遮六成文字，至少留一处。"""
    total, used, m = sum(len(p) for k, p in us if k == "text") or 1, 0.0, []
    for i in sorted(range(len(us)), key=lambda i: -prob[i]):
        z = len(us[i][1]) / total if us[i][0] == "text" else 0.0
        if prob[i] > cut and used + z <= SHARE and len(m) + 1 < len(us):
            m.append(i)
            used += z
    return tuple(sorted(m))


# ------------------------------------------------------------------ 奖励与 GRPO
def generator_coef(lp, y, G):
    """生成模型的逐层 GRPO。lp [层, 编码数]：正确路径每个节点上各编码的对数概率（CPU，不带梯度）；y [层]：正确编码。
    沿前缀树从粗到细采 G 条编码；每条在第 l 层的回报 = 第 l 层及更深各层的奖励和（前面一错，后面都得不到奖励）；
    只在“前面都对”的编码之间比较第 l 层的选择，组内标准化；损失按该层奖励大小加权，所以越细的层越重。
    损失对 lp 是线性的，返回系数 [层, 编码数]（损失 = 系数 × lp 求和）、平均奖励、有信号的层数。"""
    L = len(lp)
    w = torch.tensor(WEIGHT)
    pick = torch.stack([torch.multinomial(lp[l].exp(), G, replacement=True) for l in range(L)], 1)
    ok = (pick == y).long().cumprod(1)
    before = torch.cat([ok.new_ones(G, 1), ok[:, :-1]], 1) > 0
    gain = ok * w
    togo = gain.flip(-1).cumsum(-1).flip(-1)
    coef, live = torch.zeros_like(lp), 0
    for l in range(L):
        k = before[:, l]
        r = togo[k, l]
        if len(r) < 2 or float(r.std(unbiased=False)) < 1e-4:
            continue
        adv = (r - r.mean()) / r.std(unbiased=False).clamp_min(0.05)
        coef[l].index_add_(0, pick[k, l], -adv / G * float(w[l] / w.mean()))
        live += 1
    return coef, float(gain.sum(-1).mean()), live


def anchor(ref, y):
    """KL(监督阶段 ‖ 现在) 在正确路径各节点上的梯度系数 [层, 编码数]，每个节点按监督模型走到它的概率加权。ref [层, 编码数]。"""
    g = ref[torch.arange(len(ref)), y]
    reach = torch.cat([g.new_zeros(1), g[:-1]]).cumsum(0).exp()
    return -reach[:, None] * ref.exp()


def value(gold):
    """生成模型在这个版本上的期望奖励：各层奖励 × 该层及以前都答对的概率。gold [层]：正确路径上每层的条件对数概率。"""
    return float((torch.tensor(WEIGHT) * gold.cumsum(-1).exp()).sum())


def mask_reward(gain, drop, part):
    """遮挡模型的奖励。gain：生成模型期望奖励的变化；drop：35B 支持的变化（None：35B 连原题都不支持，不作裁判）；part：遮掉的处数占这道题最多能安全遮掉处数的比例。
    不遮为 0；误遮有效信息 −BAD，生成模型变差再扣；遮对时加上生成模型的变化，再按遮得多干净最多 +GOOD，生成模型明显变差时这份加分随之减到 0。"""
    if part == 0:
        return 0.0
    if drop is not None and drop < -DROP:
        return -BAD + min(gain, 0.0)
    return gain + (GOOD * min(part, 1.0) * min(1.0, max(0.0, 1 + 10 * gain)) if drop is not None else 0.0)


def mask_logp(z, pool):
    """遮挡模型在允许的遮法上的对数概率：各部分独立决定，再在允许的遮法里归一。z [m]，pool [K, m] 的 0/1。"""
    s = (pool * F.logsigmoid(z) + (1 - pool) * F.logsigmoid(-z)).sum(-1)
    return s.log_softmax(-1)


class Run:
    def __init__(self, a, model, device):
        self.a, self.m, self.dev = a, model, device
        self.world, self.rank = (dist.get_world_size(), dist.get_rank()) if dist.is_initialized() else (1, 0)
        self.out = Path(a.out) if a.out else ROOT / "runs/sid" / a.subject / f"seed{a.seed}"
        self.dir = self.out / a.stage
        self.dir.mkdir(parents=True, exist_ok=True)
        self.train, self.val = D.load_train_val(a.subject)
        self.train = self.train[: a.limit] if a.limit else self.train
        self.val = self.val[: a.limit] if a.limit else self.val
        self.names = D.labels(a.subject)
        self.check = {
            r["row_id"]: r
            for r in map(
                json.loads,
                (ROOT / "runs/sid" / a.subject / "check.jsonl").read_text(encoding="utf-8").splitlines(),
            )
        }
        if any(r["row_id"] not in self.check for r in self.train):
            raise ValueError("遮法核验缺少训练题，请重新运行 sid/check.py")
        self.params, sets = [], []
        for name in ("gen", "mask"):
            lora, extra = model.groups(name)
            self.params += lora + extra
            sets += [
                dict(params=lora, lr=a.lr, base=a.lr),
                dict(params=extra, lr=a.code_lr, base=a.code_lr, weight_decay=0.0),
            ]
        self.opt = torch.optim.AdamW(sets, weight_decay=0.01)
        self.state = dict(epoch=0, seen=0, step=0, best=None, bad=0, log=[])
        self.oom, self.wire, self.ref, self.crew, self.room = (
            0,
            None,
            None,
            ThreadPoolExecutor(4),
            int(a.budget * 0.7),
        )
        self.ema = [p.detach().clone() for p in self.params] if a.stage == "rl" else None
        self.fact = [self.facts(r) for r in self.train]
        with ThreadPoolExecutor(16) as ex:
            self.size = list(ex.map(weigh, self.train))

    def say(self, *x):
        if self.rank == 0:
            print(D.now(), *x, flush=True)

    def note(self, rec):
        if self.rank == 0:
            with (self.dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def auto(self):
        return torch.autocast(self.dev.split(":")[0], dtype=torch.bfloat16)

    def save(self, folder, full=True):
        if self.rank == 0:
            import shutil

            tmp, old = folder.with_name(folder.name + ".tmp"), folder.with_name(folder.name + ".old")
            shutil.rmtree(tmp, ignore_errors=True)
            self.m.save(tmp)
            torch.save(self.opt.state_dict(), tmp / "optimizer.pt") if full else None
            torch.save([x.cpu() for x in self.ema], tmp / "ema.pt") if full and self.ema else None
            D.write_json(tmp / "state.json", self.state)
            if folder.exists():
                shutil.rmtree(old, ignore_errors=True)
                folder.rename(old)
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
        if dist.is_initialized():
            dist.barrier()

    def stopping(self):
        t = torch.tensor([float(bool(STOP))])
        sync([t], dist.ReduceOp.MAX)
        return bool(t.item())

    def total(self, v):
        t = torch.tensor([float(v)])
        sync([t])
        return float(t)

    # ---- 一道题的各种样子
    def facts(self, r):
        """题目的各部分、允许的遮法、35B 对每种遮法的支持变化（35B 连原题都不支持时为 None）。"""
        us = V.units(r)
        c = self.check.get(r["row_id"])
        if not c or c["units"] != len(us):
            return us, [()], [None]
        ms = [tuple(m) for m, _ in c["pool"]]
        lo = [v for _, v in c["pool"]]
        return us, ms, [v - lo[0] if lo[0] > 0 else None for v in lo]

    def clean(self, us, ms, dl):
        """35B 认可的“只遮无效信息”的遮法：支持几乎不下降的里面，遮得最多、支持最好的。没有就不遮。"""
        ok = [
            (len(m) / len(us) + 0.25 * min(2.0, d), k)
            for k, (m, d) in enumerate(zip(ms, dl))
            if m and d is not None and d >= -DROP / 2
        ]
        return ms[max(ok)[1]] if ok else ()

    # ---- 前向
    @torch.no_grad()
    def scan(self, enc, name="gen", y=None):
        """不带梯度，enc 为已编码的题。gen：每题 [C, 层]，全部知识点的条件对数概率；steps：每题 [层, 编码数]，只看正确路径 y；mask：每题每一部分遮掉的对数几率。"""
        self.m.eval()
        out = [None] * len(enc)
        extra = dict(gen=len(self.m.node_token), steps=self.m.tree.depth - 1, mask=V.MOST + 4)[name]
        for ix in split([len(e["ids"]) for e in enc], self.a.scan_budget, extra):
            b = self.m.collate([enc[i] for i in ix])
            with self.auto():
                v = (
                    (
                        self.m.leaf(b)
                        if name == "gen"
                        else self.m.steps(b, torch.tensor([y[i] for i in ix], device=self.dev))
                        if name == "steps"
                        else self.m.hide(b, V.MOST + 4)
                    )
                    .float()
                    .cpu()
                )
            for i, x in zip(ix, v):
                out[i] = x
        return out

    @torch.no_grad()
    def family(self, groups):
        """不带梯度，groups：[(各版本的编码, 正确知识点)]，同组各版本图片相同。返回每组各版本的 [层, 编码数]；共同的开头只算一次。"""
        lines = [self.m.line(es, y) for es, y in groups]
        out = [None] * len(lines)
        for ix in split([len(x["ids"]) for x in lines], self.a.scan_budget, 0):
            with self.auto():
                v = self.m.kin(self.m.stack([lines[i] for i in ix])).float().cpu()
            for i, x in zip(ix, v.split([len(lines[i]["at"]) for i in ix])):
                out[i] = x
        return out

    def peek(self, A):
        """遮挡模型看每道题：返回 [每一部分遮掉的对数几率]，并尽量留着计算图，等奖惩出来直接反传，不用再前向一遍。总量超过 room 的不留。"""
        while True:
            hold, Z, left = [], [None] * len(A), self.room
            try:
                for ix in split([len(q["ask"]["ids"]) for q in A], self.a.budget, V.MOST + 2) if A else []:
                    n = len(ix) * (max(len(A[i]["ask"]["ids"]) for i in ix) + V.MOST + 2)
                    keep = n <= left
                    left -= n * keep
                    with torch.set_grad_enabled(keep), self.auto():
                        z = (
                            self.m.hide(
                                self.m.collate([A[i]["ask"] for i in ix]), max(len(A[i]["us"]) for i in ix)
                            )
                            .float()
                            .cpu()
                        )
                    for j, i in enumerate(ix):
                        Z[i] = z[j].detach()
                    if keep:
                        hold.append((ix, z))
                return Z, hold
            except torch.OutOfMemoryError:
                if not self.room:
                    raise
            hold = z = None
            self.less()

    def less(self):
        """显存不够：以后少留或不留计算图。"""
        self.oom += 1
        self.room = int(self.room * 0.6) if self.room > 600 else 0
        gc.collect()
        torch.cuda.empty_cache()
        print(D.now(), f"第 {self.rank} 号进程显存不够，留图上限改为 {self.room}", flush=True)

    def mine(self, rows, name="gen"):
        """本卡负责的那几题：后台编码、前向；返回 {下标: 结果}。"""
        with ThreadPoolExecutor(8) as ex:  # 长度相近的放在一起，少补齐
            size = list(ex.map(weigh, rows))
        ids, got = sorted(range(len(rows)), key=lambda i: (size[i], i))[self.rank :: self.world], {}
        for ix, enc in Ahead(
            lambda ix: (ix, [self.m.one(rows[i]) for i in ix]),
            [ids[s : s + 96] for s in range(0, len(ids), 96)],
        ):
            got.update(
                zip(ix, self.scan(enc, name, [rows[i]["label"] for i in ix] if name == "steps" else None))
            )
        return got

    def everywhere(self, rows, name="gen"):
        """各卡分题算，再合并。gen：[n, C, 层]；steps：[n, 层, 编码数]。"""
        t = self.m.tree
        full = torch.zeros((len(rows), t.C, t.depth) if name == "gen" else (len(rows), t.depth, t.n_tokens))
        for i, v in self.mine(rows, name).items():
            full[i] = v.clamp_min(-60.0)
        sync([full])
        return full

    def merge(self):
        """各卡梯度求和：拼成一条，用 bf16 分 8 块同时传，经 CPU 走 gloo。"""
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if dist.is_initialized():
            g = [p.grad for p in self.params]
            n = [x.numel() for x in g]
            if self.wire is None:
                self.wire = torch.empty(sum(n), dtype=torch.bfloat16, pin_memory=self.dev.startswith("cuda"))
            self.wire.copy_(torch.cat([x.reshape(-1) for x in g]).bfloat16())
            for h in [dist.all_reduce(c, async_op=True) for c in self.wire.chunk(8)]:
                h.wait()
            for x, v in zip(g, self.wire.to(self.dev).float().split(n)):
                x.copy_(v.view_as(x))

    def align(self):
        """各卡的参数应当完全一样；万一有出入，以 0 号卡为准并记下来。"""
        if dist.is_initialized():
            v = torch.stack([p.detach().double().abs().sum() for p in self.params]).sum().cpu().reshape(1)
            lo, hi = v.clone(), v.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            if float(lo) != float(hi):
                self.say("各卡参数有出入，以 0 号卡为准", float(lo), float(hi))
                for p in self.params:
                    x = p.data.cpu()
                    dist.broadcast(x, 0)
                    p.data.copy_(x)

    def step(self, total, epochs):
        self.merge()
        n = []
        for name in ("gen", "mask"):  # 两个模型各自裁剪梯度，互不牵连
            n.append(float(torch.nn.utils.clip_grad_norm_(sum(self.m.groups(name), []), 1.0)))
        self.state["step"] += 1
        k = self.state["step"]
        f = min(1.0, k / max(1, total * epochs))
        m = min(1.0, k / self.a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))
        for g in self.opt.param_groups:
            g["lr"] = g["base"] * m
        if not all(map(math.isfinite, n)):
            raise ValueError("梯度非有限值")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.ema:
            torch._foreach_lerp_(self.ema, [p.detach() for p in self.params], 1 - DECAY)
        return n

    def swap(self):
        """当前权重与滑动平均互换；验证前后各调一次。"""
        for p, e in zip(self.params, self.ema or []):
            t = p.detach().clone()
            p.data.copy_(e)
            e.copy_(t)

    def compute(self, jobs, clear, full=None):
        """分小批前向＋反传。jobs：[(已编码的题, 额外 token 数, 损失(下标, 批))]。显存不够时清掉这一步已有的梯度，小批调小两成，整步重算；full：重算时要做的全部内容（jobs 之外还有已经反传过的）。"""
        while True:
            clear()
            v = None
            try:
                for enc, extra, loss in jobs:
                    for ix in reversed(split([len(e["ids"]) for e in enc], self.a.budget, extra)):
                        b = self.m.collate([enc[i] for i in ix])
                        with self.auto():
                            v = loss(ix, b)
                        v.backward()
                return
            except torch.OutOfMemoryError:
                if self.a.budget < 400:
                    raise
            v = b = None
            jobs = full or jobs
            self.oom += 1
            self.a.budget = int(self.a.budget * 0.8)
            self.room = min(self.room, int(self.a.budget * 0.7))
            self.opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            print(D.now(), f"第 {self.rank} 号进程显存不够，小批改为 {self.a.budget}", flush=True)

    # ---- 监督
    def sft_epoch(self, e):
        a = self.a
        rows = self.train + [
            dict(concept=n, label=y, image_paths=[], text="") for y, n in enumerate(self.names)
        ]
        order = list(range(len(rows)))
        random.Random(f"{a.seed}-{e}").shuffle(order)
        total = math.ceil(len(order) / a.batch)
        hist = []
        size = [2.2 * v for v in self.size] + [60.0] * len(self.names)
        judged = [f[2][0] is not None and len(f[0]) > 1 for f in self.fact] + [False] * len(self.names)

        def prep(s):
            out, b = [], order[s : s + a.batch]
            for i in (b[k] for k in deal([size[i] for i in b], self.world)[self.rank]):
                r = rows[i]
                if "concept" in r:
                    out.append((r["label"], self.m.one(r), None, None))
                    continue
                us, ms, dl = self.fact[i]
                m = self.clean(us, ms, dl)
                hid = m and random.Random(f"{a.seed}-{e}-{r['row_id']}").random() < 0.5
                out.append(
                    (
                        r["label"],
                        self.m.one(V.render(r, us, m) if hid else r),
                        self.m.one(dict(r, units=us)) if judged[i] else None,
                        [float(i in m) for i in range(len(us))],
                    )
                )
            return s, out

        feed = Ahead(prep, range(self.state["seen"], len(order), a.batch))
        t0 = time.time()
        for s, items in feed:
            if self.stopping():
                feed.close()
                raise InterruptedError
            self.m.train()
            b0 = order[s : s + a.batch]
            n = len(b0)
            M = [x for x in items if x[2] is not None]
            nm = max(1, sum(judged[i] for i in b0))
            acc = []
            Y = torch.tensor([x[0] for x in items], dtype=torch.long)

            def gen(ix, b):
                lp = self.m.gold(b, Y[ix].to(self.dev)).sum(-1)
                d = lp.detach()
                acc.append(
                    torch.stack([-d.sum(), d.exp().sum(), d.new_zeros(()), d.new_zeros(()), d.new_zeros(())])
                )
                return -lp.sum() / n

            def mask(ix, b):
                m = max(len(M[i][3]) for i in ix)
                T, A = torch.zeros((len(ix), m)), torch.zeros((len(ix), m))
                for j, i in enumerate(ix):
                    T[j, : len(M[i][3])] = torch.tensor(M[i][3])
                    A[j, : len(M[i][3])] = 1.0
                z = self.m.hide(b, m)
                T, A = T.to(z.device), A.to(z.device)
                v = (
                    F.binary_cross_entropy_with_logits(z, T, reduction="none") * A / A.sum(1, keepdim=True)
                ).sum()
                d = z.detach()
                acc.append(
                    torch.stack(
                        [
                            d.new_zeros(()),
                            d.new_zeros(()),
                            v.detach(),
                            (((d > 0) == (T > 0)) * A).sum(),
                            A.sum(),
                        ]
                    )
                )
                return v / nm

            self.compute(
                [([x[1] for x in items], self.m.tree.depth - 1, gen), ([x[2] for x in M], V.MOST + 2, mask)],
                acc.clear,
            )
            g = self.step(total, a.sft_epochs)
            self.state["seen"] = s + a.batch
            v = torch.stack(acc).sum(0).float().cpu() if acc else torch.zeros(5)
            v = torch.cat([v, torch.tensor([float(len(items))])])
            sync([v])
            hist.append(v.tolist() + [nm])
            if self.state["step"] % 20 == 0:
                h = np.array(hist[-20:]).sum(0)
                rec = dict(
                    step=self.state["step"],
                    epoch=e + 1,
                    seen=min(s + a.batch, len(order)),
                    ce=round(float(h[0] / h[5]), 3),
                    p=round(float(h[1] / h[5]), 3),
                    mask_bce=round(float(h[2] / h[6]), 3),
                    mask_hit=round(float(h[3] / max(1, h[4])), 3),
                    grad=[round(x, 2) for x in g],
                    seconds=round(time.time() - t0),
                    oom=self.oom,
                )
                self.note(rec)
                self.say("监督", rec)
            if self.state["step"] % 100 == 0:
                self.save(self.dir / "last")

    # ---- 两个模型一起 GRPO
    def rl_epoch(self, e):
        a, token = self.a, self.m.token.cpu()
        L = torch.arange(token.shape[1])
        order = list(range(len(self.train)))
        random.Random(f"rl-{a.seed}-{e}").shuffle(order)
        total = math.ceil(len(order) / a.batch)
        hist = []
        unsure = lambda p: 4 * p * (1 - p) > a.least

        before = (
            [float(self.ref[i][L, token[r["label"]]].sum().exp()) for i, r in enumerate(self.train)]
            if self.ref is not None
            else [0.5] * len(self.train)
        )  # 监督阶段对每道题正确答案的把握

        def cost(i):
            """这道题这一步大约要算多少：看几个版本（不带梯度）、练几个版本（带梯度，约 2.7 倍）。"""
            m = len(self.fact[i][1])
            seen = (m - 1) * (1 - (1 - 1 / m) ** a.masks) + (m > 1)
            return self.size[i] * (
                1 + seen + (2.7 * (1 + (m > 1)) if unsure(before[i]) else 0.4) + (3.7 if m > 1 else 0)
            )

        def prep(s):
            out, b = [], order[s : s + a.batch]
            for i in (b[k] for k in deal([cost(i) for i in b], self.world)[self.rank]):
                r = self.train[i]
                us, ms, dl = self.fact[i]
                safe = [k for k in range(1, len(ms)) if dl[k] is not None and dl[k] >= -DROP]
                out.append(
                    dict(
                        i=i,
                        y=r["label"],
                        row=r,
                        us=us,
                        ms=ms,
                        dl=dl,
                        safe=safe,
                        most=max((len(ms[k]) for k in safe), default=1),
                        more=random.Random(f"{a.seed}-{e}-{r['row_id']}").choice(safe) if safe else 0,
                        full=self.m.one(r),
                        ask=self.m.one(dict(r, units=us)) if len(ms) > 1 else None,
                    )
                )
            return s, out

        feed = Ahead(prep, range(self.state["seen"], len(order), a.batch), 4)
        t0 = time.time()
        for s, Q in feed:
            if self.stopping():
                feed.close()
                raise InterruptedError
            b0 = order[s : s + a.batch]
            ng, nm = (
                len(b0),
                max(1, sum(len(self.fact[i][1]) > 1 for i in b0)),
            )  # 按整批题数平均，不按“还拿不准的题数”，免得少数难题独占更新
            self.m.eval()
            st = dict.fromkeys(
                (
                    "n",
                    "asked",
                    "reward",
                    "good",
                    "bad",
                    "kept",
                    "share",
                    "gen",
                    "p",
                    "drift",
                    "views",
                    "live",
                    "gain",
                    "mlive",
                ),
                0.0,
            )
            st["n"] = len(Q)
            # 1 遮挡模型对每道题采一组遮法；另外随机补一个 35B 认可的遮法，只给生成模型练
            A = [q for q in Q if q["ask"] is not None]
            Z, hold = self.peek(A)
            for q, z in zip(A, Z):
                q["pool"] = torch.tensor([[float(u in m) for u in range(len(q["us"]))] for m in q["ms"]])
                q["pick"] = torch.multinomial(
                    mask_logp(z[: len(q["us"])], q["pool"]).exp(), a.masks, replacement=True
                )
                q["seen"] = sorted(set(q["pick"].tolist()) - {0})
                q["look"] = sorted({*q["seen"], q["more"]} - {0})
            # 2 生成模型看原题和这些遮挡版本
            more = [(q, k, V.render(q["row"], q["us"], q["ms"][k])) for q in A for k in q["look"]]
            kin = {
                (q["i"], tuple(q["row"]["image_paths"][:IMAGES])): [(q, 0, q["full"])] for q in Q
            }  # 图片相同的版本放一组，原题打头
            for (q, k, r), x in zip(more, self.crew.map(lambda t: self.m.one(t[2]), more)):
                kin.setdefault((q["i"], tuple(r["image_paths"][:IMAGES])), []).append((q, k, x))
            groups = [sorted(g, key=lambda t: (len(t[0]["ms"][t[1]]), t[1])) for g in kin.values()]
            work = [([x for _, _, x in g], g[0][0]["y"]) for g in groups]
            try:
                seen = self.family(work)
            except torch.OutOfMemoryError:
                seen = None
            if seen is None:  # 留着的计算图太占地方：放掉再看，遮挡模型改为后面重算
                hold = z = None
                self.less()
                seen = self.family(work)
            for g, o in zip(groups, seen):
                for (q, k, enc), lp in zip(g, o):
                    g_ = lp[L, token[q["y"]]]
                    q.setdefault("v", {})[k] = value(g_)
                    q.setdefault("p", {})[k] = float(g_.sum().exp())
                    q.setdefault("enc", {})[k] = enc
            # 3 遮挡模型的奖惩
            train_mask, train_gen = [], []
            for q in A:
                R = {
                    k: mask_reward(q["v"][k] - q["v"][0], q["dl"][k], len(q["ms"][k]) / q["most"])
                    for k in [0] + q["seen"]
                }
                r = torch.tensor([R[k] for k in q["pick"].tolist()])
                st["asked"] += 1
                st["reward"] += float(r.mean())
                for k in q["pick"].tolist():
                    bad = q["dl"][k] is not None and q["dl"][k] < -DROP
                    st["kept"] += (k == 0) / a.masks
                    st["bad"] += (k != 0 and bad) / a.masks
                    st["good"] += (k != 0 and not bad) / a.masks
                    st["share"] += len(q["ms"][k]) / len(q["us"]) / a.masks
                if float(r.std(unbiased=False)) > 1e-4:
                    q["adv"] = r - r.mean()
                    train_mask.append(q)
            # 4 生成模型练哪些版本：原题（现在或监督阶段还没有完全把握的），和 35B 认可的遮挡版本里它最拿不准的一个
            for q in Q:
                st["gen"] += q["v"][0]
                st["p"] += q["p"][0]
                st["drift"] += q["p"][0] - before[q["i"]]
                if unsure(q["p"][0]) or unsure(before[q["i"]]):
                    train_gen.append((q, 0))
                ok = [k for k in q.get("look", []) if k in q["safe"]]
                k = min(ok, key=lambda k: q["p"][k]) if ok else 0
                if k:
                    st["gain"] += q["v"][k] - q["v"][0]
                    train_gen += [(q, k)] if unsure(q["p"][k]) else []
            zero = lambda: st.update(views=0.0, live=0.0)
            st["mlive"] = float(len(train_mask))

            def gen(ix, b):
                y = torch.tensor([train_gen[i][0]["y"] for i in ix], device=self.dev)
                new = self.m.steps(b, y)
                no = ~self.m.allow[self.m.path[y]]
                old = new.detach().float().cpu()
                K = torch.zeros_like(old)  # 采样和优势都在 CPU 上算，损失对 new 是线性的
                for j, i in enumerate(ix):
                    q, k = train_gen[i]
                    c, _, live = generator_coef(old[j], token[q["y"]], a.group)
                    st["views"] += 1
                    st["live"] += live > 0
                    K[j] += c
                    if a.beta:  # 不偏离监督阶段对原题的判断太远；遮掉无效信息后，答案也应当和原题一致
                        K[j] += a.beta * anchor(self.ref[q["i"]], token[q["y"]])
                return (K.to(new.device) * new.masked_fill(no, 0.0)).sum() / ng

            def blame(q, z):
                """遮挡模型在一道题上的损失；z：各部分遮掉的对数几率，带梯度。"""
                lp = mask_logp(z[: len(q["us"])], q["pool"])
                return a.entropy * (lp.exp() * lp).sum() - (q["adv"] * lp[q["pick"]]).mean()

            def again(T):
                """没留计算图的那些题：重新前向再反传。"""

                def loss(ix, b):
                    z = self.m.hide(b, max(len(T[i]["us"]) for i in ix)).float().cpu()
                    return sum(blame(T[i], z[j]) for j, i in enumerate(ix)) / nm

                return [q["ask"] for q in T], V.MOST + 2, loss

            kept = set()
            for ix, z in hold or []:  # 5 先反传留着计算图的遮挡模型，腾出显存再练生成模型
                kept |= set(ix)
                v = [blame(A[i], z[j]) for j, i in enumerate(ix) if "adv" in A[i]]
                if v:
                    (sum(v) / nm).backward()
            hold = z = v = None
            G = ([q["enc"][k] for q, k in train_gen], self.m.tree.depth - 1, gen)
            self.compute(
                [G, again([q for i, q in enumerate(A) if "adv" in q and i not in kept])],
                zero,
                [G, again(train_mask)],
            )
            g = self.step(total, a.epochs - a.sft_epochs)
            self.state["seen"] = s + a.batch
            keys = list(st)
            v = torch.tensor([float(st[k]) for k in keys])
            sync([v])
            hist.append(v.tolist())
            if self.state["step"] % 10 == 0:
                h = dict(zip(keys, np.array(hist[-10:]).sum(0).tolist()))
                q = max(1.0, h["asked"])
                w = max(1.0, h["views"])
                rec = dict(
                    step=self.state["step"],
                    epoch=e + 1,
                    seen=min(s + a.batch, len(order)),
                    gen_reward=round(h["gen"] / h["n"], 3),
                    p=round(h["p"] / h["n"], 3),
                    drift=round(h["drift"] / h["n"], 3),
                    gen_views=round(h["views"] / h["n"], 2),
                    gen_live=round(h["live"] / w, 2),
                    mask_reward=round(h["reward"] / q, 4),
                    mask_good=round(h["good"] / q, 3),
                    mask_bad=round(h["bad"] / q, 3),
                    mask_kept=round(h["kept"] / q, 3),
                    mask_share=round(h["share"] / q, 3),
                    mask_live=round(h["mlive"] / q, 2),
                    gain=round(h["gain"] / h["n"], 4),
                    grad=[round(x, 2) for x in g],
                    seconds=round(time.time() - t0),
                    oom=self.oom,
                )
                self.note(rec)
                self.say("强化", rec) if self.state["step"] % 20 == 0 else None
            if self.state["step"] % 60 == 0:
                self.save(self.dir / "last")

    # ---- 验证与主流程
    def judge_epoch(self, e):
        """验证：原题一遍、遮挡模型处理后的题一遍，两者平均作为这一轮的成绩。强化阶段验证的是滑动平均后的权重，存成 best 的也是它。"""
        self.align()
        self.swap()
        rows = self.val
        U = [V.units(r) for r in rows]
        P = torch.zeros((len(rows), V.MOST + 4))
        for i, z in self.mine([dict(r, units=u) for r, u in zip(rows, U)], "mask").items():
            P[i] = z.sigmoid()
        sync([P])
        C = [choose(P[i].tolist(), U[i], 0.5) for i in range(len(rows))]
        full = self.everywhere(rows)
        clean = full.clone()
        k = [i for i, c in enumerate(C) if c]
        if k:
            clean[k] = self.everywhere([V.render(rows[i], U[i], C[i]) for i in k])
        y = [r["label"] for r in rows]
        score = lambda lp: D.metric(y, lp.argmax(-1).tolist())
        m, mf, mc = score(full.sum(-1) + clean.sum(-1)), score(full.sum(-1)), score(clean.sum(-1))
        pred = (full.sum(-1) + clean.sum(-1)).argmax(-1).tolist()
        codes = self.m.tree.codes
        rec = dict(
            epoch=e + 1,
            stage=self.a.stage,
            accuracy=round(m["accuracy"], 4),
            weighted_f1=round(m["weighted_f1"], 4),
            full=round(mf["accuracy"], 4),
            masked=round(mc["accuracy"], 4),
            changed=len(k),
            levels=[
                round(float(np.mean([codes[p][: l + 1] == codes[t][: l + 1] for p, t in zip(pred, y)])), 4)
                for l in range(self.m.tree.depth)
            ],
            at=D.now(),
        )
        self.state["log"].append(rec)
        best = self.state["best"]
        better = best is None or (rec["accuracy"], rec["weighted_f1"]) > (
            best["accuracy"],
            best["weighted_f1"],
        )
        self.state["bad"] = 0 if better else self.state["bad"] + 1
        self.say("验证", rec, "新最佳" if better else f"连续 {self.state['bad']} 轮没有提高")
        if better:
            self.state["best"] = rec
            self.save(self.dir / "best", full=False)
        self.swap()

    def go(self):
        a = self.a
        last = self.dir / "last"
        st = D.read_json(last / "state.json")
        if st:
            self.state = st
            self.opt.load_state_dict(
                torch.load(last / "optimizer.pt", map_location="cpu", weights_only=False)
            )
            self.ema and torch._foreach_copy_(
                self.ema,
                [x.to(self.dev) for x in torch.load(last / "ema.pt", map_location="cpu", weights_only=False)],
            )
            self.say("续跑", {k: st[k] for k in ("epoch", "seen", "step", "best", "bad")})
        try:
            if a.stage == "rl":
                f = self.dir / "reference.pt"
                if a.beta and not f.exists():
                    if self.state["step"]:
                        raise RuntimeError("缺少参考分布")
                    self.say("计算监督模型在训练题上的参考分布")
                    ref = self.everywhere(self.train, "steps")
                    torch.save(ref.half(), f) if self.rank == 0 else None
                    dist.barrier() if dist.is_initialized() else None
                self.ref = torch.load(f, map_location="cpu", weights_only=False).float() if a.beta else None
                if not self.state["log"]:
                    self.judge_epoch(a.sft_epochs - 1)
                    self.state["bad"] = 0
                    self.save(last)  # 起点＝监督阶段的最佳模型
            stop = a.sft_epochs if a.stage == "sft" else a.epochs
            self.state["epoch"] = max(self.state["epoch"], 0 if a.stage == "sft" else a.sft_epochs)
            while self.state["epoch"] < stop and self.state["bad"] < a.patience:
                e = self.state["epoch"]
                (self.sft_epoch if a.stage == "sft" else self.rl_epoch)(e)
                self.judge_epoch(e)
                self.state.update(epoch=e + 1, seen=0)
                self.save(last)
            if self.rank == 0:
                D.write_json(
                    self.dir / "complete.json",
                    dict(
                        status="COMPLETED",
                        subject=a.subject,
                        seed=a.seed,
                        best=self.state["best"],
                        log=self.state["log"],
                        args=vars(a),
                        at=D.now(),
                    ),
                )
            self.say("完成", self.state["best"])
            return 0
        except InterruptedError:
            self.save(last)
            self.say(f"已在第 {self.state['epoch'] + 1} 轮第 {self.state['seen']} 题存盘，等待续跑")
            return 75


def main(model=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", choices=D.SUBJECTS)
    ap.add_argument("seed", type=int)
    ap.add_argument("--stage", choices=("sft", "rl"), required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--code-lr", type=float)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--budget", type=int)
    ap.add_argument("--scan-budget", type=int, default=12000)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--masks", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--least", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    a.budget = a.budget or (2400 if a.stage == "sft" else 3000)
    a.lr = a.lr or (1e-4 if a.stage == "sft" else 1e-5)
    a.code_lr = a.code_lr or (1e-3 if a.stage == "sft" else 5e-5)
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    signal.signal(signal.SIGINT, lambda *_: STOP.append(1))
    world = int(os.environ.get("WORLD_SIZE", 1))
    dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要支持 BF16 的 CUDA GPU")
    torch.cuda.set_device(dev)
    check = D.read_json(ROOT / "runs/sid" / a.subject / "check.json")
    if not check or check["status"] != "COMPLETED":
        raise RuntimeError("请先运行 sid/check.py 完成训练遮法核验")
    out = Path(a.out) if a.out else ROOT / "runs/sid" / a.subject / f"seed{a.seed}"
    if (out / a.stage / "complete.json").exists():
        return 0
    if a.stage == "rl" and not (out / "sft/complete.json").is_file():
        raise RuntimeError("请先完成监督训练")
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("gloo", timeout=timedelta(hours=2))
    torch.manual_seed(a.seed)
    last = out / a.stage / "last"
    init = last if (last / "state.json").exists() else out / "sft/best" if a.stage == "rl" else None
    if model is None:
        from sid.model import Duo

        model = lambda weights: Duo(a.subject, S.load(a.subject), D.labels(a.subject), dev, weights=weights)
    m = model(init)
    if init is None and dist.is_initialized():  # 各卡从同一份随机初值开始
        for p in m.parameters():
            if p.requires_grad:
                x = p.data.float().cpu()
                dist.broadcast(x, 0)
                p.data.copy_(x)
    torch.manual_seed(a.seed * 100 + (dist.get_rank() if dist.is_initialized() else 0))  # 各卡采样互不相同
    try:
        return Run(a, m, dev).go()
    finally:
        dist.destroy_process_group() if dist.is_initialized() else None


if __name__ == "__main__":
    sys.exit(main())
