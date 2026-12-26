"""一个 8B 主干，两套 LoRA：
- gen ：沿前缀树逐层生成知识点编码。把前缀树的全部节点一次接在题目后面，每个节点只看题目和自己的祖先（树形注意力），
        一次前向就得到每个知识点的精确概率，受前缀树约束的采样和逐层奖励都直接在这个分布上做。
- mask：遮挡模型。题目按部分编号，每一部分接一个槽位，给出“遮掉”的把握，用来遮掉无效信息、保留有效信息。
编码 token 和槽位 token 借用词表里没有用到的编号，输入和输出向量单独学习。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtc import data as D  # noqa: E402
from rtc.prompts import SUBJECT_CN, clip  # noqa: E402

FIRST, SLOT, SLOTS = 151700, 151780, 12
TEXT, IMAGES, PIXELS = (
    2000,
    4,
    786432,
)  # 有效信息要完整传给模型：文字最多 2000 字、图片最多 4 张，一道题的图片合计超过 78 万像素才缩小
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def pictures(paths):
    """白底合成；合计像素超限时等比缩小；边长取 32 的倍数。"""
    ims = [D.render_white(p) for p in paths[:IMAGES]]
    s = min(1.0, (PIXELS / max(1, sum(i.size[0] * i.size[1] for i in ims))) ** 0.5)
    out = []
    for im in ims:
        z = tuple(max(32, round(v * s / 32) * 32) for v in im.size)
        out.append(im if im.size == z else im.resize(z))
    return out


def message(subject, row):
    who = f"你是{SUBJECT_CN[subject]}教研员。"
    if row.get("concept"):  # 对齐用的小任务：由名称说出编码
        return [
            dict(
                role="user",
                content=[
                    dict(
                        type="text",
                        text=f"{who}请由粗到细，逐层给出下面这个知识点的编码。\n【知识点】{row['concept']}",
                    )
                ],
            )
        ]
    parts = [dict(type="image", image=im) for im in pictures(row["image_paths"])]
    if row.get("units"):  # 遮挡模型看到的题：各部分带编号
        text = "".join(
            f"［{i}］{p}"
            if k == "text"
            else f"［{i}］（第 {sum(q[0] == 'image' for q in row['units'][: i - 1]) + 1} 张图）"
            for i, (k, p) in enumerate(row["units"], 1)
        )
        return [
            dict(
                role="user",
                content=parts
                + [
                    dict(
                        type="text",
                        text=f"{who}下面的题目分成了带编号的几部分。请逐一判断：对“这道题主要考查哪个知识点”没有用或会干扰判断的部分应当遮掉，有用的部分必须保留。\n【题目】{clip(text, TEXT)}",
                    )
                ],
            )
        ]
    return [
        dict(
            role="user",
            content=parts
            + [
                dict(
                    type="text",
                    text=f"{who}请判断这道题主要考查的知识点，由粗到细逐层给出编码。\n【题目】{clip(row['text'], TEXT)}",
                )
            ],
        )
    ]


class Duo(nn.Module):
    def __init__(
        self,
        subject,
        tree,
        names,
        device="cuda:0",
        weights=None,
        lora_r=16,
        dropout=0.05,
        base=None,
        proc=None,
    ):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from peft.tuners.tuners_utils import BaseTunerLayer

        if base is None:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            path = os.environ.get("KCPATH_BACKBONE", str(ROOT / "models/Qwen3-VL-8B-Instruct"))
            proc = AutoProcessor.from_pretrained(path, local_files_only=True)
            base = Qwen3VLForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
        self.subject, self.tree, self.device, self.proc, self.tok = (
            subject,
            tree,
            device,
            proc,
            proc.tokenizer,
        )
        base.requires_grad_(False)
        E, H = base.get_input_embeddings().weight, base.lm_head.weight
        assert FIRST + tree.n_tokens <= SLOT and E.shape[0] >= SLOT + SLOTS
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)
        ids = [enc(n) for n in names]
        group = [
            [t for y in range(tree.C) if tree.token[y, l] == k for t in ids[y]]
            for l in range(tree.depth)
            for k in range(tree.offset[l], tree.offset[l + 1])
        ]
        mean = lambda W, gs: torch.stack(
            [W[torch.tensor(g)].float().mean(0) if g else W.float().mean(0) for g in gs]
        )
        self.code_in, self.code_out = nn.Parameter(mean(E, group)), nn.Parameter(mean(H, group))
        self.edge = nn.Parameter(
            torch.zeros(int(tree.allow.sum()), E.shape[1])
        )  # 每个分叉自己的修正向量：共享码本之外再各学各的，表达能力不低于平铺分类
        self.slot_in = nn.Parameter(mean(E, [enc(f"［{i + 1}］") for i in range(SLOTS)]))
        self.slot_out = nn.Parameter(mean(H, [enc("遮掉"), enc("保留")]))
        base.lm_head = nn.Identity()  # 不用原来的词表输出，省显存
        cfg = lambda: LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=dropout, target_modules=TARGETS
        )
        self.net = get_peft_model(base, cfg(), adapter_name="gen")
        self.net.add_adapter("mask", cfg())
        self.tuned = [m for m in self.net.modules() if isinstance(m, BaseTunerLayer)]
        self.active = None
        for m in self.tuned:  # 输入保持 bf16，不来回转 float32：结果一样，少很多零碎计算
            m.cast_input_dtype_enabled = False
        for n, p in self.net.named_parameters():  # LoRA 用 float32 更新，前向仍是 bf16；两套都可训练
            if "lora_" in n:
                p.data = p.data.float()
                p.requires_grad_(True)
        self.register_buffer("fork", torch.as_tensor(tree.allow).nonzero(), persistent=False)
        self.core = self.net.get_base_model().model
        self.core.get_input_embeddings().register_forward_hook(self._extra)
        self.to(device)
        t = tree
        for k, v in dict(
            node_token=t.node_token,
            node_depth=t.node_depth,
            anc=t.anc,
            allow=t.allow,
            path=t.path,
            token=t.token,
            same=t.same,
        ).items():
            self.register_buffer(k, torch.as_tensor(v, device=device), persistent=False)
        if weights:
            self.load(weights)

    def _extra(self, _, args, out):
        ids = args[0]
        m, s = (ids >= FIRST) & (ids < SLOT), ids >= SLOT
        out = out.clone() if m.any() or s.any() else out
        if m.any():
            out[m] = self.code_in[ids[m] - FIRST].to(out.dtype)
        if s.any():
            out[s] = self.slot_in[ids[s] - SLOT].to(out.dtype)
        return out

    def use(self, name):
        """切换当前用哪套 LoRA。只换指针，不动 requires_grad，已经累积的梯度保留。"""
        if self.active != name:
            for m in self.tuned:
                m._active_adapter = [name]
            self.active = name

    def groups(self, name):
        """某一个模型的参数：(LoRA, 额外向量)。"""
        return [p for n, p in self.net.named_parameters() if f".{name}." in n and "lora_" in n], [
            self.code_in,
            self.code_out,
            self.edge,
        ] if name == "gen" else [self.slot_in, self.slot_out]

    def state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state(), folder / "weights.pt")

    def load(self, folder):
        s = torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=False)
        mine = {n: p for n, p in self.named_parameters() if p.requires_grad}
        assert set(s) == set(mine), "权重与模型不匹配"
        with torch.no_grad():
            for n, p in mine.items():
                p.copy_(s[n])

    # ---- 输入
    def one(self, row):
        """单题编码（CPU）：分词、图片处理、位置编号。放在后台线程里提前做，同一步里可重复使用。"""
        b = self.proc.apply_chat_template(
            [message(self.subject, row)],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        extra = {"mm_token_type_ids": b["mm_token_type_ids"]} if "mm_token_type_ids" in b else {}
        pos, _ = self.core.get_rope_index(
            b["input_ids"],
            image_grid_thw=b.get("image_grid_thw"),
            attention_mask=b["attention_mask"],
            **extra,
        )
        return dict(
            ids=b["input_ids"][0], pos=pos[:, 0], pixels=b.get("pixel_values"), grid=b.get("image_grid_thw")
        )

    def collate(self, items):
        """左侧补齐拼成一批。"""
        L, B = max(len(e["ids"]) for e in items), len(items)
        ids, att, pos = (
            torch.full((B, L), self.tok.pad_token_id),
            torch.zeros((B, L), dtype=torch.long),
            torch.zeros((3, B, L), dtype=torch.long),
        )
        for k, e in enumerate(items):
            n = len(e["ids"])
            ids[k, L - n :], att[k, L - n :], pos[:, k, L - n :] = e["ids"], 1, e["pos"]
        out = dict(input_ids=ids, attention_mask=att, pos=pos)
        im = [e for e in items if e["pixels"] is not None]
        if im:
            out.update(
                pixel_values=torch.cat([e["pixels"] for e in im]),
                image_grid_thw=torch.cat([e["grid"] for e in im]),
            )
        return out

    def encode(self, rows):
        return self.collate([self.one(r) for r in rows])

    def hidden(self, enc, ids, step, see):
        """题目后面接 m 个额外 token：ids [B, m]，step [B, m] 是离题目末尾几步，see [B, m, m] 是它们之间谁能看谁。返回题目末尾和额外 token 的隐状态 [B, 1+m, d]。"""
        enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
        q, A = enc["input_ids"], enc["attention_mask"].bool()
        B, L = q.shape
        m = ids.shape[1]
        T = L + m
        mask = torch.zeros((B, 1, T, T), dtype=torch.bool, device=self.device)
        mask[:, 0, :L, :L] = torch.ones((L, L), dtype=torch.bool, device=self.device).tril() & A[:, None]
        mask[:, 0, L:, :L] = A[:, None]
        mask[:, 0, L:, L:] = see
        mask |= torch.eye(T, dtype=torch.bool, device=self.device)  # 补齐位置只看自己，避免整行为空得到 NaN
        pos = torch.cat([enc["pos"], (enc["pos"].amax((0, 2))[:, None] + step)[None].expand(3, B, m)], -1)
        kw = {k: enc[k] for k in ("pixel_values", "image_grid_thw") if k in enc}
        return self.core(
            input_ids=torch.cat([q, ids], 1), attention_mask=mask, position_ids=pos, use_cache=False, **kw
        ).last_hidden_state[:, L - 1 :]

    # ---- 生成模型
    def nodes(self, enc, sel):
        self.use("gen")
        return self.hidden(
            enc,
            FIRST + self.node_token[sel],
            self.node_depth[sel],
            self.anc[sel[:, :, None], sel[:, None, :]],
        )

    def score(self, h, node):
        """h [B, k, d] 是各节点的隐状态，node [B, k] 或 [k] 是节点编号（0 为根）。返回每个节点对其孩子编码的对数概率。"""
        with torch.autocast(self.device.split(":")[0], enabled=False):
            W = (
                torch.zeros((len(self.allow), self.tree.n_tokens, h.shape[-1]), device=h.device).index_put(
                    (self.fork[:, 0], self.fork[:, 1]), self.edge.float()
                )
                + self.code_out.float()
            )
            h = h.float()
            z = (
                torch.einsum("bkd,ktd->bkt", h, W[node])
                if node.ndim == 1
                else torch.einsum("bkd,bktd->bkt", h, W[node])
            )
            return z.masked_fill(~self.allow[node], float("-inf")).log_softmax(-1)

    def leaf(self, enc):
        """[B, 知识点, 层]：每个知识点每一层的条件对数概率；对层求和就是该知识点的对数概率。"""
        k = torch.arange(len(self.allow), device=self.device)
        return self.score(self.nodes(enc, k[1:].expand(len(enc["input_ids"]), -1) - 1), k)[
            :, self.path, self.token
        ]

    def steps(self, enc, y):
        """只接正确路径的节点：[B, 层, 编码数]，在“前面都对”的前提下每层各个编码的条件对数概率，不允许的为 -inf。训练只用到这些节点。"""
        node = self.path[y]
        return self.score(self.nodes(enc, node[:, 1:] - 1), node)

    def line(self, es, y):
        """一道题的几个版本排成一行（CPU）：第一个版本完整放，其余只接和它不同的那一段；每个版本后面再接正确路径上的节点。es 是 one() 的结果，各版本图片必须相同。
        own：属于哪个版本；vis：能看到开头的几个 token；at：每个版本“题目末尾 ＋ 各节点”所在的位置。"""
        base, L, m = es[0], len(es[0]["ids"]), self.tree.depth - 1
        node = FIRST + torch.as_tensor(self.tree.node_token[self.tree.path[y][1:] - 1])
        ids, pos, own, vis, at, n = (
            [base["ids"]],
            [base["pos"]],
            [torch.zeros(L, dtype=torch.long)],
            [torch.arange(1, L + 1)],
            [],
            L,
        )
        for v, e in enumerate(es, 1):
            if v == 1:
                p, k = L, 0
            else:
                w = min(L, len(e["ids"]))
                d = (base["ids"][:w] != e["ids"][:w]).nonzero()
                p = min(int(d[0]) if len(d) else w, len(e["ids"]) - 1)
                k = len(e["ids"]) - p
                assert (
                    torch.equal(base["pos"][:, :p], e["pos"][:, :p])
                    and not (e["ids"][p:] == self.core.config.image_token_id).any()
                ), "各版本图片不同，不能共用开头"
                ids.append(e["ids"][p:])
                pos.append(e["pos"][:, p:])
            ids.append(node)
            pos.append((e["pos"].max() + 1 + torch.arange(m)).expand(3, m))
            own.append(torch.full((k + m,), v))
            vis.append(torch.full((k + m,), p))
            at.append([n + k - 1, *range(n + k, n + k + m)])
            n += k + m
        return dict(
            ids=torch.cat(ids),
            pos=torch.cat(pos, 1),
            own=torch.cat(own),
            vis=torch.cat(vis),
            at=torch.tensor(at),
            y=y,
            pixels=base["pixels"],
            grid=base["grid"],
        )

    def stack(self, lines):
        """几行拼成一批，右侧补齐。"""
        T, B = max(len(e["ids"]) for e in lines), len(lines)
        ids, own, vis, pos = (
            torch.full((B, T), self.tok.pad_token_id),
            torch.full((B, T), -1),
            torch.zeros((B, T), dtype=torch.long),
            torch.zeros((3, B, T), dtype=torch.long),
        )
        for k, e in enumerate(lines):
            n = len(e["ids"])
            ids[k, :n], own[k, :n], vis[k, :n], pos[:, k, :n] = e["ids"], e["own"], e["vis"], e["pos"]
        out = dict(
            ids=ids,
            own=own,
            vis=vis,
            pos=pos,
            at=torch.cat([e["at"] for e in lines]),
            row=torch.cat([torch.full((len(e["at"]),), k) for k, e in enumerate(lines)]),
            y=torch.tensor([e["y"] for e in lines for _ in e["at"]]),
        )
        im = [e for e in lines if e["pixels"] is not None]
        if im:
            out.update(
                pixel_values=torch.cat([e["pixels"] for e in im]),
                image_grid_thw=torch.cat([e["grid"] for e in im]),
            )
        return out

    def kin(self, b):
        """stack() 拼好的一批 → 按题、按版本依次给出 [层, 编码数]，与每个版本单独用 steps() 算的相同；共同的开头只算一次。"""
        self.use("gen")
        b = {k: v.to(self.device, non_blocking=True) for k, v in b.items()}
        T = b["ids"].shape[1]
        c = torch.arange(T, device=self.device)
        kw = {k: b[k] for k in ("pixel_values", "image_grid_thw") if k in b}
        see = (c < b["vis"][:, :, None]) | (
            (b["own"][:, :, None] == b["own"][:, None, :]) & (c[:, None] >= c)
        )  # 看得到共同的开头，以及自己这个版本里排在前面的
        h = self.core(
            input_ids=b["ids"], attention_mask=see[:, None], position_ids=b["pos"], use_cache=False, **kw
        ).last_hidden_state
        return self.score(h[b["row"][:, None], b["at"]], self.path[b["y"]])

    def gold(self, enc, y):
        """正确路径上每层选对的条件对数概率 [B, 层]，监督训练用。"""
        return self.steps(enc, y).gather(-1, self.token[y][..., None])[..., 0]

    # ---- 遮挡模型
    def hide(self, enc, m):
        """[B, m]：每一部分“遮掉”的对数几率。各槽位只看题目和自己，互不影响。"""
        self.use("mask")
        B = len(enc["input_ids"])
        k = torch.arange(m, device=self.device)
        h = self.hidden(
            enc,
            (SLOT + k).expand(B, -1),
            (k + 1).expand(B, -1),
            torch.eye(m, dtype=torch.bool, device=self.device).expand(B, -1, -1),
        )[:, 1:]
        with torch.autocast(self.device.split(":")[0], enabled=False):
            s = h.float() @ self.slot_out.float().T
            return s[..., 0] - s[..., 1]
