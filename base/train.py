#!/usr/bin/env python3
"""Train the KCPath auxiliary classifier or export its logits after the final decision rule is frozen."""

import argparse
import math
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base import common as C  # noqa: E402
from rtc import data as D  # noqa: E402

STOP = False


class Paused(Exception):
    pass


def on_signal(*_):
    global STOP
    STOP = True


def check_stop():
    if STOP:
        raise Paused("Received interrupt signal")


def loader(encoder, rows, order, size, epoch, training, workers):
    batches = [order[i : i + size] for i in range(0, len(order), size)]
    return DataLoader(
        batches,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        collate_fn=lambda ids: (ids, encoder([rows[i] for i in ids], epoch, training)),
    )


def to_cuda(batch):
    return {k: v.cuda(non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, encoder, rows, cfg):
    model.eval()
    logits = []
    for _, batch in loader(
        encoder, rows, list(range(len(rows))), cfg["eval_batch"], 0, False, cfg["loader_workers"]
    ):
        check_stop()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(model(to_cuda(batch)).float().cpu())
    return torch.cat(logits)


def fit(cfg, out, signature, status):
    from base.model import Encoder, QwenVLMLP

    dataset, seed = cfg["dataset"], cfg["seed"]
    train, val = D.load_train_val(dataset)
    y_train = torch.tensor([r["label"] for r in train])
    y_val = torch.tensor([r["label"] for r in val])
    encoder = Encoder(cfg)
    model = QwenVLMLP(cfg, len(D.labels(dataset))).cuda()
    previous = (
        torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if (out / "last.pt").exists()
        else None
    )
    if previous and previous["signature"] != signature:
        raise ValueError("续跑 checkpoint 与当前配置不一致")
    groups = []
    for is_head, lr in ((False, cfg["backbone_lr"]), (True, cfg["head_lr"])):
        params = [
            p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.") == is_head
        ]
        groups.append(dict(params=params, lr=lr, initial_lr=lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    state = dict(epoch=0, next_batch=0, steps=0, best=[-1.0, -1.0], bad_epochs=0)
    if previous:
        model.restore(previous["trainables"])
        optimizer.load_state_dict(previous["optimizer"])
        state = previous["state"]
        random.setstate(previous["python_rng"])
        np.random.set_state(previous["numpy_rng"])
        torch.set_rng_state(previous["torch_rng"])
        torch.cuda.set_rng_state(previous["cuda_rng"])
        del previous
    n_batches = math.ceil(len(train) / cfg["microbatch"])
    total = cfg["epochs"] * math.ceil(n_batches / cfg["accumulation"])
    warmup = max(1, round(total * cfg["warmup_fraction"]))

    def checkpoint():
        C.save_tensor(
            out / "last.pt",
            dict(
                signature=signature,
                trainables=model.trainables(),
                optimizer=optimizer.state_dict(),
                state=dict(state),
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
        )

    for epoch in range(state["epoch"], cfg["epochs"]):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        start = state["next_batch"]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated, since = 0, time.time()
        batches = loader(
            encoder,
            train,
            order[start * cfg["microbatch"] :],
            cfg["microbatch"],
            epoch,
            True,
            cfg["loader_workers"],
        )
        for offset, (ids, batch) in enumerate(batches):
            number = start + offset
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(to_cuda(batch))
            loss = F.cross_entropy(logits.float(), y_train[ids].cuda())
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限值")
            (loss / cfg["accumulation"]).backward()
            accumulated += 1
            if accumulated == cfg["accumulation"] or number + 1 == n_batches:
                if accumulated != cfg["accumulation"]:
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(cfg["accumulation"] / accumulated)
                norm = nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                step = state["steps"]
                factor = (
                    (step + 1) / warmup
                    if step < warmup
                    else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
                )
                for g in optimizer.param_groups:
                    g["lr"] = g["initial_lr"] * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                state.update(epoch=epoch, next_batch=number + 1, steps=step + 1)
                if step == 0 or (step + 1) % 20 == 0:
                    status(
                        "RUNNING",
                        "train",
                        epoch=epoch + 1,
                        batch=number + 1,
                        batches=n_batches,
                        steps=step + 1,
                        total_steps=total,
                        loss=round(float(loss), 4),
                        grad_norm=round(float(norm), 3),
                        epoch_seconds=round(time.time() - since, 1),
                    )
                if STOP or (step + 1) % 50 == 0:
                    checkpoint()
                check_stop()
        state.update(epoch=epoch, next_batch=n_batches)
        checkpoint()
        status("RUNNING", "val", epoch=epoch + 1)
        logits = predict(model, encoder, val, cfg)
        result = D.metric(y_val, logits.argmax(-1))
        D.write_json(out / f"val_epoch{epoch + 1}.json", dict(epoch=epoch + 1, split="val", **result))
        if [result["accuracy"], result["weighted_f1"]] > state["best"]:
            state.update(best=[result["accuracy"], result["weighted_f1"]], bad_epochs=0)
            C.save_tensor(
                out / "best.pt",
                dict(signature=signature, trainables=model.trainables(), epoch=epoch + 1, val=result),
            )
            C.save_tensor(
                out / "val.pt",
                dict(
                    signature=signature,
                    epoch=epoch + 1,
                    logits=logits,
                    targets=y_val,
                    row_ids=[r["row_id"] for r in val],
                ),
            )
        else:
            state["bad_epochs"] += 1
        state.update(epoch=epoch + 1, next_batch=0)
        checkpoint()
        if state["bad_epochs"] >= cfg["patience"]:
            break
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    saved = torch.load(out / "val.pt", map_location="cpu", weights_only=False)
    if best["signature"] != signature or saved["signature"] != signature or best["epoch"] != saved["epoch"]:
        raise ValueError("Validation logits do not match the selected classifier")
    D.write_json(
        out / "frozen.json",
        dict(
            frozen=True,
            signature=signature,
            dataset=dataset,
            seed=seed,
            checkpoint_sha256=D.sha256_file(out / "best.pt"),
            val_sha256=D.sha256_file(out / "val.pt"),
            selected_epoch=best["epoch"],
            val=best["val"],
            selection_split="val",
            selection_metric="accuracy_then_weighted_f1",
            frozen_at=D.now(),
        ),
    )
    (out / "last.pt").unlink(missing_ok=True)


def export_logits(cfg, out, frozen):
    fusion_path = C.verify_fusion(cfg, frozen)
    signature = frozen["signature"]
    done = D.read_json(out / "complete.json")
    if done:
        if done["signature"] != signature or any(
            D.sha256_file(out / name) != digest for name, digest in done["artifacts"].items()
        ):
            raise ValueError("Saved classifier artifacts changed")
        return

    from base.model import Encoder, QwenVLMLP

    dataset = cfg["dataset"]
    encoder = Encoder(cfg)
    model = QwenVLMLP(cfg, len(D.labels(dataset))).cuda()
    model.restore(torch.load(out / "best.pt", map_location="cpu", weights_only=False)["trainables"])
    check_stop()
    rows = D.load_test(dataset, fusion_path)
    logits = predict(model, encoder, rows, cfg)
    C.save_tensor(
        out / "test_predictions.pt",
        dict(
            signature=signature,
            logits=logits,
            predictions=logits.argmax(-1),
            targets=torch.tensor([r["label"] for r in rows]),
            row_ids=[r["row_id"] for r in rows],
            source_rows=[r["source_row"] for r in rows],
        ),
    )
    names = ["best.pt", "frozen.json", "val.pt", "test_predictions.pt"]
    D.write_json(
        out / "complete.json",
        dict(
            signature=signature,
            status="PREDICTED",
            completed_at=D.now(),
            artifacts={name: D.sha256_file(out / name) for name in names},
        ),
    )


def run(dataset, seed, stage):
    if not torch.cuda.is_available():
        raise RuntimeError("The KCPath classifier requires a CUDA device")
    torch.set_num_threads(4)
    C.seed_all(seed)
    cfg = C.build_config(dataset, seed)
    out = Path(cfg["run_dir"])
    out.mkdir(parents=True, exist_ok=True)

    def status(state, phase, **extra):
        D.write_json(
            out / "status.json",
            dict(status=state, stage=phase, dataset=dataset, seed=seed, updated_at=D.now(), **extra),
        )
        print(state, phase, extra, flush=True)

    try:
        status("RUNNING", "verify")
        provenance = C.provenance(cfg)
        signature = provenance["signature"]
        previous = D.read_json(out / "provenance.json")
        if previous != provenance:
            if previous is not None or stage == "predict":
                raise ValueError("Missing or mismatched classifier training provenance")
            D.write_json(out / "provenance.json", provenance)
        if stage == "train" and not (out / "frozen.json").exists():
            fit(cfg, out, signature, status)
        frozen = C.verify_classifier(out, cfg, signature)
        if stage == "train":
            status("TRAINED", "frozen", epoch=frozen["selected_epoch"])
        else:
            export_logits(cfg, out, frozen)
            status("PREDICTED", "test")
        return 0
    except Paused as exc:
        status("TRAINED" if (out / "frozen.json").exists() else "PAUSED", "paused", reason=str(exc))
        return 75
    except Exception as exc:
        import traceback

        traceback.print_exc()
        status("FAILED", "error", reason=f"{type(exc).__name__}: {exc}")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=D.SUBJECTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--stage", choices=("train", "predict"), required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    return run(args.dataset, args.seed, args.stage)


if __name__ == "__main__":
    sys.exit(main())
