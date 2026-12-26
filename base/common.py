"""Configuration and checkpoint guards for the KCPath auxiliary classifier."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from rtc import data as D

ROOT = Path(__file__).resolve().parents[1]
METHOD = "qwenvl_mlp"


def build_config(dataset, seed):
    return dict(
        dataset=dataset,
        seed=seed,
        method=METHOD,
        model_path=os.environ.get("KCPATH_CLASSIFIER", str(ROOT / "models/Qwen2.5-VL-3B-Instruct")),
        run_dir=str(ROOT / "runs" / METHOD / dataset / f"seed{seed}"),
        epochs=3,
        patience=2,
        text_tokens=384,
        max_pixels=100352,
        min_pixels=3136,
        max_images=3,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        gradient_checkpointing=True,
        backbone_lr=2e-5,
        head_lr=3e-4,
        weight_decay=0.01,
        warmup_fraction=0.03,
        microbatch=4,
        accumulation=4,
        eval_batch=8,
        mlp_hidden=1024,
        mlp_dropout=0.1,
        loader_workers=3,
    )


def provenance(cfg):
    code = {
        name: D.sha256_file(ROOT / name)
        for name in ("base/common.py", "base/model.py", "base/train.py", "rtc/data.py")
    }
    state = dict(config=cfg, code=code, data_fingerprint=D.data_fingerprint(cfg["dataset"]))
    signature = hashlib.sha256(json.dumps(state, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dict(state, signature=signature)


def save_tensor(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_frozen(record, dataset, seed):
    if (
        not record
        or record.get("frozen") is not True
        or record.get("partial")
        or record.get("dataset") != dataset
        or record.get("seed") != seed
    ):
        raise PermissionError(f"Expected a frozen checkpoint for {dataset}, seed {seed}")


def verify_classifier(out, cfg, signature):
    frozen = D.read_json(out / "frozen.json")
    check_frozen(frozen, cfg["dataset"], cfg["seed"])
    if (
        signature != frozen["signature"]
        or D.sha256_file(out / "best.pt") != frozen["checkpoint_sha256"]
        or D.sha256_file(out / "val.pt") != frozen["val_sha256"]
    ):
        raise ValueError("Classifier configuration, checkpoint or validation logits changed")
    return frozen


def verify_fusion(cfg, classifier):
    dataset, seed = cfg["dataset"], cfg["seed"]
    path = ROOT / "runs/sid" / dataset / f"seed{seed}" / "frozen.json"
    fusion = D.read_json(path)
    check_frozen(fusion, dataset, seed)
    if fusion.get("classifier_sha256") != classifier["checkpoint_sha256"]:
        raise ValueError("KCPath was frozen with a different auxiliary classifier")
    return path
