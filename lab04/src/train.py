import os

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import BertForTokenClassification, BertTokenizerFast

from .core import LABELS, align, counts, decode, prf


def files(c):
    root = Path("runs") / c["name"].split("/")[-1]
    for line in Path("configs/sha256.txt").read_text().splitlines():
        sha, name = line.split()
        p = Path(name)
        if p.parent != root:
            continue
        if not p.exists():
            hf_hub_download(c["name"], p.name, revision=c["revision"], local_dir=root)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(name)
    return root


def run(name, c, rows):
    root = files(c)
    start = time.monotonic()
    seed = c["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tok = BertTokenizerFast(
        vocab_file=str(root / "vocab.txt"), do_lower_case=c["lower"]
    )
    model = BertForTokenClassification.from_pretrained(
        root,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={t: i for i, t in enumerate(LABELS)},
        local_files_only=True,
    )
    frozen = c["freeze"]
    if frozen:
        model.bert.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=c["lr"],
        weight_decay=c["weight_decay"],
    )

    def prepare(split):
        data = [r for r in rows if r["split"] == split]
        batches = []
        model.eval()
        for i in range(0, len(data), c["batch"]):
            part = data[i : i + c["batch"]]
            x = tok(
                [r["tokens"] for r in part],
                is_split_into_words=True,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            if x.input_ids.shape[1] > c["max_length"]:
                raise ValueError("Ручная проверка: превышение длины")
            y = torch.tensor(
                [align(r["bio"], x.word_ids(j)) for j, r in enumerate(part)]
            )
            assert y.shape == x.input_ids.shape
            if frozen:
                with torch.no_grad():
                    x = model.bert(**x).last_hidden_state
            batches.append((part, x, y))
        return batches

    def forward(x):
        return model.classifier(model.dropout(x)) if frozen else model(**x).logits

    @torch.no_grad()
    def evaluate(batches):
        model.eval()
        preds = []
        scores = []
        for part, x, y in batches:
            for r, p, mask in zip(part, forward(x).argmax(-1), y != -100, strict=True):
                tags = [LABELS[j] for j in p[mask].tolist()]
                e = decode(r, tags)
                scores.append(counts(r["entities"], e))
                preds.append({"id": r["id"], "entities": e, "bio": tags})
        return float(prf(*np.sum(scores, axis=0))[2]), preds

    train, val = prepare("train"), prepare("val")
    best = -1
    log = []
    path = Path("runs") / (name + ".pt")
    for ep in range(1, c["epochs"] + 1):
        model.train()
        random.shuffle(train)
        losses = []
        for _, x, y in train:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                forward(x).flatten(0, 1), y.flatten()
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        f, _ = evaluate(val)
        log.append([ep, float(np.mean(losses)), f])
        print(name, *log[-1], flush=True)
        if f > best:
            best = f
            epoch = ep
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True))
    score, preds = evaluate(prepare("test"))
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "archive"
    result = {
        "config": c,
        "commit": commit,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "seconds": round(time.monotonic() - start, 2),
        "history": log,
        "epoch": epoch,
        "test_f1": score,
        "predictions": preds,
    }
    Path(f"reports/{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    cfg = json.loads(Path("configs/models.json").read_text())
    rows = [
        json.loads(line)
        for line in Path("data/corpus.jsonl").read_text(encoding="utf8").splitlines()
    ]
    for name in ["SciBERT", "RuBERT"]:
        run(name, {**cfg["common"], **cfg[name]}, rows)
