"""Дополнительные пробы после оценки. Не входят в test."""

import json
from pathlib import Path

import torch
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

from .core import LABELS, align, annotate, decode
from .train import files


@torch.no_grad()
def probe(name, c):
    root = files(c)
    tok = BertTokenizerFast(
        vocab_file=str(root / "vocab.txt"), do_lower_case=c["lower"]
    )
    model = BertForTokenClassification(
        BertConfig.from_pretrained(root, num_labels=len(LABELS))
    )
    model.load_state_dict(torch.load(f"runs/{name}.pt", weights_only=True))
    model.eval()
    output = []
    for text in [
        "Гиперкалиемия.",
        "Температура повышена. Глюкоза 5 ммоль/л.",
        "Температура нормальная. Тахикардия.",
        "Острый бронхит. Лихорадка.",
        "Глюкоза в норме.",
        "Диагноз — тахикардия.",
        "Отмечена гипертермия.",
        "Сатурация 98 %.",
        "Пациент — Квазипримерович.",
        "Пульс в норме. " * 60 + "Пациент — Квазипримерович.",
    ]:
        row = annotate(text, [])
        x = tok(row["tokens"], is_split_into_words=True, return_tensors="pt")
        n = x.input_ids.shape[1]
        pred = None
        if n <= 160:
            scores = model(**x).logits[0].argmax(-1)
            pred = decode(
                row,
                [
                    LABELS[i]
                    for i, y in zip(
                        scores, align(row["bio"], x.word_ids()), strict=True
                    )
                    if y != -100
                ],
            )
        output.append([n, pred])
    return {"pieces": len(tok.tokenize("Квазипримерович")), "cases": output}


if __name__ == "__main__":
    torch.set_num_threads(4)
    cfg = json.loads(Path("configs/models.json").read_text())
    out = {n: probe(n, cfg[n]) for n in ("SciBERT", "RuBERT")}
    Path("reports/probes.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf8"
    )
