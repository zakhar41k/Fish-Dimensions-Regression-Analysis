import json
import random
from pathlib import Path
from statistics import mean

from .core import TYPES, annotate, counts, decode, mask, prf, rules
from .data import generate


def table(header, rows):
    data = [header, ["---"] * len(header), *rows]
    return (
        "\n".join(
            "| "
            + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row)
            + " |"
            for row in data
        )
        + "\n"
    )


def confusion(pairs):
    # Сначала точные совпадения, затем жадно по убыванию пересечения.
    names = TYPES + ["∅"]
    mat = {t: dict.fromkeys(names, 0) for t in names}
    boundary = 0
    for g, p in pairs:
        gold = set(map(tuple, g))
        pred = set(map(tuple, p))
        candidates = [
            (a == b, min(a[1], b[1]) - max(a[0], b[0]), a, b)
            for a in gold
            for b in pred
        ]
        for exact, n, a, b in sorted(candidates, reverse=True):
            if n > 0 and a in gold and b in pred:
                gold.remove(a)
                pred.remove(b)
                mat[a[2]][b[2]] += 1
                boundary += a[:2] != b[:2]
        for a in gold:
            mat[a[2]]["∅"] += 1
        for b in pred:
            mat["∅"][b[2]] += 1
    return boundary, table(
        ["Эталон / прогноз", *names], [[k, *v.values()] for k, v in mat.items()]
    )


def total(rows):
    return [sum(col) for col in zip(*rows)]


def measure(name, rows, preds):
    pairs = []
    correct = size = 0
    for r, p in zip(rows, preds, strict=True):
        assert r["id"] == p["id"] and decode(r, p["bio"]) == p["entities"]
        pairs.append((r["entities"], p["entities"]))
        correct += sum(a == b for a, b in zip(r["bio"], p["bio"], strict=True))
        size += len(p["bio"])
    detail = []
    for t in TYPES:
        c = total(
            counts([e for e in a if e[2] == t], [e for e in b if e[2] == t])
            for a, b in pairs
        )
        detail.append([name, t, *c, *prf(*c)])
    scores = [counts(a, b) for a, b in pairs]
    micro = total(scores)
    macro = list(map(mean, zip(*(r[-3:] for r in detail))))
    rng = random.Random(4206)
    boot = sorted(
        prf(*total(rng.choices(scores, k=len(scores))))[2] for _ in range(2000)
    )
    n, m = confusion(pairs)
    summary = [
        name,
        *micro,
        *prf(*micro),
        *macro,
        correct / size,
        f"{boot[49]:.3f}–{boot[1949]:.3f}",
        n,
    ]
    return summary, detail, m


if __name__ == "__main__":
    rows = [r for r in generate() if r["split"] == "test"]
    methods = {
        "Правила": [
            dict(id=r["id"], **annotate(r["text"], rules(r["text"]))) for r in rows
        ]
    }
    for name in ["SciBERT", "RuBERT"]:
        methods[name] = json.loads(
            Path(f"reports/{name}.json").read_text(encoding="utf8")
        )["predictions"]
    full = []
    parts = []
    matrices = ""
    for name, p in methods.items():
        s, d, m = measure(name, rows, p)
        full.append(s)
        parts.extend(d)
        matrices += f"\n### {name}\n\n" + m
    out = table(
        [
            "Метод",
            "TP",
            "FP",
            "FN",
            "Pμ",
            "Rμ",
            "F1μ",
            "Pмак",
            "Rмак",
            "F1мак",
            "Acc",
            "95%ДИ",
            "Границы",
        ],
        full,
    )
    out += "\n### Строгая оценка по классам\n\n" + table(
        ["Метод", "Тип", "TP", "FP", "FN", "P", "R", "F1"], parts
    )
    out += (
        "\n### Матрицы типов\n\nСтроки обозначают эталон, столбцы — прогноз. ∅ означает отсутствие пары. Сначала соединяем точные совпадения, затем оставшиеся пересечения по убыванию длины, каждую сущность один раз. В столбце «Границы» выше указано число пар с разными диапазонами. Поэтому диагональ матрицы может превышать строгие TP.\n"
        + matrices
    )
    Path("reports/metrics.md").write_text(out, encoding="utf8")
    examples = [
        {"id": r["id"], "before": r["text"], "after": mask(r["text"], r["entities"])}
        for r in rows[:3]
    ]
    Path("reports/masking.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf8"
    )
