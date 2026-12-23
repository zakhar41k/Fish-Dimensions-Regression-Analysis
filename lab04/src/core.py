import re

TYPES = "ИМЯ ДАТА ТЕЛЕФОН ПОЧТА ИДЕНТИФИКАТОР МЕСТО ОРГАНИЗАЦИЯ ВОЗРАСТ".split()
LABELS = ["O"] + [p + "-" + t for t in TYPES for p in "BI"]


def align(labels, ids):
    seen = set()
    out = []
    for i in ids:
        out.append(-100 if i is None or i in seen else LABELS.index(labels[i]))
        seen.add(i)
    return out


def decode(row, tags):
    spans = []
    for (a, b), tag in zip(row["offsets"], tags, strict=True):
        if tag == "O":
            prev = None
            continue
        t = tag[2:]
        if tag.startswith("I-") and spans and prev == t:
            spans[-1][1] = b
        else:
            spans.append([a, b, t])
        prev = t
    return spans


def annotate(text, entities):
    last = 0
    for a, b, t in entities:
        if not (last <= a < b <= len(text) and t in TYPES):
            raise ValueError("Диапазон или тип")
        last = b
    matches = list(re.finditer(r"\w+|[^\w\s]", text))
    offsets = [list(m.span()) for m in matches]
    tags = [
        next(
            (("B-" if a == i else "I-") + t for a, b, t in entities if a <= i < j <= b),
            "O",
        )
        for i, j in offsets
    ]
    row = dict(
        text=text,
        entities=entities,
        tokens=[m.group() for m in matches],
        offsets=offsets,
        bio=tags,
    )
    if decode(row, tags) != entities:
        raise ValueError("Граница внутри токена")
    return row


def counts(gold, pred):
    a, b = map(lambda x: set(map(tuple, x)), (gold, pred))
    return len(a & b), len(b - a), len(a - b)


def prf(tp, fp, fn):
    return tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn)
