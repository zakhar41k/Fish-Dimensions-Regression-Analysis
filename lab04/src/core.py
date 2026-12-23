import re

TYPES = [
    "ИМЯ",
    "ДАТА",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИДЕНТИФИКАТОР",
    "МЕСТО",
    "ОРГАНИЗАЦИЯ",
    "ВОЗРАСТ",
]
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
    prev = None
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
    row = {
        "text": text,
        "entities": entities,
        "tokens": [m.group() for m in matches],
        "offsets": offsets,
        "bio": tags,
    }
    if decode(row, tags) != entities:
        raise ValueError("Граница внутри токена")
    return row


def counts(gold, pred):
    a, b = (set(map(tuple, x)) for x in (gold, pred))
    return len(a & b), len(b - a), len(a - b)


def prf(tp, fp, fn):
    return tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn)


PATTERNS = {
    "ПОЧТА": r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "ТЕЛЕФОН": r"(?<!\w)(?:\+7|8)[ -]?(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\w)",
    "ИДЕНТИФИКАТОР": r"\bполис \d{4} \d{6}\b",
}


def rules(text):
    return sorted(
        [m.start(), m.end(), t]
        for t, p in PATTERNS.items()
        for m in re.finditer(p, text, re.IGNORECASE)
    )


def mask(text, spans):
    merged = []
    for a, b, t in sorted(spans):
        if not (0 <= a < b <= len(text) and t in TYPES):
            raise ValueError("Недопустимый диапазон")
        if merged and a < merged[-1][1]:
            old = merged[-1]
            old[1] = max(old[1], b)
            if old[2] != t:
                old[2] = "СКРЫТО"
        else:
            merged.append([a, b, t])
    for a, b, t in reversed(merged):
        text = text[:a] + f"[{t}]" + text[b:]
    return text
