import unittest
from collections import Counter

from src.core import LABELS, TYPES, align, annotate, counts, decode, mask, prf, rules
from src.data import generate


class Lab(unittest.TestCase):
    def test_roundtrip(self):
        for r in generate():
            self.assertEqual(len(r["tokens"]), len(r["bio"]))
            self.assertEqual(decode(r, r["bio"]), r["entities"])
            for tok, (a, b) in zip(r["tokens"], r["offsets"], strict=True):
                self.assertEqual(tok, r["text"][a:b])
        self.assertEqual(decode({"offsets": [[0, 2]]}, ["I-ИМЯ"]), [[0, 2, "ИМЯ"]])

    def test_invalid(self):
        for e in [[[0, 1, "ИМЯ"], [0, 2, "ДАТА"]], [[0, 5, "ИМЯ"]], [[1, 2, "ИМЯ"]]]:
            with self.assertRaises(ValueError):
                annotate("АБ", e)

    def test_split(self):
        rows = list(generate())
        self.assertEqual(rows, list(generate()))
        self.assertGreaterEqual(sum(not r["entities"] for r in rows), 30)
        self.assertEqual(len({r["text"] for r in rows}), len(rows))
        for g in range(18):
            self.assertEqual(len({r["split"] for r in rows if r["group"] == g}), 1)
        c = Counter(e[2] for r in rows for e in r["entities"])
        self.assertTrue(all(c[t] >= 25 for t in TYPES))

    def test_alignment(self):
        self.assertEqual(
            align(["B-ИМЯ", "O"], [None, 0, 0, 1, None, None]),
            [-100, LABELS.index("B-ИМЯ"), -100, 0, -100, -100],
        )

    def test_manual(self):
        a, b, c = [0, 3, "ИМЯ"], [4, 6, "ДАТА"], [4, 5, "ДАТА"]
        self.assertEqual(counts([a, b], [a, c]), (1, 1, 1))
        self.assertEqual(prf(1, 1, 1), (0.5, 0.5, 0.5))

    def test_mask(self):
        s = "Код полис 0000 000000. lab@example.org!"
        self.assertEqual(mask(s, rules(s)), "Код [ИДЕНТИФИКАТОР]. [ПОЧТА]!")
        self.assertEqual(mask("1234567", [[1, 4, "ДАТА"], [3, 6, "ИМЯ"]]), "1[СКРЫТО]7")
