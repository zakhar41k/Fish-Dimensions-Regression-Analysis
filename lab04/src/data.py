import json
import random
import string
from pathlib import Path

from .core import TYPES, annotate

SEED = 4206
# Каждая строка задаёт отдельную группу.
FORMS = [
    "Приём {1}. {0}, {7}. Адрес — {5}.",
    "{6}. Карта пациента {4}, тел. {2}, почта {3}.",
    "Связь с пациентом {0} через {3}. Осмотр {1} в {6}.",
    "Из {5} поступил звонок {2}. Возраст — {7}. Документ {4}.",
    "Выписка {1}\n{6}\n{5}\nКонтакт {2}.",
    "Регистрация на имя {0}. Возраст {7}, {4}. E-mail {3}.",
    "Заявка {4} от {1}. Ответить на {3} или позвонить {2}.",
    "{0} ({7}). Место проживания — {5}. Направившая организация — {6}.",
    "Повторно {1} — {0}. Запись по {2}. Указан {4}.",
    "{6}, {5}. Для связи {3}. Пациенту {7}.",
    "Контроль через {n} дней. Пульс в норме.",
    "Доза {n} мг. Признаков отёка нет.",
    # validation
    "Осмотрен пациент {0}, {7}, из {5}. Номер для связи {2}.",
    "Дата анализа {1}. Код {4}. Отправитель {6}, адрес почты {3}.",
    "Давление в норме. ЧСС {n} в минуту.",
    # test
    "{1} назначена консультация. Пациент — {0}. Контакты {3}, {2}.",
    "Направление в {6}. Регион {5}. В анкете {4}, возраст {7}.",
    "Температура нормальная. Глюкоза {n} ммоль/л.",
]


def generate():
    rng = random.Random(SEED)
    for g, form in enumerate(FORMS):
        split = "train" if g < 12 else "val" if g < 15 else "test"
        for i in range(16):
            k = g * 16 + i
            stem = rng.choice(
                [
                    "Тестов",
                    "Макетов",
                    "Примеров",
                    "Шаблонов",
                    "Образцов",
                    "Черновиков",
                    "Синтезов",
                    "Нулев",
                ]
            )
            d = rng.randint(1, 28)
            age = rng.choice([26, 38, 47, 56, 68, 77, 85, 96])
            values = [
                [
                    stem + " И. П.",
                    stem + "-Пробин Ян",
                    "Ян " + stem,
                    stem + "а Яна",
                    stem + "\nИвана",
                ][i % 5],
                [f"{d:02}.03.2026", f"{d} мая 2025", f"2026-02-{d:02}"][i % 3],
                ["+7 (000) 000-", "8 000 000 ", "+7\n000 000-", "+7000000"][i % 4]
                + f"{k // 100:02}"
                + ("-" if i % 4 != 3 else "")
                + f"{k % 100:02}",
                f"case-{k}@example.org" if i % 2 else f"lab.{k}+a@example.com",
                [f"полис 0000 {k:06}", f"ТЕСТ-{k:05}", f"карта № УЧ{k:04}"][i % 3],
                rng.choice(
                    [
                        "г. Тестоград",
                        "с. Пробное",
                        "Макетск",
                        "Ново-Учебное",
                        "пос. Синтетический",
                    ]
                ),
                rng.choice(
                    [
                        "ГБУЗ «Учебная больница»",
                        "Центр «Макет»",
                        "Клиника Тест-Мед",
                        "НПЦ «Пример»",
                    ]
                ),
                f"{age} лет" if i % 2 else f"{age} г.",
            ]
            text = ""
            entities = []
            for lit, field, _, _ in string.Formatter().parse(form):
                text += lit
                if field == "n":
                    text += str(i + (60 if g == 14 else 2))
                elif field is not None:
                    j = int(field)
                    a = len(text)
                    text += values[j]
                    entities.append([a, len(text), TYPES[j]])
            yield dict(id=k, group=g, split=split, **annotate(text, entities))


if __name__ == "__main__":
    rows = list(generate())
    assert len({r["text"] for r in rows}) == len(rows)
    Path("data/corpus.jsonl").write_bytes(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    )
