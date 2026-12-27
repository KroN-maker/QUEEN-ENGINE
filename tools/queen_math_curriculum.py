#!/usr/bin/env python3
"""Generate a deterministic, original Russian math curriculum for QUEEN (grades 1-10).

Every example is created from integer arithmetic or exact symbolic identities.
The resulting text is original project-authored material and is marked CC0-1.0.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def qa(topic: str, grade: int, question: str, solution: str, answer: str) -> str:
    return (
        f"Тема: {topic}. Уровень: {grade} класс.\n"
        f"Вопрос: {question}\n"
        f"Решение: {solution}\n"
        f"Ответ: {answer}"
    )


def build_examples() -> list[str]:
    items: list[str] = []

    # Grade 1: counting and single-digit addition/subtraction.
    for n in range(1, 31):
        items.append(qa("счёт и сложение", 1, f"Сколько будет {n} + 1?",
                        f"Следующее натуральное число после {n} — это {n+1}.", str(n+1)))
        items.append(qa("счёт и вычитание", 1, f"Сколько будет {n+1} − 1?",
                        f"Предыдущее число перед {n+1} — это {n}.", str(n)))

    # Grades 1-4: arithmetic, order of operations, measurement and geometry.
    for a in range(11, 51):
        b = (a * 7) % 39 + 11
        items.append(qa("сложение", 2, f"Сколько будет {a} + {b}?",
                        f"Складываем слагаемые: {a} + {b} = {a+b}.", str(a+b)))
        hi, lo = max(a, b), min(a, b)
        items.append(qa("вычитание", 2, f"Вычисли {hi} − {lo}.",
                        f"Из большего числа вычитаем меньшее: {hi} − {lo} = {hi-lo}.", str(hi-lo)))
        items.append(qa("умножение", 3, f"Вычисли {a} × {b}.",
                        f"Умножаем: {a} × {b} = {a*b}.", str(a*b)))
        if b:
            dividend = a * b
            items.append(qa("деление", 3, f"Вычисли {dividend} : {a}.",
                            f"Деление обратно умножению: {dividend} : {a} = {b}.", str(b)))

    for n in range(2, 42):
        x, y = n + 3, n + 8
        items.append(qa("порядок действий", 4, f"Вычисли {n} + 3 × {x}.",
                        f"Сначала умножение: 3 × {x} = {3*x}. Затем сложение: {n} + {3*x} = {n+3*x}.",
                        str(n+3*x)))
        side = n + 2
        items.append(qa("периметр квадрата", 3, f"Сторона квадрата равна {side} см. Найди периметр.",
                        f"Периметр квадрата P = 4a = 4 × {side} = {4*side} см.", f"{4*side} см"))
        items.append(qa("площадь прямоугольника", 4, f"Длина прямоугольника {n+4} см, ширина {n} см. Найди площадь.",
                        f"Площадь S = длина × ширина = {n+4} × {n} = {(n+4)*n} см².",
                        f"{(n+4)*n} см²"))

    # Grades 5-6: fractions, decimals, percentages, ratios, negative numbers.
    for n in range(2, 32):
        den = n + 2
        num = n
        g = math.gcd(num, den)
        rn, rd = num // g, den // g
        items.append(qa("сокращение дробей", 5, f"Сократи дробь {num}/{den}.",
                        f"НОД({num}, {den}) = {g}. Делим числитель и знаменатель на {g}: {num}/{den} = {rn}/{rd}.",
                        f"{rn}/{rd}"))
        base = n * 10
        pct = (n % 8 + 1) * 5
        value = base * pct // 100
        items.append(qa("проценты", 6, f"Найди {pct}% от {base}.",
                        f"{pct}% = {pct}/100. Вычисляем {base} × {pct}/100 = {value}.", str(value)))
        items.append(qa("отрицательные числа", 6, f"Вычисли ({-n}) + {n+5}.",
                        f"Числа разных знаков: вычитаем модули {n+5} − {n} = 5; знак положительный.", "5"))
        dec = n / 10
        items.append(qa("десятичные дроби", 5, f"Вычисли {dec:.1f} + 0,5.".replace(".", ","),
                        f"Складываем десятые: {dec:.1f} + 0,5 = {dec+0.5:.1f}.",
                        f"{dec+0.5:.1f}".replace(".", ",")))

    # Grades 7-8: algebra, linear equations, proportions, powers, coordinates.
    for n in range(2, 42):
        x = n + 3
        rhs = 3*x + n
        items.append(qa("линейные уравнения", 7, f"Реши уравнение 3x + {n} = {rhs}.",
                        f"Переносим {n}: 3x = {rhs} − {n} = {3*x}. Делим на 3: x = {x}.", f"x = {x}"))
        items.append(qa("раскрытие скобок", 7, f"Упрости выражение 2(x + {n}) + 3x.",
                        f"Раскрываем скобки: 2x + {2*n} + 3x. Приводим подобные: 5x + {2*n}.",
                        f"5x + {2*n}"))
        k = n + 1
        items.append(qa("степени", 7, f"Вычисли {k}².",
                        f"Квадрат числа — произведение числа на себя: {k} × {k} = {k*k}.", str(k*k)))
        # A proportional relationship with an exact integer result.
        items.append(qa("пропорции", 8, f"За {n} одинаковых тетрадей заплатили {n*7} рублей. Сколько стоят {n+2} тетради?",
                        f"Цена одной тетради: {n*7} : {n} = 7 рублей. Затем 7 × {n+2} = {7*(n+2)} рублей.",
                        f"{7*(n+2)} рублей"))

    # Grades 8-10: systems, quadratics, roots, functions, geometry, probability, trig.
    for n in range(2, 32):
        root1, root2 = n, n + 2
        b = -(root1 + root2)
        c = root1 * root2
        items.append(qa("квадратные уравнения", 9,
                        f"Реши уравнение x² {b:+d}x + {c} = 0.",
                        f"Подбираем корни с суммой {root1+root2} и произведением {c}: "
                        f"(x − {root1})(x − {root2}) = 0. Поэтому x = {root1} или x = {root2}.",
                        f"x = {root1}; x = {root2}"))
        m = n + 1
        items.append(qa("квадратные корни", 8, f"Вычисли √{m*m}.",
                        f"Квадратный корень — неотрицательное число, квадрат которого равен подкоренному. "
                        f"{m}² = {m*m}, значит √{m*m} = {m}.", str(m)))
        # Function values and slope.
        xval = n - 10
        yval = 2*xval + 3
        items.append(qa("линейные функции", 9, f"Дана функция y = 2x + 3. Найди y при x = {xval}.",
                        f"Подставляем x: y = 2 × ({xval}) + 3 = {yval}.", str(yval)))
        # Pythagorean triples: (3t, 4t, 5t).
        t = n
        items.append(qa("теорема Пифагора", 8,
                        f"Катеты прямоугольного треугольника равны {3*t} и {4*t}. Найди гипотенузу.",
                        f"По теореме Пифагора c² = ({3*t})² + ({4*t})² = {25*t*t}. "
                        f"Так как гипотенуза положительна, c = {5*t}.", f"{5*t}"))
        # Basic probability with equally likely outcomes.
        total = n + 6
        favorable = 2
        items.append(qa("вероятность", 9,
                        f"В коробке {total} одинаково вероятных жетонов, из них 2 красных. "
                        f"Какова вероятность достать красный жетон?",
                        f"Вероятность = число благоприятных исходов / число всех исходов = 2/{total}.",
                        f"2/{total}"))
        # Right-triangle trigonometric ratios on a 3-4-5 triangle.
        items.append(qa("тригонометрия", 10,
                        f"В прямоугольном треугольнике противолежащий катет равен 3, гипотенуза 5. "
                        f"Чему равен синус соответствующего острого угла?",
                        "Синус острого угла равен отношению противолежащего катета к гипотенузе: 3/5.",
                        "3/5"))

    # Explicit definitions and method reminders make the corpus teach concepts too.
    concepts = [
        ("натуральные числа", 5, "Что называют натуральными числами?",
         "Натуральные числа используют при счёте предметов: 1, 2, 3 и так далее.", "1, 2, 3, ..."),
        ("простые числа", 6, "Что такое простое число?",
         "Простое число больше 1 и имеет ровно два положительных делителя: 1 и само число.", "Число с двумя положительными делителями"),
        ("обыкновенная дробь", 5, "Что показывает знаменатель обыкновенной дроби?",
         "Знаменатель показывает, на сколько равных частей разделили целое.", "Количество равных частей целого"),
        ("уравнение", 7, "Что называется решением уравнения?",
         "Решение уравнения — значение переменной, при котором равенство становится верным.", "Значение переменной, обращающее равенство в верное"),
        ("дискриминант", 9, "Как вычислить дискриминант ax² + bx + c = 0?",
         "Для квадратного уравнения дискриминант вычисляют по формуле D = b² − 4ac.", "D = b² − 4ac"),
        ("теорема Пифагора", 8, "Сформулируй теорему Пифагора.",
         "В прямоугольном треугольнике квадрат гипотенузы равен сумме квадратов катетов.", "c² = a² + b²"),
        ("синус", 10, "Что такое синус острого угла прямоугольного треугольника?",
         "Синус равен отношению противолежащего катета к гипотенузе.", "Противолежащий катет / гипотенуза"),
        ("процент", 6, "Что означает один процент?",
         "Один процент — это одна сотая часть целого.", "1/100"),
    ]
    for topic, grade, question, solution, answer in concepts:
        items.append(qa(topic, grade, question, solution, answer))

    # Stable order, exact deduplication.
    return list(dict.fromkeys(items))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    examples = build_examples()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(examples) + "\n", encoding="utf-8")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["sources"].append({
        "path": args.output.name,
        "license": "CC0-1.0",
        "attribution": "Original deterministic educational examples authored for the QUEEN project; dedicated to the public domain under CC0 1.0.",
        "source_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    })
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"examples": len(examples), "output_bytes": args.output.stat().st_size,
                      "grades": list(range(1, 11)), "license": "CC0-1.0"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
