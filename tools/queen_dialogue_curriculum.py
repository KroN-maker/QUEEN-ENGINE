#!/usr/bin/env python3
"""Generate original Russian learning examples for QUEEN (dedicated CC0-1.0)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ATTRIBUTION = (
    "Original deterministic Russian language, dialogue, context-retention and reasoning "
    "curriculum authored for QUEEN; dedicated to the public domain under CC0 1.0."
)
CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"

def build_examples() -> list[str]:
    rows: list[str] = []
    def add(kind: str, prompt: str, answer: str) -> None:
        rows.append(f"Тип задания: {kind}.\n{prompt}\n{answer}")

    # Conversational forms: greeting, clarification, explanation, uncertainty and repair.
    greetings = [
        ("Привет!", "Привет! Рад общению. Чем могу помочь?"),
        ("Доброе утро!", "Доброе утро! Что будем делать сегодня?"),
        ("Спасибо!", "Пожалуйста! Обращайся, если понадобится помощь."),
        ("До встречи!", "До встречи! Хорошего дня."),
    ]
    for q, a in greetings:
        add("диалог", f"Пользователь: {q}", f"Ответ: {a}")
    for topic, definition in [
        ("искусственный интеллект", "это область информатики, изучающая системы, выполняющие задачи, обычно требующие человеческого интеллекта."),
        ("нейронная сеть", "это вычислительная модель из связанных параметров, которая учится находить закономерности на данных."),
        ("контекст", "это предыдущая часть сообщения или разговора, которая помогает правильно понять текущую фразу."),
        ("обучение", "это изменение параметров модели на основе примеров и ошибки предсказания."),
        ("проверочная выборка", "это данные, которые используют для оценки качества модели и не используют для обновления её весов."),
        ("токен", "это единица текста или данных, которую модель обрабатывает за один шаг."),
    ]:
        add("объяснение понятия", f"Вопрос: Что такое {topic}?", f"Ответ: {topic.capitalize()} {definition}")

    # Context retention: explicit facts followed by a question referring back to them.
    names = ["Аня", "Борис", "Вера", "Глеб", "Даша", "Егор", "Жанна", "Илья"]
    colors = ["синий", "зелёный", "красный", "жёлтый", "фиолетовый", "белый"]
    animals = ["кот", "пёс", "заяц", "лиса", "ёж", "попугай"]
    for i, name in enumerate(names):
        color, animal = colors[i % len(colors)], animals[i % len(animals)]
        add("удержание контекста",
            f"Запомни факты: героя зовут {name}. Его любимый цвет — {color}. У него живёт {animal}.\n"
            "Вопрос: Как зовут героя и какой у него любимый цвет?",
            f"Ответ: Героя зовут {name}, его любимый цвет — {color}.")
        add("удержание контекста",
            f"Контекст: {name} держит дома {animal}.\nВопрос: Какое животное живёт у {name}?",
            f"Ответ: У {name} живёт {animal}.")

    # Reasoning patterns with short, verifiable answers.
    for a in range(2, 21):
        b = (a * 3) % 17 + 2
        add("арифметика с объяснением", f"Вопрос: Сколько будет {a} + {b}?",
            f"Решение: складываем {a} и {b}. Ответ: {a+b}.")
        add("обратная арифметика", f"Вопрос: Если из {a+b} вычесть {a}, какое число останется?",
            f"Решение: {a+b} − {a} = {b}. Ответ: {b}.")
        add("логическая последовательность", f"Вопрос: Продолжи ряд: {a}, {a+2}, {a+4}, ...",
            f"Правило: каждый раз прибавляем 2. Следующее число: {a+6}.")
        add("сравнение", f"Вопрос: Какое число больше: {a} или {b}?",
            f"Ответ: {max(a,b)}, потому что {max(a,b)} больше {min(a,b)}.")

    # Safe response behavior: do not fabricate facts; ask for missing details.
    for q, a in [
        ("Сделай это лучше.", "Уточни, пожалуйста, что именно нужно улучшить."),
        ("Сколько это стоит?", "Уточни, о каком товаре или услуге идёт речь."),
        ("Кто победил вчера?", "Уточни, о каком матче или соревновании ты спрашиваешь."),
        ("Я не понял объяснение.", "Давай разберём ещё раз. Какая часть вызвала трудность?"),
        ("Назови точный факт, которого ты не знаешь.", "Я не должен выдумывать ответ. Лучше проверю данные или честно скажу, что не знаю."),
    ]:
        add("уточнение и честность", f"Пользователь: {q}", f"Ответ: {a}")

    # Stable deduplication makes every generated run byte-for-byte reproducible.
    return list(dict.fromkeys(rows))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    examples = build_examples()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(examples) + "\n", encoding="utf-8")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rel = args.output.name
    manifest["sources"] = [s for s in manifest["sources"] if s.get("path") != rel]
    manifest["sources"].append({
        "path": rel, "license": "CC0-1.0", "attribution": ATTRIBUTION,
        "source_url": CC0_URL,
    })
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"examples": len(examples), "bytes": args.output.stat().st_size,
                      "license": "CC0-1.0", "categories": [
                          "dialogue", "context-retention", "reasoning", "clarification"
                      ]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
