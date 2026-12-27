import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from queen_math_curriculum import build_examples


class QueenMathCurriculumTests(unittest.TestCase):
    def test_curriculum_has_grade_1_to_10_and_many_examples(self):
        examples = build_examples()
        self.assertGreaterEqual(len(examples), 700)
        for grade in range(1, 11):
            self.assertTrue(any(f"Уровень: {grade} класс." in item for item in examples), grade)

    def test_examples_are_unique_and_have_question_solution_answer(self):
        examples = build_examples()
        self.assertEqual(len(examples), len(set(examples)))
        for item in examples:
            self.assertIn("Вопрос:", item)
            self.assertIn("Решение:", item)
            self.assertIn("Ответ:", item)

    def test_known_arithmetic_examples_are_present(self):
        examples = build_examples()
        self.assertTrue(any("Сколько будет 11 + 49?" in item and "Ответ: 60" in item for item in examples))
        self.assertTrue(any("Реши уравнение 3x + 2 = 17." in item and "Ответ: x = 5" in item for item in examples))


if __name__ == "__main__":
    unittest.main()
