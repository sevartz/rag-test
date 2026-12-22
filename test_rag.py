import json
import unittest

from rag import ROOT, UNKNOWN, Generator, Search, grounded, literal_match


class AuditTests(unittest.TestCase):
    def test_known_answers_are_retrievable(self):
        search = Search(ROOT / "data/site-lab.jsonl")
        self.assertTrue(all(500 <= len(p["text"]) <= 1000 for p in search.parts))
        for case in json.loads((ROOT / "data/cases.json").read_text()):
            hits = search.retrieve(case["question"])
            self.assertEqual(len(hits), 4)
            if case["expected"]:
                self.assertRegex(" ".join(h["text"] for h in hits).lower(), case["expected"])

    def test_keep_separate_refund_deadline(self):
        corpus = (ROOT / "data/site-lab.jsonl").read_text()
        self.assertIn("Пропорциональный возврат мы перечисляем в течение четырнадцати (14) дней", corpus)
        self.assertIn("отказаться от Подписки в течение 23 дней", corpus)

    def test_missing_error_code(self):
        search = Search(ROOT / "data/site.jsonl")
        hits = search.retrieve("Что делать при E99999 в Sota VPN?")
        self.assertEqual(grounded(None, "E99999", hits), UNKNOWN)

    def test_literal_values(self):
        self.assertIsNone(literal_match("119 дней", "19"))
        self.assertIsNone(literal_match("shop@service.example", "hop@service.example"))
        self.assertTrue(literal_match("За 19 дней.", "19"))

    def test_digit_and_word_equivalence(self):
        class Checker(Generator):
            def __init__(self):
                pass

            def generate(self, messages, max_tokens):
                return "YES"

        checker = Checker()
        self.assertTrue(checker.supports("Сколько?", "8 лет", "Восемь лет"))
        self.assertFalse(checker.supports("Сколько?", "8 лет", "18 лет"))

    def test_wrong_citation(self):
        class Model:
            def __call__(self, question, hits):
                return "C0002 | Красная площадь."

            def supports(self, question, answer, passage):
                return "Красная площадь" in passage

        hits = [
            {"text": "Рядом Красная площадь.", "title": "План", "score": 5, "id": "C0001"},
            {"text": "Музей", "title": "План", "score": 4, "id": "C0002"},
        ]
        self.assertEqual(grounded(Model(), "Какая площадь рядом?", hits), "Красная площадь. [C0001]")


if __name__ == "__main__":
    unittest.main()
