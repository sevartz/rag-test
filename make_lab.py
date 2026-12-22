"""Build the modified copy used only for the classroom evaluation."""
import json
import re

from collect import ROOT, write_rows

FACTS = [
    ("operator", r"Cat Connect Oy", "Sota Example Oy", "Cat Connect Oy", "Sota Example Oy", "Какая компания является оператором персональных данных по политике конфиденциальности Sota VPN?", "sota example oy"),
    ("street", r"Sturenkatu", "Esimerkkikatu", "Sturenkatu", "Esimerkkikatu", "На какой улице находится юридический адрес оператора, указанный в политике конфиденциальности Sota VPN?", "esimerkkikatu"),
    ("account-retention", r"\b12 (?=месяцев после окончания подписки)", "19 ", "12 месяцев", "19 месяцев", "Через сколько месяцев неактивности после окончания подписки удаляют аккаунт?", "19"),
    ("accounting", r"десять лет с конца финансового года", "восемь лет с конца финансового года", "10 лет", "8 лет", "Сколько лет хранят бухгалтерские книги с конца финансового года по политике конфиденциальности?", "восемь|8"),
    ("support-retention", r"\b90 (?=дней после закрытия обращения)", "125 ", "90 дней", "125 дней", "Сколько дней хранят данные поддержки клиентов после закрытия обращения?", "125"),
    ("withdrawal", r"четырнадцати \(14\) дней(?= с момента её оформления)|14 дней(?= уведомите| и при этом)", "23 дней", "14 дней", "23 дня", "В течение скольких дней можно отказаться от подписки Sota VPN по условиям договора?", "23"),
    ("court", r"суд Хельсинки", "суд Тампере", "Окружной суд Хельсинки", "Окружной суд Тампере", "В какой окружной суд подаются «иные иски» по разделу о спорах в условиях Sota VPN?", "тампере"),
    ("email", r"support@sotavpn\.com", "support@sota-example.invalid", "support@sotavpn.com", "support@sota-example.invalid", "Какой электронный адрес указан для вопросов защиты персональных данных Sota VPN?", "support@sota-example[.]invalid"),
    ("status", r"sotastatus\.com", "status.sota-example.invalid", "sotastatus.com", "status.sota-example.invalid", "Какой домен указан в строке «Статус Сервиса» в контактах условий использования?", "status[.]sota-example[.]invalid"),
    ("language", r"Мы рассматриваем обращения на английском языке", "Мы рассматриваем обращения на испанском языке", "английский", "испанский", "На каком основном языке рассматривают обращения по Закону о цифровых услугах в разделе «Контакты»?", r"испанск\w*"),
]

UNKNOWN = [
    ("unknown-dog", "Как зовут собаку автора политики конфиденциальности Sota VPN?"),
    ("unknown-office", "Какого цвета кофемашина в офисе команды поддержки Sota VPN?"),
]


def main():
    rows = [json.loads(line) for line in (ROOT / "data/site.jsonl").read_text().splitlines()]
    cases = []
    for key, pattern, replacement, before, after, question, expected in FACTS:
        sources = {}
        for row in rows:
            row["text"], count = re.subn(pattern, replacement, row["text"])
            row["title"] = re.sub(pattern, replacement, row["title"])
            if count:
                sources[row["source"]] = count
        if not sources:
            raise ValueError(f"No occurrences found for {key}")
        cases.append({"id": key, "question": question, "original": before, "modified": after,
                      "expected": expected, "sources": sources})
    for key, question in UNKNOWN:
        cases.append({"id": key, "question": question, "expected": None})
    write_rows(ROOT / "data/site-lab.jsonl", rows)
    (ROOT / "data/cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(rows)} pages, {sum(len(row['text']) for row in rows)} characters, {len(cases)} cases")


if __name__ == "__main__":
    main()
