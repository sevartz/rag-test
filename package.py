from pathlib import Path
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED

from rag import ROOT, Search

root = ROOT
cases = [json.loads(line) for line in (root / "data/evaluation.jsonl").read_text().splitlines()]
expected = json.loads((root / "data/cases.json").read_text())
assert len(cases) == 12 and len(expected) == len(cases)
assert all(row["question"] == case["question"] for row, case in zip(cases, expected))
corpus = root / "data/site-lab.jsonl"
source_rows = [json.loads(line) for line in corpus.read_text().splitlines()]
search = Search(corpus)
part_count = len(search.parts)
character_count = sum(len(row["text"]) for row in source_rows)
known = [case for case in cases if case["expected"]]
unknown = [case for case in cases if not case["expected"]]
for case in cases:
    assert case["hits"] == search.retrieve(case["question"])
    assert len(case["hits"]) == 4
    assert all(500 <= len(hit["text"]) <= 1000 for hit in case["hits"])
    assert "baseline" in case and "rag" in case
    for hit in case["hits"]:
        assert hit["source"].startswith("https://sotavpn.ws/")
    for reference in re.findall(r"\[(C\d+)\]", case["rag"]):
        assert reference in {hit["id"] for hit in case["hits"]}


def cell(value):
    return str(value).replace("|", "｜").replace("\n", " ").strip()


def passed(case, field):
    return "Да" if case.get(field) else "Нет"


metrics = {
    "retrieval": sum(c["retrieved_fact"] for c in known),
    "baseline": sum(c["baseline_ok"] for c in known),
    "rag": sum(c["rag_ok"] for c in known),
    "refusal": sum(c["rag_ok"] for c in unknown),
}
lines = [
    "# Проверка учебного RAG",
    "",
    f"Модель прогона — {cases[0].get('model', 'Qwen2.5-3B-Instruct, 4-bit (MLX)')}.",
    "",
    f"Учебная копия содержит {len(source_rows)} страницы SotaVPN, {character_count:,} знаков и {part_count} фрагмента. "
    "Для каждого вопроса модель получала четыре фрагмента с наибольшим BM25. "
    "Для проверки ссылки система искала дословный ответ и запрашивала цитату в пределах тех же фрагментов.",
    "",
    f"- Поиск нашёл изменённый факт в первых четырёх фрагментах в {metrics['retrieval']} из 10 случаев.",
    f"- Без RAG модель воспроизвела учебный факт в {metrics['baseline']} из 10 случаев.",
    f"- С RAG модель воспроизвела учебный факт в {metrics['rag']} из 10 случаев.",
    f"- Для вопросов без ответа правильный отказ получен в {metrics['refusal']} из 2 случаев.",
    "",
    "Критерий для RAG — совпадение числа или строки в ответе и в указанном фрагменте. "
    "Результат показывает, как модель использовала подставленные фрагменты на этих 12 вопросах.",
    "",
    "| Вопрос | Исходный факт | Учебный факт | Без RAG | С RAG | Факт совпал |",
    "|---|---|---|---|---|---|",
]
for case in known:
    row = (case["question"], case["original"], case["modified"], case["baseline"], case["rag"], passed(case, "rag_ok"))
    lines.append("| " + " | ".join(map(cell, row)) + " |")
lines.extend(("", "## Вопросы без ответа", "",
              "| Вопрос | Без RAG | С RAG | Отказ |", "|---|---|---|---|"))
for case in unknown:
    row = (case["question"], case["baseline"], case["rag"], passed(case, "rag_ok"))
    lines.append("| " + " | ".join(map(cell, row)) + " |")
lines.extend(("", "Тексты четырёх фрагментов, их оценки и оба ответа, включая черновик и результат проверки, сохранены в `data/evaluation.jsonl`.", ""))
(root / "RESULTS.md").write_text("\n".join(lines))
manifest = [
    "package.py", "test_rag.py", "README.md", "RESULTS.md", "requirements.txt", "collect.py", "make_lab.py", "rag.py",
    "data/cases.json", "data/evaluation.jsonl", "data/site-collection.json", "data/site.jsonl", "data/site-lab.jsonl",
]
archive = root.parent / "sotavpn-rag-classroom.zip"
assert all(hit["source"] in {row["source"] for row in source_rows} for case in cases for hit in case["hits"])
temp = archive.with_suffix(".zip.tmp")
with ZipFile(temp, "w", ZIP_DEFLATED) as bundle:
    for name in manifest:
        bundle.write(root / name, Path(root.name) / name)
with ZipFile(temp) as bundle:
    assert bundle.testzip() is None
temp.replace(archive)
print(metrics)
print(archive, archive.stat().st_size)
