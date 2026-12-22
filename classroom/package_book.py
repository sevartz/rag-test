"""Validate the saved search and package the current classroom run."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from book_rag import ROOT, find_fact, index_book, read_book

FILES = ['README.md', 'book.md', 'CHANGES.md', 'cases.json', 'RESULTS.md',
         'retrieval.jsonl', 'volume.json', 'book_rag.py', 'rag.py',
         'requirements.txt', 'package_book.py', 'evaluate_mlx.py']


def cell(value):
    return str(value).replace('|', '｜').replace('\n', ' ')


def main():
    book = ROOT / 'book.md'
    search = index_book(book)
    sizes = [len(part['text']) for part in search.parts]
    volume = sum(len(row['text']) for row in read_book(book))
    if volume < 150000 or not 500 <= min(sizes) <= max(sizes) <= 1000:
        raise ValueError('Проверьте объём книги и размер фрагментов.')
    cases = json.loads((ROOT / 'cases.json').read_text(encoding='utf-8'))
    if len(cases) != 12 or sum(bool(c['expected']) for c in cases) != 10:
        raise ValueError('Нужно десять изменений и два вопроса без ответа.')
    files = FILES.copy()
    evaluation = ROOT / 'evaluation.jsonl'
    if evaluation.exists():
        files.append(evaluation.name)
    table = []
    for name in ['retrieval.jsonl', 'evaluation.jsonl']:
        if name not in files:
            continue
        records = [json.loads(line) for line in (ROOT / name).read_text(encoding='utf-8').splitlines()]
        for case, record in zip(cases, records, strict=True):
            hits = search.retrieve(case['question'])
            if (case['id'] != record['id'] or case['question'] != record['question']
                    or record['hits'] != hits or not 3 <= len(hits) <= 5):
                raise ValueError(f'Устарел журнал {name}, повторите проверку.')
        if name == 'retrieval.jsonl':
            found = sum(bool(find_fact(c, r['hits'])) for c, r in zip(cases, records))
            table = ['| Вопрос | Глава | Позиция факта | Фрагменты и оценки BM25 |', '|---|---|---|---|']
            for case, record in zip(cases, records):
                ranks = [str(i) for i, h in enumerate(record['hits'], 1) if find_fact(case, [h])]
                scores = ', '.join(f"{h['id']} ({h['score']:.4f})" for h in record['hits'])
                table.append(f"| {cell(case['question'])} | {case.get('chapter', 'Ответ отсутствует')} | {', '.join(ranks) or '—'} | {scores} |")
    report = ['# Проверка учебной книги SotaVPN', '',
              f'Книга содержит {volume} знаков основного текста. В индексе {len(sizes)} фрагментов длиной от {min(sizes)} до {max(sizes)} знаков.',
              f'Изменённый факт найден в первых четырёх фрагментах для {found} из 10 вопросов.',
              'В некоторых разделах встречаются исходные значения. Вопросы уточняют, по какому источнику отвечать.', '']
    if evaluation.exists():
        known = [r for r in records if r['expected']]
        unknown = [r for r in records if not r['expected']]
        baseline = sum(r['baseline_ok'] for r in known)
        drafts = sum(bool(re.search(
            r"(?<![\w.])(?:" + r["expected"] + r")(?!\w)",
            r["trace"].get("draft", "").split("|", 1)[-1], re.I
        )) for r in known)
        correct = sum(r['rag_ok'] for r in known)
        refusals = sum(r['rag_ok'] for r in unknown)
        report.extend([
            f"Модель прогона — {cell(records[0]['model'])}. [Полный журнал](evaluation.jsonl)", '',
            f"- Без RAG учебное значение встретилось в {baseline} из 10 ответов.",
            f"- С RAG до проверки ссылок модель назвала учебное значение в {drafts} из 10 ответов.",
            f"- С RAG учебное значение и ссылка на фрагмент с ним совпали в {correct} из 10 ответов.",
            f"- На два вопроса без данных система корректно отказалась отвечать в {refusals} из 2 случаев.", '',
            "Каждый вопрос задан в отдельном контексте. В первом режиме модель видит только вопрос и краткую инструкцию. "
            "Во втором она получает четыре фрагмента, затем система проверяет подтверждение и при необходимости запрашивает цитату. "
            "Журнал сохраняет исходный ответ модели в поле trace.draft и итог проверки в rag. "
            "Совпадение с учебной правкой проверяется по шаблону из cases.json. "
            "Это проверка конкретных замен на фиксированных вопросах.", '',
            '| Вопрос | Учебное значение | Без RAG | С RAG до проверки | С RAG после проверки | Совпадение с RAG |',
            '|---|---|---|---|---|---|',
        ])
        for record in records:
            expected = record.get('modified', 'Нет данных')
            result = 'Да' if record['rag_ok'] else 'Нет'
            report.append(f"| {cell(record['question'])} | {cell(expected)} | {cell(record['baseline'])} | {cell(record['trace'].get('draft', '—'))} | {cell(record['rag'])} | {result} |")
    else:
        report.append('Для сравнения ответов и проверки двух отказов требуется прогон через API.')
    report.extend(['', '## Результаты поиска', '', *table, '', '[Полный журнал поиска](retrieval.jsonl)', ''])
    (ROOT / 'RESULTS.md').write_text('\n'.join(report), encoding='utf-8')
    target = ROOT.parent / 'sota-rag-book.zip'
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        with ZipFile(tmp, 'w', ZIP_DEFLATED) as archive:
            for name in files:
                archive.write(ROOT / name, 'sota-rag-book/' + name)
    Path(tmp.name).replace(target)
    print(target)


if __name__ == '__main__':
    main()
