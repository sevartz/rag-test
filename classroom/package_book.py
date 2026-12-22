"""Validate the saved search and package the current classroom run."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from book_rag import ROOT, find_fact, index_book, read_book

FILES = ['README.md', 'book.md', 'CHANGES.md', 'cases.json', 'RESULTS.md',
         'retrieval.jsonl', 'volume.json', 'book_rag.py', 'rag.py',
         'requirements.txt', 'package_book.py']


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
        report.extend([f"Модель прогона — {cell(records[0]['model'])}. [Полный журнал](evaluation.jsonl)", '',
                       '| Вопрос | Без RAG | С RAG |', '|---|---|---|'])
        for record in records:
            report.append(f"| {cell(record['question'])} | {cell(record['baseline'])} | {cell(record['rag'])} |")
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
