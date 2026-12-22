"""Search and evaluate the assembled classroom book."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from rag import Generator, Search, UNKNOWN, evaluate, grounded

ROOT = Path(__file__).resolve().parent


def read_book(path):
    text = path.read_text(encoding="utf-8")
    headings = list(re.finditer(r'^## (\d{2}\. [^\n]+)$', text, re.M))
    rows = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        sections = list(re.finditer(
            r'^### ([^\n]+)\n\n<!-- source: [^\n]+ -->\n',
            text[heading.end():end],
            re.M,
        ))
        chapter = text[heading.end():end]
        for i, section in enumerate(sections):
            limit = sections[i + 1].start() if i + 1 < len(sections) else len(chapter)
            body = chapter[section.end():limit].strip()
            if body:
                rows.append({'source': heading[1], 'title': section[1], 'text': body})
    if not rows:
        raise ValueError(f'В книге нет глав: {path}')
    return rows


def index_book(path):
    rows = read_book(path)
    indexed = []
    short_parts = {}
    for row in rows:
        text = f'{row["title"]}. {row["text"]}'
        if len(re.sub(r'\s+', ' ', text)) < 500:
            short_parts.setdefault(row['source'], []).append(text)
        else:
            indexed.append({**row, 'text': text})
    for chapter, parts in short_parts.items():
        text = '\n\n'.join(parts)
        if len(re.sub(r'\s+', ' ', text)) < 500:
            for row in indexed:
                if row['source'] == chapter:
                    row['text'] += '\n\n' + text
                    break
            else:
                raise ValueError(f'В главе меньше 500 знаков: {chapter}')
        else:
            indexed.append({'source': chapter, 'title': chapter, 'text': text})
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'book.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in indexed), encoding='utf-8')
        return Search(path)


def find_fact(case, hits):
    if not case['expected']:
        return None
    pattern = r'(?<![\w.])(?:' + case['expected'] + r')(?![\w])'
    return any(hit['source'] == case['chapter'] and re.search(pattern, hit['text'], re.I) for hit in hits)


def audit(search, cases, output):
    if not all(500 <= len(part['text']) <= 1000 for part in search.parts):
        raise ValueError('Есть фрагменты за пределами 500–1000 знаков')
    with output.open('w', encoding='utf-8') as file:
        for case in cases:
            hits = search.retrieve(case['question'])
            record = {'id': case['id'], 'question': case['question'], 'hits': hits,
                      'retrieved_fact': find_fact(case, hits)}
            file.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(case['id'], record['retrieved_fact'], [(h['id'], h['source'], h['score']) for h in hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question', nargs='?')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit', action='store_true', help='Проверить поиск без API')
    mode.add_argument('--generate', action='store_true', help='Отправить найденные фрагменты в LLM API')
    mode.add_argument('--evaluate', action='store_true', help='Сравнить ответы API по всем 12 вопросам')
    args = parser.parse_args()
    if args.audit or args.evaluate:
        if args.question:
            parser.error('Режим проверки использует вопросы из cases.json')
    elif not args.question:
        parser.error('Укажите вопрос, --audit или --evaluate')
    search = index_book(ROOT / 'book.md')
    if args.audit or args.evaluate:
        cases = json.loads((ROOT / 'cases.json').read_text(encoding='utf-8'))
        if args.audit:
            audit(search, cases, ROOT / 'retrieval.jsonl')
        else:
            evaluate(Generator(), search, cases, ROOT / 'evaluation.jsonl')
        return
    hits = search.retrieve(args.question)
    if args.generate:
        print(grounded(Generator(), args.question, hits))
        return
    if not hits:
        print(UNKNOWN)
    for hit in hits:
        print(f'[{hit["id"]}] {hit["score"]:.4f} · {hit["source"]} · {hit["title"]}\n{hit["text"]}\n')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
