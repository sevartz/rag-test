"""Collect public SotaVPN pages and import local text exports."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
SITEMAP = "https://sotavpn.ws/ru-sitemap.xml"
POLICY_PATHS = {"/ru/policies", "/ru/privacy-policy", "/ru/terms-of-service"}


def public_url(url):
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc == "sotavpn.ws"


def fetch(url):
    if not public_url(url):
        raise ValueError(f"Outside the public site: {url}")
    request = Request(url, headers={"User-Agent": "SotaVPN-RAG-Classroom/1.0"})
    with urlopen(request, timeout=15) as result:
        if not public_url(result.url):
            raise ValueError(f"Redirect outside the public site: {url}")
        return result.read(4_000_000)


def website():
    sitemap = ElementTree.fromstring(fetch(SITEMAP))
    urls = list(dict.fromkeys(el.text.strip() for el in sitemap.findall("{*}url/{*}loc") if el.text))
    selected = [url for url in urls if urlsplit(url).path in POLICY_PATHS]
    if {urlsplit(url).path for url in selected} != POLICY_PATHS:
        raise ValueError("Some policy pages are missing from the sitemap")
    rows, failures = [], []
    for url in selected:
        try:
            page = BeautifulSoup(fetch(url), "html.parser")
            node = page.find("main") or page.find("article") or page.body
            if node is None:
                raise ValueError("No body")
            for tag in node.select("script, style, nav, header, footer, noscript, svg, [hidden]"):
                tag.decompose()
            heading = node.find("h1") or page.title
            title = heading.get_text(" ", strip=True) if heading else url
            content = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if not content:
                raise ValueError("Empty body")
            rows.append({"kind": "site", "source": url, "title": title, "text": content})
        except (OSError, ValueError) as error:
            failures.append({"source": url, "error": str(error)})
    return rows, failures, len(selected)


def quick_replies(paths):
    rows = {}
    for path in paths:
        product, code, body = "", None, []
        for line in path.read_text().splitlines() + ["# END"]:
            h = re.match(r"^(#{1,3})\s+(.+)$", line)
            if h:
                if code and body:
                    content = "\n".join(body).strip()
                    if content:
                        rows[code] = {"kind": "quick", "source": f"quick:{path.name}#{code}",
                                      "title": f"/{code}", "text": content}
                code, body = None, []
                label = h[2].strip()
                if h[1] in ("#", "##") and re.match(r"^(SotaVPN|Faygo|GLOBAL)(?:\s*\(|\s*$|\s+VPN)", label, re.I):
                    product = label.split()[0].casefold()
                elif h[1] == "###" and product == "sotavpn":
                    match = re.match(r"[`/]([^\s`]+)", label)
                    code = match[1] if match else None
            elif code:
                body.append(line)
    return list(rows.values())


def imports(path, kind):
    if not path:
        return []
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [{"kind": kind, "source": str(row["source"]), "title": str(row["title"]),
             "text": row["text"].strip()} for row in entries if row["text"].strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


    Path(file.name).replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-site", action="store_true")
    parser.add_argument("--quick", type=Path, action="append", default=[])
    parser.add_argument("--chats", type=Path)
    parser.add_argument("--tickets", type=Path)
    args = parser.parse_args()
    site_path = ROOT / "data/site.jsonl"
    if args.fetch_site:
        site, failures, listed = website()
        if failures or len(site) != listed:
            raise SystemExit(f"Incomplete website snapshot: {failures}")
        write_rows(site_path, site)
        info = {"listed": listed, "downloaded": len(site), "failures": failures,
                "collected_at_utc": datetime.now(timezone.utc).isoformat()}
        (ROOT / "data/site-collection.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    if args.quick:
        write_rows(ROOT / "private/quick.jsonl", quick_replies(args.quick))
    for path, kind in ((args.chats, "chat"), (args.tickets, "ticket")):
        if path:
            write_rows(ROOT / f"private/{kind}.jsonl", imports(path, kind))
    rows = []
    sources = [(site_path, "site")]
    for kind in ("quick", "chat", "ticket", "notes"):
        sources.append((ROOT / f"private/{kind}.jsonl", kind))
    for path, kind in sources:
        if path.exists():
            rows.extend(imports(path, kind))
    write_rows(ROOT / "private/corpus.jsonl", rows)
    print(dict(Counter(row["kind"] for row in rows)))
    if args.fetch_site:
        print(info)


if __name__ == "__main__":
    main()
