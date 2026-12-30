"""Validate the rendered tree using only the standard library."""
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
import os
import re
import sys
from urllib.parse import urlsplit, unquote
from xml.etree import ElementTree as ET

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
GIT_FILE = re.compile(r"/xzhang2523-c/libmoon/(?:blob|tree)/(?:main|[a-f0-9]{40})/(.*)")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = set()
        self.links = set()
        self.math = 0
        self.footer = False
        self.canonicals = []
        self.descriptions = []
        self.language = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "html":
            self.language = attrs.get("lang")
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonicals.append(attrs.get("href", ""))
        if tag == "meta" and attrs.get("name") == "description":
            self.descriptions.append(attrs.get("content", "").strip())
        if attrs.get("id"):
            self.targets.add(attrs["id"])
        if "math" in attrs.get("class", "").split():
            self.math += 1
        key = "href" if tag in {"a", "link"} else "src"
        if attrs.get(key):
            self.links.add(attrs[key])

    def handle_data(self, text):
        if "Copyright 2024–∞, Xiaoyuan Zhang and contributors." in text:
            self.footer = True


def check_discovery(folder, pages, errors):
    root = pages[folder / "index.html"].canonicals
    if len(root) != 1 or not root[0].startswith("https://") or not root[0].endswith("/"):
        errors.add("Expected a canonical HTTPS version root on the homepage")
        return
    expected = set()
    for path, page in pages.items():
        name = path.relative_to(folder).as_posix()
        if name == "search.html":
            continue
        url = root[0] if name == "index.html" else root[0] + name
        expected.add(url)
        if page.canonicals != [url]:
            errors.add(f"Incorrect canonical link on {name}")
    sitemap = ET.parse(folder / "sitemap.xml")
    locations = [node.text for node in sitemap.findall("{*}url/{*}loc")]
    if len(locations) != len(expected) or set(locations) != expected:
        errors.add("Sitemap must include each canonical documentation URL exactly once")
    summaries = set()
    for name in ("index", "guide/psl", "guide/mobo", "guide/morl", "guide/learning", "start/zh"):
        page = pages[folder / f"{name}.html"]
        if len(page.descriptions) != 1 or not page.descriptions[0] or page.descriptions[0] in summaries:
            errors.add(f"Expected a unique page description on {name}")
        summaries.update(page.descriptions)
        if not any(url.startswith("https://github.com/xzhang2523-c/libmoon/") or
                   url == "https://github.com/xzhang2523-c/libmoon" for url in page.links):
            errors.add(f"Missing link to the public repository on {name}")
    if pages[folder / "start/zh.html"].language != "zh-CN":
        errors.add("Missing Chinese language declaration on start/zh")


def check(folder):
    errors, pages, assets = set(), {}, set()
    for path in folder.rglob("*.html"):
        page = Page()
        page.feed(path.read_text(encoding="utf8"))
        pages[path] = page
        if not page.footer:
            errors.add(f"Missing copyright on {path.name}")
    check_discovery(folder, pages, errors)
    edges = defaultdict(set)
    for p, page in pages.items():
        for url in page.links:
            if "&amp;" in url:
                errors.add(f"{p.name}: double-escaped URL {url}")
            u = urlsplit(url)
            target = unquote(u.path)
            if u.netloc or u.scheme:
                match = GIT_FILE.fullmatch(target) if u.netloc == "github.com" else None
                if match and not (ROOT / match[1]).exists():
                    errors.add(f"Unknown repository path: {match[1]}")
                continue
            dest = Path(os.path.normpath(p.parent / target)) if target else p
            if dest in pages:
                edges[p].add(dest)
                if u.fragment and unquote(u.fragment) not in pages[dest].targets:
                    errors.add(f"{p.name}: unknown anchor {url}")
            elif not dest.is_file():
                errors.add(f"{p.name}: missing file {url}")
            else:
                assets.add(dest)
    reachable, todo = set(), [folder / "index.html"]
    while todo:
        p = todo.pop()
        if p not in reachable:
            reachable.add(p)
            todo.extend(edges[p] - reachable)
    expected = {p.relative_to(DOCS).with_suffix(".html") for p in DOCS.rglob("*.rst")}
    for group, pattern in (("academic", "*.md"), ("docs", "*.md"), ("results", "*.md"), ("examples", "*.py")):
        for p in (ROOT / group).rglob(pattern):
            expected.add(Path("catalog") / p.relative_to(ROOT).with_suffix(".html"))
    for p in expected:
        if folder / p not in reachable:
            errors.add(f"Unreachable page {p}")
    for p in pages:
        if p.name != "search.html" and p not in reachable:
            errors.add(f"Orphan page {p}")
    for name in ("catalog/project/metrics.html", "catalog/academic/finite.html", "catalog/methods/pmgda.html"):
        if not pages[folder / name].math:
            errors.add(f"Missing math in {name}")
    overview = pages[folder / "catalog/project/overview.html"]
    for doc in (ROOT / "docs/problems").glob("*.md"):
        target = folder / "catalog/docs/problems" / doc.with_suffix(".html").name
        if target not in pages or not pages[target].math:
            errors.add(f"Missing problem formulas in {doc.name}")
        for section in doc.read_text(encoding="utf8").split("\n## ")[1:]:
            name, _, body = section.partition("\n")
            if "\n**PS**" not in body and "\n**PF**" not in body:
                continue
            if not all(token in body for token in ("\n**PS**", "\n**PF**", "\n$$")):
                errors.add(f"Incomplete problem definition for {name}")
            slug = name.lower().replace(" ", "-")
            if f"../docs/problems/{doc.stem}.html#{slug}" not in overview.links:
                errors.add(f"Missing problem link for {name}")
    if errors:
        raise SystemExit("\n".join(sorted(errors)))
    print(f"PASS {len(pages)} HTML files, {len(assets)} linked assets, "
          f"{sum(page.math for page in pages.values())} math elements")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
