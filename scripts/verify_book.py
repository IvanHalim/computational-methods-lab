"""Check catalog order, chapter sources, captured figures, fragment targets and offline assets."""

import base64
import hashlib
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.figures = []
        self.nav = []
        self.in_nav = False
        self.notebook_digest = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("name") == "cml-notebook-sha256":
            self.notebook_digest = attrs.get("content")
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "nav":
            self.in_nav = True
        if tag not in {"a", "script", "link", "img", "iframe", "source"}:
            return
        target = attrs.get("href") or attrs.get("src")
        if not target:
            return
        if self.in_nav and tag == "a":
            self.nav.append(target)
        if tag == "img" and target.startswith("data:image/png;base64,"):
            self.figures.append(base64.b64decode(target.split(",", 1)[1]))
        else:
            self.links.append((tag, target))

    def handle_endtag(self, tag):
        if tag == "nav":
            self.in_nav = False


def main():
    book = ROOT / "book"
    catalog = json.loads((ROOT / "docs/notebook_catalog.json").read_text(encoding="utf-8"))
    names = [Path(name).with_suffix(".html").name for name, _ in catalog]
    pages = {}
    for path in sorted(book.glob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        pages[path.name] = page
    issues = []
    if set(pages) != {"index.html", *names}:
        issues.append("Book inventory differs from catalog")
    index_chapters = [raw for tag, raw in pages["index.html"].links if tag == "a" and raw in names]
    if index_chapters != names:
        issues.append("Index chapter order differs from catalog")
    figure_count = 0
    for name, page in pages.items():
        for tag, raw in page.links:
            url = urlsplit(raw)
            if url.scheme in {"http", "https"} or url.netloc:
                if tag != "a":
                    issues.append(f"{name}: external asset {raw}")
                continue
            if url.scheme in {"data", "mailto"}:
                continue
            target = (book / unquote(url.path)).resolve() if url.path else book / name
            if not target.is_file():
                issues.append(f"{name}: missing {raw}")
            elif url.fragment and target.parent == book and target.name in pages:
                if unquote(url.fragment) not in pages[target.name].ids:
                    issues.append(f"{name}: missing fragment {raw}")
        if name not in names:
            continue
        i = names.index(name)
        filename = catalog[i][0]
        expected_nav = [
            "index.html",
            *names[max(0, i - 1) : i],
            *names[i + 1 : i + 2],
            f"../notebooks/{filename}",
        ]
        if page.nav != expected_nav:
            issues.append(f"{name}: navigation differs: {page.nav}")
        if ("script", "assets/mathjax/tex-svg-full.js") not in page.links:
            issues.append(f"{name}: missing local formula renderer")
        raw = (ROOT / "notebooks" / filename).read_text(encoding="utf-8")
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != page.notebook_digest:
            issues.append(f"{name}: exported chapter is stale for {filename}")
        nb = json.loads(raw)
        outputs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"]]
        originals = [
            base64.b64decode("".join(o["data"]["image/png"]))
            for o in outputs
            if "image/png" in o.get("data", {})
        ]
        if Counter(originals) != Counter(page.figures):
            issues.append(f"{name}: embedded PNGs differ from executed notebook")
        figure_count += len(page.figures)
    report = {
        "pages": len(pages),
        "expected_pages": len(catalog) + 1,
        "embedded_figures": figure_count,
        "navigation_and_fragments_checked": True,
        "executed_notebook_digests_checked": True,
        "issues": issues,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts/html_integrity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
