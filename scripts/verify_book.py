"""Check the HTML reading edition for broken local links and remote assets."""

from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"a", "script", "link", "img"}:
            target = attrs.get("href") or attrs.get("src")
            if target:
                self.links.append((tag, target))


def main():
    broken, remote = [], []
    pages = sorted((ROOT / "book").glob("*.html"))
    for page in pages:
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        for tag, raw in parser.links:
            url = urlsplit(raw)
            if raw.startswith(("#", "data:", "mailto:")):
                continue
            if url.scheme in {"https", "http"}:
                if tag != "a":
                    remote.append([page.name, raw])
            elif url.path and not (page.parent / unquote(url.path)).exists():
                broken.append([page.name, raw])
    expected = len(json.loads((ROOT / "docs/notebook_catalog.json").read_text())) + 1
    report = {
        "pages": len(pages),
        "expected_pages": expected,
        "broken_links": broken,
        "remote_assets": remote,
        "browser_rendering_tested": False,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts/html_integrity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))
    if broken or remote or len(pages) != expected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
