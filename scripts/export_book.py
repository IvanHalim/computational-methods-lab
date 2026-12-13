"""Export executed notebooks into a local HTML reading edition, with local math."""

import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import unquote
import nbformat
from nbconvert import HTMLExporter
from cml import __version__

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "book"
    output.mkdir(exist_ok=True)
    catalog = json.loads((ROOT / "docs" / "notebook_catalog.json").read_text(encoding="utf-8"))
    exporter = HTMLExporter(
        template_name="lab",
        embed_images=True,
        exclude_input_prompt=True,
        exclude_output_prompt=True,
        mathjax_url="",
    )
    items = []
    for i, (filename, title) in enumerate(catalog):
        source = ROOT / "notebooks" / filename
        raw = source.read_text(encoding="utf-8")
        notebook = nbformat.reads(raw, as_version=4)
        if any(
            c.cell_type == "code"
            and c.source.strip()
            and (c.execution_count is None or any(o.output_type == "error" for o in c.outputs))
            for c in notebook.cells
        ):
            raise ValueError(f"Execute {filename} before exporting")
        body, _ = exporter.from_notebook_node(notebook)
        # nbconvert percent-encodes both the href and the literal heading ID.
        # Use the decoded DOM ID so a decoded URL fragment locates its heading.
        body = re.sub(
            r'(<h[1-6]\b[^>]*?\bid=")([^"]*)(")',
            lambda m: m[1] + html.escape(unquote(html.unescape(m[2])), quote=True) + m[3],
            body,
        )
        # All outputs are static PNG/text. Remove remote renderer scripts; local
        # MathJax renders formulas offline, and no widget runtime is required.
        body = re.sub(r"<script\b[^>]*>.*?</script>", "", body, flags=re.DOTALL | re.IGNORECASE)
        math = r"""<script>window.MathJax={tex:{inlineMath:[['$','$'],['\\(','\\)']]},svg:{fontCache:'local'},options:{enableMenu:false}};</script>
<script defer src="assets/mathjax/tex-svg-full.js"></script>"""
        css = """<style>
body{background:#faf9f5!important;color:#162d3b!important;margin:0}
main{max-width:1060px;margin:32px auto!important;padding:0 22px}
.cml-nav{padding:17px 24px;background:#102c3b;color:white;display:flex;gap:22px;flex-wrap:wrap;font:14px system-ui;position:sticky;top:0;z-index:5}
.cml-nav a{color:#e9e6db;text-decoration:none}.cml-nav a:hover{text-decoration:underline}
.jp-InputArea-editor{border-radius:8px;background:#edf1f3!important}
.jp-RenderedHTMLCommon{font-family:system-ui,sans-serif;line-height:1.75;font-size:15px}
.jp-RenderedHTMLCommon h1{font-size:2.3em;color:#123a49}.jp-RenderedHTMLCommon h2{margin-top:1.7em;color:#164f60}
.jp-OutputArea-output img{max-width:100%;height:auto}.jp-Cell{margin-bottom:14px}
@media(max-width:650px){main{padding:0 8px}.cml-nav{gap:12px;padding:12px;font-size:12px}}
</style>"""
        name = Path(filename).with_suffix(".html").name
        previous = (
            f'<a href="{Path(catalog[i - 1][0]).with_suffix(".html").name}">← Previous</a>'
            if i
            else ""
        )
        following = (
            f'<a href="{Path(catalog[i + 1][0]).with_suffix(".html").name}">Next →</a>'
            if i + 1 < len(catalog)
            else ""
        )
        nav = f'<nav class="cml-nav"><a href="index.html"><strong>Computational Methods Lab</strong></a>{previous}{following}<a href="../notebooks/{filename}">Notebook source</a></nav>'
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        provenance = f'<meta name="cml-notebook-sha256" content="{digest}">'
        body = body.replace("</head>", css + math + provenance + "</head>")
        body = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + nav, body, count=1)
        body = re.sub(
            r"<title>.*?</title>",
            f"<title>{html.escape(title)} · Computational Methods Lab</title>",
            body,
            count=1,
        )
        (output / name).write_text(body, encoding="utf-8")
        kind = "Start" if i == 0 else "Case study" if i >= 15 else "Chapter"
        items.append(
            f'<a class="card" href="{name}" data-search="{html.escape(title.lower())}"><span>{kind} {i:02d}</span><h2>{html.escape(title)}</h2><div>Read the lesson <b>↗</b></div></a>'
        )
    index = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Computational Methods Lab</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f4f3ed;color:#163341;font:16px/1.65 system-ui,sans-serif}
header{background:#102d3a;color:#f6f3e8;padding:66px max(24px,calc((100vw - 1160px)/2)) 52px}
.eyebrow{text-transform:uppercase;letter-spacing:.17em;font-size:12px;color:#91c5c9;font-weight:700}
h1{font-size:clamp(38px,5vw,66px);line-height:1.07;letter-spacing:-.04em;max-width:850px;margin:20px 0}
.subtitle{max-width:700px;font-size:19px;color:#d1dddd}.stats{display:flex;gap:30px;margin-top:30px;flex-wrap:wrap}.stats strong{font-size:30px;display:block;color:#e8b16b}.stats span{font-size:13px;color:#c0d0d4}
main{max-width:1208px;margin:0 auto;padding:34px 24px 60px}.toolbar{display:flex;gap:18px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:24px}
input{padding:13px 16px;border:1px solid #b7c8c9;border-radius:8px;background:white;font:inherit;width:min(100%,390px)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:16px}.card{background:#fff;border:1px solid #dbe1df;border-radius:12px;padding:24px;text-decoration:none;color:inherit;display:flex;flex-direction:column;min-height:205px;transition:transform .15s,border-color .15s}
.card:hover{transform:translateY(-3px);border-color:#176e75}.card span{text-transform:uppercase;letter-spacing:.12em;font-size:11px;color:#397880;font-weight:700}.card h2{font-size:20px;line-height:1.35;margin:16px 0 24px}.card div{font-size:13px;color:#49666b;margin-top:auto}.card b{float:right;color:#b77531}
a{color:#17646d}.note{padding:18px 22px;border-left:3px solid #d9954d;background:#ecefe9;margin:28px 0}footer{margin-top:36px;font-size:13px;color:#5d7479}#empty{display:none} [hidden]{display:none!important}
</style></head><body><header><div class="eyebrow">Learn by building · Version VERSION</div>
<h1>Computational<br>Methods Lab</h1><p class="subtitle">From mathematical ideas to working algorithms. Explore numerical computing, statistical inference, learning, and decisions through experiments you can inspect and reproduce.</p>
<div class="stats"><div><strong>14</strong><span>Subject areas</span></div><div><strong>21</strong><span>Executable notebooks</span></div><div><strong>6</strong><span>Integrated case studies</span></div></div></header>
<main><div class="toolbar"><div><strong>Your learning desk</strong><br><span>Choose a chapter or follow the numbered sequence.</span></div><input id="search" type="search" aria-label="Search chapter titles" placeholder="Find a topic: kernels, graphs, statistics…"></div>
<div class="grid">CARDS</div><p id="empty">No matching chapters. Try a broader topic.</p>
<div class="note"><strong>Every answer needs a check.</strong> Lessons pair equations and implementations with numerical checks, reference comparisons, assumptions, and exercises. Educational implementations and library-based examples are labeled explicitly.</div>
<footer><a href="../README.md">Installation</a> · <a href="../docs/LEARNING_GUIDE.md">Learning paths</a> · <a href="../docs/COVERAGE.md">Coverage</a> · <a href="../VALIDATION_REPORT.md">Validation evidence</a> · <a href="../docs/REFERENCES.md">References</a><br>Code, figures, and formulas are available locally. This reading edition does not execute Python; use the notebooks to run and modify experiments.</footer>
</main><script>const search=document.getElementById('search');search.addEventListener('input',()=>{let count=0;document.querySelectorAll('.card').forEach(card=>{card.hidden=!card.dataset.search.includes(search.value.trim().toLowerCase());if(!card.hidden)count++;});document.getElementById('empty').style.display=count?'none':'block';});</script></body></html>"""
    (output / "index.html").write_text(
        index.replace("CARDS", "\n".join(items)).replace("VERSION", __version__), encoding="utf-8"
    )
    print(f"Exported {len(catalog)} chapters to {output / 'index.html'}")


if __name__ == "__main__":
    main()
