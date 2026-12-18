"""Build the standalone HTML edition from the study's Markdown and linked data.

Run with Python 3.10+ from any directory. The renderer supports this article's
small Markdown vocabulary and embeds local assets for reading without a server.
"""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path
import re


DOCS = Path(__file__).resolve().parents[1]
SOURCE = DOCS / "gpu_scaling_study.md"
OUTPUT = DOCS.parent / "output/html/gpu-scaling-study.html"
TYPES = {".svg": "image/svg+xml", ".csv": "text/csv",
         ".md": "text/markdown", ".py": "text/plain"}
INLINE = re.compile(r"\*\*(.+?)\*\*|\*([^*]+)\*|`([^`]+)`|\[([^]]+)\]\(([^)]+)\)")

STYLE = """
*{box-sizing:border-box}
:root{--ink:#132f42;--teal:#006a65;--muted:#476173;--line:#cddde0}
body{margin:0;color:var(--ink);font:19px/1.66 Georgia,serif;background:white;border-top:4px solid var(--teal)}
a{color:var(--teal);text-underline-offset:.18em}
a:hover,summary:hover{color:#943b1e}
:focus-visible{outline:2px solid #aa421c;outline-offset:3px}
header,nav,footer{max-width:1060px;margin:auto;font-family:system-ui,sans-serif}
header{padding:1.75rem 1rem 1rem;display:flex;flex-wrap:wrap;gap:.45rem;justify-content:space-between;font-size:12px;letter-spacing:.11em;font-weight:700;color:var(--teal);text-transform:uppercase}
time{color:var(--muted)}
nav{border-block:1px solid var(--line);font-size:15px;position:relative;padding:.7rem 1rem}
summary{cursor:pointer;max-width:max-content;color:var(--teal);font-weight:600}
ol{columns:2 20rem;column-gap:3rem;padding-left:1.5rem;margin-bottom:.6rem}
li{padding:.25rem .4rem;break-inside:avoid}
li::marker{font-variant-numeric:tabular-nums;color:var(--muted)}
li a{text-decoration:none}
li a:hover{text-decoration:underline}
nav>a{position:absolute;top:.7rem;right:1rem}
main{max-width:940px;margin:auto;padding:0 20px}
section{padding:2.1rem 0 1.8rem;border-top:1px solid var(--line);scroll-margin-top:1rem}
section:first-child{border:0;padding-top:3rem}
p,h2,h3,blockquote{max-width:712px;margin:0 auto 1.17rem}
h1,h2{letter-spacing:-.032em;text-wrap:balance;line-height:1.13}
h1{font-size:clamp(2.5rem,5.75vw,4.55rem);text-align:center;max-width:890px;margin:0 auto 1.4rem}
h2{font-size:clamp(1.95rem,3.8vw,2.7rem);margin-bottom:1.6rem}
h3{font:650 1.36rem/1.3 system-ui,sans-serif;margin:2.2rem auto .8rem;letter-spacing:-.02em;color:var(--teal)}
p strong{color:#103b45}
p,li,blockquote{overflow-wrap:anywhere}
code{font-size:.87em}
blockquote{border-left:3px solid var(--line);padding-left:1rem;font:16px/1.6 system-ui,sans-serif}
.caption,figure,.scroll{max-width:875px;margin:1.25rem auto}
figure{margin-block:2rem 1rem;overflow:auto}
img{display:block;width:100%;height:auto}
.caption{font:15px/1.55 system-ui,sans-serif;color:var(--muted);margin:0 auto 1.7rem}
.caption em{font-style:normal}
h1+.caption{text-align:center;color:var(--teal);font-size:1.19rem;max-width:730px;text-wrap:balance;margin:0 auto 2.8rem}
h1+.caption+p{font-size:1.33rem;line-height:1.55}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
th,td{padding:.65rem .65rem;text-align:right}
td{white-space:nowrap}
th{text-wrap:balance}
td:first-child,th:first-child{text-align:left}
thead th{background:var(--ink);color:#fff;font-size:14px}
tbody th{font-weight:500;min-width:9rem}
tbody tr{background:white}
tbody tr:nth-child(even){background:#eff6f5}
tbody tr:hover{background:#e2f0ef}
footer{padding:1.2rem 0 2.5rem;border-top:1px solid var(--line);font-size:14px;text-align:center}
@media(max-width:850px){body{font-size:17px}table{font-size:14px}th,td{padding:.55rem .5rem}header{font-size:11px}}
@media(max-width:650px){
 figure img{min-width:610px}
 h1,h1+.caption{text-align:left}
 h1+.caption+p{font-size:1.16rem}
 section:first-child{padding-top:2rem}
 th:first-child{position:sticky;left:0;box-shadow:1px 0 var(--line);max-width:41vw}
 tbody th{background:inherit}
}
@media print{
 body{font-size:11pt;border:0}
 nav,footer{display:none}
 section{border:0;padding:0}
 h1{font-size:30pt}h2{font-size:20pt}
 table,thead th,.caption{font-size:8pt}
 th,td{padding:4pt}
 .scroll,figure{overflow:visible}
 figure,table{break-inside:avoid}
 h2,h3,figure{break-after:avoid}
}
"""


def asset(target):
    path = (DOCS / target).resolve(strict=True)
    if not path.is_relative_to(DOCS):
        raise ValueError(f"Unexpected attachment outside docs: {target}")
    payload = b64encode(path.read_bytes()).decode("ascii")
    return f"data:{TYPES[path.suffix]};base64,{payload}"


def inline(text):
    def replace(token):
        bold, emphasis, code, label, href = token.groups()
        if bold:
            return f"<strong>{inline(bold)}</strong>"
        if emphasis:
            return f"<em>{inline(emphasis)}</em>"
        if code:
            return f"<code>{escape(code)}</code>"
        if href.startswith(("https://", "http://", "#")):
            return f'<a href="{escape(href)}">{inline(label)}</a>'
        name = escape(Path(href).name)
        return f'<a download="{name}" title="Download {name}" href="{asset(href)}">{inline(label)}</a>'

    parts = []
    end = 0
    for match in INLINE.finditer(text):
        parts.extend([escape(text[end:match.start()]), replace(match)])
        end = match.end()
    return "".join(parts) + escape(text[end:])


def table(block):
    head, rule, *rows = [[v.strip() for v in line.strip("|").split("|")] for line in block.splitlines()]
    if any(len(r) != len(head) for r in [rule, *rows]) or any(not re.fullmatch(":?-+:?", s) for s in rule):
        raise ValueError(f"Invalid table at {head}")
    parts = [f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(head[0])}">',
             '<table><thead><tr>', *[f'<th scope="col">{inline(v)}</th>' for v in head], '</tr></thead><tbody>']
    for label, *cells in rows:
        parts.append(f'<tr><th scope="row">{inline(label)}</th>' +
                     "".join(f"<td>{inline(v)}</td>" for v in cells) + "</tr>")
    return "\n".join(parts) + "\n</tbody></table></div>"


def render(markdown):
    title, *blocks = re.split(r"\n\s*\n", markdown.strip())
    if not title.startswith("# "):
        raise ValueError("Missing article title")
    title = escape(title[2:])
    body = [f'<section id="section-1"><h1>{title}</h1>']
    headings = ["Introduction"]
    for block in blocks:
        text = " ".join(block.splitlines())
        if text == "---":
            continue
        if text.startswith("## "):
            headings.append(inline(text[3:]))
            body.append(f'</section><section id="section-{len(headings)}"><h2>{headings[-1]}</h2>')
        elif text.startswith("### "):
            body.append(f"<h3>{inline(text[4:])}</h3>")
        elif text.startswith("> "):
            body.append(f"<blockquote>{inline(text[2:])}</blockquote>")
        elif text.startswith("|"):
            body.append(table(block))
        elif image := re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", text):
            alt, path = image.groups()
            body.append(f'<figure tabindex="0"><img alt="{escape(alt)}" src="{asset(path)}"></figure>')
        elif re.fullmatch(r"\*(?!\*).+\*", text):
            body.append(f'<p class="caption">{inline(text)}</p>')
        else:
            body.append(f"<p>{inline(text)}</p>")
    contents = "\n".join(f'<li><a href="#section-{i}">{label}</a></li>' for i, label in enumerate(headings, 1))
    first_appendix = next((i for i, h in enumerate(headings, 1) if h.startswith("Appendix")), None)
    shortcut = f'<a href="#section-{first_appendix}">Results appendix</a>' if first_appendix else ""
    article = "\n".join(body)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Vulkan compute</title>
<style>{STYLE}</style></head>
<body id="top"><header><span>Vulkan compute &nbsp; / &nbsp; Research note</span><time datetime="2026-12-18">18 December 2026</time></header>
<nav aria-label="Article contents"><details><summary>Contents</summary><ol>
{contents}
</ol></details>{shortcut}</nav>
<main>
{article}
</section></main>
<footer><a href="#top">Back to the beginning ↑</a></footer>
</body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    destination = parser.parse_args().output
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
