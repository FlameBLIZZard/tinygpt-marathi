"""Render blog/*.md into docs/ pages for GitHub Pages.

    uv run --with markdown python scripts/build_site.py
"""

from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/FlameBLIZZard/tinygpt-marathi/blob/main/"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><meta name="description" content="{desc}"><link rel="stylesheet" href="style.css"></head>
<body>
<nav><a class="brand" href="./">TinyGPT-Marathi</a><a href="./">Try the model</a><a class="on" href="blog.html">Blog</a>
<a href="https://github.com/FlameBLIZZard/tinygpt-marathi">Code</a></nav>
<article>
{body}
</article>
<footer>Written by Aditya Bhoite. Every number here comes from the scripts in
<a href="https://github.com/FlameBLIZZard/tinygpt-marathi">the repository</a>.</footer>
</body></html>
"""


def main() -> None:
    md = (ROOT / "blog" / "tokenization-cost.md").read_text(encoding="utf-8")
    title = md.splitlines()[0].lstrip("# ").strip()
    body = markdown.markdown(md, extensions=["tables"])
    # repo paths in the post (`src/...`, `scripts/...`) become links to the code
    for path in ("src/tinygpt/bpe.py", "scripts/bench_tokens.py"):
        body = body.replace(f"<code>{path}</code>", f'<a href="{REPO}{path}"><code>{path}</code></a>')
    desc = "Marathi needs 6x the tokens on GPT-2's tokenizer. Why, and what a 16k Marathi BPE tokenizer changes."
    page = PAGE.format(title=title, desc=desc, body=body)
    (ROOT / "docs" / "blog.html").write_text(page, encoding="utf-8")
    print("wrote docs/blog.html", len(body), "chars")


if __name__ == "__main__":
    main()
