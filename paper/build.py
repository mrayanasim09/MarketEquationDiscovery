"""Rebuild the LaTeX, PDF and Word copies of the paper from paper/manuscript.md.

Run from the repo root: .venv/bin/python paper/build.py
Needs pandoc and xelatex. The LaTeX preamble is kept from paper/manuscript.tex.
"""
from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def to_latex(markdown: str) -> str:
    # --columns: pipe tables with longer lines get fixed column widths and graph names overflow.
    command = ["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none", "--columns=130"]
    return subprocess.run(command, input=markdown, capture_output=True, text=True, check=True).stdout


def escape(text: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(text))


def author_block(authors: list[dict]) -> str:
    return r" \and ".join(
        rf"{escape(a['name'])} \\ {escape(a['affiliation'])} \\ \texttt{{{escape(a['email'])}}} \\ ORCID: {a['orcid']}" for a in authors
    )


def build_tex(markdown: str, old_tex: str) -> str:
    front, body = markdown.removeprefix("---\n").split("\n---\n", 1)
    meta = yaml.safe_load(front)
    preamble = old_tex[: old_tex.index("\\begin{document}")]
    for pattern, value in (
        (r"(pdftitle=\{).*?(\},\n)", escape(meta["title"])),
        (r"(pdfkeywords=\{).*?(\},\n  hidelinks)", escape(", ".join(meta["keywords"]))),
        (r"(\\title\{).*?(\}\n)", escape(meta["title"])),
        (r"(\\author\{).*?(\}\n\\date)", author_block(meta["author"])),
        (r"(\\date\{).*?(\}\n)", str(meta["date"])),
    ):
        preamble, count = re.subn(pattern, lambda m, v=value: m[1] + v + m[2], preamble, count=1, flags=re.S)
        if count != 1:
            raise ValueError(f"LaTeX preamble has no match for {pattern}")
    abstract = to_latex(meta["abstract"]).strip()
    # A title inside its longtable cannot be split from it by a page break.
    latex_body, titles = re.subn(
        r"\\textbf\{(Table [A-Z]?\d+:[^\n]*)\}\n\n(\{\\def\\LTcaptype\{none\}[^\n]*\n\\begin\{longtable\}[^\n]*\n)",
        r"\2\\caption*{\\textbf{\1}}\\\\\n",
        to_latex(body),
    )
    if titles != body.count("\n**Table "):
        raise ValueError(f"placed {titles} table titles, expected one for each '**Table N' line")
    # \\keeprows (in the preamble) starts a new page when a table does not fit on what is left of this one.
    latex_body = re.sub(
        r"\{\\def\\LTcaptype\{none\}[^\n]*\n\\begin\{longtable\}.*?\\end\{longtable\}",
        lambda table: f"\\keeprows{{{table[0].count(chr(92) * 2 + chr(10)) + 4}}}\n{table[0]}", latex_body, flags=re.S,
    )
    return (
        f"{preamble}\\begin{{document}}\n\\maketitle\n\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n\n"
        f"{latex_body}\n\\end{{document}}\n"
    )


def build_word(markdown: str) -> str:
    """The same paper with what Word needs in the text: author lines and figure numbers."""
    front, body = markdown.removeprefix("---\n").split("\n---\n", 1)
    meta = yaml.safe_load(front)
    meta["author"] = [f"{a['name']}, {a['affiliation']}, {a['email']}, ORCID {a['orcid']}" for a in meta["author"]]
    number = itertools.count(1)
    body = re.sub(r"^!\[", lambda _: f"![Figure {next(number)}: ", body, flags=re.M)
    return f"---\n{yaml.safe_dump(meta, allow_unicode=True)}---\n{body}"


def main() -> None:
    source, tex = PAPER / "manuscript.md", PAPER / "manuscript.tex"
    tex.write_text(build_tex(source.read_text(), tex.read_text()))
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(2):  # the second pass resolves references
            latex = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}", str(tex)],
                cwd=ROOT, stdout=subprocess.PIPE, text=True, errors="replace",
            )
            if latex.returncode:
                raise SystemExit(f"xelatex failed:\n{latex.stdout[-3000:]}")
        shutil.copy(Path(folder) / "manuscript.pdf", PAPER / "manuscript.pdf")
    subprocess.run(
        ["pandoc", "-f", "markdown", "--columns=130", "-o", str(PAPER / "manuscript.docx")],
        input=build_word(source.read_text()), text=True, cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
