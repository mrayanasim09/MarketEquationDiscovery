"""Rebuild every copy of the paper from paper/manuscript.md.

Run from the repo root: .venv/bin/python paper/build.py
Needs pandoc and xelatex. The LaTeX preamble is kept from paper/manuscript.tex.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SUBMISSION = ROOT / "experiments/results/v2_1/manuscript/submission"
COPIES = {
    "manuscript.md": [SUBMISSION / "manuscript.md"],
    "manuscript.tex": [ROOT / "main.tex", SUBMISSION / "manuscript.tex"],
    "manuscript.pdf": [PAPER / "main.pdf", SUBMISSION / "manuscript.pdf"],
    "manuscript.docx": [SUBMISSION / "manuscript.docx"],
}


def to_latex(markdown: str) -> str:
    # --columns: pipe tables with longer lines get fixed column widths and graph names overflow.
    command = ["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none", "--columns=130"]
    return subprocess.run(command, input=markdown, capture_output=True, text=True, check=True).stdout


def build_tex(markdown: str, old_tex: str) -> str:
    front, body = markdown.removeprefix("---\n").split("\n---\n", 1)
    meta = yaml.safe_load(front)
    preamble = old_tex[: old_tex.index("\\begin{document}")]
    for pattern, value in (
        (r"(pdftitle=\{).*?(\},\n)", meta["title"]),
        (r"(pdfkeywords=\{).*?(\},\n  hidelinks)", ", ".join(meta["keywords"])),
        (r"(\\title\{).*?(\}\n)", meta["title"]),
        (r"(\\date\{).*?(\}\n)", str(meta["date"])),
    ):
        preamble, count = re.subn(pattern, lambda m, v=value: m[1] + v + m[2], preamble, count=1, flags=re.S)
        if count != 1:
            raise ValueError(f"LaTeX preamble has no match for {pattern}")
    abstract = to_latex(meta["abstract"]).strip()
    # A title inside its longtable cannot be split from it by a page break.
    latex_body, titles = re.subn(
        r"\\textbf\{(Table \d+:[^\n]*)\}\n\n(\{\\def\\LTcaptype\{none\}[^\n]*\n\\begin\{longtable\}[^\n]*\n)",
        r"\2\\caption*{\\textbf{\1}}\\\\\n",
        to_latex(body),
    )
    if titles != body.count("\n**Table "):
        raise ValueError(f"placed {titles} table titles, expected one for each '**Table N' line")
    return (
        f"{preamble}\\begin{{document}}\n\\maketitle\n\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n\n"
        f"{latex_body}\n\\end{{document}}\n"
    )


def main() -> None:
    source, tex = PAPER / "manuscript.md", PAPER / "manuscript.tex"
    tex.write_text(build_tex(source.read_text(), tex.read_text()))
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(2):  # the second pass resolves references
            subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}", str(tex)],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            )
        shutil.copy(Path(folder) / "manuscript.pdf", PAPER / "manuscript.pdf")
    subprocess.run(["pandoc", str(source), "-o", str(PAPER / "manuscript.docx")], cwd=ROOT, check=True)
    for name, targets in COPIES.items():
        for target in targets:
            shutil.copy(PAPER / name, target)


if __name__ == "__main__":
    main()
