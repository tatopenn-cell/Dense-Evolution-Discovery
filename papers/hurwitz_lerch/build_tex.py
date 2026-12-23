"""Build the LaTeX source package of the paper from docs/papers/hurwitz_lerch.md.

Writes main.tex, references.bib and figures/ next to this file, ready to be compiled
(pdflatex or xelatex, then bibtex) or sent to arXiv. The text of the paper is the one of the
markdown file; nothing is typed twice.

    python papers/hurwitz_lerch/build_tex.py
"""

import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "docs" / "papers" / "hurwitz_lerch.md"
ASSETS = REPO / "docs" / "papers" / "assets" / "hurwitz_lerch"

BIB = [
    ("dlmf25", "misc", {"title": "{NIST} Digital Library of Mathematical Functions, Sections 25.11, 25.12 and 25.14 (Lerch's transcendent)", "howpublished": r"\url{https://dlmf.nist.gov/25.14}", "year": "2026"}),
    ("erdelyi1953", "book", {"author": r"Erd{\'e}lyi, A. and Magnus, W. and Oberhettinger, F. and Tricomi, F. G.", "title": "Higher Transcendental Functions, Volume {I}", "publisher": "McGraw-Hill", "year": "1953"}),
    ("johansson2017", "article", {"author": "Johansson, F.", "title": "Arb: efficient arbitrary-precision midpoint-radius interval arithmetic", "journal": "IEEE Transactions on Computers", "volume": "66", "pages": "1281--1292", "year": "2017"}),
    ("johansson2013", "article", {"author": "Johansson, F.", "title": "Rigorous high-precision computation of the {Hurwitz} zeta function and its derivatives", "journal": "Numerical Algorithms", "note": "arXiv:1309.2877, doi 10.1007/s11075-014-9893-1", "year": "2013"}),
    ("navas2023", "misc", {"author": "Navas-Palencia, G.", "title": "Numerical methods and arbitrary-precision computation of the Lerch transcendent", "howpublished": "arXiv:2302.05928", "year": "2023"}),
    ("hardy1940", "book", {"author": "Hardy, G. H.", "title": "Ramanujan: Twelve Lectures on Subjects Suggested by His Life and Work", "publisher": "Cambridge University Press", "year": "1940", "note": "chapter XI"}),
    ("mpmath", "misc", {"title": "mpmath, {\\texttt{lerchphi}}", "howpublished": r"\url{https://mpmath.org/doc/current/functions/zeta.html}", "year": "2026"}),
    ("wolfram", "misc", {"title": "Wolfram Language documentation, {\\texttt{LerchPhi}}", "howpublished": r"\url{https://reference.wolfram.com/language/ref/LerchPhi.html}", "year": "2026"}),
    ("boost1722", "misc", {"title": "{Boost.Math}, pull request 1722, ``Add complex Hurwitz zeta and complex gamma functions'', merged on 2026-12-17", "howpublished": r"\url{https://github.com/boostorg/math/pull/1722}", "year": "2026"}),
    ("boost1748", "misc", {"title": "{Boost.Math}, pull request 1748, ``Add the Lerch transcendent and the polylogarithm'', open", "howpublished": r"\url{https://github.com/boostorg/math/pull/1748}", "year": "2026"}),
    ("boost1731", "misc", {"title": "{Boost.Math}, issue 1731, ``Lerch transcendent and polylogarithm''", "howpublished": r"\url{https://github.com/boostorg/math/issues/1731}", "year": "2026"}),
    ("boost303", "misc", {"title": r"{Boost.Math}, issue 303, wish list: the item ``make further progress on zeta, phi and friends (Lerch phi transcendent, polylog, and more)''", "howpublished": r"\url{https://github.com/boostorg/math/issues/303}", "year": "2026"}),
    ("cppdraft", "misc", {"title": r"{C++} working draft, [sf.cmath] and [sf.cmath.riemann.zeta], read on 2026-12-23", "howpublished": r"\url{https://eel.is/c++draft/}", "year": "2026"}),
    ("logbook", "misc", {"author": "Pennacchio, S.", "title": "The {Hurwitz} zeta function and the {Lerch} transcendent for complex arguments in double-double arithmetic, in {C++17}, with an estimate of their own error (the logbook of the first implementation)", "howpublished": r"\url{https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch_logbook/}", "year": "2026"}),
]
KEYS = [b[0] for b in BIB]

SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))
SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉ᵢ", "0123456789i"))
SYM = {
    "š": r"\v{s}",
    "Γ": r"$\Gamma$",
    "Φ": r"$\Phi$",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "ε": r"$\varepsilon$",
    "ζ": r"$\zeta$",
    "θ": r"$\theta$",
    "κ": r"$\kappa$",
    "τ": r"$\tau$",
    "ψ": r"$\psi$",
    "∞": r"$\infty$",
    "∫": r"$\int$",
    "B̃": r"$\tilde{B}$",
    "ê": r"$\hat{e}$",
    "·": r"$\cdot$", "−": r"$-$", "≤": r"$\leq$", "≥": r"$\geq$", "×": r"$\times$", "≈": r"$\approx$",
    "→": r"$\rightarrow$", "Σ": r"$\Sigma$", "μ": r"$\mu$", "σ": r"$\sigma$", "√": r"$\surd$", "±": r"$\pm$",
    "—": "---", "–": "--", "’": "'", "‘": "`", "“": "``", "”": "''", "…": r"\ldots{}", "≠": r"$\neq$", "π": r"$\pi$", "∎": r"$\square$",
}
SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(?:,\s*([A-Za-z][^\]]*))?\]")


def esc(t):
    return "".join(SPECIAL.get(c, c) for c in t)


def uni(t):
    t = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "$^{" + "".join(SUP[c] for c in m.group()) + "}$", t)
    t = re.sub("[₀₁₂₃₄₅₆₇₈₉ᵢ]+", lambda m: "$_{" + "".join(SUB[c] for c in m.group()) + "}$", t)
    for k, v in SYM.items():
        t = t.replace(k, v)
    return t


def plain(t):
    out, pos = [], 0
    for m in CITE.finditer(t):
        nums = [int(n) for n in re.split(r"\s*,\s*", m.group(1))]
        if m.group(2) or not all(1 <= n <= len(KEYS) for n in nums):
            if not all(1 <= n <= len(KEYS) for n in nums):
                continue
        out.append(uni(esc(t[pos:m.start()])))
        keys = ",".join(KEYS[int(n) - 1] for n in re.split(r"\s*,\s*", m.group(1)))
        note = f"[{esc(m.group(2))}]" if m.group(2) else ""
        out.append(f"\\cite{note}{{{keys}}}")
        pos = m.end()
    out.append(uni(esc(t[pos:])))
    return "".join(out)


APPENDIX = ""

TOK = re.compile(r"`([^`]+)`|\$([^$]+)\$|\*\*(.+?)\*\*|\*(.+?)\*")


def fence(lang, block):
    if lang == "latex":
        return "\\begin{equation}\n" + "\n".join(block) + "\n\\end{equation}"
    if lang == "algorithm":
        cap = block[0][len("%caption: "):]
        return "\\begin{algorithm}[H]\n\\caption{" + cap + "}\n\\begin{algorithmic}[1]\n" + "\n".join(block[1:]) + "\n\\end{algorithmic}\n\\end{algorithm}"
    return "\\begin{verbatim}\n" + "\n".join(block) + "\n\\end{verbatim}"


def inline(t):
    out, pos = [], 0
    for m in TOK.finditer(t):
        out.append(plain(t[pos:m.start()]))
        if m.group(1) is not None:
            out.append("\\texttt{" + uni(esc(m.group(1))) + "}")
        elif m.group(2) is not None:
            out.append("$" + m.group(2) + "$")
        elif m.group(3) is not None:
            out.append("\\textbf{" + inline(m.group(3)) + "}")
        else:
            out.append("\\emph{" + inline(m.group(4)) + "}")
        pos = m.end()
    out.append(plain(t[pos:]))
    return "".join(out)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    n = len(head)
    wide = n >= 5
    o = ["\\begin{table}[H]", "\\centering", "\\small"]
    if wide:
        o.append("\\resizebox{\\textwidth}{!}{%")
    longest = max(len(c) for r in cells for c in r)
    if n == 3 and longest > 40:
        spec = "p{0.14" + chr(92) + "textwidth}p{0.30" + chr(92) + "textwidth}p{0.48" + chr(92) + "textwidth}"
    elif n == 2 and longest > 50:
        spec = "p{0.55" + chr(92) + "textwidth}p{0.35" + chr(92) + "textwidth}"
    else:
        spec = "l" * n
    o.append("\\begin{tabular}{" + spec + "}")
    o.append("\\toprule")
    o.append(" & ".join(inline(c) for c in head) + " \\\\")
    o.append("\\midrule")
    for r in body:
        o.append(" & ".join(inline(c) for c in r) + " \\\\")
    o.append("\\bottomrule")
    o.append("\\end{tabular}" + ("}" if wide else ""))
    o.append("\\end{table}")
    return "\n".join(o)


def body(lines):
    o, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
        elif ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            o.append(fence(ln[3:].strip(), lines[i + 1 : j]))
            i = j + 1
        elif ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            o.append(table(lines[i:j]))
            i = j
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            name = Path(m.group(2)).name
            shutil.copy(ASSETS / name, HERE / "figures" / name)
            cap = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith("*Figure"):
                cap = re.sub(r"^Figure \d+\.\s*", "", lines[j].strip().strip("*"))
                i = j
            o.append("\\begin{figure}[H]\n\\centering\n\\includegraphics[width=0.85\\linewidth]{figures/" + name + "}\n\\caption{" + inline(cap or m.group(1)) + "}\n\\end{figure}")
            i += 1
        elif re.match(r"^- ", ln):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i += 1
            o.append("\\begin{itemize}\n" + "\n".join("\\item " + inline(x) for x in items) + "\n\\end{itemize}")
        elif re.match(r"^\d+\. ", ln):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i]):
                items.append(re.sub(r"^\d+\. ", "", lines[i]))
                i += 1
            o.append("\\begin{enumerate}\n" + "\n".join("\\item " + inline(x) for x in items) + "\n\\end{enumerate}")
        else:
            j = i
            par = []
            while j < len(lines) and lines[j].strip() and not lines[j].startswith(("|", "![", "- ", "#", "```")) and not re.match(r"^\d+\. ", lines[j]):
                par.append(lines[j].strip())
                j += 1
            o.append(inline(" ".join(par)))
            i = j
    return "\n\n".join(o)


def main():
    text = SRC.read_text(encoding="utf-8").replace("\r\n", "\n")
    text = text.split("\n## References")[0]
    lines = text.split("\n")
    title = lines[0][2:].strip()
    author, date = [x.strip().rstrip(".") for x in lines[2].split(",", 1)]
    (HERE / "figures").mkdir(exist_ok=True)
    parts = re.split(r"(?m)^(## .*|### .*)$", "\n".join(lines[3:]))
    out = []
    for k in range(1, len(parts), 2):
        head, chunk = parts[k], parts[k + 1].split("\n")
        name = re.sub(r"^#+\s*(\d+(\.\d+)?\.?\s+)?", "", head)
        if head.startswith("## Abstract"):
            out.append("\\begin{abstract}\n" + body(chunk) + "\n\\end{abstract}")
            continue
        cmd = "\\section" if head.startswith("## ") else "\\subsection"
        out.append(cmd + "{" + inline(name) + "}\n\n" + body(chunk))
    tex = (
        "\\documentclass[11pt]{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n"
        "\\usepackage{amsmath,amssymb,graphicx,booktabs,float}\n\\usepackage{algorithm}\n\\usepackage{algpseudocode}\n\\usepackage{listings}\n\\usepackage[numbers]{natbib}\n\\usepackage[margin=2.5cm]{geometry}\n"
        "\\usepackage{hyperref}\n\\setlength{\\parskip}{0.5em}\\setlength{\\parindent}{0pt}\n\\sloppy\\emergencystretch=3em\n"
        f"\\title{{{inline(title)}}}\n\\author{{{esc(author)}}}\n\\date{{{esc(date)}}}\n\n\\begin{{document}}\n\\maketitle\n\n"
        + "\n\n".join(out)
        + APPENDIX
        + "\n\n\\bibliographystyle{unsrtnat}\n\\bibliography{references}\n\n\\end{document}\n"
    )
    (HERE / "main.tex").write_text(tex, encoding="utf-8")
    bib = []
    for key, kind, f in BIB:
        bib.append("@" + kind + "{" + key + ",\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items()) + "\n}\n")
    (HERE / "references.bib").write_text("\n".join(bib), encoding="utf-8")
    print("written main.tex, references.bib and", len(list((HERE / "figures").glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
