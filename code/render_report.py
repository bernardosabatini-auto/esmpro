"""render_report: one markdown report -> PDF (pdflatex) + self-contained HTML.

pdflatex here has no unicode-math support, so the PDF is built from a transliterated copy: superscript
digits and ion charges become real math or pandoc superscripts, and the handful of other non-ASCII
characters are mapped to LaTeX equivalents. The markdown itself keeps the proper characters, and the HTML
is built from it unchanged. The script fails loudly if any non-ASCII character survives the mapping,
because the alternative is a LaTeX error three hundred lines into a log.

  python code/render_report.py reports/additional/additional_text_12.md
"""
import os, re, sys, time, subprocess, tempfile

SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5",
       "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-"}
PLAIN = [("°C", r"$^\circ$C"), ("µM", r"$\mu$M"), ("µ", r"$\mu$"), ("ρ", r"$\rho$"), ("σ", r"$\sigma$"), ("φ", r"$\varphi$"), ("Δ", r"$\Delta$"),
         ("×", r"$\times$"), ("≥", r"$\ge$"), ("≤", r"$\le$"), ("≈", r"$\approx$"), ("−", "-"),
         ("–", "--"), ("—", "---"), ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"),
         ("…", "..."), ("·", r"$\cdot$"), ("∩", r"$\cap$"), ("∪", r"$\cup$"), ("→", r"$\rightarrow$"), ("§", r"$\S$"), ("±", r"$\pm$"), ("≠", r"$\ne$"),
         # Must be MATH, not \AA{} and not a bare \AA. pandoc passes \AA through raw but escapes the braces
         # after it, so \AA{} renders as a literal "Å{}"; a bare "\AA " has its trailing space eaten by
         # LaTeX, so "2 \AA and" renders as "Åand". Inside math both problems disappear.
         ("Å", r"$\mathrm{\AA}$"),
         # Accents are TRANSLITERATED, not escaped. \"{u} and \~{n} hit the same pandoc behaviour as
         # \AA{} above -- the accent command passes through raw and the braces after it are escaped, so
         # "Saldano" rendered as "Salda~{n}o" on the title page. The markdown and the HTML keep the
         # proper characters; only the pdflatex copy is folded.
         ("ü", "u"), ("ö", "o"), ("ä", "a"), ("é", "e"), ("è", "e"), ("á", "a"), ("í", "i"), ("ó", "o"),
         ("ñ", "n"), ("ç", "c"), ("å", "a"), ("ø", "o"),
         ("α", r"$\alpha$"), ("β", r"$\beta$"), ("γ", r"$\gamma$"), ("√", r"$\surd$"),
         # pandoc's default LaTeX template loads amssymb, which is where \checkmark comes from.
         ("✓", r"$\checkmark$")]


# Inside a code span pandoc emits verbatim, so a math replacement is printed literally: `q ≤ 0.05`
# came out as "q $\le$ 0.05" in the PDF. Code spans get an ASCII fold instead, applied first.
CODE_FOLD = {"≤": "<=", "≥": ">=", "≠": "!=", "×": "x", "Å": "A", "−": "-", "–": "-", "—": "-",
             "→": "->", "·": ".", "±": "+/-", "“": '"', "”": '"', "‘": "'", "’": "'", "…": "..."}


def fold_code_spans(t):
    def f(m):
        s = m.group(2)
        for a, b in CODE_FOLD.items():
            s = s.replace(a, b)
        return m.group(1) + s + m.group(1)
    return re.sub(r"(`+)(.+?)\1", f, t, flags=re.S)


def for_latex(t):
    t = fold_code_spans(t)
    t = re.sub(r"10([⁻]?)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
               lambda m: "$10^{" + ("-" if m.group(1) else "") + "".join(SUP[c] for c in m.group(2)) + "}$", t)
    t = re.sub(r"\b(Mg|Li|Na|K|Ca|Zn|Mn)([²³]?)([⁺⁻])",
               lambda m: m.group(1) + "^" + ("".join(SUP[c] for c in m.group(2)) if m.group(2) else "")
                         + SUP[m.group(3)] + "^", t)
    for a, b in PLAIN: t = t.replace(a, b)
    for c, v in SUP.items(): t = t.replace(c, v)
    # pandoc refuses to close inline math when the closing $ is followed directly by a digit, so "$\approx$0"
    # is not math at all and the bare $ reaches LaTeX unbalanced ("Missing $ inserted").
    #
    # The previous fix inserted an empty group, "${}", on the theory that it is invisible in both modes. It
    # is not: pandoc ESCAPES literal braces in text, emitting \{\}, so every such site printed a visible
    # "{}" -- "3x{}3", "Å{}". Pull the digit inside the math span instead, which has no literal braces and
    # no stray space: "$\times$3" -> "$\times 3$".
    t = re.sub(r"\$([^$\n]+)\$(\d+)", r"$\1 \2$", t)
    return t


def stamp(src, raw):
    """Rewrite the YAML `date:` to the moment of THIS render, plus the commit the numbers came from.

    A hand-written date in the header is wrong the first time the report is re-rendered and silently stays
    wrong: a reader opening the PDF has no way to tell which run produced the numbers in it. The render is
    the only moment that knows, so it stamps -- date, local time with zone, and the short commit hash, with
    `-dirty` when the tree has uncommitted changes, because a PDF built from an uncommitted edit is not
    reproducible from any commit. The source markdown is rewritten too, so the file in git carries the same
    stamp as the PDF built from it.
    """
    t = time.strftime("%-d %B %Y, %H:%M %Z")
    try:
        d = os.path.dirname(os.path.abspath(src))
        sha = subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        sha += "-dirty" if dirty else ""
    except Exception:
        sha = "no git"
    line = f'date: "{t} (rendered); commit {sha}"'
    new, n = re.subn(r'^date:.*$', line.replace("\\", "\\\\"), raw, count=1, flags=re.M)
    if not n:                                   # no date field: put one under the title, inside the header
        new, n = re.subn(r'^(title:.*)$', lambda m: m.group(1) + "\n" + line, raw, count=1, flags=re.M)
    if n and new != raw:
        open(src, "w").write(new)
    return new


def main(src):
    root = os.environ.get("ESM_PROAE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(src))))
    base = os.path.splitext(src)[0]
    raw = stamp(src, open(src).read())
    nofig = re.sub(r"!\[\*\*Figure \d+\.\*\* ", "![", raw)          # pandoc numbers figures itself
    tex = for_latex(nofig)
    left = sorted({c for c in tex if ord(c) > 127})
    if left:
        sys.exit(f"render_report: no LaTeX mapping for {left} -- add them to PLAIN or SUP")
    rp = f"{os.path.dirname(os.path.abspath(src))}:{root}/reports:{root}"
    with tempfile.TemporaryDirectory() as d:
        a, b = f"{d}/tex.md", f"{d}/html.md"
        open(a, "w").write(tex); open(b, "w").write(nofig)
        subprocess.run(["pandoc", a, "-o", f"{base}.pdf", "--pdf-engine=pdflatex", "--resource-path", rp,
                        "-V", "geometry:margin=1in", "-V", "fontsize=10pt", "-V", "colorlinks=true",
                        "--toc", "--toc-depth=2"], check=True)
        subprocess.run(["pandoc", b, "-o", f"{base}.html", "--self-contained", "--standalone",
                        "--resource-path", rp, "--toc", "--toc-depth=2"], check=True)
    for f in (f"{base}.pdf", f"{base}.html"):
        print(f"  {f}  {os.path.getsize(f):,} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
