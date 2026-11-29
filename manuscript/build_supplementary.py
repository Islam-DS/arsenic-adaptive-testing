"""Build the Supplementary Materials (Text S1, Figures S1-S2, Tables S1-S10) as a separate PDF and Word file.

    python -X utf8 manuscript/build_supplementary.py

Input: manuscript/supplementary.md (written by make_supplementary.py from the results). The tables are converted with the
same code as the main manuscript (build_latex.body_to_tex), so their content and layout match the audited source.
Output: manuscript/supplementary/supplementary.tex and .pdf, and manuscript/supplementary.docx.
"""
import pathlib, re, shutil, subprocess, sys

M = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(M))
import build_latex
import build

S = M / "supplementary"
TITLE = "Learning Where to Test: Adaptive Arsenic Testing of Tube Wells Could Protect More Exposed Households for the Same Field Effort in Bangladesh"
AUTHORS = "Md. Mahbubul Islam, Ainur Yerkos and Nadezhda Kunicina"

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper,left=1.4cm,right=1.4cm,top=2cm,bottom=2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{newpxtext,newpxmath}
\usepackage{graphicx,booktabs,longtable,array,float,changepage,enumitem}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage[hidelinks]{hyperref}
\newlength{\extralength}\setlength{\extralength}{0pt}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{secnumdepth}{0}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\begin{document}
"""


def tex_source():
    md = (M / "supplementary.md").read_text(encoding="utf-8")
    body = build_latex.body_to_tex(md.strip(), label_prefix="s")
    head = ("{\\Large\\bfseries Supplementary Materials}\\par\\medskip\n"
            f"{{\\large {build_latex.esc_text(TITLE)}}}\\par\\medskip\n"
            f"{build_latex.esc_text(AUTHORS)}\\par\n\\textit{{Sustainability}} (MDPI)\\par\\bigskip\n")
    return PREAMBLE + head + body + "\n\\end{document}\n"


def main():
    S.mkdir(exist_ok=True)
    (S / "figures").mkdir(exist_ok=True)
    for f in ("figS1_blocks.png", "figS2_calibration.png"):
        shutil.copy2(M / "figures" / f, S / "figures" / f)
    (S / "supplementary.tex").write_text(tex_source(), encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"], cwd=S,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    # Word version (same Markdown, same converter as manuscript.docx)
    md = (M / "supplementary.md").read_text(encoding="utf-8").replace("US$", "US" + build.DOLLAR)
    md = build.number_figures(md)
    build.write_docx(md, [], M / "supplementary.docx", "Supplementary Materials: " + TITLE, AUTHORS)
    print("built", S / "supplementary.pdf", "and", M / "supplementary.docx")


if __name__ == "__main__":
    main()
