"""Check that the files in submission/ were generated from the current, audited sources.   python -X utf8 manuscript/check_submission.py

1. supplementary.md equals what make_supplementary.py produces from the current results;
2. the LaTeX source of the manuscript in the submission zip equals the source generated now from manuscript.md and
   references.bib, and equals manuscript/latex/main.tex; the supplementary LaTeX source equals the one generated from
   supplementary.md;
3. every figure in the zip and in submission/figures is byte-identical to manuscript/figures;
4. the text of submission/manuscript_MDPI_latex.pdf equals that of a fresh compilation of the zip (the version line,
   which carries the build date, is ignored) and contains every number of Tables 1-2; the text of
   submission/supplementary.pdf equals that of manuscript/supplementary/supplementary.pdf and contains every number of
   Tables S1-S10.
Exits with status 1 on any failure.
"""
import hashlib, pathlib, re, subprocess, sys, tempfile, zipfile
import pymupdf

M = pathlib.Path(__file__).resolve().parent
ROOT = M.parent
SUB = ROOT / "submission"
sys.path.insert(0, str(M))
fails = []


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pdf_text(path):
    t = "".join(p.get_text() for p in pymupdf.open(path))
    return re.sub(r"Version \w+ \d+, \d{4} submitted to", "", re.sub(r"\s+", " ", t))


def table_numbers(md):
    cells = [c.strip() for line in md.split("\n") if line.startswith("|") and not re.match(r"^\|[\s\-|:]+\|$", line)
             for c in line.strip("|").split("|")]
    return {tok for c in cells for tok in re.findall(r"[<+-]?\d[\d,]*\.?\d*", c)}


def numbers_in(numbers, text, label):
    missing = sorted(n for n in numbers if n.lstrip("+") not in text and n.replace("-", "−") not in text)
    ok(not missing, f"all {len(numbers)} distinct numbers of {label} occur in the PDF" + (f" (missing: {missing[:10]})" if missing else ""))


def main():
    # 1. supplementary Markdown
    before = (M / "supplementary.md").read_text(encoding="utf-8")
    import make_supplementary
    make_supplementary.main()
    ok((M / "supplementary.md").read_text(encoding="utf-8") == before, "supplementary.md is up to date with the results")
    # 2. LaTeX sources
    import build_latex, build_supplementary
    tex, _ = build_latex.make_tex()
    z = zipfile.ZipFile(SUB / "manuscript_MDPI_latex_source.zip")
    ok(z.read("main.tex").decode("utf-8").replace(chr(13) + chr(10), chr(10)) == tex,  # Windows line endings
       "submission zip main.tex = source generated from the current Markdown")
    ok((M / "latex" / "main.tex").read_text(encoding="utf-8") == tex, "manuscript/latex/main.tex = generated source")
    ok("appendix" not in tex.lower() or "\\appendix" not in tex, "the manuscript has no appendix (supplementary material is separate)")
    stex = build_supplementary.tex_source()
    ok((M / "supplementary" / "supplementary.tex").read_text(encoding="utf-8") == stex, "supplementary.tex = source generated from supplementary.md")
    # 3. figures
    figs = {p.name: sha(p.read_bytes()) for p in (M / "figures").glob("*.png")}
    for n in z.namelist():
        if n.startswith("figures/") and n.endswith(".png"):
            ok(figs.get(pathlib.Path(n).name) == sha(z.read(n)), f"zip {n} = manuscript/figures")
    names = {"Figure1.png": "fig1_map.png", "Figure2.png": "fig2_protected.png", "Figure3.png": "fig3_decomposition.png",
             "Figure4.png": "fig4_upazila.png", "Figure5.png": "fig5_robustness.png", "Figure6.png": "fig6_harm.png"}
    for sub, src in names.items():
        p = SUB / "figures" / sub
        ok(p.exists() and sha(p.read_bytes()) == figs.get(src), f"submission/figures/{sub} = manuscript/figures/{src}")
    for f in ("figS1_blocks.png", "figS2_calibration.png"):
        p = M / "supplementary" / "figures" / f
        ok(p.exists() and sha(p.read_bytes()) == figs.get(f), f"supplementary figure {f} = manuscript/figures/{f}")
    # 4. PDFs
    with tempfile.TemporaryDirectory() as d:
        z.extractall(d)
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=d,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok(r.returncode == 0, "the submission zip compiles")
        fresh = pdf_text(pathlib.Path(d) / "main.pdf")
    main_text = pdf_text(SUB / "manuscript_MDPI_latex.pdf")
    ok(main_text == fresh, "submitted manuscript PDF text = fresh compilation of the submitted source")
    numbers_in(table_numbers((M / "manuscript.md").read_text(encoding="utf-8")), main_text, "Tables 1-2")
    supp_text = pdf_text(SUB / "supplementary.pdf")
    ok(supp_text == pdf_text(M / "supplementary" / "supplementary.pdf"), "submitted supplementary PDF = compiled supplementary source")
    numbers_in(table_numbers(before), supp_text, "Tables S1-S10")
    for item in ["Text S1", "Figure S1", "Figure S2"] + [f"Table S{i}" for i in range(1, 11)]:
        ok(re.search(re.escape(item) + r"(?!\d)", main_text) is not None, f"{item} is cited in the manuscript")
    if fails:
        sys.exit(1)
    print("\nThe submission files match the current sources.")


if __name__ == "__main__":
    main()
