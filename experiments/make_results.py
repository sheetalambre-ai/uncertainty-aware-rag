"""Fill the tables in docs/RESULTS.md from the result files in analysis/.

  python experiments/make_results.py           rewrite the tables
  python experiments/make_results.py --check   exit with an error if the document and the result files disagree (runs in CI)

Each table sits between `<!-- table:NAME -->` and `<!-- end -->`. The text around it is written by hand.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOC, AN = ROOT / "docs" / "RESULTS.md", ROOT / "analysis"
MODELS = {"flan": "flan-t5-base", "qwen": "Qwen2.5-1.5B"}
WORDS = {
    "nested": "depths 1, 2, 4", "subset": "random subsets", "perm": "reordered passages", "sample": "3 samples", "a1": "top passage",
    "one sample": "1 sample", "sample10": "10 samples", "se10": "semantic entropy of 10 samples", "anchored": "anchored subsets",
    "LR": "single-depth scores", "LR+nested": "single-depth + depths", "LR+a1": "single-depth + top passage",
    "LR+se10": "single-depth + entropy", "LR+se10+nested": "single-depth + entropy + depths", "LR+anchored": "single-depth + anchored",
}


def signed(x):
    return f"{x:+.3f}".replace("0.", ".", 1).replace("-", "\N{MINUS SIGN}")


def interval(lo, hi):
    return f"[{signed(lo)}, {signed(hi)}]"


def p_value(p):
    return "" if pd.isna(p) else "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def contrast_words(c):
    m = re.fullmatch(r"(?:([A-Z]\d) )?(.+) - (.+)", c)
    code, a, b = m.groups()
    return f"{code or ''} | {WORDS[a]} \N{MINUS SIGN} {WORDS[b]}"


def contrasts(path, keep=None, equivalence=()):
    """One row per contrast: estimate, 95% interval and Holm-corrected p for each model.
    `equivalence`: contrasts whose planned test is equivalence; they show the 90% interval's verdict instead of p."""
    d = pd.read_csv(AN / path)
    out = ["| | Contrast | " + " | ".join(f"{m} | Holm p" for m in MODELS.values()) + " |", "|---|---|" + "---|---|" * len(MODELS)]
    for c in keep or list(dict.fromkeys(d.contrast)):
        cells = []
        for m in MODELS:
            r = d[(d.model == m) & (d.contrast == c)].iloc[0]
            last = ("equivalent" if r.equivalent else "not shown") if c in equivalence else p_value(r.p_holm)
            est = f"{signed(r['diff'])} {interval(r.lo, r.hi)}"
            cells += [f"**{est}**" if c not in equivalence and r.p_holm < 0.05 else est, last]
        out.append(f"| {contrast_words(c)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def robustness(*checks, places=3):
    d = pd.concat([pd.read_csv(AN / "robustness" / f"{m}.csv") for m in MODELS])
    out = ["| | " + " | ".join(MODELS.values()) + " |", "|---|" + "---|" * len(MODELS)]
    for check in checks:
        s = d[d.check == check]
        for name in dict.fromkeys(s.name):
            cells = []
            for m in MODELS:
                r = s[(s.model == m) & (s.name == name)].iloc[0]
                diff = "difference" in check or "change" in check
                show = signed if diff else (lambda x: f"{x:.{places}f}".lstrip("0"))
                cells.append(show(r.value) + ("" if pd.isna(r.lo) else f" [{show(r.lo)}, {show(r.hi)}]"))
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def anchored():
    d = pd.read_csv(AN / "v4e" / "tests.csv")
    out = ["| | Contrast | Model | Difference [95%] | 90% interval | Holm p | Verdict |", "|---|---|---|---|---|---|---|"]
    for r in d.sort_values(["contrast", "model"]).itertuples():
        out.append(f"| {contrast_words(r.contrast)} | {MODELS[r.model]} | {signed(r.diff)} {interval(r.lo, r.hi)} | {interval(r.lo90, r.hi90)} | {p_value(r.p_holm)} | {r.verdict} |")
    return "\n".join(out)


TABLES = {
    "main": lambda: contrasts("v4_corrected/main_primary.csv"),
    "confirm": lambda: contrasts("v4_corrected/confirm_tests.csv", ["C1 a1 - one sample", "C2 LR+a1 - LR", "C3 LR+nested - LR+a1"], ["C3 LR+nested - LR+a1"]),
    "weak": lambda: contrasts("v4_corrected/weak_tests.csv", equivalence=["W6 LR+nested - LR+a1"]),
    "samples10": lambda: contrasts("v4_corrected/samples10_tests.csv", ["S1 nested - sample10", "S2 nested - se10", "S3 LR+se10+nested - LR+se10"]),
    "anchored": anchored,
    "other_model": lambda: robustness("1 signal alone, AUROC", "1 signal alone, difference"),
    "other_model_combined": lambda: robustness("1 combined, difference in AUROC"),
    "coverage": lambda: robustness("4 unused questions, error rate keeping the safest 50%", "4 change in that error rate"),
    "calibration": lambda: robustness("3 unused questions, calibration error"),
}


def fill(text):
    names = re.findall(r"<!-- table:(\w+) -->", text)
    for n in names:
        text = re.sub(rf"(<!-- table:{n} -->\n).*?(<!-- end -->)", lambda m: f"{m[1]}{TABLES[n]()}\n{m[2]}", text, flags=re.S)
    return text, names


def main():
    old = DOC.read_text(encoding="utf-8")
    new, names = fill(old)
    if "--check" in sys.argv:
        if new != old:
            sys.exit("docs/RESULTS.md does not match the result files. Run: python experiments/make_results.py")
        print(f"{len(names)} tables match the result files")
        return
    DOC.write_text(new, encoding="utf-8", newline="\n")
    print(f"wrote {len(names)} tables: {', '.join(names)}")


if __name__ == "__main__":
    main()
