"""LaTeX tables for paper/v4, so that no number is typed by hand. Regression contrasts come from analysis/v4_corrected
(refitted intervals, v4_corrected.py); everything else from analysis/v4."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AN, FIX, OUT = ROOT / "analysis" / "v4", ROOT / "analysis" / "v4_corrected", ROOT / "paper" / "v4" / "tables"
M = {"flan": "flan-t5-base", "qwen": "Qwen2.5-1.5B"}
f = lambda v: f"{v:.3f}".replace("0.", ".", 1)
g = lambda v: ("+" if v >= 0 else "$-$") + f"{abs(v):.3f}".replace("0.", ".", 1)
rng = lambda r: f"[{g(r.lo)}, {g(r.hi)}]"
pv = lambda p: f"{p:.3f}".replace("0.", ".", 1)


def write(name, spec, head, rows):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    text = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")


def both(rows_for):
    out = []
    for t in M:
        out += ([r"\midrule"] if out else []) + rows_for(t)
    return out


pr = pd.read_csv(FIX / "main_primary.csv")
H = {"H1 nested - subset": "H1: nested $-$ random subsets", "H2 nested - perm": "H2: nested $-$ reordered",
     "H3 nested - sample": "H3: nested $-$ resampled", "H4 LR+nested - LR": "H4: LR + nested $-$ LR"}
V = {"nested better": "nested better", "inconclusive": "inconclusive"}
write("primary", "llrlrl", r"Model & Contrast & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ & Reading", both(lambda t: [
    f"{M[t]} & {H[r.contrast]} & {g(r['diff'])} & {rng(r)} & {pv(r.p_holm)} & {V.get(r.verdict, r.verdict)}"
    for _, r in pr[pr.model == t].iterrows()]))

au = pd.read_csv(AN / "main_auroc.csv")
S = {"nested": "Nested prefixes", "subset": "Random subsets", "perm": "Reordered passages", "sample": "Resampled answers",
     "token NLL": "Token NLL", "NLI non-entailment": "NLI non-entailment", "LR single-depth": "LR, single depth",
     "LR single-depth + nested": "LR + nested", "LR single-depth + sample": "LR + resampled"}
def au_rows(t):
    a = au[(au.model == t) & (au.population == "answered")].set_index("score")
    b = au[(au.model == t) & (au.population == "all")].set_index("score")
    return [f"{M[t]} & {n} & {f(a.auroc[s])} & {f(a.squad_v2[s])} & {f(a.boolq[s])} & {f(a.hotpotqa[s])} & {f(b.auroc[s])}"
            for s, n in S.items()]
write("auroc", "llrrrrr", r"Model & Score & Mean & SQuAD v2 & BoolQ & HotpotQA & Mean, all q.", both(au_rows))

ex = pd.concat([pd.read_csv(FIX / f"explore_{t}.csv") for t in M])
acc = ex[ex.check.str.startswith("1 ")].pivot(index="name", columns="model", values="value")
one = ex[ex.check.str.startswith("2 ")].pivot(index="name", columns="model", values="value")
C = {"nested_1": "Top-1 passage", "nested_2": "Top-2", "nested_4": "Top-4", "subset_1": "Random 1 passage",
     "subset_2": "Random 2", "subset_4": "Random 4", "perm_0": "Reordering 1", "sample_0": "Sample 1"}
write("single", "lrrrr", r"& \multicolumn{2}{c}{flan-t5-base} & \multicolumn{2}{c}{Qwen2.5-1.5B} \\"
      "\n" r"Comparison answer & Accuracy & AUROC & Accuracy & AUROC",
      [f"{n} & {f(acc.flan[c])} & {f(one.flan[c])} & {f(acc.qwen[c])} & {f(one.qwen[c])}" for c, n in C.items()]
      + [r"\midrule", f"All three nested & & {f(one.flan['nested'])} & & {f(one.qwen['nested'])}"])

E5 = {"LR+a1 - LR": "LR + top-1 $-$ LR", "LR+nested - LR+a1": "LR + nested $-$ (LR + top-1)",
      "LR+controls+nested - LR+controls": "nested, added to LR + all controls",
      "LR+depth1+nested - LR+depth1": "nested, added to LR + top-1 confidence"}
E3 = {f"3 gold in both, size {k}": f"nested $-$ subset, gold in both, size {k}" for k in (1, 2, 4)}
def ex_rows(t):
    d = ex[ex.model == t]
    a = d[(d.check == "5 combined") & d.name.isin(E5)].set_index("name")
    b = d[d.check.isin(E3) & (d.name == "nested - subset")].set_index("check")
    return [f"{M[t]} & {E5[k]} & {int(a.n[k])} & {g(a.value[k])} & {rng(a.loc[k])}" for k in E5] + [
        f"{M[t]} & {E3[k]} & {int(b.n[k])} & {g(b.value[k])} & {rng(b.loc[k])}" for k in E3]
write("explore", "llrrl", r"Model & Contrast & $n$ & $\Delta$ & 95\% CI", both(ex_rows))

po = pd.read_csv(AN / "main_policy.csv")
P = ["fixed k=1", "fixed k=2", "fixed k=4", "fixed k=6", "TASR-style (repeat and margin)", "gate tau=0.5",
     "gate + trajectory tau=0.5", "gate tau=0.7", "gate + trajectory tau=0.7", "oracle depth (one call)"]
q = {t: po[po.model == t].set_index("policy") for t in M}
nm = lambda s: s.replace("tau=", r"$\tau$=").replace("k=", "$k$=").replace("gate", "risk gate")
write("policy", "lrrrr", r"& \multicolumn{2}{c}{flan-t5-base} & \multicolumn{2}{c}{Qwen2.5-1.5B} \\"
      "\n" "Policy & F1 & Tokens & F1 & Tokens",
      [f"{nm(p)} & {f(q['flan'].f1[p])} & {q['flan'].tokens[p]:.0f} & {f(q['qwen'].f1[p])} & {q['qwen'].tokens[p]:.0f}" for p in P])

if (AN / "confirm_tests.csv").exists():
    ct = pd.read_csv(FIX / "confirm_tests.csv")
    N = {"C1 a1 - one sample": "C1: top-1 $-$ one sample", "C2 LR+a1 - LR": "C2: LR + top-1 $-$ LR",
         "C3 LR+nested - LR+a1": "C3: LR + nested $-$ (LR + top-1)", **H}
    def ct_rows(t):
        out = []
        for _, r in ct[ct.model == t].iterrows():
            v = pv(r.p_holm) if r.contrast[:2] in ("C1", "C2") else (
                f"90\\% CI [{g(r.lo90)}, {g(r.hi90)}]" if r.contrast.startswith("C3") else "descriptive")
            out.append(f"{M[t]} & {N[r.contrast]} & {int(r.n)} & {g(r['diff'])} & {rng(r)} & {v}")
        return out
    write("confirm", "llrrll", r"Model & Contrast & $n$ & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ / basis", both(ct_rows))

if (AN / "weak_tests.csv").exists():
    wk, ch = pd.read_csv(FIX / "weak_tests.csv"), pd.read_csv(FIX / "weak_change.csv")
    W = {"W1": "W1: nested $-$ random subsets", "W2": "W2: nested $-$ reordered", "W3": "W3: nested $-$ resampled",
         "W4": "W4: LR + nested $-$ LR", "W5": "W5: LR + top-1 $-$ LR", "W6": "W6: LR + nested $-$ (LR + top-1)"}
    def wk_rows(t):
        c = ch[ch.model == t].set_index("contrast")
        return [f"{M[t]} & {W[r.contrast[:2]]} & {g(r['diff'])} & {rng(r)} & "
                f"{pv(r.p_holm) if r.contrast[:2] != 'W6' else 'equivalence'} & {g(c.change[r.contrast])} & {rng(c.loc[r.contrast])}"
                for _, r in wk[wk.model == t].iterrows()]
    write("weak", "llrlrrl", r"Model & Contrast & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ & Change & 95\% CI of change", both(wk_rows))

if (AN / "samples10_tests.csv").exists():
    st, sa = pd.read_csv(FIX / "samples10_tests.csv"), pd.read_csv(AN / "samples10_auroc.csv")
    N10 = {"S1 nested - sample10": "S1: nested $-$ ten samples", "S2 nested - se10": "S2: nested $-$ semantic entropy",
           "S3 LR+se10+nested - LR+se10": "S3: nested, added to LR + semantic entropy",
           "sample10 - sample": "ten samples $-$ three samples"}
    write("samples", "llrlr", r"Model & Contrast & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$", both(lambda t: [
        f"{M[t]} & {N10[r.contrast]} & {g(r['diff'])} & {rng(r)} & {pv(r.p_holm) if r.contrast[0] == 'S' else 'descriptive'}"
        for _, r in st[(st.model == t) & st.contrast.isin(N10)].iterrows()]))
print("written:", *sorted(p.name for p in OUT.glob("*.tex")))
