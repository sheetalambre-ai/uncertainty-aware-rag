"""Human check of the 170 sampled error labels.

  python experiments/v4_label_adjudicate.py build    -> results/v4c/label_adjudication.xlsx (to fill in) and label_adjudication_key.csv (do not open first)
  python experiments/v4_label_adjudicate.py score    -> analysis/v4/label_adjudicated.csv and a comparison with token F1 and the AI labels

The sheet never shows the model, the F1 label or the AI label. Texts come from the original datasets and saved model outputs, not from the sample file.
"""
import re
import sys

import pandas as pd

import v4_run as R  # offline mode

BOOK, KEY = R.ROOT / "results/v4c/label_adjudication.xlsx", R.ROOT / "results/v4c/label_adjudication_key.csv"
VERDICTS = ["Right", "Wrong", "Borderline", "Can't tell"]
HEAD = ["Item", "Dataset", "Question", "Reference answer(s)", "Model answer", "Key evidence", "Passages", "Verdict", "Reference looks wrong?", "Notes"]


def records():
    """One dict per item, joined by id from the raw datasets, the v4 question file and the v4 generations."""
    from datasets import load_dataset

    items = pd.read_csv(R.ROOT / "analysis/v4/label_check_items.csv")
    qs = {q["id"]: q for q in R.read_jsonl(R.ROOT / "results/v4/questions.jsonl")}
    gen = {t: {r["id"]: r["out"]["nested_6"]["prediction"] for r in R.read_jsonl(R.ROOT / f"results/v4/gen_{t}_main.jsonl")} for t in ("flan", "qwen")}
    want = set(items.id)
    squad = {r["id"]: r for r in load_dataset("squad_v2", split="validation") if r["id"] in want}
    hotpot = {r["id"]: r for r in load_dataset("hotpot_qa", "fullwiki", split="validation") if r["id"] in want}
    # The fullwiki version lists only retrieved pages. Take absent evidence pages from other questions' lists (same title, same Wikipedia dump).
    need = {t for r in hotpot.values() for t in r["supporting_facts"]["title"]} - {None}
    pages = {}
    for split in ("validation", "train"):
        for c in load_dataset("hotpot_qa", "fullwiki", split=split)["context"]:
            for t, x in zip(c["title"], c["sentences"]):
                if t in need and x not in pages.setdefault(t, []):
                    pages[t].append(x)
    out = []
    for it in items.itertuples():
        q, full, missing = qs[it.id], [], []
        if it.dataset == "squad_v2":
            r = squad[it.id]
            golds, c = list(dict.fromkeys(r["answers"]["text"])), r["context"]
            keep, pos = [], 0
            for s in re.split(r"(?<=[.!?])\s+", c):  # sentences that overlap a reference answer
                a = c.index(s, pos)
                pos = a + len(s)
                if any(b < pos and b + len(t) > a for b, t in zip(r["answers"]["answer_start"], r["answers"]["text"])):
                    keep.append(s)
            key, full = f"[{r['title'].replace('_', ' ')}] " + " ".join(keep), [(r["title"].replace("_", " "), c)]
        else:
            r = hotpot[it.id]
            golds, key, ctx = [r["answer"]], [], dict(zip(r["context"]["title"], r["context"]["sentences"]))
            sup = list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
            for t in dict.fromkeys(t for t, _ in sup):
                top = max(k for u, k in sup if u == t)
                if t not in ctx and any(len(x) > top for x in pages.get(t, [])):
                    ctx[t] = next(x for x in pages[t] if len(x) > top)
                if t in ctx:
                    key.append(f"[{t}] " + " ".join(ctx[t][k].strip() for u, k in sup if u == t and k < len(ctx[t])))
                    full.append((t, "".join(ctx[t])))
                else:
                    missing.append(t)
            key = "\n".join(key + [f"[{t}] Page not in the local dataset. Look up: https://en.wikipedia.org/wiki/{t.replace(' ', '_')}" for t in missing])
        out.append(dict(item=it.item, id=it.id, model=it.model, dataset=it.dataset, question=r["question"].strip(), golds=golds, answer=gen[it.model][it.id],
                        key=key, full=full, missing=missing, seen=list(zip(q["passages"], q["is_gold"])), f1_error=it.f1_error, ai_label=it.ai_label))
    return out


def build():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    if BOOK.exists():
        sys.exit(f"{BOOK.name} already exists and may hold your verdicts; it is never replaced. Rename it first.")
    rec = records()
    wb = Workbook()
    guide, ws, ps = wb.active, wb.create_sheet("Adjudicate"), wb.create_sheet("Passages")
    guide.title = "Start here"
    font, bold, top = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), Alignment(wrap_text=True, vertical="top")
    dark, fill = PatternFill("solid", fgColor="1F3864"), PatternFill("solid", fgColor="FFF9DB")
    line = Border(bottom=Side(style="thin", color="D0D0D0"))

    def put(sheet, r, c, v, f=font, a=top, **kw):
        x = sheet.cell(r, c, v)
        x.font, x.alignment = f, a
        if isinstance(v, str) and not kw.get("formula"):
            x.data_type = "s"  # an answer that starts with "=" stays text
        return x

    def header(sheet, names, widths):
        for c, (n, w) in enumerate(zip(names, widths), 1):
            x = put(sheet, 1, c, n, Font(name="Arial", size=10, bold=True, color="FFFFFF"), Alignment(wrap_text=True, vertical="center"))
            x.fill = dark
            sheet.column_dimensions[x.column_letter].width = w
        sheet.freeze_panes = "A2"

    header(ps, ["Item", "Source", "Title / rank", "Supports the reference answer?", "Text"], [7, 24, 26, 18, 120])
    n, where = 2, {}
    for r in rec:
        where[r["item"]] = n
        rows = [("Original dataset", t, "yes", x) for t, x in r["full"]] + [("Shown to the model", f"Rank {k}", "yes" if g else "", p) for k, (p, g) in enumerate(r["seen"], 1)]
        for row in rows:
            for c, v in enumerate((r["item"], *row), 1):
                put(ps, n, c, v).border = line
            n += 1
    ps.auto_filter.ref = f"A1:E{n - 1}"

    header(ws, HEAD, [7, 11, 38, 26, 30, 62, 11, 13, 15, 32])
    for i, r in enumerate(rec, 2):
        vals = [r["item"], {"squad_v2": "SQuAD v2", "hotpotqa": "HotpotQA"}[r["dataset"]], r["question"], "\n".join(r["golds"]), r["answer"], r["key"], "open"]
        for c, v in enumerate(vals, 1):
            put(ws, i, c, v).border = line
        link = ws.cell(i, 7)
        link.hyperlink = f"#Passages!A{where[r['item']]}"
        link.font = Font(name="Arial", size=10, color="0563C1", underline="single")
        for c in (8, 9, 10):
            put(ws, i, c, None).fill = fill
            ws.cell(i, c).border = line
        size = lambda t, w: sum(1 + len(p) // w for p in str(t).split("\n"))
        ws.row_dimensions[i].height = min(400, 14 * max(size(r["question"], 36), size(vals[3], 24), size(r["answer"], 28), size(r["key"], 60)) + 6)
    last = len(rec) + 1
    for col, opts in (("H", VERDICTS), ("I", ["Yes"])):
        v = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True, showErrorMessage=True, error="Choose a value from the list.")
        v.add(f"{col}2:{col}{last}")
        ws.add_data_validation(v)
    ws.auto_filter.ref = f"A1:J{last}"
    ws.freeze_panes = "C2"

    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 24, 105
    text = [("Checking 170 answers by hand", None), ("What to do", "On the Adjudicate sheet, choose a Verdict for every row. Fill in only the yellow columns. Judge whether the model answer is a correct answer to the question."),
            ("Right", "Means the same as a reference answer, or is equally correct according to the passages. Extra words, a full sentence or another spelling are fine."),
            ("Wrong", "Gives a different or false answer, does not answer the question, or adds a false claim that changes the answer."),
            ("Borderline", "Partly right: incomplete, too vague or too broad for you to call it right or wrong."),
            ("Can't tell", "The evidence here is not enough to decide. Say why in Notes."),
            ("Reference looks wrong?", "Choose Yes if the reference answer itself seems wrong or is only one of several valid answers. Still judge the model answer on the evidence."),
            ("Key evidence", "The sentences the dataset's authors marked as support. \"open\" jumps to the full original passage and the six passages the model was shown. Where a HotpotQA evidence page is not in the local dataset, a Wikipedia address is given instead; today's page may differ from the 2017 version the question was based on."),
            ("Example", "Question: Who wrote Hamlet?  Reference: Shakespeare  Model answer: It was written by William Shakespeare.  Verdict: Right"),
            ("Hidden on purpose", "The model, the automatic score and the AI's earlier verdict are not shown, so that they cannot influence you. Please do not open label_adjudication_key.csv or label_check_items.csv until you finish. Some questions appear twice because both models were sampled."),
            ("When finished", "Save the file and run: python experiments/v4_label_adjudicate.py score")]
    for i, (a, b) in enumerate(text, 1):
        put(guide, i, 1, a, Font(name="Arial", size=14, bold=True) if i == 1 else bold, Alignment(vertical="top"))
        if b:
            put(guide, i, 2, b)
            guide.row_dimensions[i].height = 14 * (1 + len(b) // 105) + 4
    k = len(text) + 2
    for j, (a, f) in enumerate([("Judged so far", f"=COUNTA(Adjudicate!H2:H{last})"), ("Still to do", f"=COUNTA(Adjudicate!A2:A{last})-B{k}")]):
        put(guide, k + j, 1, a, bold)
        put(guide, k + j, 2, f, formula=True).alignment = Alignment(horizontal="left")
    put(guide, k + 3, 1, "Sources", bold)
    put(guide, k + 3, 2, "Questions, references and passages: SQuAD v2 and HotpotQA (CC BY-SA 4.0), validation sets. Model answers: saved v4 outputs.")
    for s in (ws, ps):
        s.page_setup.orientation, s.page_setup.fitToWidth, s.page_setup.fitToHeight = "landscape", 1, 0
        s.sheet_properties.pageSetUpPr.fitToPage = True
        s.print_title_rows = "1:1"
    wb.save(BOOK)
    pd.DataFrame(rec)[["item", "id", "model", "dataset", "f1_error", "ai_label"]].to_csv(KEY, index=False)
    print(f"{len(rec)} items, {n - 2} passage rows, {sum(bool(r['missing']) for r in rec)} items with evidence pages missing from the dataset")


def score():
    t = pd.read_excel(BOOK, sheet_name="Adjudicate").merge(pd.read_csv(KEY), left_on="Item", right_on="item", validate="1:1")
    left = t.Verdict.isna().sum()
    if left or len(t) != 170 or not t.Verdict.isin(VERDICTS).all():
        sys.exit(f"{left} rows still need a verdict; nothing was written")
    t["human_label"], t["reference_doubted"] = t.Verdict.str.lower(), t["Reference looks wrong?"].eq("Yes")
    t[["item", "model", "dataset", "id", "f1_error", "ai_label", "human_label", "reference_doubted"]].to_csv(R.ROOT / "analysis/v4/label_adjudicated.csv", index=False)
    print("Human verdicts by automatic label\n", pd.crosstab([t.model, t.f1_error], t.human_label).to_string())
    print("\nAI against human\n", pd.crosstab(t.ai_label, t.human_label).to_string())


if __name__ == "__main__":
    dict(build=build, score=score)[sys.argv[1]]()
