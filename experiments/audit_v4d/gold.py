"""Independent check of every stored question, label and gold flag against the raw Hugging Face datasets."""
import json,os
os.environ.update(HF_DATASETS_OFFLINE="1",HF_HUB_OFFLINE="1")
from datasets import load_dataset
Q=[json.loads(l) for l in open("results/v4/questions.jsonl",encoding="utf8")]; cap=lambda t:" ".join(t.split()[:220]); bad=[];flag=0;late=0;n=0
s={r["id"]:r for r in load_dataset("squad_v2",split="validation")}; b=load_dataset("google/boolq",split="validation"); h={r["id"]:r for r in load_dataset("hotpot_qa","fullwiki",split="validation")}
for q in Q:
    if q["dataset"]=="squad_v2":
        r=s[q["id"]]; ok=q["q"]==r["question"].strip() and set(q["golds"])==set(r["answers"]["text"]) and q["answerable"]==bool(r["answers"]["text"]); g={cap(r["context"])}; m=[p.split(": ",1)[1] if p.split(": ",1)[0]==r["title"].replace("_"," ") else None for p in q["passages"]]; fl=[x in g for x in m]
        if q["answerable"]: n+=1; late+=not any(a in cap(r["context"]) or a.split()[0] in cap(r["context"]) for a in q["golds"])
    elif q["dataset"]=="boolq":
        r=b[int(q["id"].split("-")[1])]; ok=q["q"].lower()==(r["question"].strip()+"?").lower() and q["golds"]==["yes" if r["answer"] else "no"]; fl=[p==cap(r["passage"]) for p in q["passages"]]
    else:
        r=h[q["id"]]; ok=q["q"]==r["question"].strip() and q["golds"]==[r["answer"]]; T=set(r["supporting_facts"]["title"]); fl=[any(p.startswith(t+": ") for t in T) for p in q["passages"]]
    if not ok: bad.append(q["id"])
    if fl!=q["is_gold"]: flag+=1; ex=(q["dataset"],q["id"],fl,q["is_gold"])
print("questions checked",len(Q),"| wrong text, answer or answerable flag:",len(bad),bad[:3],"| gold-passage flags that differ:",flag, ex if flag else "")
print("SQuAD answerable questions whose answer was cut off by the 220-word cap:",late,"of",n)
