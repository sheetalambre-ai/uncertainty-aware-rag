import json,sys,collections,re
import numpy as np
sys.path[:0]=["experiments","."]
import v4_run as R
from uncertainty_rag.metrics import is_abstention
Q={q["id"]:q for q in R.read_jsonl("results/v4/questions.jsonl")}
for f in ["v4/gen_flan_main","v4/gen_qwen_main","v4/gen_flan_confirm","v4/gen_qwen_confirm","v4c/gen_flan_main","v4c/gen_qwen_main","v4d/gen_qwen25nf4_raw_pilot"]:
    r=R.read_jsonl(f"results/{f}.jsonl"); o=[(x["id"],c,v) for x in r for c,v in x["out"].items()]
    print("\n==",f,"rows",len(r),"dup ids",len(r)-len({x["id"] for x in r}),"models",{x["model"] for x in r},"conds",{len(x["out"]) for x in r},"samples",{len(x["samples"]) for x in r}, "row fields",sorted(r[0]))
    print(" fallback signature (input_tokens 0):",sum(v["input_tokens"]==0 for *_,v in o),"| zero generated tokens:",sum(v["generated_tokens"]==0 for *_,v in o),
      "| hit token cap: factoid",round(np.mean([v["generated_tokens"]>=24 for i,_,v in o if Q[i]["qtype"]=="factoid"]),4),"boolean",round(np.mean([v["generated_tokens"]>=8 for i,_,v in o if Q[i]["qtype"]=="boolean"]),4))
    b=[v for i,_,v in o if Q[i]["qtype"]=="boolean"]; print(" boolean answers",collections.Counter(v["prediction"] for v in b), "| 'unknown' with >3 tokens:",sum(v["prediction"]=="unknown" and v["generated_tokens"]>3 for v in b))
    a=[v["prediction"] for i,_,v in o if Q[i]["qtype"]=="factoid"]
    sus=[p for p in a if not is_abstention(p) and re.search(r"not (mention|provid|stat|specif|contain|give|enough|know)|no information|does not|doesn.t|cannot|unknown|insufficient",p.lower())]
    print(" refusal-like answers scored as answers:",len(sus),"of",len(a),collections.Counter(sus).most_common(4))
    print(" abstention forms",collections.Counter(p.lower() for p in a if is_abstention(p)).most_common(5))
def same(f,g):
    a={x["id"]:x for x in R.read_jsonl(f)}; b={x["id"]:x for x in R.read_jsonl(g)}; k=set(a)&set(b)
    return round(np.mean([a[i]["out"]["nested_6"]["prediction"]==b[i]["out"]["nested_6"]["prediction"] for i in k]),3), round(np.mean([a[i]["samples"]==b[i]["samples"] for i in k]),3), round(np.mean([a[i]["out"]["nested_6"]["gen_nll"]==b[i]["out"]["nested_6"]["gen_nll"] for i in k]),3)
print("\ncopy check a6 same / samples same / identical nll: flan vs qwen",same("results/v4/gen_flan_main.jsonl","results/v4/gen_qwen_main.jsonl"),"strong vs weak qwen",same("results/v4/gen_qwen_main.jsonl","results/v4c/gen_qwen_main.jsonl"))
m={x["id"] for x in R.read_jsonl("results/v4/gen_qwen_main.jsonl")}; c={x["id"] for x in R.read_jsonl("results/v4/gen_qwen_confirm.jsonl")}; print("main & confirm overlap",len(m&c))
# earlier generations of this project: did they already use v4's evaluation questions?
import glob
qs={re.sub(r"\W+"," ",q["q"].lower()).strip():i for i,q in Q.items()}
for p in glob.glob("**/*.csv",recursive=True)+glob.glob("**/*.jsonl",recursive=True):
    if any(s in p for s in ("ragenv","v4","node_modules")): continue
    try: t=open(p,encoding="utf8",errors="ignore").read()
    except Exception: continue
    hit=sum(1 for i in Q if len(i)>12 and i in t)
    if hit: print("older file",p,"contains",hit,"v4 question ids")
