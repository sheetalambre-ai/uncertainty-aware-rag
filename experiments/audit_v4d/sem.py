import json,os,re,string,torch,numpy as np
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
from collections import Counter
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download
Q=[json.loads(l) for l in open("results/v4/questions.jsonl",encoding="utf8")]; c=Counter(); sp=[]
for q in Q:
    if q["split"]=="pilot": sp.append("pilot"); continue
    c[q["dataset"]]+=1; sp.append("study" if c[q["dataset"]]<=400 else "confirm")
e=SentenceTransformer(snapshot_download("sentence-transformers/all-MiniLM-L6-v2",local_files_only=True),device="cuda").encode([q["q"] for q in Q],batch_size=256,normalize_embeddings=True); S=np.triu(e@e.T,1)
for t in (.95,.9): 
    i,j=np.where(S>t); print(f"semantic pairs cosine>{t}:",len(i),"| cross-split",sum(sp[a]!=sp[b] for a,b in zip(i,j)),"| pilot-study",sum({sp[a],sp[b]}=={"pilot","study"} for a,b in zip(i,j)))
from transformers import AutoTokenizer,AutoModelForCausalLM
n="Qwen/Qwen2.5-1.5B-Instruct"; t=AutoTokenizer.from_pretrained(n,padding_side="left"); m=AutoModelForCausalLM.from_pretrained(n,torch_dtype=torch.float16).eval().cuda()
N=lambda s:re.sub(r"\b(a|an|the)\b"," ","".join(x for x in s.lower() if x not in string.punctuation)).split()
def f1(a,b):
    a,b=N(a),N(b); k=sum((Counter(a)&Counter(b)).values()); return 2*k/(len(a)+len(b)) if k else 0
old={r["id"]:r["out"]["nested_6"]["prediction"] for r in map(json.loads,open("results/v4/gen_qwen_main.jsonl",encoding="utf8"))}
for d in ("squad_v2","hotpotqa","boolq"):
    qs=[q for q,s in zip(Q,sp) if q["dataset"]==d and s=="study" and q["answerable"]][:120]; o=[]
    for i in range(0,120,40):
        b=t([t.apply_chat_template([dict(role="user",content=("Answer yes or no only: " if d=="boolq" else "Answer with the shortest possible phrase only: ")+q["q"])],tokenize=False,add_generation_prompt=True) for q in qs[i:i+40]],return_tensors="pt",padding=True).to("cuda")
        with torch.no_grad(): g=m.generate(**b,max_new_tokens=20,do_sample=False)
        o+=t.batch_decode(g[:,b.input_ids.shape[1]:],skip_special_tokens=True)
    print(d,"closed-book (no passages) correct %.2f"%np.mean([max(f1(a,g) for g in q["golds"])>=.5 for a,q in zip(o,qs)]),"| with six passages %.2f"%np.mean([max(f1(old[q["id"]],g) for g in q["golds"])>=.5 for q in qs]), "| always-'yes' rate" if d=="boolq" else "", round(np.mean([q["golds"]==["yes"] for q in qs]),2) if d=="boolq" else "")
