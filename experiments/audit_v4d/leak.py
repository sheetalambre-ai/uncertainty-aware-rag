import json,re,sys,collections,itertools
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path[:0]=["experiments","."]
import v4_run as R
from uncertainty_rag.generator import build_prompt
Q=R.read_jsonl("results/v4/questions.jsonl"); print("questions",len(Q),collections.Counter((q["dataset"],q["split"]) for q in Q))
print("fields",sorted(Q[0]))
print("dup ids",len(Q)-len({q["id"] for q in Q}))
n=lambda s:re.sub(r"\W+"," ",s.lower()).strip()
by=collections.defaultdict(list)
for q in Q: by[n(q["q"])].append(q)
print("exact duplicate question text:",[[(q["id"],q["split"],q["golds"],q["answerable"]) for q in v] for v in by.values() if len(v)>1])
cnt={}
for q in Q: cnt.setdefault(q["dataset"],[]).append(q)
first={}
for d,qs in cnt.items():
    m=[q for q in qs if q["split"]=="main"]
    for i,q in enumerate(m): first[q["id"]]="study" if i<400 else "confirm"
    for q in qs:
        if q["split"]=="pilot": first[q["id"]]="pilot"
for d,qs in cnt.items():
    T=TfidfVectorizer(ngram_range=(1,2),token_pattern=r"\w+").fit_transform([q["q"] for q in qs]); S=(T@T.T).toarray(); np.fill_diagonal(S,0)
    ij=[(S[i,j],i,j) for i,j in zip(*np.where(np.triu(S)>=.7))]
    print(d,"near-dup pairs tfidf>=.7:",len(ij),"cross-split:",sum(first[qs[i]["id"]]!=first[qs[j]["id"]] for _,i,j in ij))
    for s,i,j in sorted(ij,reverse=True)[:4]: print("   %.2f"%s,first[qs[i]["id"]],first[qs[j]["id"]],"|",qs[i]["q"],"|",qs[j]["q"],"|",qs[i]["golds"][:1],qs[j]["golds"][:1])
    for a,b in (("pilot","study"),("study","confirm")):
        ca={q["cluster"] for q in qs if first[q["id"]]==a}; cb=[q for q in qs if first[q["id"]]==b]
        pa={p for q in qs if first[q["id"]]==a for p in q["passages"]}
        print("  ",a,"->",b,": share of",b,"questions whose cluster is in",a,round(np.mean([q["cluster"] in ca for q in cb]),3),"| share a top-6 passage",round(np.mean([any(p in pa for p in q["passages"]) for q in cb]),3))
# label leakage into the prompt
bad=0
for q in Q:
    for c,ix in R.prompts_for(q).items():
        p=build_prompt(q["q"],[q["passages"][j] for j in ix],q["qtype"])
        rebuilt=p.replace(q["q"],"").split("Context:\n")[1].split("\n\nQuestion:")[0]
        if q["id"] in p or any(k in p for k in ("golds","is_gold","answerable","cluster","rerank")) and not any(k in " ".join(q["passages"])+q["q"] for k in ("golds","is_gold","answerable","cluster","rerank")): bad+=1
print("prompts containing id or metadata:",bad)
print("qtype by dataset",collections.Counter((q["dataset"],q["qtype"]) for q in Q))
print("answer string inside own question:",{d:round(np.mean([any(n(g) and f" {n(g)} " in f" {n(q['q'])} " for g in q["golds"]) for q in qs if q["qtype"]=="factoid" and q["answerable"]] or [0]),3) for d,qs in cnt.items()})
print("hotpot 'A or B' comparison questions:",round(np.mean([" or " in q["q"].lower() for q in cnt["hotpotqa"]]),3))
# order carries label?
for d,qs in cnt.items():
    m=[q for q in qs if first[q["id"]]=="study"]
    if d=="squad_v2":
        a=np.array([q["answerable"] for q in m]); print("squad answerable by even/odd position",a[::2].mean(),a[1::2].mean())
    if d=="boolq":
        y=np.array([q["golds"][0]=="yes" for q in m]); print("boolq yes rate",y.mean(),"lag-1 corr",round(np.corrcoef(y[1:],y[:-1])[0,1],3))
print("empty/dup passages:",sum(any(not p.strip() for p in q["passages"]) for q in Q),sum(len(set(q["passages"]))<6 for q in Q))
print("clusters in study:",{d:len({q['cluster'] for q in qs if first[q['id']]=='study'}) for d,qs in cnt.items()})
same=[ [q["subsets"][i]==list(range(k)) for i,k in enumerate((1,2,4))] for q in Q if first[q["id"]]=="study"]; print("subset identical to nested prompt at k=1,2,4:",np.mean(same,0).round(3))
print("recall gold in top k (answerable)",{d:[round(np.mean([any(q["is_gold"][:k]) for q in qs if q["answerable"] and first[q["id"]]=="study"]),3) for k in (1,2,4,6)] for d,qs in cnt.items()})
