import os,sys,json,subprocess,shutil,random
from pathlib import Path
S=Path(sys.argv[1])/"sb"; os.chdir(S); sys.path[:0]=[str(S/"experiments"),str(S)]
import v4_run as R, v4d_run as D, v4_analyze as A, v4d_models as M
import uncertainty_rag.generator as G, numpy as np, pandas as pd
assert str(D.OUT).startswith(str(S))
class Fake:                       # deterministic stand-in model: answers depend on the prompt only
    calls=0
    def __init__(s,*a,**k): pass
    def generate_batch(s,items,batch_size=None):
        Fake.calls+=len(items); return [dict(prediction=f"ans{len(' '.join(c))}",gen_nll=.1,gen_token_entropy=.1,gen_max_entropy=.1,gen_min_prob=.9,gen_logit_margin=1.,input_tokens=9,generated_tokens=2,input_truncated=0.) for q,c,t in items]
    def sample_batch(s,items,n,temperature=1.,seed=0,batch_size=0): return [[f"seed{seed+i}"]*n for i in range(len(items))]
G.SLMGenerator=Fake; R.OUT=D.OUT; R.N_CONTROL=10; f=D.OUT/"gen_t_raw_main.jsonl"
run=lambda lim:R.generate("m","t_raw","main",12,8,lim)
run(48); whole=f.read_text(); f.unlink()
run(17); run(48); print("RESUME after 17 of 48: same rows and seeds as an uninterrupted run:",whole==f.read_text(),"| duplicates",48-len({r['id'] for r in R.read_jsonl(f)}))
c=Fake.calls; run(48); print("REPEATED run: extra model calls",Fake.calls-c)
f.write_text(whole[:-40]); 
try: run(48); print("TORN last line: resumed")
except Exception as e: print("TORN last line (process killed mid-write): resume crashes with",type(e).__name__)
f.unlink()
# child killed by the system (out of memory): what does the job report?
print("KILLED CHILD: exit code -9 counted as failure by the job's test `p.wait() > 0`:",-9>0)
# wrong model's rows under a new tag
rows=[json.loads(l) for l in open(S/"results/v4/gen_qwen_main.jsonl",encoding="utf8")]
for r in rows: r["samples"]=(r["samples"]*4)[:10]
(D.OUT/"gen_gemma3_raw_main.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
R.nli=lambda *a:None; D.C.semantic=lambda *a:None; D.score("gemma3","main"); print("CROSS-MODEL: Qwen2.5 rows filed as gemma3 were accepted by score(); model field says",rows[0]["model"])
# analysis on missing / reordered / misassigned rows
D.C.OUT=D.STRONG; A.OUT=S/"results/v4"; full=A.load("qwen","main"); g=S/"results/v4/gen_qwen_main.jsonl"; keep=g.read_text(encoding="utf8"); L=keep.splitlines(True)
key=["id","error","dis_nested","dis_subset","dis_sample","answer"]
random.Random(0).shuffle(L); g.write_text("".join(L),encoding="utf8"); z=A.load("qwen","main")
print("ORDER: shuffled rows give identical per-question values:",full[key].sort_values("id").reset_index(drop=True).equals(z[key].sort_values("id").reset_index(drop=True)))
from uncertainty_rag.controls import stratified_auroc
b=A.single_depth(6)+["dis_nested"]; u=lambda d:d[~d.abstain].reset_index(drop=True); F,Z=u(full),u(z)
print("ORDER: LR+nested AUROC original %.5f shuffled %.5f"%tuple(stratified_auroc(A.crossfit(d,b,d.error.to_numpy()),d.error.to_numpy(),d.dataset.to_numpy()) for d in (F,Z)))
g.write_text("".join(L[:900]),encoding="utf8"); print("MISSING: v4_analyze.load accepts 900 of 1200 rows without a warning:",len(A.load("qwen","main")))
g.write_text(keep,encoding="utf8")
# leakage in cross-fitting: shuffled labels must give chance
rng=np.random.default_rng(0); y0=F.error.to_numpy(); st=F.dataset.to_numpy(); out=[]
for _ in range(25):
    y=y0.copy()
    for d in np.unique(st): y[st==d]=rng.permutation(y[st==d])
    out.append((stratified_auroc(A.crossfit(F,b,y),y,st),stratified_auroc(F.dis_nested.to_numpy(),y,st)))
print("SHUFFLED LABELS: mean AUROC LR+nested %.3f, nested %.3f (should be .5); sd %.3f"%(*np.mean(out,0),np.std([o[0] for o in out])))
tr=[set(F.cluster[i])&set(F.cluster[j]) for i,j in A.folds(F)]; print("clusters shared by train and test folds:",sum(map(len,tr)))
