import sys,os,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore")
sys.path[:0]=["experiments","."]
import v4_analyze as AN, v4c_analyze as Z, v4c_run as C
from uncertainty_rag.controls import stratified_auroc as SA, auroc, agreement
from sklearn.metrics import roc_auc_score
D={t:Z.load(t,C.STRONG) for t in ("flan","qwen")}; P=pd.read_csv("analysis/v4/main_primary.csv")
for t,d in D.items():
    s=d[~d.abstain]; print("\n##",t,"answered",len(s))
    for ds,g in s.groupby("dataset"):
        print(ds,"n",len(g),"errors",int(g.error.sum()),"| nested levels",g.dis_nested.nunique(),"| nested==0 share %.2f"%(g.dis_nested==0).mean(),"| AUROC nested %.3f subset %.3f perm %.3f sample %.3f"%tuple(roc_auc_score(g.error,g["dis_"+k]) for k in AN.SIGNALS))
    q=s[s.dataset=="squad_v2"]; print("SQuAD errors that are answers to unanswerable questions: %.2f"%(~q.answerable[q.error]).mean())
    for lab,m in (("answerable only",s.answerable),("without BoolQ",s.dataset!="boolq")):
        g=s[m].reset_index(drop=True); y,st=g.error.to_numpy(),g.dataset.to_numpy(); print(" ",lab,"nested-subset %+.3f nested-perm %+.3f nested-sample %+.3f"%tuple(SA(g.dis_nested.to_numpy(),y,st)-SA(g["dis_"+k].to_numpy(),y,st) for k in ("subset","perm","sample")))
    b=s[s.dataset=="boolq"]; print("  BoolQ answered: ",b.answer.value_counts().to_dict(),"error if yes %.2f"%b.error[b.answer=="yes"].mean(),"error if no %.2f"%b.error[b.answer=="no"].mean())
    # drop questions whose random subset equals the nested prompt? overlap makes H1 conservative
# 1) are the two models' results independent evidence? joint bootstrap over shared clusters
rng=np.random.default_rng(0); F,W=D["flan"],D["qwen"]; W=W.set_index("id").loc[F.id].reset_index(); G=[]
for ds in F.dataset.unique(): 
    m=F.dataset==ds; G.append([np.flatnonzero(m&(F.cluster==c)) for c in F.cluster[m].unique()])
R=[]
for _ in range(400):
    ix=np.concatenate([g[j] for g in G for j in rng.integers(0,len(g),len(g))]); r=[]
    for X in (F,W):
        x=X.iloc[ix]; x=x[~x.abstain]; y,st=x.error.to_numpy(),x.dataset.to_numpy(); a={k:SA(x["dis_"+k].to_numpy(),y,st) for k in AN.SIGNALS}; r+= [a["nested"]-a["subset"],a["nested"]-a["perm"],a["nested"]-a["sample"]]
    R.append(r)
c=np.corrcoef(np.array(R).T); print("\nbootstrap correlation of the SAME contrast between models (H1,H2,H3):",[round(c[i,i+3],2) for i in range(3)])
# 2) CIs keep the fitted regression fixed. Refit inside the bootstrap:
base=AN.single_depth(6)
for t,d in D.items():
    s=d[~d.abstain].reset_index(drop=True); y=s.error.to_numpy(); st=s.dataset.to_numpy(); gr=[[np.flatnonzero((s.dataset==ds)&(s.cluster==c)) for c in s.cluster[s.dataset==ds].unique()] for ds in s.dataset.unique()]
    lr,ln,la=(AN.crossfit(s,base+e,y) for e in ([],["dis_nested"],["a1"])); fx=[];rf=[]
    for _ in range(120):
        ix=np.concatenate([g[j] for g in gr for j in rng.integers(0,len(g),len(g))]); b=s.iloc[ix].reset_index(drop=True); yb,sb=y[ix],st[ix]
        v=[SA(x[ix],yb,sb) for x in (lr,ln,la)]; w=[SA(AN.crossfit(b,base+e,yb),yb,sb) for e in ([],["dis_nested"],["a1"])]; fx.append((v[1]-v[0],v[1]-v[2])); rf.append((w[1]-w[0],w[1]-w[2]))
    fx,rf=np.array(fx),np.array(rf); print(t,"H4 gain: fixed-model SD %.4f, refit SD %.4f | equivalence contrast: %.4f vs %.4f"%(fx[:,0].std(),rf[:,0].std(),fx[:,1].std(),rf[:,1].std()))
    seeds=[]; of=AN.folds
    for k in range(8): AN.folds=lambda df,seed=0,k=k:of(df,k); seeds.append(SA(AN.crossfit(s,base+["dis_nested"],y),y,st)-SA(AN.crossfit(s,base,y),y,st))
    AN.folds=of; print("   H4 gain across 8 fold assignments: %.4f to %.4f"%(min(seeds),max(seeds)))
print("\nminimum detectable effect (80%% power, alpha .05/16 two-sided) from published CI widths:"); P["sd"]=(P.hi-P.lo)/3.92; P["mde"]=P.sd*(2.955+.842); print(P[["model","contrast","n","diff","sd","mde","p_holm"]].round(3).to_string(index=False))
