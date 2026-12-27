import sys,numpy as np
sys.path[:0]=["experiments","."]
import v4_analyze as AN,v4c_analyze as Z,v4c_run as C,v4_run as R  # noqa: F401
from uncertainty_rag.controls import cluster_bootstrap,stratified_auroc as SA
q={x["id"]:x for x in R.read_jsonl("results/v4/questions.jsonl")}; z={}
for t in ("flan","qwen"):
    d=Z.load(t,C.STRONG); d=d[~d.abstain].copy(); d["top"]=[sum(0 in s for s in q[i]["subsets"]) for i in d.id]; B={}
    for lab,m in (("never",d.top==0),("at size 4 only",d.top==1),("at 2 and 4",d.top==2),("always",d.top==3)):
        g=d[m]; y,s=g.error.to_numpy(),g.dataset.to_numpy(); c={"n":g.dis_nested.to_numpy(),"s":g.dis_subset.to_numpy()}
        b=cluster_bootstrap(c,y,s,g.cluster.to_numpy(),1000); x=b["n"]-b["s"]; B[lab]=x
        print(t,"top passage in subsets:",lab,"n",len(g),"gap %+.3f [%+.3f, %+.3f]"%(SA(c["n"],y,s)-SA(c["s"],y,s),*np.nanpercentile(x,[2.5,97.5])))
    x=B["never"]-B["always"]; print("   never minus always: 95%% CI [%+.3f, %+.3f]"%tuple(np.nanpercentile(x,[2.5,97.5])))
