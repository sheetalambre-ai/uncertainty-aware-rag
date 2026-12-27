import sys,json,torch,numpy as np
sys.path[:0]=["experiments","."]
import v4_run as R, v4d_models as M
from uncertainty_rag.generator import build_prompt,length_aware_batches
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
from torch.nn.attention import sdpa_kernel,SDPBackend
def meas(b,L,h=32):
    q=torch.randn(b,h,L,128,device="cuda",dtype=torch.bfloat16); m=torch.ones(b,1,L,L,dtype=torch.bool,device="cuda").tril(); torch.cuda.reset_peak_memory_stats(); a=torch.cuda.memory_allocated()
    with sdpa_kernel(SDPBackend.MATH): torch.nn.functional.scaled_dot_product_attention(q,q,q,attn_mask=m)
    x=(torch.cuda.max_memory_allocated()-a)/2**30; del q,m; torch.cuda.empty_cache(); return x
pts=[(b,L,meas(b,L)) for b,L in ((1,1000),(1,1784),(2,1200),(3,1000))]; c=np.mean([x/(b*L*L*32) for b,L,x in pts]); print("math kernel GiB",[(b,L,round(x,2),round(c*b*L*L*32,2)) for b,L,x in pts])
tok=AutoTokenizer.from_pretrained(snapshot_download("Qwen/Qwen3-4B",revision=M.MODELS["qwen3"].revision,local_files_only=True))
qs=[q for q in R.read_jsonl("results/v4/questions.jsonl") if q["split"]=="main"]; by={}
for q in qs: by.setdefault(q["dataset"],[]).append(q)
qs=[q for t in zip(*by.values()) for q in t][:1200]
W=[];mx=0
for s in range(0,1200,12):
    for bo in (True,False):
        L=[len(tok(build_prompt(q["q"],[q["passages"][j] for j in ix],q["qtype"])).input_ids)+45 for q in qs[s:s+12] if (q["qtype"]=="boolean")==bo for ix in R.prompts_for(q).values()]
        for b in length_aware_batches(L,8,10000,1): m=max(L[i] for i in b); mx=max(mx,m); W.append((c*len(b)*m*m,len(b),m))
W=np.array(W); print("batches",len(W),"longest prompt",mx)
for n,h,w in (("qwen3",32,8.04),("phi4mini",32,7.67),("llama32",24,6.43),("gemma3",8,8.6)):
    g=W[:,0]*h; free=14.74*.93-w*1e9/2**30-.8
    print(n,"heads",h,"| GiB left after weights, cache and overhead ~%.1f"%free,"| worst batch needs %.1f"%g.max(),"| batches that do not fit:",int((g>free).sum()),"first at batch",int(np.argmax(g>free)) if (g>free).any() else None)
