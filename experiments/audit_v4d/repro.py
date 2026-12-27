"""Fresh answers from raw inputs with v4's settings, own prompt text and own decoding loop; nothing from this project is imported."""
import json,sys,torch,re,string,os
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForSeq2SeqLM
L=lambda p:[json.loads(x) for x in open(p,encoding="utf8")]
Q={q["id"]:q for q in L("results/v4/questions.jsonl")}
I={"factoid":"Using ONLY the context below, give the shortest exact answer span copied from the context. If the context does not contain enough information to answer, respond with: unknown.","boolean":"Using ONLY the context below, answer the question with exactly 'yes', 'no', or 'unknown' if the context does not contain enough information."}
S="You are a concise, faithful extractive QA assistant. Answer ONLY from the provided context. If insufficient, output exactly: unknown"
n=lambda s:" ".join(re.sub(r"\b(a|an|the)\b"," ","".join(c for c in s.lower() if c not in string.punctuation)).split())
for tag,name in (("qwen","Qwen/Qwen2.5-1.5B-Instruct"),("flan","google/flan-t5-base")):
    rows=L(f"results/v4/gen_{tag}_main.jsonl")[300:312]; t=AutoTokenizer.from_pretrained(name); s2=tag=="flan"
    m=(AutoModelForSeq2SeqLM if s2 else AutoModelForCausalLM).from_pretrained(name,torch_dtype=torch.float32 if s2 else torch.float16).eval().cuda(); ok=[];d=[]
    for r in rows:
        q=Q[r["id"]]
        conds={f"nested_{k}":range(k) for k in (1,2,4,6)}|{f"subset_{k}":s for k,s in zip((1,2,4),q["subsets"])}|{f"perm_{i}":p for i,p in enumerate(q["perms"])}
        for c,ix in conds.items():
            p=I[q["qtype"]]+"\n\nContext:\n"+"\n\n".join(f"[{i+1}] {q['passages'][j].strip()}" for i,j in enumerate(ix))+f"\n\nQuestion: {q['q']}\nAnswer:"
            if not s2: p=t.apply_chat_template([dict(role="system",content=S),dict(role="user",content=p)],tokenize=False,add_generation_prompt=True)
            e=t(p,return_tensors="pt").to("cuda"); dec=torch.full((1,1),m.config.decoder_start_token_id if s2 else 0).cuda(); past=None; out=[]; nll=[]; x=e.input_ids; enc=None
            with torch.no_grad():
                if s2: enc=m.get_encoder()(**e)
                for _ in range(8 if q["qtype"]=="boolean" else 24):
                    o=m(encoder_outputs=enc,attention_mask=e.attention_mask,decoder_input_ids=dec,past_key_values=past,use_cache=True) if s2 else m(input_ids=x,past_key_values=past,use_cache=True)
                    past=o.past_key_values; lp=o.logits[0,-1].float().log_softmax(-1); k=int(lp.argmax())
                    if k==t.eos_token_id: break
                    out.append(k); nll.append(-float(lp[k])); x=dec=torch.tensor([[k]]).cuda()
            a=t.decode(out,skip_special_tokens=True); old=r["out"][c]; same=n(a)==n(old["prediction"]); ok.append(same); d.append(abs(sum(nll)/max(1,len(nll))-old["gen_nll"]))
            if not same: print("  differs",tag,r["id"][:12],c,ascii([a,old["prediction"]]),"nll shift %.3f"%d[-1])
    print(tag,"same answer",sum(ok),"of",len(ok),"| NLL shift median %.4f max %.4f"%(sorted(d)[len(d)//2],max(d))); del m; torch.cuda.empty_cache()
