"""Tiny random models of each NEW architecture: does the shared-prefill sampler equal generate(), past the sliding window?"""
import sys,torch,types
sys.path[:0]=["experiments","."]
import v4d_models as M, v4c_run as C
from types import SimpleNamespace as NS
from transformers import Gemma3Config,Gemma3TextConfig,SiglipVisionConfig,Gemma3ForConditionalGeneration,Phi3Config,Phi3ForCausalLM,LlamaConfig,LlamaForCausalLM,Qwen3Config,Qwen3ForCausalLM
import transformers.integrations.sdpa_attention as s; s.use_gqa_in_sdpa=lambda *_:False
kw=dict(vocab_size=500,hidden_size=64,intermediate_size=128,num_hidden_layers=7,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=8192,pad_token_id=0,bos_token_id=1,eos_token_id=2,initializer_range=0.4)
def gem(): 
    t=Gemma3TextConfig(**kw,head_dim=16,sliding_window=1024,query_pre_attn_scalar=16); v=SiglipVisionConfig(hidden_size=32,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,image_size=28,patch_size=14)
    m=Gemma3ForConditionalGeneration(Gemma3Config(text_config=t,vision_config=v,mm_tokens_per_image=4,image_token_index=499,boi_token_index=498,eoi_token_index=497)); m.model.vision_tower=None; m.model.multi_modal_projector=None; m.generation_config.cache_implementation="hybrid"; return m
B={"gemma3":gem,"phi3":lambda:Phi3ForCausalLM(Phi3Config(**kw)),"llama":lambda:LlamaForCausalLM(LlamaConfig(**kw)),"qwen3":lambda:Qwen3ForCausalLM(Qwen3Config(**kw,head_dim=16))}
real=torch.multinomial
for n,b in B.items():
  torch.manual_seed(0); 
  try:
    m=b().eval().cuda(); m.generation_config.eos_token_id=2; m.generation_config.pad_token_id=0; r=[]
    for L in (300,1500):
        ids=torch.randint(5,490,(1,L)).cuda()
        with torch.no_grad(): g=m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=24,do_sample=False)[0,L:].tolist()
        full=ids; ref=[]
        for _ in range(24):
            with torch.no_grad(): t=m(input_ids=full,use_cache=False).logits[0,-1].argmax()[None,None]
            ref.append(int(t)); full=torch.cat([full,t],1)
            if ref[-1]==2: break
        tok=NS(batch_decode=lambda x,**k:x.tolist()); tok2=lambda s,return_tensors:NS(input_ids=ids)
        class T:
            __call__=lambda self,s,return_tensors:NS(input_ids=ids)
            batch_decode=lambda self,x,skip_special_tokens:x.tolist()
        torch.multinomial=lambda p,k,generator=None:p.argmax(-1,keepdim=True)
        out=C.causal_samples(NS(_tokenizer=T(),_model=M._CacheView(m),_format_causal_input=lambda p:p),"",24,10,None); torch.multinomial=real
        r.append((L,"generate==no-cache",g==ref,"sampler==no-cache",all(o==ref for o in out),len(set(ref))))
    print(n,r)
  except Exception as e: torch.multinomial=real; print(n,"FAILED",type(e).__name__,str(e)[:300])
