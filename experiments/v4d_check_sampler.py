"""With sampling replaced by argmax, the shared-prefill sampler must reproduce greedy decoding, on short and long prompts.
  ragenv/v4d/Scripts/python experiments/v4d_check_sampler.py qwen3"""
import sys

import torch

import v4_run as R
import v4d_models as M
from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.controls import agreement

cfg = ExperimentConfig()
cfg.max_input_tokens = 4096
qs = [q for q in R.read_jsonl(R.OUT / "questions.jsonl") if q["split"] == "pilot"]
g = M.ChatGenerator(sys.argv[1], cfg)
g.load()
qs.sort(key=lambda q: sum(len(p) for p in q["passages"]))
qs = qs[:: max(1, len(qs) // 12)][-12:]
items = [(q["q"], q["passages"], q["qtype"]) for q in qs]
greedy = g.generate_batch(items, batch_size=1)
real, torch.multinomial = torch.multinomial, lambda p, n, generator=None: p.argmax(-1, keepdim=True)
forced = [[M.parse(t, it[2], 8 if it[2] == "boolean" else 24, True) for t in raw] for raw, it in zip(g.sample_raw(items, 10, 0)[0], items)]
torch.multinomial = real
ok = [all(agreement(o["prediction"], s, soft=False) for s in f) for o, f in zip(greedy, forced)]
print(sys.argv[1], "argmax sampler equals greedy:", sum(ok), "of", len(ok), "| prompt tokens", [o["input_tokens"] for o in greedy])
print("peak VRAM reserved GB", round(torch.cuda.max_memory_reserved() / 1e9, 2))
