"""Memory and speed at the study's extremes, on synthetic prompts: full greedy batches and ten samples.
  <v4d python> experiments/v4d_memory.py qwen3"""
import sys
import time

import torch

import v4d_models as M
from uncertainty_rag.config import ExperimentConfig

cfg = ExperimentConfig()
cfg.max_input_tokens = 4096
g = M.ChatGenerator(sys.argv[1], cfg)
g.load()
print("weights GB", round(torch.cuda.memory_allocated() / 1e9, 2), "of", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
unit = len(g._tokenizer(" The river passes the old town.")["input_ids"])
for tokens, name in ((1900, "longest"), (900, "typical")):  # the longest study prompt has about 1,750 tokens
    ctx = " The river passes the old town." * (tokens // unit)
    items = [(f"What passes town number {i}?", [ctx], "factoid") for i in range(8)]
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    o = g.generate_batch(items, batch_size=8)
    a = time.time() - t
    g.sample_raw(items[:1], M.N_SAMPLES, 0)
    print(name, "prompt tokens", o[0]["input_tokens"], f"greedy {a / 8:.2f}s per prompt, ten samples {time.time() - t - a:.1f}s,",
          "peak reserved GB", round(torch.cuda.max_memory_reserved() / 1e9, 2), flush=True)
