"""v4d model registry and the one adapter that new chat models need. Prompts, parsing and decoding come from the v4 code.

What differs between models is only what each publisher's chat format requires: the template itself, the end-of-turn token,
Qwen3's thinking switch (off, because answers are capped at 24 tokens as in v4) and a fixed date in Llama's template.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict

import v4_run as R  # noqa: F401  (sets offline mode and sys.path)
import v4c_run as C
from uncertainty_rag.generator import SLMGenerator, build_prompt, finalize_prediction, length_aware_batches


@dataclass(frozen=True)
class Spec:
    repo: str
    revision: str
    end_of_turn: str
    family: str
    params_b: float
    licence: str
    gb: float  # size of the weight files
    template: Dict[str, object] = field(default_factory=dict)
    control: bool = False


MODELS = {
    "llama32": Spec("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", "<|eot_id|>", "Llama",
                    3.2, "llama3.2 (gated)", 6.43, {"date_string": "26 Jul 2024"}),
    "qwen3": Spec("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "<|im_end|>", "Qwen", 4.0, "apache-2.0", 8.04,
                  {"enable_thinking": False}),
    "gemma3": Spec("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767", "<end_of_turn>", "Gemma", 4.3,
                   "gemma (gated)", 8.60),
    "phi4mini": Spec("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "<|end|>", "Phi", 3.8,
                     "mit", 7.67),
    # Same weights as v4's Qwen model in this study's setup: separates "new model" from "new precision, library and GPU".
    "qwen25new": Spec("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "<|im_end|>", "Qwen", 1.5,
                      "apache-2.0", 3.09, control=True),
}
PLANNED = ["llama32", "qwen3", "gemma3", "phi4mini"]
# The study runs uncompressed (bf16) on a 16 GB GPU. int8 is kept only for trials on the 6 GB laptop.
PRECISION = os.environ.get("V4D_PRECISION", "bf16")
assert PRECISION in ("bf16", "int8")
LAPTOP = os.name == "nt"
PLAN_TOKENS = 2400  # laptop: prompt tokens per greedy batch
# Kaggle's T4 has no memory-efficient attention for bf16. PyTorch falls back to a kernel that needs about 1.4e-8 GiB x heads x batch
# size x tokens squared, so batches are limited by tokens squared: at most 2.9 GiB for 32 heads (Qwen3, Phi), less for the others.
PLAN_SQUARED = 6.5e6
SAMPLE_TOKENS = 3000 if LAPTOP else 20000  # copies x prompt tokens held in the KV cache while sampling
N_SAMPLES = 10  # drawn from one prefill; the first three are v4's "sample" signal


MAX_TEMP, RESUME_TEMP = 80, 68  # Celsius
MEMORY_CAP = 0.93  # share of VRAM; beyond it PyTorch raises an error instead of spilling into system memory


def cool_down():
    """Pause while the GPU is hot. The study laptop crashed twice under sustained load. Timing only: answers are unaffected."""
    import subprocess
    import time

    def temp():
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return int(out.stdout.split()[0])

    if LAPTOP and temp() >= MAX_TEMP:
        while temp() > RESUME_TEMP:
            time.sleep(5)


class _Handle:
    """Stands in for the key/value tensors that v4c's sampler repeats, so that the model's own cache object is kept.

    Converting to tuples and back would lose token positions for Gemma, whose sliding layers keep only the last 1,024 tokens.
    """

    def __init__(self, cache):
        self.cache = cache

    def repeat(self, n, *_):
        self.cache.batch_repeat_interleave(n)
        return self


class _CacheView:
    def __init__(self, model):
        self.model, self.generation_config = model, model.generation_config

    def __call__(self, ids, past_key_values=None, **kw):
        o = self.model(input_ids=ids, past_key_values=past_key_values[0][0].cache if past_key_values else None, **kw)
        return SimpleNamespace(logits=o.logits, past_key_values=((_Handle(o.past_key_values),),))


def parse(raw, qtype, max_words, original=False):
    """Decoded text -> answer. `original` is v4's parser. The v4d parser first removes formatting that v4's models never wrote:
    Markdown emphasis, a colon after "the answer is", and a list number before yes or no. The refusal rule is v4's."""
    if not original:
        raw = re.sub(r"\*\*|__", "", raw).strip()
        raw = re.sub(r"^\*(.+?)\*?$", r"\1", raw, flags=re.S)
        raw = re.sub(r"^((?:the )?(?:correct )?answer is)\s*:\s*", r"\1 ", raw, flags=re.I)
        if qtype == "boolean":
            raw = re.sub(r"^\d+[.)]\s*", "", raw)
            raw = re.sub(r"^answer is ", "", raw, flags=re.I)
    return finalize_prediction(raw, qtype, max_words)


class _EndWatch:
    """The tokenizer v4c's sampler sees. It also notes, for each sample, whether the model ended its turn within the token limit."""

    def __init__(self, tok, ends):
        self.tok, self.ends, self.cut = tok, set(ends if isinstance(ends, (list, tuple)) else [ends]), []

    def __call__(self, *a, **kw):
        return self.tok(*a, **kw)

    def batch_decode(self, ids, **kw):
        self.cut += [not self.ends & set(row) for row in ids.tolist()]
        return self.tok.batch_decode(ids, **kw)


class ChatGenerator(SLMGenerator):
    def __init__(self, tag, config):
        self.spec = MODELS[tag]
        super().__init__(self.spec.repo, config, cache=None)

    def load(self):
        if self._model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        import transformers.integrations.sdpa_attention as sdpa

        # torch 2.5 runs grouped-query SDPA only through its "math" kernel: same result, but quadratic memory (1.4 GB at 1,800
        # tokens instead of 20 MB). Expanding the key/value heads first lets it use the memory-efficient kernel.
        sdpa.use_gqa_in_sdpa = lambda *_: False
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.cuda.set_per_process_memory_fraction(MEMORY_CAP)
        path = snapshot_download(self.spec.repo, revision=self.spec.revision, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        # The shared code stops at tokenizer.eos_token. For Phi and Gemma that is not the token that ends a chat turn.
        tok.eos_token = self.spec.end_of_turn
        assert tok.convert_tokens_to_ids(self.spec.end_of_turn) != tok.unk_token_id or tok.unk_token_id is None
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        q = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=0.0) if PRECISION == "int8" else None
        m = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa").eval()
        for part in ("vision_tower", "multi_modal_projector"):  # Gemma's image encoder is never used
            if getattr(getattr(m, "model", None), part, None) is not None:
                setattr(m.model, part, None)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Sampling must be plain T = 1: drop any top-k, top-p or penalty the publisher ships as a default.
        for k in ("top_k", "top_p", "temperature", "repetition_penalty"):
            setattr(m.generation_config, k, None)
        m.generation_config.eos_token_id = tok.eos_token_id
        m.get_output_embeddings().register_forward_pre_hook(lambda _m, a: (a[0][:, -1:, :],))
        self._tokenizer, self._model, self._device = tok, m, "cuda"

    def _format_causal_input(self, prompt):
        tok, extra = self._tokenizer, self.spec.template
        plain, tok.apply_chat_template = tok.apply_chat_template, None
        try:  # same system and user messages as v4; only the template arguments are added
            tok.apply_chat_template = lambda msgs, **kw: plain(msgs, **kw, **extra)
            text = super()._format_causal_input(prompt)
        finally:
            del tok.apply_chat_template
        bos = tok.bos_token
        if bos and text.startswith(bos) and tok("x").input_ids[0] == tok.bos_token_id:
            text = text[len(bos):]  # the tokenizer adds it again
        return text

    def _plan_batches(self, prompts, max_size, copies=1):
        n = [len(self._tokenizer(self._format_causal_input(p))["input_ids"]) for p in prompts]
        return length_aware_batches(n, max_size, PLAN_TOKENS, 1) if LAPTOP else length_aware_batches(n, max_size, PLAN_SQUARED, 2)

    @staticmethod
    def _release_vram(limit_gb=4.8 if LAPTOP else 11.0):  # called before every batch
        cool_down()
        SLMGenerator._release_vram(limit_gb)

    def sample_raw(self, items, num_samples, seed):
        """(texts, cut-off flags) of T = 1 samples from a shared prefill. `seed` + position is unique per question and survives a resume."""
        import torch

        self.load()
        watch = _EndWatch(self._tokenizer, self._model.generation_config.eos_token_id)
        view = SimpleNamespace(_tokenizer=watch, _model=_CacheView(self._model),
                               _format_causal_input=self._format_causal_input)
        out, cut = [], []
        for i, (q, ctx, qtype) in enumerate(items):
            mx = self.config.max_new_tokens_bool if qtype == "boolean" else self.config.max_new_tokens_extractive
            prompt, rng = build_prompt(q, ctx, qtype), torch.Generator("cuda").manual_seed(seed + i)
            n = max(1, min(num_samples, SAMPLE_TOKENS // len(self._tokenizer(prompt).input_ids)))
            parts = [min(n, num_samples - k) for k in range(0, num_samples, n)]
            raw = [t for n in parts for t in C.causal_samples(view, prompt, mx, n, rng)]
            out.append(raw)
            cut.append(watch.cut[-num_samples:])
            self._release_vram()
        return out, cut
