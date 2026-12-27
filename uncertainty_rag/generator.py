"""SLM generator with fixed output cleaning, white-box logit telemetry (U_gen), and SQLite caching.

Supports:
  - Seq2Seq models (e.g., google/flan-t5-base — Apache 2.0)
  - Causal instruction models (e.g., Qwen/Qwen2.5-1.5B-Instruct, HuggingFaceTB/SmolLM2-1.7B-Instruct — Apache 2.0)
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from uncertainty_rag.cache import SQLiteCache, make_key
from uncertainty_rag.config import ExperimentConfig, get_device
from uncertainty_rag.metrics import is_abstention

_SPECIAL_TAG_RE = re.compile(r"<\|.*?\|>|<pad>|</s>|<eos>|<bos>", re.IGNORECASE)
_LEADING_ROLE_RE = re.compile(r"^\s*(?:assistant|user|system|answer|final answer)\s*:\s*", re.IGNORECASE)
_STOP_MARKERS = ("\nHuman:", "\nAssistant:", "\nQuestion:", "\nContext:", "<|im_end|>", "<|im_start|>")
_LEADING_PHRASES = (
    "the answer is ",
    "the correct answer is ",
    "based on the context, ",
    "based on the provided context, ",
    "according to the context, ",
)


def clean_generation(text: Optional[str], max_words: int = 24) -> str:
    """Clean model output WITHOUT corrupting normal English substrings.

    Fixes legacy generator.py bug that stripped 'assistant', 'user', and 'system'
    inside words like 'ecosystem', 'abuser', or 'assistant coach'.
    """
    if text is None:
        return ""
    s = str(text)
    for sw in _STOP_MARKERS:
        if sw in s:
            s = s.split(sw, 1)[0]
    s = _SPECIAL_TAG_RE.sub("", s)
    s = s.replace("\n", " ").strip()
    # Repeatedly strip only leading role/answer labels (e.g., "Assistant: Answer: ")
    prev = None
    while prev != s:
        prev = s
        s = _LEADING_ROLE_RE.sub("", s).strip()
    s_lower = s.lower()
    for p in _LEADING_PHRASES:
        if s_lower.startswith(p):
            s = s[len(p) :].strip()
            s_lower = s.lower()
    s = s.strip(" \t\r\n\"'`.,;:!?")
    s = " ".join(s.split())
    words = s.split()
    if max_words > 0 and len(words) > max_words:
        s = " ".join(words[:max_words])
    return s.strip()


def finalize_prediction(raw_text: str, query_type: str, max_words: int = 24) -> str:
    """Decoded text -> final answer string, shared by greedy and sampled decoding."""
    pred = clean_generation(raw_text, max_words=max_words)
    if query_type == "boolean":
        # Match the whole first word: "not enough information" must not become "no".
        first = re.match(r"[a-z]*", pred.lower()).group(0)
        return first if first in ("yes", "no") else "unknown"
    return pred or "unknown"


def build_prompt(query: str, contexts: Sequence[str], query_type: str = "factoid") -> str:
    ctx_block = "\n\n".join(f"[{i + 1}] {c.strip()}" for i, c in enumerate(contexts) if c.strip())
    if not ctx_block:
        ctx_block = "(No context provided.)"
    if query_type == "boolean":
        instr = (
            "Using ONLY the context below, answer the question with exactly 'yes', 'no', "
            "or 'unknown' if the context does not contain enough information."
        )
    else:
        instr = (
            "Using ONLY the context below, give the shortest exact answer span copied from the context. "
            "If the context does not contain enough information to answer, respond with: unknown."
        )
    return f"{instr}\n\nContext:\n{ctx_block}\n\nQuestion: {query}\nAnswer:"


def _extract_token_stats(step_scores: Sequence[Any], generated_ids: Sequence[int]) -> Dict[str, float]:
    """Compute white-box uncertainty telemetry (U_gen) from greedy/beam step logits."""
    import torch

    if not step_scores or not generated_ids:
        return {
            "gen_nll": 5.0,
            "gen_token_entropy": 1.0,
            "gen_max_entropy": 1.0,
            "gen_min_prob": 0.0,
            "gen_logit_margin": 0.0,
            "gen_num_tokens": 0.0,
        }

    nlls: List[float] = []
    entropies: List[float] = []
    probs_chosen: List[float] = []
    margins: List[float] = []

    steps = min(len(step_scores), len(generated_ids))
    for t in range(steps):
        logits = step_scores[t].float()
        if logits.ndim > 1:
            logits = logits[0]
        # Replace -inf/nan safely
        # NaN means a numerically broken forward pass: fail loudly, never score it.
        if torch.isnan(logits).any():
            raise FloatingPointError("NaN logits during generation (check model dtype)")
        logits = torch.nan_to_num(logits, posinf=50.0, neginf=-50.0)
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        tok_id = int(generated_ids[t])
        lp = float(log_probs[tok_id].item())
        p = float(probs[tok_id].item())
        ent = -float(torch.sum(probs * log_probs).item())

        top2 = torch.topk(logits, k=2).values
        margin = float((top2[0] - top2[1]).item())

        nlls.append(-lp)
        entropies.append(ent)
        probs_chosen.append(p)
        margins.append(margin)

    return {
        "gen_nll": float(np.mean(nlls)),
        "gen_token_entropy": float(np.mean(entropies)),
        "gen_max_entropy": float(np.max(entropies)),
        "gen_min_prob": float(np.min(probs_chosen)),
        "gen_logit_margin": float(np.mean(margins)),
        "gen_num_tokens": float(steps),
    }


def _batch_token_stats(step_logits: Sequence[Any], ids: Sequence[Sequence[int]]) -> List[Dict[str, float]]:
    """Vectorised `_extract_token_stats` over a batch (one device transfer instead of thousands)."""
    import torch

    n_steps = min(len(step_logits), max((len(x) for x in ids), default=0))
    if n_steps == 0:
        return [_extract_token_stats([], x) for x in ids]
    rows = []
    for t in range(n_steps):
        logits = step_logits[t].float()
        nan = torch.isnan(logits).any(dim=-1)
        logits = torch.nan_to_num(logits, posinf=50.0, neginf=-50.0)
        lp = torch.log_softmax(logits, dim=-1)
        tok = torch.tensor([x[t] if t < len(x) else 0 for x in ids], device=logits.device)
        top2 = torch.topk(logits, k=2, dim=-1).values
        rows.append(torch.stack([
            -lp.gather(1, tok[:, None])[:, 0],
            -(lp.exp() * lp).sum(-1),
            top2[:, 0] - top2[:, 1],
            nan.float(),
        ]))
    a = torch.stack(rows).double().cpu().numpy()  # steps x 4 x batch
    out = []
    for b, x in enumerate(ids):
        n = min(len(x), n_steps)
        if n == 0:
            out.append(_extract_token_stats([], x))
            continue
        nll, ent, margin, nan = a[:n, :, b].T
        if nan.any():
            raise FloatingPointError("NaN logits during generation (check model dtype)")
        out.append({
            "gen_nll": float(nll.mean()),
            "gen_token_entropy": float(ent.mean()),
            "gen_max_entropy": float(ent.max()),
            "gen_min_prob": float(np.exp(-nll).min()),
            "gen_logit_margin": float(margin.mean()),
            "gen_num_tokens": float(n),
        })
    return out


def length_aware_batches(
    lengths: Sequence[int], max_size: int, max_cost: float = float("inf"), power: int = 1
) -> List[List[int]]:
    """Group indices, shortest first, with size <= max_size and size * longest**power <= max_cost.

    A batch that overflows VRAM on Windows does not fail; it spills to system RAM and runs
    about 50x slower, so batch size has to shrink as prompts get longer.
    """
    batches: List[List[int]] = []
    for i in sorted(range(len(lengths)), key=lambda j: lengths[j]):
        cur = batches[-1] if batches else None
        if cur is None or len(cur) >= max_size or (len(cur) + 1) * lengths[i] ** power > max_cost:
            batches.append([i])
        else:
            cur.append(i)
    return batches


def _default_abstention_output() -> Dict[str, Any]:
    return {
        "prediction": "unknown",
        "gen_nll": 0.0,
        "gen_token_entropy": 0.0,
        "gen_max_entropy": 0.0,
        "gen_min_prob": 1.0,
        "gen_logit_margin": 10.0,
        "gen_num_tokens": 0.0,
        "input_tokens": 0,
        "generated_tokens": 0,
        "gen_abstained": 1.0,
        "gen_latency_ms": 0.0,
        "cache_hit": 0.0,
    }


class SLMGenerator:
    """Unified batched Seq2Seq / CausalLM generator with exact logit telemetry and SQLite cache."""

    def __init__(
        self,
        model_name: str,
        config: ExperimentConfig,
        cache: Optional[SQLiteCache] = None,
    ):
        self.model_name = model_name
        self.config = config
        self.cache = cache
        self._tokenizer = None
        self._model = None
        self._is_seq2seq: bool = False
        self._device: str = get_device()

    def _detect_seq2seq(self) -> bool:
        lower = self.model_name.lower()
        return any(k in lower for k in ("t5", "bart", "pegasus"))

    def load(self) -> None:
        if self._model is not None:
            return
        if self.config.offline:
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(max(1, min(os.cpu_count() or 4, 8)))
        self._device = get_device()
        self._is_seq2seq = self._detect_seq2seq()

        load_target = self.model_name
        if self.config.offline:
            try:
                from huggingface_hub import snapshot_download

                load_target = snapshot_download(self.model_name, local_files_only=True)
            except Exception:
                load_target = self.model_name

        self._tokenizer = AutoTokenizer.from_pretrained(
            load_target,
            local_files_only=self.config.offline,
        )
        if not self._is_seq2seq:
            self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # T5 encoder/decoder activations overflow in fp16, so seq2seq models stay in fp32.
        use_fp16 = self._device == "cuda" and not self._is_seq2seq
        dtype = torch.float16 if use_fp16 else torch.float32
        if self._is_seq2seq:
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                load_target,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=self.config.offline,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                load_target,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=self.config.offline,
            )
        self._model.to(self._device)
        self._model.eval()
        if not self._is_seq2seq and hasattr(self._model, "lm_head"):
            # Decoding only needs the last position. Without this, prefill materialises
            # batch x prompt_len x vocab float32 logits (about 5 GB for 8 x 1000 tokens on Qwen).
            self._model.lm_head.register_forward_pre_hook(lambda _m, a: (a[0][:, -1:, :],))

    def unload(self) -> None:
        import gc
        import torch

        self._model = None
        self._tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _cache_key(self, prompt: str, max_new_tokens: int, query_type: str) -> str:
        # v4: raw-logit telemetry, no repetition penalty. The device class and input limit are
        # part of the key because fp16/fp32 and truncation can both change the output.
        return make_key(
            "gen_nested_v4", self.model_name, max_new_tokens, query_type, prompt,
            get_device(), self._max_input_tokens(),
        )

    def _max_input_tokens(self) -> int:
        if self.config.max_input_tokens:
            return int(self.config.max_input_tokens)
        return 768 if self._detect_seq2seq() else 1024

    def _format_causal_input(self, prompt: str) -> str:
        if hasattr(self._tokenizer, "apply_chat_template") and getattr(
            self._tokenizer, "chat_template", None
        ):
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a concise, faithful extractive QA assistant. "
                        "Answer ONLY from the provided context. If insufficient, output exactly: unknown"
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            return self._tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def generate_batch(
        self,
        items: Sequence[Tuple[str, Sequence[str], str]],
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Generate answers + U_gen telemetry for list of (query, contexts, query_type)."""
        import torch

        if not items:
            return []

        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        missing: List[Tuple[int, str, str, int, str]] = []  # (orig_idx, key, prompt, max_new, qtype)
        seen_keys: Dict[str, List[int]] = {}

        ns = f"gen:{self.model_name}"
        for i, (query, contexts, qtype) in enumerate(items):
            if not contexts:
                results[i] = _default_abstention_output()
                continue
            max_new = (
                self.config.max_new_tokens_bool
                if qtype == "boolean"
                else self.config.max_new_tokens_extractive
            )
            prompt = build_prompt(query, contexts, query_type=qtype)
            key = self._cache_key(prompt, max_new, qtype)

            if self.cache is not None:
                hit = self.cache.get_json(ns, key)
                if hit is not None:
                    out = dict(hit)
                    out["cache_hit"] = 1.0
                    results[i] = out
                    continue

            if key in seen_keys:
                seen_keys[key].append(i)
            else:
                seen_keys[key] = [i]
                missing.append((i, key, prompt, max_new, qtype))

        if missing:
            self.load()
            bs = batch_size or (self.config.batch_size_t5 if self._is_seq2seq else 2)
            # Group by max_new_tokens so batches share decode length cleanly
            by_len: Dict[int, List[Tuple[int, str, str, int, str]]] = {}
            for entry in missing:
                by_len.setdefault(entry[3], []).append(entry)

            for max_new, group in by_len.items():
                batches = self._plan_batches([e[2] for e in group], bs)
                total_b = len(batches)
                for b_num, b_idxs in enumerate(batches, start=1):
                    batch = [group[i] for i in b_idxs]
                    self._release_vram()
                    t0 = time.perf_counter()
                    if self._is_seq2seq:
                        texts = [e[2] for e in batch]
                        enc = self._tokenizer(
                            texts,
                            padding=True,
                            truncation=True,
                            max_length=self._max_input_tokens(),
                            return_tensors="pt",
                        )
                    else:
                        texts = [self._format_causal_input(e[2]) for e in batch]
                        enc = self._tokenizer(
                            texts,
                            padding=True,
                            truncation=True,
                            max_length=self._max_input_tokens(),
                            return_tensors="pt",
                        )
                    attn_counts = enc["attention_mask"].sum(dim=1).tolist()
                    limit = self._max_input_tokens()
                    truncated = [
                        n >= limit and len(self._tokenizer(t)["input_ids"]) > limit
                        for n, t in zip(attn_counts, texts)
                    ]
                    enc = {k: v.to(self._device) for k, v in enc.items()}
                    in_len = enc["input_ids"].shape[1]

                    with torch.no_grad():
                        gen_out = self._model.generate(
                            **enc,
                            max_new_tokens=max_new,
                            do_sample=False,
                            num_beams=1,
                            return_dict_in_generate=True,
                            # Raw logits: `scores` are post-processor values, which for models
                            # shipping a repetition penalty (Qwen2.5: 1.1) are not model probabilities.
                            output_logits=True,
                            repetition_penalty=1.0,
                            pad_token_id=self._tokenizer.pad_token_id,
                            eos_token_id=self._tokenizer.eos_token_id,
                        )
                    per_item_ms = (time.perf_counter() - t0) * 1000.0 / len(batch)

                    pad_id = self._tokenizer.pad_token_id
                    eos_id = self._tokenizer.eos_token_id
                    batch_cache: List[Tuple[str, Any]] = []
                    all_ids: List[List[int]] = []
                    for seq in gen_out.sequences:
                        if self._is_seq2seq:
                            gen_ids = seq[1:].tolist()  # skip decoder_start_token
                        else:
                            gen_ids = seq[in_len:].tolist()
                        # Trim trailing pad/eos tokens
                        trimmed_ids: List[int] = []
                        for tid in gen_ids:
                            if tid == pad_id or tid == eos_id:
                                break
                            trimmed_ids.append(tid)
                        all_ids.append(trimmed_ids)
                    all_stats = _batch_token_stats(gen_out.logits, all_ids)
                    for b_idx, (_, key, _, _, qtype) in enumerate(batch):
                        trimmed_ids = all_ids[b_idx]
                        raw_text = self._tokenizer.decode(trimmed_ids, skip_special_tokens=True)
                        pred = finalize_prediction(raw_text, qtype, max_new)

                        stats = all_stats[b_idx]
                        rec = {
                            "prediction": pred,
                            "raw_text": raw_text,
                            **stats,
                            "input_tokens": int(attn_counts[b_idx]),
                            "input_truncated": float(truncated[b_idx]),
                            "generated_tokens": int(len(trimmed_ids)),
                            "gen_abstained": 1.0 if is_abstention(pred) else 0.0,
                            "gen_latency_ms": float(per_item_ms),
                            "cache_hit": 0.0,
                        }
                        batch_cache.append((key, rec))
                        for orig_idx in seen_keys[key]:
                            results[orig_idx] = dict(rec)

                    if self.cache is not None and batch_cache:
                        self.cache.set_json_many(ns, batch_cache)
                    if total_b > 1 and (b_num % 5 == 0 or b_num == total_b):
                        print(f"  [Gen:{self.model_name}] max_new={max_new} batch {b_num}/{total_b} ({per_item_ms/1000:.1f}s/item)", flush=True)

        return [r if r is not None else _default_abstention_output() for r in results]

    @staticmethod
    def _release_vram(limit_gb: float = 4.2) -> None:
        """Return cached blocks once varied batch shapes have fragmented the allocator."""
        import torch

        if torch.cuda.is_available() and torch.cuda.memory_reserved() > limit_gb * 1024**3:
            torch.cuda.empty_cache()

    def _plan_batches(self, prompts: Sequence[str], max_size: int, copies: int = 1) -> List[List[int]]:
        lengths = [len(self._tokenizer(p)["input_ids"]) for p in prompts]
        if self._device != "cuda":
            return length_aware_batches(lengths, max_size)
        # T5 here has eager attention (quadratic memory); causal models use SDPA (linear).
        cost, power = (4.0e6, 2) if self._is_seq2seq else (5000.0, 1)
        return length_aware_batches(lengths, max_size, cost / (1 if self._is_seq2seq else copies), power)

    def sample_batch(
        self,
        items: Sequence[Tuple[str, Sequence[str], str]],
        num_samples: int,
        temperature: float = 1.0,
        seed: int = 0,
        batch_size: int = 4,
    ) -> List[List[str]]:
        """Draw `num_samples` ancestral samples per item (uncached; seeded per batch)."""
        import torch

        self.load()
        out: List[List[str]] = [[] for _ in items]
        for qtype in sorted({it[2] for it in items}):
            idxs = [i for i in range(len(items)) if items[i][2] == qtype]
            max_new = (
                self.config.max_new_tokens_bool
                if qtype == "boolean"
                else self.config.max_new_tokens_extractive
            )
            prompts = [build_prompt(items[i][0], items[i][1], qtype) for i in idxs]
            for batch in self._plan_batches(prompts, batch_size, copies=num_samples):
                chunk = [idxs[b] for b in batch]
                self._release_vram()
                texts = [build_prompt(items[i][0], items[i][1], qtype) for i in chunk]
                if not self._is_seq2seq:
                    texts = [self._format_causal_input(t) for t in texts]
                enc = self._tokenizer(
                    texts, padding=True, truncation=True,
                    max_length=self._max_input_tokens(), return_tensors="pt",
                ).to(self._device)
                torch.manual_seed(seed + chunk[0])
                with torch.no_grad():
                    seqs = self._model.generate(
                        **enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                        top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=num_samples,
                        pad_token_id=self._tokenizer.pad_token_id,
                        eos_token_id=self._tokenizer.eos_token_id,
                    )
                skip = 1 if self._is_seq2seq else enc["input_ids"].shape[1]
                dec = self._tokenizer.batch_decode(seqs[:, skip:], skip_special_tokens=True)
                for j, i in enumerate(chunk):
                    out[i] = [
                        finalize_prediction(t, qtype, max_new)
                        for t in dec[j * num_samples : (j + 1) * num_samples]
                    ]
        return out

    def generate(self, query: str, contexts: Sequence[str], query_type: str = "factoid") -> Dict[str, Any]:
        return self.generate_batch([(query, contexts, query_type)], batch_size=1)[0]
