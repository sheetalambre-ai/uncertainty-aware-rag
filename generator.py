# ==========================================================
# UABA LLM GENERATOR
# ==========================================================
#
# FINAL CALIBRATED VERSION
#
# Features
# --------
# - Proper Qwen chat-template usage
# - Extractive retrieval-grounded prompting
# - Deterministic inference
# - Cleaner answer extraction
# - Better EM/F1 behavior
# - Stable CPU/GPU execution
# - Concise span-focused decoding
# - Yes/No specialization
# - Hallucination suppression
# - Soft grounding verification
# - Unknown-answer calibration
#
# ==========================================================

import re
import gc
import torch

from rapidfuzz import fuzz

from transformers import (

    AutoTokenizer,

    AutoModelForCausalLM
)

try:
    import openai
except ImportError:
    openai = None

# ==========================================================
# MODEL CONFIG
# ==========================================================

DEFAULT_MODEL = (
    "Qwen/Qwen2.5-1.5B-Instruct"
)

MAX_NEW_TOKENS = 20

MAX_CONTEXT_CHARS = 6000

REPETITION_PENALTY = 1.08

GROUNDING_FUZZY_THRESHOLD = 0.72

# ==========================================================
# GLOBAL CACHE
# ==========================================================

_tokenizer = None
_model = None
_model_name = None

# ==========================================================
# DEVICE
# ==========================================================

def get_device():

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"

# ==========================================================
# LOAD MODEL
# ==========================================================

def load_llm(

    model_name=DEFAULT_MODEL
):

    global _tokenizer
    global _model
    global _model_name

    if (

        _model is not None

        and

        _model_name == model_name
    ):

        return _tokenizer, _model

    print(
        "\n========== "
        "LOADING LLM "
        "=========="
    )

    device = get_device()

    print(f"[Generator] Device: {device}")

    print(f"[Generator] Model: {model_name}")

    # ------------------------------------------------------
    # TOKENIZER
    # ------------------------------------------------------

    _tokenizer = AutoTokenizer.from_pretrained(

        model_name,

        trust_remote_code=True
    )

    if _tokenizer.pad_token is None:

        _tokenizer.pad_token = (
            _tokenizer.eos_token
        )

    # ------------------------------------------------------
    # MODEL
    # ------------------------------------------------------

    if device == "cuda":

        _model = AutoModelForCausalLM.from_pretrained(

            model_name,

            torch_dtype=torch.float16,

            device_map="auto",

            trust_remote_code=True
        )

    else:

        _model = AutoModelForCausalLM.from_pretrained(

            model_name,

            torch_dtype=torch.float32,

            low_cpu_mem_usage=True,

            trust_remote_code=True
        )

        _model.to(device)

    _model.eval()

    _model_name = model_name

    print(
        "[Generator] LLM loaded successfully."
    )

    return _tokenizer, _model

# ==========================================================
# CLEAN TEXT
# ==========================================================

def clean_text(text):

    text = str(text)

    text = text.replace("\n", " ")

    text = " ".join(
        text.split()
    )

    return text.strip()

# ==========================================================
# CONTEXT TRUNCATION
# ==========================================================

def truncate_contexts(

    contexts,

    max_chars=MAX_CONTEXT_CHARS
):

    merged = []

    total = 0

    for ctx in contexts:

        ctx = clean_text(ctx)

        clen = len(ctx)

        if total + clen > max_chars:
            break

        merged.append(ctx)

        total += clen

    return merged

# ==========================================================
# YES/NO DETECTION
# ==========================================================

def is_yes_no_query(query):

    query = query.lower().strip()

    prefixes = (

        "is ",
        "are ",
        "was ",
        "were ",
        "do ",
        "does ",
        "did ",
        "can ",
        "could ",
        "has ",
        "have ",
        "had ",
        "will ",
        "would ",
        "should "
    )

    return query.startswith(prefixes)

# ==========================================================
# PROMPT
# ==========================================================

def build_prompt(

    query,

    contexts,
    
    task_mode="extractive"
):

    contexts = truncate_contexts(
        contexts
    )

    joined_context = "\n\n".join([

        f"[Document {i+1}]\n{c}"

        for i, c in enumerate(contexts)
    ])

    # ------------------------------------------------------
    # TASK-SPECIFIC SPECIALIZATION
    # ------------------------------------------------------

    if task_mode == "longform_ambiguous":
        type_instruction = (
            "Use ONLY the retrieved evidence.\n"
            "Provide a concise but comprehensive answer covering all relevant facets of the question.\n"
            "Synthesize information across documents when necessary.\n"
            "Do not invent unsupported claims.\n"
            "If evidence is insufficient, return: unknown"
        )

    elif is_yes_no_query(query):

        type_instruction = (
            "Answer ONLY using:\n"
            "yes\n"
            "or\n"
            "no\n\n"
            "Use ONLY the retrieved context.\n"
            "Do not explain.\n"
            "Do not guess.\n"
            "If evidence is insufficient, return:\n"
            "unknown"
        )

    else:

        type_instruction = (
            "If the answer is a person, return ONLY the full person name.\n"
            "If the answer is numeric, return ONLY the number.\n"
            "If the answer is a location, return ONLY the location phrase.\n"
            "If the answer is a date, return ONLY the date.\n"
            "Return ONLY the shortest exact answer span "
            "copied verbatim from the retrieved context.\n"
            "Do NOT paraphrase. Do NOT infer. "
            "Do NOT use outside knowledge.\n"
            "The answer MUST appear word-for-word "
            "in the context above.\n"
            "Copy the answer EXACTLY as it appears in the context. "
            "Do not add, change, or infer any words.\n"
            "If you cannot find the exact answer span "
            "in the context, return: unknown\n"
            "If the answer is not explicitly stated "
            "in the context, return:\n"
            "unknown"
        )

    # ------------------------------------------------------
    # PROMPT
    # ------------------------------------------------------

    prompt = f"""
Use ONLY the retrieved context.

{type_instruction}

Question:
{query}

Retrieved Context:
{joined_context}

Answer:
"""

    return prompt.strip()

# ==========================================================
# OUTPUT CLEANING
# ==========================================================

def clean_generation(text):

    text = str(text)

    # ------------------------------------------------------
    # REMOVE SPECIAL TOKENS
    # ------------------------------------------------------

    bad_patterns = [

        r"<\|.*?\|>",

        r"assistant",

        r"user",

        r"system"
    ]

    for pat in bad_patterns:

        text = re.sub(

            pat,

            "",

            text,

            flags=re.IGNORECASE
        )

    # ------------------------------------------------------
    # STOP TOKENS
    # ------------------------------------------------------

    stop_words = [

        "Human:",
        "Assistant:",
        "Question:",
        "Retrieved Context:",
        "<|im_end|>",
        "<|im_start|>"
    ]

    for sw in stop_words:

        if sw in text:

            text = text.split(sw)[0]

    # ------------------------------------------------------
    # PREFIX REMOVAL
    # ------------------------------------------------------

    prefixes = [

        "The answer is",
        "Answer:",
        "The correct answer is",
        "It is",
        "The film was directed by",
        "The name was"
    ]

    for p in prefixes:

        if text.startswith(p):

            text = text.replace(
                p,
                ""
            ).strip()

    # ------------------------------------------------------
    # CLEAN SPACES & PUNCTUATION
    # ------------------------------------------------------

    text = text.replace("\n", " ")

    import string
    text = text.strip(string.punctuation).strip()

    text = " ".join(
        text.split()
    )

    # ------------------------------------------------------
    # SHORT ANSWERS
    # ------------------------------------------------------

    toks = text.split()

    if len(toks) > MAX_NEW_TOKENS:

        text = " ".join(
            toks[:MAX_NEW_TOKENS]
        )

    return text.strip()

# ==========================================================
# NORMALIZED STRING
# ==========================================================

def normalize_string(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = " ".join(
        text.split()
    )

    return text.strip()

# ==========================================================
# GENERATION
# ==========================================================

@torch.no_grad()
def llm_generate(
    query,
    contexts,
    model_name=DEFAULT_MODEL,
    max_new_tokens=MAX_NEW_TOKENS,
    dataset_name=None
):
    import hashlib
    import json
    import os

    if not contexts:
        return "unknown"

    from config import get_task_mode
    task_mode = get_task_mode(dataset_name)
    prompt = build_prompt(query, contexts, task_mode=task_mode)
    
    cache_key = hashlib.md5(f"{model_name}_{max_new_tokens}_{prompt}".encode('utf-8')).hexdigest()
    cache_dir = "cache"
    cache_path = os.path.join(cache_dir, "llm_generation_cache.json")
    
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except:
            cache = {}
            
    if cache_key in cache:
        return cache[cache_key]
        
    res = _llm_generate_raw(
        query=query,
        contexts=contexts,
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        dataset_name=dataset_name
    )
    
    cache[cache_key] = res
    os.makedirs(cache_dir, exist_ok=True)
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except:
        pass
        
    return res

@torch.no_grad()
def _llm_generate_raw(
    query,
    contexts,
    model_name=DEFAULT_MODEL,
    max_new_tokens=MAX_NEW_TOKENS,
    dataset_name=None
):

    from config import get_task_mode
    task_mode = get_task_mode(dataset_name)
    
    if task_mode == "longform_ambiguous":
        max_new_tokens = 96

    # ------------------------------------------------------
    # EMPTY
    # ------------------------------------------------------

    if not contexts:

        return "unknown"

    # ------------------------------------------------------
    # API SUPPORT (GPT-4o-mini)
    # ------------------------------------------------------
    
    if "gpt-" in model_name.lower():
        if openai is None:
            raise ImportError("openai package is not installed.")
        client = openai.OpenAI()
        
        prompt = build_prompt(query=query, contexts=contexts, task_mode=task_mode)
        
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an extractive retrieval-grounded "
                            "QA system. "
                            "Return only short exact answers "
                            "copied from the context. "
                            "Never hallucinate unsupported facts."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_new_tokens,
                temperature=0.0
            )
            generated = response.choices[0].message.content
        except Exception as e:
            print(f"[Generator] OpenAI API Error: {e}")
            return "unknown"
            
        generated = clean_generation(generated)
        generated_lower = generated.lower().strip()
        
        if not generated:
            return "unknown"

        if task_mode == "longform_ambiguous":
            return generated

        pathological = {"he", "she", "it", "they", "this", "that", "middle", "another", "his", "her", "their", "its", "him", "them"}
        if generated_lower in pathological and not is_yes_no_query(query):
            return "unknown"
            
        if is_yes_no_query(query):
            if generated_lower.startswith("yes"):
                return "yes"
            if generated_lower.startswith("no"):
                return "no"
            return "unknown"
            
        merged_context = " ".join(contexts)
        normalized_context = normalize_string(merged_context)
        normalized_generated = normalize_string(generated)
        
        if normalized_generated in normalized_context:
            return generated
            
        if sliding_window_grounded(normalized_generated, normalized_context):
            return generated
            
        # SPAN EXTRACTION FALLBACK
        context_words_set = set(normalized_context.split())
        gen_words = normalized_generated.split()
        
        if len(gen_words) > 0:
            valid_words = [w for w in gen_words if w in context_words_set and len(w) > 2]
            if len(valid_words) >= max(1, len(gen_words) // 2):
                return generated
                
        return "unknown"

    # ------------------------------------------------------
    # LOAD LOCAL
    # ------------------------------------------------------

    tokenizer, model = load_llm(
        model_name
    )

    device = get_device()

    # ------------------------------------------------------
    # PROMPT
    # ------------------------------------------------------

    prompt = build_prompt(

        query=query,

        contexts=contexts,
        
        task_mode=task_mode
    )

    # ------------------------------------------------------
    # CHAT TEMPLATE
    # ------------------------------------------------------

    messages = [

        {
            "role": "system",

            "content":
            (
                "You are an extractive retrieval-grounded "
                "QA system. "
                "Return only short exact answers "
                "copied from the context. "
                "Never hallucinate unsupported facts."
            )
        },

        {
            "role": "user",

            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True
    )

    # ------------------------------------------------------
    # TOKENIZE
    # ------------------------------------------------------

    inputs = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        max_length=4096
    )

    inputs = {

        k: v.to(device)

        for k, v in inputs.items()
    }

    input_length = inputs[
        "input_ids"
    ].shape[1]

    # ------------------------------------------------------
    # GENERATE
    # ------------------------------------------------------

    outputs = model.generate(

        **inputs,

        max_new_tokens=max_new_tokens,

        do_sample=False,

        num_beams=1,

        repetition_penalty=
            REPETITION_PENALTY,

        pad_token_id=
            tokenizer.eos_token_id,

        eos_token_id=
            tokenizer.eos_token_id
    )

    # ------------------------------------------------------
    # GENERATED TOKENS ONLY
    # ------------------------------------------------------

    generated_tokens = outputs[
        0
    ][input_length:]

    generated = tokenizer.decode(

        generated_tokens,

        skip_special_tokens=True
    )

    # ------------------------------------------------------
    # CLEAN
    # ------------------------------------------------------

    generated = clean_generation(
        generated
    )

    generated_lower = generated.lower().strip()

    # ------------------------------------------------------
    # EMPTY SAFETY & PATHOLOGICAL FILTERS
    # ------------------------------------------------------

    if not generated:

        return "unknown"

    if task_mode == "longform_ambiguous":
        return generated

    pathological = {"he", "she", "it", "they", "this", "that", "middle", "another", "his", "her", "their", "its", "him", "them"}
    
    if generated_lower in pathological and not is_yes_no_query(query):
        return "unknown"

    # ------------------------------------------------------
    # YES/NO CALIBRATION
    # ------------------------------------------------------

    if is_yes_no_query(query):

        if generated_lower.startswith("yes"):
            return "yes"

        if generated_lower.startswith("no"):
            return "no"

        return "unknown"

    # ------------------------------------------------------
    # SOFT GROUNDING CHECK
    # ------------------------------------------------------

    merged_context = " ".join(contexts)

    normalized_context = normalize_string(
        merged_context
    )

    normalized_generated = normalize_string(
        generated
    )

    # --------------------------------------------------
    # EXACT-MATCH BYPASS (task 15.4)
    # --------------------------------------------------

    if normalized_generated in normalized_context:
        return generated

    # --------------------------------------------------
    # SLIDING-WINDOW GROUNDING CHECK
    # --------------------------------------------------

    if sliding_window_grounded(
        normalized_generated,
        normalized_context
    ):
        return generated

    # --------------------------------------------------
    # SPAN EXTRACTION FALLBACK
    # --------------------------------------------------

    context_words_set = set(normalized_context.split())
    gen_words = normalized_generated.split()

    if len(gen_words) > 0:
        valid_words = [w for w in gen_words if w in context_words_set and len(w) > 2]
        if len(valid_words) >= max(1, len(gen_words) // 2):
            return generated

    # --------------------------------------------------
    # TIGHTENED HALLUCINATION THRESHOLD
    # --------------------------------------------------

    return "unknown"

# ==========================================================
# SLIDING-WINDOW GROUNDING
# ==========================================================

def sliding_window_grounded(
    answer_norm,
    context_norm,
    window_words=50
):
    """Return True if answer_norm is found in any sliding window of context_norm."""

    if not context_norm:
        return False

    ctx_words = context_norm.split()
    ans_words = answer_norm.split()
    ans_len = len(ans_words)

    if ans_len == 0:
        return False

    # Fast path: exact substring match anywhere in context
    if answer_norm in context_norm:
        return True

    # Window size: use answer length + small buffer for fuzzy matching
    if ans_len <= 3:
        win_size = window_words
    else:
        win_size = min(ans_len + 10, window_words)

    # Slide with stride 1
    n_ctx = len(ctx_words)
    for start in range(max(1, n_ctx - win_size + 1)):
        window = " ".join(ctx_words[start: start + win_size])
        if ans_len <= 3:
            if answer_norm in window:
                return True
        else:
            ratio = fuzz.ratio(answer_norm, window) / 100.0
            if ratio >= GROUNDING_FUZZY_THRESHOLD:
                return True

    return False

# ==========================================================
# FUZZ HELPERS
# ==========================================================

def fuzz_ratio(a, b):

    return fuzz.ratio(a, b) / 100.0

def partial_fuzz_ratio(a, b):

    return fuzz.partial_ratio(a, b) / 100.0

# ==========================================================
# BATCH GENERATION
# ==========================================================

@torch.no_grad()
def batch_generate(

    queries,

    contexts_list,

    model_name=DEFAULT_MODEL,

    max_new_tokens=MAX_NEW_TOKENS,
    
    dataset_name=None
):

    outputs = []

    for q, c in zip(
        queries,
        contexts_list
    ):

        out = llm_generate(

            query=q,

            contexts=c,

            model_name=model_name,

            max_new_tokens=max_new_tokens,
            
            dataset_name=dataset_name
        )

        outputs.append(out)

    return outputs

# ==========================================================
# MEMORY CLEANUP
# ==========================================================

def clear_generator_memory():

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

# ==========================================================
# BACKWARD COMPATIBILITY
# ==========================================================

def lightweight_generate(
    query,
    contexts,
    dataset_name=None
):

    return llm_generate(
        query=query,
        contexts=contexts,
        dataset_name=dataset_name
    )

# ==========================================================
# DEBUG
# ==========================================================

if __name__ == "__main__":

    query = (
        "Who directed Stagecoach?"
    )

    contexts = [

        "Stagecoach is a 1939 American "
        "Western film directed by John Ford.",

        "The film stars John Wayne.",

        "It is considered one of the "
        "greatest films ever made."
    ]

    answer = llm_generate(

        query=query,

        contexts=contexts
    )

    print(
        "\n========== "
        "UABA GENERATOR DEBUG "
        "==========\n"
    )

    print("QUESTION:")
    print(query)

    print("\nANSWER:")
    print(answer)