# ==========================================================
# TOKEN UTILS
# ==========================================================

import re

_GLOBAL_TOKENIZER = None

def get_tokenizer():
    global _GLOBAL_TOKENIZER
    if _GLOBAL_TOKENIZER is None:
        import os
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        try:
            from config import LLM_MODEL
            model_name = LLM_MODEL
        except ImportError:
            model_name = "Qwen/Qwen2.5-1.5B-Instruct"
            
        from transformers import AutoTokenizer
        _GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            use_fast=True
        )
    return _GLOBAL_TOKENIZER

def normalize_text(text):
    if text is None:
        return ""
    text = str(text)
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()
    return text

# ==========================================================
# CANONICAL TOKEN LENGTH
# ==========================================================

def token_length(text):
    text = normalize_text(text)
    if len(text) == 0:
        return 0
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=False))

# ==========================================================
# DOCUMENT TOKEN LENGTH
# ==========================================================

def document_tokens(doc):
    if isinstance(doc, list):
        return sum(
            token_length(x)
            for x in doc
        )
    return token_length(doc)