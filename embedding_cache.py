# ==========================================================
# EMBEDDING CACHE
# ==========================================================
#
# Features:
# - Persistent disk cache
# - In-memory cache
# - Fast hash lookup
# - Batch caching
# - Corruption-safe loading
# - Laptop-friendly optimization
#
# ==========================================================

import os
import gc
import hashlib
import pickle

import numpy as np

# ==========================================================
# CACHE DIR
# ==========================================================

CACHE_DIR = "embeddings"

os.makedirs(
    CACHE_DIR,
    exist_ok=True
)

# ==========================================================
# MEMORY CACHE
# ==========================================================

MEMORY_CACHE = {}

# prevent RAM explosion on laptop

MAX_MEMORY_CACHE = 5000

# ==========================================================
# HASH
# ==========================================================

def text_hash(text):

    text = str(text)

    return hashlib.md5(

        text.encode("utf-8")

    ).hexdigest()

# ==========================================================
# CACHE PATH
# ==========================================================

def cache_path(key):

    return os.path.join(

        CACHE_DIR,

        f"{key}.pkl"
    )

# ==========================================================
# SAVE
# ==========================================================

def save_embedding(
    key,
    emb
):

    path = cache_path(key)

    try:

        with open(path, "wb") as f:

            pickle.dump(
                emb,
                f,
                protocol=pickle.HIGHEST_PROTOCOL
            )

    except Exception as e:

        print(
            f"[CACHE SAVE ERROR] {e}"
        )

# ==========================================================
# LOAD
# ==========================================================

def load_embedding(key):

    path = cache_path(key)

    if not os.path.exists(path):
        return None

    try:

        with open(path, "rb") as f:

            emb = pickle.load(f)

        return emb

    except Exception:

        # corrupted cache cleanup

        try:
            os.remove(path)
        except:
            pass

        return None

# ==========================================================
# MEMORY CONTROL
# ==========================================================

def maybe_cleanup_memory():

    global MEMORY_CACHE

    if len(MEMORY_CACHE) > MAX_MEMORY_CACHE:

        keys = list(
            MEMORY_CACHE.keys()
        )

        # remove oldest half

        for k in keys[:len(keys)//2]:

            del MEMORY_CACHE[k]

        gc.collect()

# ==========================================================
# SINGLE EMBEDDING
# ==========================================================

def get_cached_embedding(

    text,
    embed_fn
):

    key = text_hash(text)

    # ======================================================
    # MEMORY CACHE
    # ======================================================

    if key in MEMORY_CACHE:

        return MEMORY_CACHE[key]

    # ======================================================
    # DISK CACHE
    # ======================================================

    emb = load_embedding(key)

    if emb is not None:

        MEMORY_CACHE[key] = emb

        return emb

    # ======================================================
    # COMPUTE
    # ======================================================

    emb = embed_fn([text])[0]

    emb = np.array(
        emb,
        dtype=np.float32
    )

    # ======================================================
    # STORE
    # ======================================================

    save_embedding(
        key,
        emb
    )

    MEMORY_CACHE[key] = emb

    maybe_cleanup_memory()

    return emb

# ==========================================================
# BATCH EMBEDDINGS
# ==========================================================

def batch_cached_embeddings(

    texts,
    embed_fn
):

    out = []

    missing_texts = []
    missing_indices = []

    # ======================================================
    # FIRST PASS
    # ======================================================

    for i, text in enumerate(texts):

        key = text_hash(text)

        # ----------------------------------------------
        # MEMORY
        # ----------------------------------------------

        if key in MEMORY_CACHE:

            out.append(
                MEMORY_CACHE[key]
            )

            continue

        # ----------------------------------------------
        # DISK
        # ----------------------------------------------

        emb = load_embedding(key)

        if emb is not None:

            MEMORY_CACHE[key] = emb

            out.append(emb)

            continue

        # ----------------------------------------------
        # MISSING
        # ----------------------------------------------

        out.append(None)

        missing_texts.append(text)

        missing_indices.append(i)

    # ======================================================
    # COMPUTE MISSING IN BATCH
    # ======================================================

    if missing_texts:

        computed = embed_fn(
            missing_texts
        )

        for idx, text, emb in zip(

            missing_indices,
            missing_texts,
            computed

        ):

            emb = np.array(
                emb,
                dtype=np.float32
            )

            key = text_hash(text)

            save_embedding(
                key,
                emb
            )

            MEMORY_CACHE[key] = emb

            out[idx] = emb

    maybe_cleanup_memory()

    return np.array(
        out,
        dtype=np.float32
    )

# ==========================================================
# CACHE STATS
# ==========================================================

def cache_stats():

    disk_files = len(

        os.listdir(CACHE_DIR)
    )

    mem_items = len(
        MEMORY_CACHE
    )

    return {

        "disk_cache":
            disk_files,

        "memory_cache":
            mem_items
    }

# ==========================================================
# CLEAR MEMORY ONLY
# ==========================================================

def clear_memory_cache():

    global MEMORY_CACHE

    MEMORY_CACHE = {}

    gc.collect()

# ==========================================================
# CLEAR EVERYTHING
# ==========================================================

def clear_all_cache():

    clear_memory_cache()

    for f in os.listdir(CACHE_DIR):

        try:

            os.remove(

                os.path.join(
                    CACHE_DIR,
                    f
                )
            )

        except:
            pass

# ==========================================================
# DEBUG
# ==========================================================

if __name__ == "__main__":

    print(
        "\n========== "
        "EMBEDDING CACHE "
        "==========\n"
    )

    stats = cache_stats()

    print(
        "Disk cache:",
        stats["disk_cache"]
    )

    print(
        "Memory cache:",
        stats["memory_cache"]
    )