"""Fetch (or, with --check, only verify) the exact model and dataset revisions used by v4/v4b/v4c.

  python experiments/v4_setup.py            needs internet, about 5 GB
  python experiments/v4_setup.py --check    offline; also compares generated question files with recorded hashes
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "google/flan-t5-base": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "MoritzLaurer/deberta-v3-base-mnli-fever-anli": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
}
DATASETS = {"squad_v2": (None, "3ffb306f725f7d2ce8394bc1873b24868140c412"),
            "google/boolq": (None, "35b264d03638db9f4ce671b711558bf7ff0f80d5"),
            "hotpot_qa": ("fullwiki", "1908d6afbbead072334abe2965f91bd2709910ab")}
QUESTIONS = {"results/v4/questions.jsonl": "f69d08c7e839fc4ba8268f739c2a9a39f965abff6b07b3ace3e5b946a6832a68",
             "results/v4c/questions.jsonl": "6d6f9ee2e77b5a15f7fb0d479e57ee4ffbfa2aa165b37faad5432878f39342f6"}


def main():
    check, bad = "--check" in sys.argv, 0
    from datasets import config
    from huggingface_hub import constants, snapshot_download

    for name, sha in MODELS.items():
        repo = Path(constants.HF_HUB_CACHE) / ("models--" + name.replace("/", "--"))
        if not check:
            snapshot_download(name, revision=sha, ignore_patterns=["*.h5", "*.msgpack", "*.ot", "onnx/*", "openvino/*"])
            (repo / "refs").mkdir(exist_ok=True)
            (repo / "refs" / "main").write_text(sha)  # the study scripts load "main" offline
        ref = repo / "refs" / "main"
        ok = ref.exists() and ref.read_text().strip() == sha and (repo / "snapshots" / sha).is_dir()
        bad += not ok
        print("ok " if ok else "BAD", name, sha[:10])
    for name, (conf, sha) in DATASETS.items():
        if not check:
            from datasets import load_dataset
            load_dataset(name, conf, revision=sha)
        ok = any(Path(config.HF_DATASETS_CACHE).glob(f"{name.replace('/', '___')}/*/*/{sha}"))
        bad += not ok
        print("ok " if ok else "BAD", name, sha[:10])
    for rel, want in QUESTIONS.items():
        p = ROOT / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "not generated yet"
        print("ok " if got == want else "-- ", rel, "" if got == want else got)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
