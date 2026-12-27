"""Run v4d generation on Kaggle's free GPUs. Everything it creates there is private.

  ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py bundle
  ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py push --tags qwen3,phi4mini --split pilot --limit 12
  ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py start
  ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py status
  ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py pull

After `pull`, run `v4d_run.py merge` for each model: it validates the rows and adds them to results/v4d, from where the next `push`
sends them back so that the run continues. Main questions need a locked protocol (v4d_lock.py) at every step, also on Kaggle.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import v4d_lock

ROOT = Path(__file__).resolve().parents[1]
OUT, BUILD = ROOT / "results" / "v4d", ROOT / "results" / "v4d_kaggle"
SLUG = "v4d-depth-agreement"
FILES = sorted({*v4d_lock.LOCKED, "experiments/v4d_lock.py", "experiments/v4d_memory.py",
                *(f"uncertainty_rag/{n}.py" for n in ("__init__", "cache", "config"))})
GATED = {"llama32", "gemma3"}
TAGS = {"llama32", "qwen3", "gemma3", "phi4mini", "qwen25new"}


def cli(*args, **kw):
    return subprocess.run([str(Path(sys.executable).with_name("kaggle.exe")), *args], text=True, encoding="utf-8", **kw)


def user():
    text = cli("config", "view", capture_output=True).stdout
    m = re.search(r"username:\s*(\S+)", text)
    if not m or m[1] == "None":
        sys.exit("Not signed in to Kaggle. Run: ragenv/kaggle/Scripts/kaggle.exe auth login")
    return m[1]


def bundle():
    """Code, questions and any rows already generated. No results from v4, no credentials, no paper."""
    d = BUILD / "dataset" / "bundle"
    if d.exists():
        shutil.rmtree(d)
    keep = [*FILES, *([v4d_lock.LOCK] if (OUT / "protocol.sha256").exists() else [])] + [p.relative_to(ROOT).as_posix() for p in OUT.glob("gen_*_raw_*.jsonl")
                                                      if p.stem.split("_raw_")[0][4:] in TAGS]
    for f in keep:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, d / f)
    print(*keep, sep="\n")


def unmerged(tag, split):
    """Pulled rows that were never merged would be generated a second time."""
    n = [sum(1 for _ in open(p, "rb")) if p.exists() else 0 for p in (d / f"gen_{tag}_raw_{split}.jsonl" for d in (BUILD / "output", OUT))]
    if n[0] > n[1]:
        sys.exit(f"{tag}/{split}: {n[0]} pulled rows but only {n[1]} merged. Run: python experiments/v4d_run.py merge --tag {tag} --split {split}")


def job(tags, split, limit, hours):
    assert set(tags) <= TAGS and 1 <= len(tags) <= 2
    if split == "main":
        v4d_lock.check(ROOT)
    cfg = dict(jobs=[dict(tag=t, gated=t in GATED) for t in tags], split=split, limit=limit, hours=hours)
    d = BUILD / "kernel"
    d.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "experiments" / "v4d_kaggle_job.py").read_text(encoding="utf-8").replace("__CONFIG__", json.dumps(cfg))
    (d / "job.py").write_text(text, encoding="utf-8")
    return d


def push(tags, split, limit, hours):
    if split == "main":
        v4d_lock.check(ROOT)
    for t in tags:
        unmerged(t, split)
    me = user()
    bundle()
    d = BUILD / "dataset"
    (d / "dataset-metadata.json").write_text(json.dumps(dict(title=SLUG, id=f"{me}/{SLUG}", licenses=[dict(name="other")])))
    exists = cli("datasets", "status", f"{me}/{SLUG}", capture_output=True).returncode == 0
    # Without --public, a new dataset is private.
    done = cli("datasets", *(["version", "-m", "update"] if exists else ["create"]), "-p", str(d), "--dir-mode", "zip")
    if done.returncode:
        sys.exit("upload failed")
    k = job(tags, split, limit, hours)
    (k / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{me}/{SLUG}-run", title=f"{SLUG}-run", code_file="job.py", language="python", kernel_type="script", is_private="true",
        enable_gpu="true", enable_internet="true", machine_shape="NvidiaTeslaT4", dataset_sources=[f"{me}/{SLUG}"],
        competition_sources=[], kernel_sources=[], model_sources=[])))
    print("Uploaded. Kaggle needs a minute to process it; then start the run with:\n  "
          "ragenv/kaggle/Scripts/python experiments/v4d_kaggle.py start")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bundle", "job", "push", "start", "status", "pull"])
    ap.add_argument("--tags", default="qwen3,phi4mini")
    ap.add_argument("--split", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hours", type=float, default=8.5)
    a = ap.parse_args()
    if a.stage == "bundle":
        bundle()
    elif a.stage == "job":
        print(job(a.tags.split(","), a.split, a.limit, a.hours))
    elif a.stage == "push":
        push(a.tags.split(","), a.split, a.limit, a.hours)
    elif a.stage == "start":
        if '"split": "main"' in (BUILD / "kernel" / "job.py").read_text(encoding="utf-8"):
            v4d_lock.check(ROOT)
        sys.exit(cli("kernels", "push", "-p", str(BUILD / "kernel")).returncode)
    elif a.stage == "status":
        me = user()
        cli("datasets", "status", f"{me}/{SLUG}")
        cli("kernels", "status", f"{me}/{SLUG}-run")
    else:
        # Into its own folder: nothing in results/v4d is replaced until the rows have been checked.
        (BUILD / "output").mkdir(parents=True, exist_ok=True)
        cli("kernels", "output", f"{user()}/{SLUG}-run", "-p", str(BUILD / "output"), "--force")
