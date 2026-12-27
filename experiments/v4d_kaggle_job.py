"""Runs on Kaggle. v4d_kaggle.py fills in CONFIG. One process per GPU, so two models run side by side.

Rows are appended to /kaggle/working as they are made. A run that reaches its time limit ends cleanly, and the next run
continues from the rows that v4d_kaggle.py uploads with it.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CONFIG = json.loads("""__CONFIG__""")
INPUT, WORK = Path(os.environ.get("JOB_INPUT", "/kaggle/input")), Path(os.environ.get("JOB_WORK", "/kaggle/working"))
LOCAL = "JOB_INPUT" in os.environ
start = time.time()

src = next(INPUT.rglob("v4d_run.py")).parents[1]
code = WORK.parent / "v4d_code"  # outside the output folder
shutil.copytree(src, code, dirs_exist_ok=True)
out = code / "results" / "v4d"
if not LOCAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1"], check=True)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)

env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_TELEMETRY="1")
if any(j["gated"] for j in CONFIG["jobs"]) and not LOCAL:
    from kaggle_secrets import UserSecretsClient

    env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # passed to the download only, never printed


def save():
    for f in out.glob("*"):
        if f.name.startswith(("gen_", "meta_", "log_")):
            shutil.copy2(f, WORK / f.name)


def finish(procs, stopped):
    """Tags that failed. Any non-zero exit is a failure (a process killed for memory returns -9), unless this job stopped it."""
    return [tag for tag, p in procs if p.wait() != 0 and tag not in stopped]


def main():
    deadline = start + CONFIG["hours"] * 3600
    procs, failed, stopped = [], [], set()
    for gpu, job in enumerate(CONFIG["jobs"]):
        e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), V4D_DEADLINE=str(deadline))
        log = open(out / f"log_{job['tag']}_{CONFIG['split']}_{int(start)}.txt", "a", encoding="utf-8")
        run = lambda script, *a: [sys.executable, str(code / "experiments" / script), *a]
        if not LOCAL and subprocess.run(run("v4d_run.py", "fetch", "--tag", job["tag"]), env=e, stdout=log, stderr=log).returncode:
            failed.append(job["tag"])
            continue
        e.pop("HF_TOKEN", None)
        if CONFIG["split"] == "pilot":  # longest-prompt memory and speed, before any answer
            if subprocess.run(run("v4d_memory.py", job["tag"]), env=e, stdout=log, stderr=log, cwd=code).returncode:
                failed.append(job["tag"])
                continue
        args = run("v4d_run.py", "generate", "--tag", job["tag"], "--split", CONFIG["split"])
        if CONFIG["limit"]:
            args += ["--limit", str(CONFIG["limit"])]
        procs.append((job["tag"], subprocess.Popen(args, env=e, stdout=log, stderr=log, cwd=code)))

    while any(p.poll() is None for _, p in procs):
        if time.time() > deadline + 1200:  # each run ends itself at the deadline; this is only a backstop
            for tag, p in procs:
                if p.poll() is None:
                    print(tag, "did not stop by itself; stopping it", flush=True)
                    stopped.add(tag)
                    p.terminate()
            break
        time.sleep(5 if LOCAL else 30)
        save()
    failed += finish(procs, stopped)
    save()
    for f in sorted(WORK.glob("log_*")):
        print("=====", f.name, "\n", f.read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
    print("minutes", round((time.time() - start) / 60, 1), "| failed:", failed or "none", flush=True)
    sys.exit(1 if failed else 0)


main()
