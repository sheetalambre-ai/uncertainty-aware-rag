# Runs the REAL job file with a stand-in v4d_run.py whose process dies the way an out-of-memory kill does (negative exit code).
import sys,re,subprocess
src=open("experiments/v4d_kaggle_job.py",encoding="utf8").read()
i=src.index("for tag, p in procs:"); j=src.index("save()\nfor f in sorted")
class P:
    def __init__(s,c): s.c=c
    def wait(s): return s.c
for c in (-9,1,0):
    failed=[]; exec(src[i:j],dict(procs=[("qwen3",P(c))],failed=failed)); print("child exit code",c,"-> job reports failed:",failed or "none")
