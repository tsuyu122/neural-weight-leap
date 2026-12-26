import os, subprocess, sys

subprocess.run(["tar", "-xzf", "/content/code_v3.tar.gz", "-C", "/content"], check=True)
os.makedirs("/content/results_v3", exist_ok=True)
os.makedirs("/content/checkpoints", exist_ok=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"

cmd = [
    sys.executable, "-u", "/content/run_v3.py",
    "--data-dir", "/content/data",
    "--out-dir", "/content/results_v3",
    "--ckpt-dir", "/content/checkpoints",
    "--seeds", "101,202,303",
]
print("Running:", " ".join(cmd), flush=True)
with open("/content/results_v3/progress_v3.log", "w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line); lf.flush()
    rc = proc.wait()

print(f"\nV3 EXIT CODE: {rc}", flush=True)
if rc != 0:
    raise RuntimeError(f"run_v3.py failed with exit code {rc}")

subprocess.run(["tar", "-czf", "/content/results_v3_bundle.tar.gz", "-C", "/content", "results_v3", "checkpoints"], check=True)
print("v3 bundle created:", os.path.getsize("/content/results_v3_bundle.tar.gz"), "bytes", flush=True)
