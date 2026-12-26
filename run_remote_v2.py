import os, subprocess, sys

subprocess.run(["tar", "-xzf", "/content/code_v2.tar.gz", "-C", "/content"], check=True)
os.makedirs("/content/results_v2", exist_ok=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"

cmd = [
    sys.executable, "-u", "/content/run_v2.py",
    "--data-dir", "/content/data",
    "--out-dir", "/content/results_v2",
    "--leap-k", "8",
    "--leap-every-m", "6",
    "--editor-iters", "2500",
]
print("Running:", " ".join(cmd), flush=True)
with open("/content/results_v2/progress_v2.log", "w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line); lf.flush()
    rc = proc.wait()

print(f"\nV2 EXIT CODE: {rc}", flush=True)
if rc != 0:
    raise RuntimeError(f"run_v2.py failed with exit code {rc}")

subprocess.run(["tar", "-czf", "/content/results_v2_bundle.tar.gz", "-C", "/content/results_v2", "."], check=True)
print("Bundle created:", os.path.getsize("/content/results_v2_bundle.tar.gz"), "bytes", flush=True)
