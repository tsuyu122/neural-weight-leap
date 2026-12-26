import os, subprocess, sys
os.makedirs("/content/results_v2_1", exist_ok=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"
proc = subprocess.Popen([sys.executable, "-u", "/content/run_v2_calibrated.py"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"v2.1 failed with code {rc}")
subprocess.run(["tar", "-czf", "/content/results_v2_1_bundle.tar.gz", "-C", "/content/results_v2_1", "."], check=True)
print("v2.1 bundle ready!", flush=True)
