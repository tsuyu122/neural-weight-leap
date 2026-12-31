"""Compare NWL, the weight-decay variant and the NorMuon-EMA control, then apply the release criterion.

    python scripts/eval_variant.py                       # everything (CUDA), resumable
    python scripts/eval_variant.py --parts fineweb
    python scripts/eval_variant.py --verdict-only
    python scripts/eval_variant.py --smoke               # CPU check of the code paths, not a result

See `scripts/VARIANT.md`.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from nwl.core import NWL, NWLConfig, NWLEditor, load_nwl_checkpoint, save_nwl_checkpoint
from variant_common import REFERENCE_FINEWEB_LOSS, verdict

PARTS = ("fineweb", "multiarch", "qlora", "overhead")
ARMS = ("nwl", "variant", "control")


def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_fineweb(args, ckpts, device):
    import run_long_fineweb as long_run

    if args.smoke:
        from nwl.models_v2 import build_llama_proxy

        long_run.build_llama_35m = build_llama_proxy
        toks = torch.randint(0, 256, (4000,), device=device)
        data = {"vocab_size": 256, "train": toks[:3000], "val": toks[3000:]}
        steps, bs, seq, accum, every = 3, 2, 32, 1, 3
    else:
        from nwl.data_v2 import load_fineweb_edu_tokens

        data = load_fineweb_edu_tokens(args.data_dir, device, max_tokens=25_000_000, use_bpe=True)
        steps, bs, seq, accum, every = 3000, 8, 256, 2, 250  # 4,096 tokens per step, as in the reference

    path = os.path.join(args.out_dir, "fineweb.json")
    res = load_json(path)
    for seed in args.seeds:
        for arm in ARMS:
            key = f"{arm}/{seed}"
            if key in res:
                continue
            method = "normuon_ema_018_25" if arm == "control" else "nwl_horizon"
            res[key] = long_run.run_one(method, data, ckpts.get(arm, ""), device, steps, bs, seq, accum, seed,
                                        every, adam_lr=6e-4, muon_lr=0.018)
            save_json(path, res)


def multiarch_tasks(args, device):
    """(name, model factory, data factory, steps, total_steps passed to NWL)."""
    from nwl.datasets import make_cls_fns, make_lm_fns
    from nwl.models import ResNetTiny, YOCOLanguageModel
    from nwl.models_v2 import build_vit_cifar, build_vit_proxy
    from nwl.models_v4 import SparseMoETransformer, build_sparse_moe_large

    if args.smoke:
        toks = torch.randint(0, 256, (3000,))
        lm = {"vocab_size": 256, "train": toks[:2000], "probe": toks[2000:2500], "val": toks[2500:]}
        x, y = torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,))
        cls = {f"{s}_{k}": v for s in ("train", "probe", "val") for k, v in (("X", x), ("y", y))}
        return [
            ("smoke_lm", lambda: SparseMoETransformer(vocab_size=256, d=32, n_layers=1, n_experts=2, expert_hidden=16),
             lambda s: make_lm_fns(lm, 2, 16, device, s), 3, 3),
            ("smoke_cls", build_vit_proxy, lambda s: make_cls_fns(cls, 8, device, s), 3, None),
        ]

    from nwl.data_v2 import load_alice_corpus
    from nwl.datasets import load_cifar10, load_tiny_shakespeare

    alice = load_alice_corpus(args.data_dir, device)
    shk = load_tiny_shakespeare(args.data_dir, device)
    cifar = load_cifar10(args.data_dir, device)

    def yoco():
        return YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6)

    def moe():
        return build_sparse_moe_large(vocab_size=256)

    def lm_data(ds, seq):
        return lambda s: make_lm_fns(ds, 16, seq, device, s)

    def cls_data(s):
        return make_cls_fns(cifar, 64, device, s)

    return [
        ("YOCO_Alice_150", yoco, lm_data(alice, 128), 150, 150),
        ("MoE_Alice_120", moe, lm_data(alice, 64), 120, 120),
        ("ResNet_CIFAR_120", lambda: ResNetTiny(num_classes=10), cls_data, 120, 120),
        ("ViT_CIFAR_120", build_vit_cifar, cls_data, 120, 120),
        ("YOCO_Shkspr_1000", yoco, lm_data(shk, 128), 1000, 1000),
        ("YOCO_Shkspr_1000_noH", yoco, lm_data(shk, 128), 1000, None),
        ("MoE_Shkspr_500", moe, lm_data(shk, 64), 500, 500),
    ]


def run_multiarch(args, ckpts, device):
    from run_ablations import eval_run

    path = os.path.join(args.out_dir, "multiarch.json")
    res = load_json(path)
    tasks = multiarch_tasks(args, device)
    editors = {arm: load_nwl_checkpoint(ckpts[arm], device) for arm in ("nwl", "variant")}
    for name, model_fn, data_fn, steps, horizon in tasks:
        for seed in args.seeds:
            for arm in ARMS:
                key = f"{arm}/{name}/{seed}"
                if key in res:
                    continue
                if arm == "control":
                    res[key] = eval_run(model_fn, data_fn, "normuon_ema", None, device, steps, seed, lr=0.018, cosine=True)
                else:
                    res[key] = eval_run(model_fn, data_fn, "nwl", editors[arm], device, steps, seed, total_steps=horizon)
                print(f"  {key}: loss={res[key]['loss']}", flush=True)
                save_json(path, res)


def run_qlora(args, ckpts, device):
    if args.smoke or device.type != "cuda":
        print("qlora: skipped (needs CUDA, bitsandbytes and peft)")
        return
    script = os.path.join(ROOT, "scripts", "run_qlora.py")
    for arm in ARMS:
        out = os.path.join(args.out_dir, f"qlora_{arm}.json")
        if os.path.exists(out):
            continue
        methods = "normuon_ema" if arm == "control" else "nwl_raw_1x,nwl_no_horizon"
        subprocess.run([sys.executable, script, "--ckpt", ckpts.get(arm, ckpts["nwl"]), "--methods", methods,
                        "--out", out, "--data-dir", args.data_dir], check=True)


def run_overhead(args, ckpts, device):
    """Median wall time of `opt.step` alone (same model, same gradients)."""
    from nwl.models import YOCOLanguageModel
    from nwl.models_v2 import build_llama_35m
    from nwl.models_v4 import SparseMoETransformer, build_sparse_moe_large

    if args.smoke:
        models = {"smoke": lambda: SparseMoETransformer(vocab_size=256, d=32, n_layers=1, n_experts=2, expert_hidden=16)}
        warmup, timed, bs, seq = 1, 3, 2, 16
    else:
        models = {
            "YOCO-13.5M": lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6),
            "SparseMoE-8.27M": lambda: build_sparse_moe_large(vocab_size=256),
            "Llama-32M": lambda: build_llama_35m(vocab_size=50257),
        }
        warmup, timed, bs, seq = 8, 30, 8, 64

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    res = {}
    for name, model_fn in models.items():
        for arm in ("nwl", "variant"):
            torch.manual_seed(0)
            model = model_fn().to(device)
            opt = NWL(model, checkpoint_path=ckpts[arm], total_steps=warmup + timed)
            x = torch.randint(0, 256, (bs, seq), device=device)
            y = torch.randint(0, 256, (bs, seq), device=device)
            times = []
            for i in range(warmup + timed):
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss.backward()
                value = float(loss.detach())
                sync()
                t0 = time.perf_counter()
                opt.step(loss=value)
                sync()
                if i >= warmup:
                    times.append(1000.0 * (time.perf_counter() - t0))
            res[f"{arm}/{name}"] = statistics.median(times)
            del model, opt
    save_json(os.path.join(args.out_dir, "overhead.json"), res)


def collect(out_dir):
    """Read the raw JSON files into the four tables `verdict` expects."""
    fineweb, multi, qlora, overhead = {}, {}, {}, {}
    for key, run in load_json(os.path.join(out_dir, "fineweb.json")).items():
        arm, seed = key.split("/")
        fineweb.setdefault(arm, {})[seed] = run["end_val_loss"]
    runs = {}
    for key, run in load_json(os.path.join(out_dir, "multiarch.json")).items():
        arm, task, _seed = key.split("/")
        runs.setdefault((arm, task), []).append(run["loss"])
    for (arm, task), losses in runs.items():
        multi.setdefault(arm, {})[task] = statistics.mean(losses)
    for arm in ARMS:
        for method, run in load_json(os.path.join(out_dir, f"qlora_{arm}.json")).get("results", {}).items():
            qlora.setdefault(arm, {})[method] = run["best_loss"]
    for key, ms in load_json(os.path.join(out_dir, "overhead.json")).items():
        arm, model = key.split("/")
        overhead.setdefault(arm, {})[model] = ms
    return fineweb, multi, qlora, overhead


def make_smoke_checkpoints(tmp):
    ckpts = {}
    for arm, extra in (("nwl", {}), ("variant", {"base_beta2": 0.99, "max_wd": 0.08})):
        torch.manual_seed(0)
        path = os.path.join(tmp, f"{arm}.safetensors")
        save_nwl_checkpoint(NWLEditor(NWLConfig(d_tensor=48, n_blocks=1, n_heads=4, **extra)), path)
        ckpts[arm] = path
    return ckpts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nwl", default=os.path.join(ROOT, "checkpoints", "nwl-1m.safetensors"))
    ap.add_argument("--variant", default=os.path.join("checkpoints", "variant", "variant.safetensors"))
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--out-dir", default=os.path.join("results", "variant"))
    ap.add_argument("--data-dir", default=os.environ.get("NWL_DATA_DIR", "data"))
    ap.add_argument("--verdict-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    args.out_dir = os.path.abspath(args.out_dir)

    ckpts = {"nwl": args.nwl, "variant": args.variant}
    if args.smoke:
        tmp = tempfile.mkdtemp(prefix="variant-eval-smoke-")
        ckpts, args.out_dir, args.seeds = make_smoke_checkpoints(tmp), tmp, args.seeds[:1]

    if not args.verdict_only:
        if not args.smoke and not torch.cuda.is_available():
            sys.exit("The evaluation needs a CUDA GPU. Use --smoke on CPU.")
        device = torch.device("cpu" if args.smoke else "cuda")
        for part in args.parts.split(","):
            print(f"=== {part} ===", flush=True)
            {"fineweb": run_fineweb, "multiarch": run_multiarch, "qlora": run_qlora,
             "overhead": run_overhead}[part](args, ckpts, device)

    fineweb, multi, qlora, overhead = collect(args.out_dir)
    result = verdict(fineweb, multi, qlora, overhead)
    if "101" in fineweb.get("control", {}):
        gap = fineweb["control"]["101"] - REFERENCE_FINEWEB_LOSS
        result["control_reproduction_gap_seed101"] = round(gap, 4)
    if args.smoke:
        result = {"status": "smoke (not a result)", "checks_evaluated": len(result["checks"])}
    else:
        save_json(os.path.join(args.out_dir, "verdict.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
