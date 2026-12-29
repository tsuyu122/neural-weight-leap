"""Meta-train NWL-2.5 with the persistent on-policy pool. See `scripts/NWL25.md`.

    python scripts/train_nwl25.py --variant nwl25          # new base: row beta2 0.99, max_wd 0.08
    python scripts/train_nwl25.py --variant nwl2-recipe    # optional: same recipe, NWL-2 base
    python scripts/train_nwl25.py --smoke                  # CPU check, synthetic data, seconds

The script that trained the released NWL-2 checkpoint is not in the repository, so the recipe below
(soup, iterations, unroll) is a reconstruction.
"""

import argparse
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from torch.func import functional_call

from nwl.nwl2 import NWL2Config, save_nwl2_checkpoint, train_nwl2_persistent_pool

OFFICIAL_META = os.path.join(ROOT, "checkpoints", "nwl2-1m.json")


def smoke_specs():
    def spec(name, n_in, n_out):
        def loss_fn(model, pdict, key):
            g = torch.Generator().manual_seed(1000 + int(key))
            x = torch.randn(16, n_in, generator=g)
            return F.cross_entropy(functional_call(model, pdict, (x,)), x[:, :n_out].argmax(1))

        def factory():
            return torch.nn.Sequential(torch.nn.Linear(n_in, 24), torch.nn.GELU(), torch.nn.Linear(24, n_out))

        return {"name": name, "factory": factory, "func_loss": loss_fn, "val_func_loss": loss_fn}

    return [spec("smoke-a", 12, 4), spec("smoke-b", 20, 3)]


def make_config(variant: str, beta2: float, max_wd: float) -> NWL2Config:
    with open(OFFICIAL_META, encoding="utf-8") as f:
        cfg = json.load(f)["config"]
    if variant == "nwl25":
        cfg.update(base_beta2=beta2, max_wd=max_wd)
    return NWL2Config.from_dict(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("nwl25", "nwl2-recipe"), default="nwl25")
    ap.add_argument("--out", default=None, help="default: checkpoints/<variant>/<variant>.safetensors")
    ap.add_argument("--data-dir", default=os.environ.get("NWL_DATA_DIR", "data"))
    ap.add_argument("--soup", choices=("v2", "v27"), default="v2")
    ap.add_argument("--stage-a", type=int, default=160)
    ap.add_argument("--pool-steps", type=int, default=240)
    ap.add_argument("--unroll", type=int, default=8)
    ap.add_argument("--anchor", type=float, default=0.15)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--max-wd", type=float, default=0.08)
    ap.add_argument("--wd-target", type=float, default=0.05, help="nwl25 imitation target (nwl2-recipe uses 1e-4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = make_config(args.variant, args.beta2, args.max_wd)
    wd_target = args.wd_target if args.variant == "nwl25" else 1e-4
    kwargs = dict(stage_a_iters=args.stage_a, pool_size=12, pool_meta_steps=args.pool_steps,
                  unroll_steps=args.unroll, late_decay_anchor=args.anchor, wd_target=wd_target,
                  prob_no_horizon=0.5, lr_meta=6e-4, seed=args.seed)

    if args.smoke:
        device = torch.device("cpu")
        specs = smoke_specs()
        kwargs.update(stage_a_iters=4, pool_size=3, pool_meta_steps=4, unroll_steps=2, max_horizon_range=(30, 60))
        out = args.out or os.path.join(tempfile.mkdtemp(prefix="nwl25-smoke-"), f"{args.variant}.safetensors")
    else:
        from run_nwl2_ablations import build_proxy_soup_v2, build_proxy_soup_v27
        from nwl.datasets import load_fashion_mnist, load_tiny_shakespeare

        if not torch.cuda.is_available():
            sys.exit("Meta-training needs a CUDA GPU (about 10 minutes on a T4). Use --smoke on CPU.")
        device = torch.device("cuda")
        build = build_proxy_soup_v2 if args.soup == "v2" else build_proxy_soup_v27
        specs = build(load_fashion_mnist(args.data_dir, device), load_tiny_shakespeare(args.data_dir, device),
                      device, paired_val=True)
        out = args.out or os.path.join("checkpoints", args.variant, f"{args.variant}.safetensors")

    editor, hist = train_nwl2_persistent_pool(specs, device, config=cfg, **kwargs)
    recipe = {k: v for k, v in kwargs.items()}
    recipe.update(soup="smoke" if args.smoke else args.soup)
    save_nwl2_checkpoint(editor, out, {"name": args.variant, "recipe": recipe, "train_sec": hist["train_sec"],
                                       "resets": hist["resets"]})
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
