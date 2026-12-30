"""Training run of the released checkpoint (`NWL26_sc_022_b240`, identical to
`checkpoints/nwl2-1m.safetensors`), 2026-12-27, Tesla T4.

Recovered from the Colab session history. Only changes: imports renamed from `src` to `nwl`, the
tarball unpacking removed and `/content/` paths made relative. The trainer has changed since, so
a rerun is not guaranteed to reproduce the weights bit for bit.
"""

import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch
from run_nwl2_ablations import build_proxy_soup_v2, eval_run, summarize
from nwl.data_v2 import load_alice_corpus
from nwl.datasets import load_cifar10, load_fashion_mnist, load_tiny_shakespeare, make_cls_fns, make_lm_fns
from nwl.models import ResNetTiny, YOCOLanguageModel
from nwl.models_v2 import build_vit_cifar
from nwl.models_v4 import build_sparse_moe_large
from nwl.nwl2 import NWL2Config, save_nwl2_checkpoint, train_nwl2_persistent_pool

device = torch.device("cuda")
print(f"=== NWL-2.6 Scale-Invariant Residual (`scale_corr=True`) Suite | {torch.cuda.get_device_name(0)} ===", flush=True)

os.makedirs("data", exist_ok=True)
os.makedirs("nwl26_ckpts", exist_ok=True)
fmnist = load_fashion_mnist("data", device)
shkspr = load_tiny_shakespeare("data", device)
alice = load_alice_corpus("data", device)
cifar = load_cifar10("data", device)
soup_paired = build_proxy_soup_v2(fmnist, shkspr, device, paired_val=True)

# Also measure fair tuned NorMuon_Cos_0.022 baseline once!
eval_tasks = [
    ("YOCO_Alice_150",   lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6), lambda s: make_lm_fns(alice, 16, 128, device, s), 150, 3),
    ("MoE_Alice_120",    lambda: build_sparse_moe_large(vocab_size=256), lambda s: make_lm_fns(alice, 16, 64, device, s), 120, 3),
    ("ResNet_CIFAR_120", lambda: ResNetTiny(num_classes=10), lambda s: make_cls_fns(cifar, 64, device, s), 120, 3),
    ("ViT_CIFAR_120",    lambda: build_vit_cifar(), lambda s: make_cls_fns(cifar, 64, device, s), 120, 3),
    ("YOCO_Shkspr_1000", lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6), lambda s: make_lm_fns(shkspr, 16, 128, device, s), 1000, 2),
    ("MoE_Shkspr_500",   lambda: build_sparse_moe_large(vocab_size=256), lambda s: make_lm_fns(shkspr, 16, 64, device, s), 500, 2),
]

seeds_all = [101, 202, 303]
results = {"gpu": torch.cuda.get_device_name(0), "baselines": {"NorMuon_Cos_0.022": {}}, "models": {}}

print("\n--- Fair LR-Matched Baseline: NorMuon_Cos_0.022 ---", flush=True)
for tn, mm, mf, ns, nsd in eval_tasks:
    runs = [eval_run(mm, mf, "normuon", None, device, ns, s, lr=0.022, cosine=True) for s in seeds_all[:nsd]]
    sm = summarize(runs)
    results["baselines"]["NorMuon_Cos_0.022"][tn] = sm
    print(f"  [BASE] {tn:<20} loss={sm['loss_mean']:.4f} +/- {sm['loss_std']:.4f} | {sm['ms_mean']:5.1f} ms/st", flush=True)

variants = [
    ("NWL26_sc_022_b240",  NWL2Config(d_tensor=192, n_blocks=2, n_heads=6, use_cautious=False, use_spectral_cond=True, scale_invariant_meta=True, scale_corr=True, init_lr_2d=0.022), 500, 240, 8, 0.20, 3.0e-4),
    ("NWL26_sc_022_noanc", NWL2Config(d_tensor=192, n_blocks=2, n_heads=6, use_cautious=False, use_spectral_cond=True, scale_invariant_meta=True, scale_corr=True, init_lr_2d=0.022), 500, 240, 8, 0.0,  2.5e-4),
]

for name, cfg, sa, sb, kunroll, anchor, mlr in variants:
    print(f"\n=== Training {name} (scale_corr=True, sa={sa}, sb={sb}, K={kunroll}, anc={anchor}) ===", flush=True)
    ed, hist = train_nwl2_persistent_pool(
        soup_paired, device=device, config=cfg,
        stage_a_iters=sa, pool_size=12, pool_meta_steps=sb,
        unroll_steps=kunroll, prob_no_horizon=0.5, late_decay_anchor=anchor,
        lr_meta=mlr, seed=42, verbose=True,
    )
    ckpt_p = f"nwl26_ckpts/{name}.safetensors"
    save_nwl2_checkpoint(ed, ckpt_p, {"name": name, "train_sec": hist["train_sec"], "resets": hist["resets"]})
    ed.eval()

    mres = {
        "n_params": hist["n_params"], "train_sec": hist["train_sec"], "resets": hist["resets"],
        "lr_2d": hist["lr_2d"], "lr_low_rank": hist["lr_low_rank"], "lr_1d": hist["lr_1d"],
        "tasks": {},
    }
    for tn, mm, mf, ns, nsd in eval_tasks:
        runs = [eval_run(mm, mf, "nwl2", ed, device, ns, s, total_steps=ns) for s in seeds_all[:nsd]]
        sm = summarize(runs)
        mres["tasks"][tn] = sm
        print(f"  [{name}] {tn:<20} loss={sm['loss_mean']:.4f} +/- {sm['loss_std']:.4f} | {sm['ms_mean']:5.1f} ms/st", flush=True)

    r_nh = [eval_run(eval_tasks[4][1], eval_tasks[4][2], "nwl2", ed, device, 1000, s, total_steps=None) for s in seeds_all[:2]]
    sm_nh = summarize(r_nh)
    mres["tasks"]["YOCO_Shkspr_1000_noH"] = sm_nh
    print(f"  [{name}] {'YOCO_Shkspr_1000_noH':<20} loss={sm_nh['loss_mean']:.4f} +/- {sm_nh['loss_std']:.4f} | {sm_nh['ms_mean']:5.1f} ms/st", flush=True)

    results["models"][name] = mres
    with open("nwl26_results.json", "w") as f:
        json.dump(results, f, indent=2)
    del ed
    torch.cuda.empty_cache()

print("\n=== DONE: nwl26_results.json ===", flush=True)
