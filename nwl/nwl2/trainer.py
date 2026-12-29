"""Meta-trainer: spectral imitation followed by the persistent on-policy pool."""

import math
import random
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from nwl.nwl1 import extract_tensor_meta_v4
from nwl.spectral import build_normuon_optimizer, normuon_direction
from nwl.nwl2.config import NWL2Config
from nwl.nwl2.tracker import GlobalLossTrackerV2
from nwl.nwl2.editor import NWL2Editor, _make_static_meta


def _build_diff_stats_v2(
    meta, params, grads, m1_list, m2_list, v_list, rv_list,
    prev_dw_list, prev_prev_dw_list, dw_ema_list,
    t_step: int, device: torch.device, cfg: NWL2Config, ns_steps: int = 5,
):
    b1, b2 = 0.9, 0.99
    bc1 = 1.0 - b1 ** t_step
    bc2 = 1.0 - 0.95 ** t_step
    bcv = 1.0 - b2 ** t_step
    dyn_rows, prepared = [], []
    nm1, nm2, nv, nrv = [], [], [], []

    for m, p, g, m1, m2, v, rv, pdw, ppdw, dema in zip(
        meta, params, grads, m1_list, m2_list, v_list, rv_list, prev_dw_list, prev_prev_dw_list, dw_ema_list
    ):
        gd = torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float()
        m1_n = m1 * b1 + gd * (1.0 - b1)
        m2_n = m2 * 0.95 + gd * 0.05
        v_n = v * b2 + gd * gd * (1.0 - b2)
        m1_bc = m1_n / bc1
        m2_bc = m2_n / bc2
        rms_v = torch.sqrt(v_n / bcv + 1e-12)

        gf = gd.reshape(-1)
        wf = p.detach().float().reshape(-1)
        m1f = m1_bc.reshape(-1)
        m2f = m2_bc.reshape(-1)
        rmsf = rms_v.reshape(-1)

        g_rms = torch.sqrt((gf * gf).mean() + 1e-16)
        w_rms = torch.sqrt((wf * wf).mean() + 1e-16)
        m1_rms = torch.sqrt((m1f * m1f).mean() + 1e-16)
        inv_g = 1.0 / torch.clamp_min(g_rms, 1e-8)
        g_max = gf.abs().max()
        gz = (gf.abs() <= 1e-12).float().mean()
        c_frac = (gf * m1_n.reshape(-1) > 0.0).float().mean() if cfg.use_cautious else torch.zeros((), device=device)
        snr = torch.clamp(m1_rms * inv_g, 0.0, 5.0) / 5.0

        if pdw is not None:
            pdw_rms = torch.sqrt((pdw * pdw).mean() + 1e-16)
            cos_e = F.cosine_similarity(pdw.unsqueeze(0), dema.unsqueeze(0), dim=1, eps=1e-12).squeeze(0)
            cos_p = F.cosine_similarity(pdw.unsqueeze(0), ppdw.unsqueeze(0), dim=1, eps=1e-12).squeeze(0) if ppdw is not None else cos_e
        else:
            pdw_rms = torch.zeros((), device=device)
            cos_p = torch.zeros((), device=device)
            cos_e = torch.zeros((), device=device)

        adam_dir = (m1f / (rmsf + 1e-6)).clamp(-5.0, 5.0)
        s_cond = torch.zeros((), device=device)
        if m["is_muon_eligible"]:
            g_nes = gd + m2_bc * 0.95
            g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
            u_norm, rv_n = normuon_direction(g_2d, rv, beta2=0.95, steps=ns_steps)
            u_flat = u_norm.reshape(-1).float()
            u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
            u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
            base_dir = u_flat
            sc = m["aspect_scale"]
            if cfg.use_spectral_cond:
                x0 = g_2d.float()
                if x0.size(0) > x0.size(1):
                    x0 = x0.t()
                x0 = x0 / (x0.norm() * 1.01 + 1e-6)
                A0 = x0 @ x0.t()
                s_cond = (A0.norm() / A0.diagonal().sum().clamp_min(1e-6)).clamp(0.0, 1.0)
        else:
            rv_n = rv
            u_feat = adam_dir
            base_dir = adam_dir
            sc = 1.0

        dyn_rows.append(torch.stack([
            torch.clamp(torch.log10(w_rms + 1e-8) / 3.0, -3.0, 2.0),
            torch.clamp(torch.log10(g_rms + 1e-8) / 4.0, -3.0, 2.0),
            torch.clamp(torch.log10(pdw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
            cos_p, cos_e,
            torch.clamp(torch.log1p(g_max * inv_g) / 3.0, 0.0, 3.0),
            gz, snr, c_frac, s_cond,
        ]))
        pf = torch.stack([
            torch.asinh(gf * inv_g), torch.asinh(m1f * inv_g), torch.asinh(m2f * inv_g),
            (torch.log10(rmsf * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0),
            adam_dir, (wf / (w_rms + 1e-6)).clamp(-5.0, 5.0),
            torch.tanh(gf * inv_g * 5.0), u_feat,
        ], dim=-1)
        prepared.append((pf, gf, base_dir, wf, sc, m["is_muon_eligible"], m["is_low_rank"] > 0.5))
        nm1.append(m1_n); nm2.append(m2_n); nv.append(v_n); nrv.append(rv_n)

    return torch.stack(dyn_rows, dim=0), prepared, nm1, nm2, nv, nrv


def _init_pool_slot(
    spec: dict,
    slot_seed: int,
    device: torch.device,
    prob_no_horizon: float = 0.5,
    max_horizon_range=(150, 1200),
    scale_invariant_meta: bool = False,
):
    torch.manual_seed(slot_seed)
    mdl = spec["factory"]().to(device)
    meta = extract_tensor_meta_v4(mdl)
    trainable_names = [n for n, p in mdl.named_parameters() if p.requires_grad]
    frozen_dict = {n: p.detach() for n, p in mdl.named_parameters() if not p.requires_grad}
    buf_dict = dict(mdl.named_buffers())
    params = [p for n, p in mdl.named_parameters() if p.requires_grad]
    max_h = random.randint(max_horizon_range[0], max_horizon_range[1])
    total_steps = None if (random.random() < prob_no_horizon) else max_h
    return {
        "spec": spec,
        "model": mdl,
        "meta": meta,
        "static": _make_static_meta(meta, device, scale_invariant=scale_invariant_meta),
        "trainable_names": trainable_names,
        "frozen_dict": frozen_dict,
        "buf_dict": buf_dict,
        "params_det": {n: p.detach().clone() for n, p in zip(trainable_names, params)},
        "m1": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "m2": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "v": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "rv": [None for _ in params],
        "pdw": [None for _ in params],
        "ppdw": [None for _ in params],
        "dema": [None for _ in params],
        "tracker": GlobalLossTrackerV2(total_steps=total_steps),
        "hg": None,
        "ht": None,
        "step": 0,
        "max_h": max_h,
        "seed": slot_seed,
    }


def train_nwl2_persistent_pool(
    task_specs: List[dict],
    device: torch.device,
    config: Optional[NWL2Config] = None,
    stage_a_iters: int = 160,
    pool_size: int = 12,
    pool_meta_steps: int = 220,
    unroll_steps: int = 8,
    prob_no_horizon: float = 0.5,
    late_decay_anchor: float = 0.15,
    wd_target: float = 1e-4,
    max_horizon_range: Tuple[int, int] = (150, 1200),
    lr_meta: float = 6e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[NWL2Editor, dict]:
    """
    2-stage NWL-2 trainer:
      Stage A: Clean spectral imitation (Polar-Express NorMuon + Cosine, separate lr_low_rank).
      Stage B: Persistent On-Policy Pool (VeLO-style): live models age 0..max_h guided 100% by
               NWL-2 itself, unrolled for `unroll_steps` on held-out `val_func_loss`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = config or NWL2Config()
    editor = NWL2Editor(cfg).to(device)
    meta_opt = torch.optim.AdamW(editor.parameters(), lr=lr_meta, weight_decay=1e-4)
    total_meta = stage_a_iters + pool_meta_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(meta_opt, T_max=max(total_meta, 1), eta_min=lr_meta * 0.1)

    t0 = time.perf_counter()
    hist = {
        "n_params": sum(p.numel() for p in editor.parameters()),
        "config": cfg.to_dict(),
        "stage_a": [],
        "stage_b": [],
        "stage_b_no_horizon": [],
        "resets": 0,
    }

    if verbose:
        print(
            f"[NWL-2] Params={hist['n_params']:,} | d={cfg.d_tensor} blk={cfg.n_blocks} "
            f"cautious={cfg.use_cautious} spec_cond={cfg.use_spectral_cond} | "
            f"StageA={stage_a_iters} Pool={pool_size} MetaSteps={pool_meta_steps} K={unroll_steps}",
            flush=True,
        )

    # ---------------- Stage A: Clean Spectral Imitation (Decorrelated Horizon!) ----------------
    # CRITICAL FIX (NWL-2.4): Previously max_h = max(sa // n_tasks, 24) = 24, so Stage A coupled
    # log_step with prog and decayed step_mult to 0.12x by step 20! Now every task gets a real
    # random horizon in [120, 1200] AND random virtual progress prog_a in [0, 0.98], completely
    # decorrelating `prog` from `log_step` and matching NorMuon+Cosine across ALL horizons!
    active = []
    for ti, spec in enumerate(task_specs):
        slot = _init_pool_slot(
            spec, seed + ti * 17, device, prob_no_horizon=0.0,
            max_horizon_range=(120, 1200),
            scale_invariant_meta=cfg.scale_invariant_meta,
        )
        active.append(slot)

    for it in range(1, stage_a_iters + 1):
        slot = active[it % len(active)]
        slot["step"] += 1
        mdl = slot["model"]
        pdict_req = {n: p.detach().clone().requires_grad_(True) for n, p in slot["params_det"].items()}
        full_d = {**slot["frozen_dict"], **pdict_req, **slot["buf_dict"]}
        loss = slot["spec"]["func_loss"](mdl, full_d, slot["step"])
        plist = [pdict_req[n] for n in slot["trainable_names"]]
        grads = torch.autograd.grad(loss, plist, allow_unused=True)
        loss_val = float(loss.detach().item())

        dyn, prepared, nm1, nm2, nv, nrv = _build_diff_stats_v2(
            slot["meta"], plist, grads,
            slot["m1"], slot["m2"], slot["v"], slot["rv"],
            slot["pdw"], slot["ppdw"], slot["dema"],
            slot["step"], device, cfg,
        )
        g_w = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in plist) + 1e-16)
        g_dw = math.sqrt(sum(float(d.pow(2).sum().item()) for d in slot["pdw"] if d is not None) + 1e-16)
        # Decorrelate `prog` and `log_step` on every Stage A iteration!
        if random.random() < 0.25:
            # noH mode (`total_steps=None`): target healthy peak LR so noH never starts collapsed
            slot["tracker"].total_steps = None
            virt_step = random.randint(1, 1000)
            prog_a = 0.0
            cos_decay = 0.85
        else:
            t_h = random.choice([80, 120, 150, 200, 350, 500, 800, 1000, 1200, 3000])
            prog_a = random.uniform(0.0, 0.98)
            virt_step = max(1, int(prog_a * t_h))
            slot["tracker"].total_steps = t_h
            cos_decay = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_a))
        slot["tracker"].step = virt_step - 1
        g_feat = slot["tracker"].update_and_get_features(loss_val, g_dw, g_w, device)
        t_feats = torch.cat([dyn, slot["static"]], dim=-1)

        meta_opt.zero_grad(set_to_none=True)
        ctrl, nhg, nht = editor.forward_controllers(
            g_feat, t_feats,
            slot["hg"].detach() if slot["hg"] is not None else None,
            slot["ht"].detach() if slot["ht"] is not None else None,
        )

        im_loss = torch.zeros((), device=device)
        wd_aux_loss = torch.zeros((), device=device)
        targets = []
        for tid, (pf, gf, base_dir, wf, sc, is_2d, is_lr) in enumerate(prepared):
            pred = editor.apply_micro_mlp(
                pf, gf, ctrl["gamma"][tid], ctrl["beta"][tid],
                ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid], ctrl["c_gate"][tid],
                is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc, is_low_rank=is_lr,
            )
            if is_lr and is_2d:
                tlr = cfg.init_lr_low_rank * cos_decay
            else:
                tlr = (cfg.init_lr_2d if is_2d else cfg.init_lr_1d) * cos_decay
            m_tid = slot["meta"][tid]
            is_bias_or_norm = (m_tid["is_bias"] > 0.5) or (m_tid["is_norm"] > 0.5)
            wd_t = 0.0 if is_bias_or_norm else wd_target
            tgt = -tlr * sc * base_dir - (wd_t * tlr) * wf
            denom = tgt.pow(2).mean().detach() + 1e-6
            im_loss = im_loss + (F.mse_loss(pred, tgt) / denom).clamp_max(2.0)
            if wd_target > 1e-3:
                wd_tgt_g = min(wd_t * cos_decay, cfg.max_wd * 0.95)
                wd_aux_loss = wd_aux_loss + ((ctrl["g_wd"][tid] - wd_tgt_g) / max(wd_target, 1e-3)) ** 2
            targets.append(tgt.detach())
        im_loss = im_loss / max(len(prepared), 1)
        if wd_target > 1e-3:
            im_loss = im_loss + 0.05 * (wd_aux_loss / max(len(prepared), 1))
        im_loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        meta_opt.step()
        sched.step()

        with torch.no_grad():
            for i, (n, tgt) in enumerate(zip(slot["trainable_names"], targets)):
                p0 = slot["params_det"][n]
                slot["params_det"][n] = p0 + tgt.view_as(p0).to(p0.dtype)
                slot["dema"][i] = tgt.clone() if slot["dema"][i] is None else (0.85 * slot["dema"][i] + 0.15 * tgt)
                slot["ppdw"][i] = slot["pdw"][i]
                slot["pdw"][i] = tgt
        slot["m1"], slot["m2"], slot["v"], slot["rv"] = nm1, nm2, nv, nrv
        slot["hg"], slot["ht"] = nhg.detach(), nht.detach()
        hist["stage_a"].append(float(im_loss.item()))
        if verbose and (it == 1 or it % max(stage_a_iters // 4, 1) == 0):
            print(f"  [A {it:3d}/{stage_a_iters}] task={slot['spec']['name']:<16} im_loss={im_loss.item():.4f}", flush=True)

    # ---------------- Stage B: Persistent On-Policy Pool (Staggered Real Ages!) ----------------
    if pool_meta_steps <= 0:
        hist["train_sec"] = round(time.perf_counter() - t0, 1)
        hist["lr_2d"] = float(torch.exp(editor.log_lr_2d).item())
        hist["lr_low_rank"] = float(torch.exp(editor.log_lr_low_rank).item())
        hist["lr_1d"] = float(torch.exp(editor.log_lr_1d).item())
        return editor, hist

    if verbose:
        print(f"[NWL-2] Stage B Persistent Pool: {pool_size} live slots, {pool_meta_steps} meta-steps, K={unroll_steps}...", flush=True)

    # Lower meta-LR gently for Stage B unrolled gradients (prevents noisy jumps in 2-block Transformer!)
    for pg in meta_opt.param_groups:
        pg["lr"] = lr_meta * 0.35

    stagger_ages = [0, 0, 15, 35, 70, 120, 180, 260, 380, 520, 700, 900]
    pool = []
    for i in range(pool_size):
        spec = task_specs[i % len(task_specs)]
        sl = _init_pool_slot(
            spec, seed + 5000 + i * 97, device, prob_no_horizon=prob_no_horizon,
            max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
        )
        init_age = stagger_ages[i % len(stagger_ages)]
        if sl["max_h"] <= init_age + 20:
            sl["max_h"] = init_age + random.randint(100, 400)
            if sl["tracker"].total_steps is not None:
                sl["tracker"].total_steps = sl["max_h"]
        # Pre-warm slot with NorMuon+Cosine up to `init_age` so pool spans early/mid/late from meta-step 1!
        if init_age > 0:
            mdl = sl["model"]
            with torch.no_grad():
                for n, p in mdl.named_parameters():
                    if n in sl["params_det"]:
                        p.copy_(sl["params_det"][n])
            w_opt = build_normuon_optimizer(mdl, muon_lr=0.016, adam_lr=0.0022, wd=wd_target, ns_steps=5)
            base_wl = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in w_opt.param_groups]
            t_ref = max(sl["max_h"], init_age + 1)
            for ws in range(1, init_age + 1):
                c_m = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(ws / t_ref, 1.0)))
                for g, blr in zip(w_opt.param_groups, base_wl):
                    if g.get("use_muon", False):
                        g["muon_lr"] = blr * c_m
                    else:
                        g["adam_lr"] = blr * c_m
                w_opt.zero_grad(set_to_none=True)
                wl = sl["spec"]["func_loss"](mdl, {**sl["frozen_dict"], **dict(mdl.named_parameters()), **sl["buf_dict"]}, ws)
                wl.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                w_opt.step()
            with torch.no_grad():
                sl["params_det"] = {n: p.detach().clone() for n, p in mdl.named_parameters() if n in sl["params_det"]}
            sl["step"] = init_age
            sl["tracker"].step = init_age
            sl["tracker"].best_loss = float(wl.detach().item())
            sl["tracker"].ema_short = sl["tracker"].best_loss
            sl["tracker"].ema_long = sl["tracker"].best_loss
            sl["tracker"].prev_loss = sl["tracker"].best_loss
        pool.append(sl)

    editor.train()
    reset_counter = 0
    for ms in range(1, pool_meta_steps + 1):
        slot_idx = (ms - 1) % pool_size
        sl = pool[slot_idx]
        mdl = sl["model"]
        val_fl = sl["spec"].get("val_func_loss", sl["spec"]["func_loss"])

        pdict = {n: p.detach().clone().requires_grad_(True) for n, p in sl["params_det"].items()}
        m1, m2, v, rv = list(sl["m1"]), list(sl["m2"]), list(sl["v"]), list(sl["rv"])
        pdw, ppdw, dema = list(sl["pdw"]), list(sl["ppdw"]), list(sl["dema"])
        hg = None if sl["hg"] is None else sl["hg"].detach()
        ht = None if sl["ht"] is None else sl["ht"].detach()

        # Paired probe key: evaluates l0_val and meta_val on the EXACT SAME held-out probe batch(es)
        # to eliminate random-batch noise that causes greedy short-horizon LR shrinkage!
        probe_key = 100000 + ms
        with torch.no_grad():
            l0_val = float(val_fl(mdl, {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}, probe_key).item())

        if not math.isfinite(l0_val) or l0_val > 20.0:
            reset_counter += 1
            hist["resets"] += 1
            new_spec = task_specs[(slot_idx + reset_counter) % len(task_specs)]
            pool[slot_idx] = _init_pool_slot(
                new_spec, seed + 10000 + reset_counter * 131, device, prob_no_horizon=prob_no_horizon,
                max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
            )
            continue

        meta_opt.zero_grad(set_to_none=True)
        last_step_mult_mean = None
        cur_step = sl["step"]
        for k in range(1, unroll_steps + 1):
            cur_step += 1
            full_d = {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}
            l_k = sl["spec"]["func_loss"](mdl, full_d, cur_step)
            plist = [pdict[n] for n in sl["trainable_names"]]
            grads = torch.autograd.grad(l_k, plist, create_graph=False, allow_unused=True)

            dyn, prep, m1, m2, v, rv = _build_diff_stats_v2(
                sl["meta"], plist, grads, m1, m2, v, rv, pdw, ppdw, dema, cur_step, device, cfg,
            )
            gw = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in plist) + 1e-16)
            gdw = math.sqrt(sum(float(d.pow(2).sum().item()) for d in pdw if d is not None) + 1e-16)
            g_feat = sl["tracker"].update_and_get_features(float(l_k.detach().item()), gdw, gw, device)
            ctrl, hg, ht = editor.forward_controllers(g_feat, torch.cat([dyn, sl["static"]], dim=-1), hg, ht)
            last_step_mult_mean = ctrl["step_mult"].mean()

            new_dict = {}
            new_pdw, new_dema = [], []
            for tid, (n, (pf, gf, base_dir, wf, sc, is_2d, is_lr)) in enumerate(zip(sl["trainable_names"], prep)):
                dw = editor.apply_micro_mlp(
                    pf, gf, ctrl["gamma"][tid], ctrl["beta"][tid],
                    ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid], ctrl["c_gate"][tid],
                    is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc, is_low_rank=is_lr,
                )
                dw_t = dw.view_as(pdict[n]).to(pdict[n].dtype)
                new_dict[n] = pdict[n] + dw_t
                dw_det = dw.detach()
                new_pdw.append(dw_det)
                new_dema.append(dw_det.clone() if dema[tid] is None else (0.85 * dema[tid] + 0.15 * dw_det))
            pdict = new_dict
            ppdw = pdw
            pdw, dema = new_pdw, new_dema

        meta_val = val_fl(mdl, {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}, probe_key)
        rel_meta = ((meta_val - l0_val) / (abs(l0_val) + 1e-4)).clamp(-1.0, 1.0)

        # Smooth full-horizon cosine prior ONLY when total_steps is known (leaves total_steps=None 100% free!)
        if late_decay_anchor > 0.0 and sl["tracker"].total_steps is not None and last_step_mult_mean is not None:
            prog_b = min(float(cur_step) / float(max(sl["tracker"].total_steps, 1)), 1.0)
            tgt_m = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_b))
            rel_meta = rel_meta + late_decay_anchor * ((last_step_mult_mean - tgt_m) ** 2)

        if torch.isfinite(rel_meta) and float(rel_meta.item()) < 5.0:
            rel_meta.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            meta_opt.step()
            sched.step()
            rv_val = float(rel_meta.item())
            hist["stage_b"].append(rv_val)
            if sl["tracker"].total_steps is None:
                hist["stage_b_no_horizon"].append(rv_val)
            # Advance live pool slot strictly ON-POLICY!
            sl["params_det"] = {n: p.detach() for n, p in pdict.items()}
            sl["m1"], sl["m2"], sl["v"], sl["rv"] = [x.detach() for x in m1], [x.detach() for x in m2], [x.detach() for x in v], [None if x is None else x.detach() for x in rv]
            sl["pdw"], sl["ppdw"], sl["dema"] = pdw, ppdw, dema
            sl["hg"], sl["ht"] = hg.detach(), ht.detach()
            sl["step"] = cur_step
            mv_f = float(meta_val.detach().item())
        else:
            meta_opt.zero_grad(set_to_none=True)
            mv_f = float("nan")

        if not math.isfinite(mv_f) or mv_f > 20.0 or sl["step"] >= sl["max_h"]:
            reset_counter += 1
            hist["resets"] += 1
            new_spec = task_specs[(slot_idx + reset_counter) % len(task_specs)]
            pool[slot_idx] = _init_pool_slot(
                new_spec, seed + 10000 + reset_counter * 131, device, prob_no_horizon=prob_no_horizon,
                max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
            )

        if verbose and (ms == 1 or ms % max(pool_meta_steps // 6, 1) == 0):
            hz_tag = "noH" if sl["tracker"].total_steps is None else f"H={sl['tracker'].total_steps}"
            print(
                f"  [B {ms:3d}/{pool_meta_steps}] slot={slot_idx:2d} {sl['spec']['name']:<14} "
                f"step={cur_step:4d} ({hz_tag:<6}) rel_dL={float(rel_meta.item()):+.4f} resets={hist['resets']}",
                flush=True,
            )

    hist["train_sec"] = round(time.perf_counter() - t0, 1)
    hist["lr_2d"] = float(torch.exp(editor.log_lr_2d).item())
    hist["lr_low_rank"] = float(torch.exp(editor.log_lr_low_rank).item())
    hist["lr_1d"] = float(torch.exp(editor.log_lr_1d).item())
    return editor, hist
