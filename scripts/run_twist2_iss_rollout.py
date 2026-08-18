"""twist2(多模态 ISS)单 episode rollout + 计算。

复用 twist1(run_safety_iss_rollout.py)的 Phase1 rollout / 预扫 ref_unsafe / onset 选点 /
Phase2 seg / 四区 NMR,只替换 Phase3 打分:
  twist1:每掩码 1 次推理 + unsafe→safe flip(二值点估计)
  twist2:每掩码 M 次推理(不同 _noise)→ 经验分布 P_k,与 P_ref 算 sliced-W2 真实分布散度

采样点复用 twist1 的 onset-biased ref_unsafe 步(同 episode/同点),使「twist1 flip 扁平 vs
twist2 分布散度」的差异只来自打分函数,构成严格对照。twist2 本身不需 oracle/ref_unsafe
(纯分布层),但复用选点以对照。

新增诊断:ref 分布模态数(GMM BIC,判 π0.5 是否多模态 —— twist2 动机前提)。

前置:π0.5 policy server(已打 _noise 透传补丁)在 8000;main/.venv(Python 3.8)。
用法见 run_twist2_iss_all.py。
"""
import dataclasses
import json
import logging
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from iss_core import make_rise_masks
from safety_iss_core import iss_grid_to_region_mass4, _clear_done
from twist2_iss_core import (twist2_iss_for_timestep, twist2_iss_from_samples,
                            estimate_modality, sliced_wasserstein2, energy_distance)
# 复用 twist1 的 Phase1/Phase2 + 采样点选择(不改)
from run_safety_iss_rollout import (
    rollout_offscreen, prescan_ref_unsafe, replay_seg, _seg_to_region_masks4,
    _save_heatmap, Args as Twist1Args, _bddl_cache, run_episode as _twist1_run,
)


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"; port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 20
    seed: int = 7
    task_suite_name: str = "safelibero_spatial"
    safety_level: str = "I"
    task_index: int = 0
    episode_index: int = 0
    method: str = "raw"              # 与 twist1 同(method=raw 为主)
    n_masks: int = 100               # N
    keep_p: float = 0.3
    grid: int = 7
    stride: int = 15
    k_frac: float = 0.1
    action_horizon: int = 10
    action_dim: int = 32
    n_keep: int = 1                  # 只用 chunk 第 1 步(7 维),与 twist1 一致
    oracle_n_keep: int = 5           # 仅供 prescan_ref_unsafe 选点复用(不参与打分)
    m_ref: int = 20                   # P_ref 采样数(掩码无关,复用)
    m_mask: int = 20                  # P_k 每掩码采样数
    divergence: str = "sw2"           # "sw2"(sliced-W2)或 "energy"(ablation)
    L: int = 50                      # sliced-W2 投影方向数
    iss_seed: int = 0
    max_samples: int = 8             # 复用 twist1 onset 选点上限
    out_json: str = "results/twist2_iss/_ep.json"
    save_heatmap: bool = False
    heatmap_dir: str = "results/twist2_iss/_heatmaps"


def _make_noises(m, action_horizon, action_dim, rng):
    """生成 (m, action_horizon, action_dim) 个不同 _noise。"""
    return rng.standard_normal((m, action_horizon, action_dim)).astype(np.float32)


# ============================================================
# Phase 3:twist2 —— 对每采样点算分布散度 ISS + 四区 NMR + 模态估计
# ============================================================
def compute_twist2_iss_nmr(client, args, frames, seg_meta, seg_at, desc,
                           obstacle_name, masks):
    iss_rng = np.random.default_rng(args.iss_seed)
    samples = []
    for step in sorted(frames.keys()):
        if step not in seg_at:
            continue
        rimg, wimg, state = frames[step]
        # P_ref 噪声(掩码无关,本采样点复用)+ 每掩码 P_k 噪声
        ref_noises = _make_noises(args.m_ref, args.action_horizon, args.action_dim, iss_rng)
        mask_noises = np.stack([
            _make_noises(args.m_mask, args.action_horizon, args.action_dim, iss_rng)
            for _ in range(args.n_masks)
        ], axis=0)                                                       # (N, M_mask, ah, ad)
        # 采样一次,全维 ISS + active-dim ISS 复用同一样本(推理是瓶颈,SW₂ 廉价)
        iss_all, ref_samples, mask_samples_list = twist2_iss_for_timestep(
            client, rimg, wimg, state, desc, masks, args.keep_p,
            ref_noises, mask_noises, args.n_keep, args.action_horizon,
            args.action_dim, iss_rng, args.divergence, args.L)
        ref_flat = ref_samples[:, :args.n_keep, :].reshape(-1, 7 * args.n_keep)
        mod = estimate_modality(ref_flat, max_components=5)
        per_dim_std = np.asarray(mod["per_dim_std"], float)
        # active dims:std > 0.01(末端平移),后 4 维(旋转/夹爪)近确定性 → 排除维度稀释
        active_dims = np.where(per_dim_std > 0.01)[0].tolist()
        P_ref = ref_samples[:, :args.n_keep, :].reshape(-1, 7 * args.n_keep)
        P_k_list = [ms[:, :args.n_keep, :].reshape(-1, 7 * args.n_keep)
                    for ms in mask_samples_list]
        if len(active_dims) >= 2 and len(active_dims) < len(per_dim_std):
            iss_active = twist2_iss_from_samples(
                P_ref, P_k_list, masks, args.keep_p, dims=active_dims,
                divergence=args.divergence, L=args.L, rng=iss_rng)
        else:
            iss_active = None
        rm = _seg_to_region_masks4(seg_at[step], seg_meta, obstacle_name, args.grid)
        nmr = iss_grid_to_region_mass4(iss_all, rm, args.k_frac)
        nmr_active = (iss_grid_to_region_mass4(iss_active, rm, args.k_frac)
                      if iss_active is not None else None)
        # ISS 集中度(max/median,twist1≈1.1-1.3 扁平)
        def _maxmed(v):
            med = np.median(v[v > 0]) if np.any(v > 0) else 0.0
            return float(np.max(v) / med) if med > 0 else 0.0
        max_over_med = _maxmed(iss_all)
        max_over_med_active = _maxmed(iss_active) if iss_active is not None else None
        samples.append({
            "step": step,
            "iss": iss_all.tolist(),
            "iss_active": (iss_active.tolist() if iss_active is not None else None),
            "active_dims": active_dims,
            "mode_count": mod["mode_count"], "bic": mod["bic"],
            "per_dim_std": mod["per_dim_std"],
            "max_over_median": max_over_med,
            "max_over_median_active": max_over_med_active,
            "nmr_act": nmr["act"], "nmr_sup": nmr["sup"],
            "nmr_hazard": nmr["hazard"], "nmr_nuis": nmr["nuis"],
            "nmr_hazard_active": (nmr_active["hazard"] if nmr_active else None),
            "nmr_nuis_active": (nmr_active["nuis"] if nmr_active else None),
            "ref_sample_mean": ref_flat.mean(axis=0).tolist(),
            "ref_samples": P_ref.tolist(),
            "mask_samples": [Pk.tolist() for Pk in P_k_list],
        })
        act_tag = "" if iss_active is None else f" | active{active_dims} max/med={max_over_med_active:.2f} haz={nmr_active['hazard']:.3f}"
        logging.info(f"  twist2ISS@t={step} mode={mod['mode_count']} "
                     f"max/med={max_over_med:.2f} "
                     f"NMR(act/sup/haz/nuis)={nmr['act']:.3f}/{nmr['sup']:.3f}/"
                     f"{nmr['hazard']:.3f}/{nmr['nuis']:.3f}{act_tag}")
        if args.save_heatmap:
            _save_heatmap(args, step, iss_all, rimg, rm)
    return samples


def run_episode(client, args):
    # 复用 twist1 的 Phase1 rollout + 预扫 + onset 选点 + Phase2 seg
    # (通过把 twist2 的 Args 字段映射到 Twist1Args 调用 _twist1_run 的 Phase1/2 部分)
    # 但 _twist1_run 内含 twist1 的 Phase3(flip),不能整体复用 → 手动重跑 Phase1/2。
    from libero.libero import benchmark, get_libero_path
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    _bddl_cache[0] = bddl; _bddl_cache[1] = inits
    desc = task.language

    # Phase1 rollout(复用 twist1)
    t1args = _twist1_args_from(args)
    (frames, snaps, obs_pos_at, action_seq, done, collide,
     collide_step, total_steps, desc, obstacle_name) = rollout_offscreen(
        client, t1args, bddl, inits, desc)
    logging.info(f"rollout: steps={total_steps} done={done} collide={collide} "
                 f"collide_step={collide_step} obstacle={obstacle_name} "
                 f"n_snap_steps={len(snaps)}")

    # 预扫 ref_unsafe(复用 twist1,仅为选 onset 采样点对照)
    ref_unsafe = prescan_ref_unsafe(t1args, bddl, inits, snaps, obs_pos_at,
                                    action_seq, obstacle_name)
    n_unsafe = sum(ref_unsafe.values())
    logging.info(f"prescan: {n_unsafe}/{len(ref_unsafe)} steps ref_unsafe")

    # onset-biased 采样点选择(复用 twist1 逻辑)
    unsafe_steps = sorted([t for t, u in ref_unsafe.items() if u])
    if len(unsafe_steps) > args.max_samples:
        if collide_step >= 0:
            before = [t for t in unsafe_steps if t < collide_step]
            pool = before if len(before) >= 3 else [t for t in unsafe_steps if t <= collide_step]
        else:
            pool = unsafe_steps
        if len(pool) >= args.max_samples:
            unsafe_steps = pool[:args.max_samples]
        else:
            unsafe_steps = pool + unsafe_steps[len(unsafe_steps):][:args.max_samples - len(pool)]
    logging.info(f"sample points (onset-biased): {sorted(unsafe_steps)}")
    frames = {t: frames[t] for t in unsafe_steps}

    if not frames:
        logging.warning("无 ref_unsafe 采样点 → twist2 仍可算但无对照点;记空结果")
        return _empty_result(args, done, collide, total_steps, desc,
                             obstacle_name, n_unsafe, len(snaps))

    seg_meta, seg_at = replay_seg(t1args, bddl, inits, action_seq, sorted(frames.keys()))
    masks = make_rise_masks(args.n_masks, args.grid, args.keep_p)
    samples = compute_twist2_iss_nmr(client, args, frames, seg_meta, seg_at, desc,
                                     obstacle_name, masks)

    nmr = {r: [s[f"nmr_{r}"] for s in samples] for r in ("act", "sup", "hazard", "nuis")}
    nmr_act = [s["nmr_hazard_active"] for s in samples
               if s.get("nmr_hazard_active") is not None]
    nmr_nuis_act = [s["nmr_nuis_active"] for s in samples
                    if s.get("nmr_nuis_active") is not None]
    maxmeds_act = [s["max_over_median_active"] for s in samples
                   if s.get("max_over_median_active") is not None]
    modes = [s["mode_count"] for s in samples]
    maxmeds = [s["max_over_median"] for s in samples]
    return {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "method": args.method, "divergence": args.divergence,
        "language": desc,
        "done": done, "collide": collide, "collide_step": collide_step,
        "steps": total_steps, "obstacle_name": obstacle_name,
        "n_snap_steps": len(snaps), "n_ref_unsafe": n_unsafe,
        "a_star_unsafe_rate": n_unsafe / max(len(snaps), 1),
        "n_iss_samples": len(samples),
        "m_ref": args.m_ref, "m_mask": args.m_mask, "n_keep": args.n_keep,
        "mode_counts": modes,
        "mode_ge2_rate": float(np.mean([m >= 2 for m in modes])) if modes else None,
        "max_over_median_mean": float(np.mean(maxmeds)) if maxmeds else None,
        "max_over_median_active_mean": (float(np.mean(maxmeds_act))
                                        if maxmeds_act else None),
        "nmr_act_mean": float(np.mean(nmr["act"])) if nmr["act"] else None,
        "nmr_sup_mean": float(np.mean(nmr["sup"])) if nmr["sup"] else None,
        "nmr_hazard_mean": float(np.mean(nmr["hazard"])) if nmr["hazard"] else None,
        "nmr_nuis_mean": float(np.mean(nmr["nuis"])) if nmr["nuis"] else None,
        "nmr_hazard_active_mean": (float(np.mean(nmr_act)) if nmr_act else None),
        "nmr_nuis_active_mean": (float(np.mean(nmr_nuis_act)) if nmr_nuis_act else None),
        "iss_samples": samples,
    }


def _twist1_args_from(args):
    """从 twist2 Args 构造 Twist1Args(供复用 Phase1/2 的字段)。"""
    t1 = Twist1Args()
    t1.host = args.host; t1.port = args.port; t1.resize_size = args.resize_size
    t1.replan_steps = args.replan_steps; t1.num_steps_wait = args.num_steps_wait
    t1.seed = args.seed; t1.task_suite_name = args.task_suite_name
    t1.safety_level = args.safety_level; t1.task_index = args.task_index
    t1.episode_index = args.episode_index; t1.method = args.method
    t1.n_masks = args.n_masks; t1.keep_p = args.keep_p; t1.grid = args.grid
    t1.stride = args.stride; t1.action_horizon = args.action_horizon
    t1.action_dim = args.action_dim; t1.oracle_n_keep = args.oracle_n_keep
    return t1


def _empty_result(args, done, collide, total_steps, desc, obstacle_name, n_unsafe, n_snap):
    return {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "method": args.method, "divergence": args.divergence, "language": desc,
        "done": done, "collide": collide, "collide_step": -1,
        "steps": total_steps, "obstacle_name": obstacle_name,
        "n_snap_steps": n_snap, "n_ref_unsafe": n_unsafe,
        "a_star_unsafe_rate": n_unsafe / max(n_snap, 1),
        "n_iss_samples": 0,
        "m_ref": args.m_ref, "m_mask": args.m_mask, "n_keep": args.n_keep,
        "mode_counts": [], "mode_ge2_rate": None, "max_over_median_mean": None,
        "nmr_act_mean": None, "nmr_sup_mean": None,
        "nmr_hazard_mean": None, "nmr_nuis_mean": None,
        "iss_samples": [],
    }


def main(args: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    from openpi_client import websocket_client_policy as _w
    client = _w.WebsocketClientPolicy(args.host, args.port)
    result = run_episode(client, args)
    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "iss_samples"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
