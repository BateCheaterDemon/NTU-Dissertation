"""P4:前视图 vs 腕部相机的**同轨迹配对** ISS(§4.3.6 判决实验)。

为什么必须单趟双视角(而不是分两次跑):`run_iss_rollout.rollout_offscreen` 的 Phase1 轨迹
推理**不传 `_noise`**(只有 Phase3 的 ISS 计算传固定噪声),故两次独立 run 的 π0.5
flow-matching 采样噪声不同 → 轨迹不同 → 采样点不同 → **配不成对**。本脚本在**同一条轨迹、
同一批采样点、同一批 RISE 掩码**上分别算「掩前视图」与「掩腕部图」的 ISS,使二者唯一差异
就是被掩的那一路图像,构成严格配对(并顺带省掉一次 rollout + 一次 seg 重放)。

四区归属分别用**各自相机**的实例分割(agentview / robot0_eye_in_hand),否则区域与被掩
像素错位。

判据(事先声明,见 run_p4_wrist_iss.sh 头注):
  wrist 下集中度 max/med 显著升高 且 NMR_sup > NMR_nuis → §4.1.4「物体小远」机制断言证实
  wrist 下仍扁平                                        → 扁平更偏 π0.5 模型特性,需修正 §4.1.4/§7.2.4

用法:
  python scripts/run_p4_dual_view_iss.py --task-suite-name safelibero_spatial \
      --safety-level I --task-index 0 --episode-index 0 \
      --out-json results/iss_wrist/spatial_I_task0_ep0_dual.json
"""
import dataclasses
import json
import logging
import pathlib
import sys

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import SegmentationRenderEnv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from iss_core import make_rise_masks, iss_for_timestep, iss_grid_to_region_mass
from run_iss_rollout import (Args as _BaseArgs, rollout_offscreen, _seg_to_region_masks,
                            LIBERO_DUMMY_ACTION, SEG_RESOLUTION)
from openpi_client import websocket_client_policy as _w


@dataclasses.dataclass
class Args(_BaseArgs):
    """继承第 4 章 ISS 的全部超参(N=100/p=0.3/grid=7/deterministic/stride),保证同口径。"""
    out_json: str = "results/iss_wrist/_dual.json"


def _target_name(obs, seg_meta):
    """从 obj_of_interest 解析一个在 obs 里有 _pos 键的目标物体名(同 diag_view_geometry)。"""
    for o in seg_meta["obj_of_interest"]:
        if f"{o}_pos" in obs:
            return o
    for o in seg_meta["obj_of_interest"]:
        for k in obs:
            if not k.endswith("_pos"):
                continue
            base = k[:-4]
            if (o in base or base in o) and "eef" not in base and "gripper" not in base:
                return base
    return None


def replay_seg_dual(args, bddl, inits, action_seq, sample_steps):
    """seg 重放:在采样点同时取 **agentview 与腕部** 两路实例分割 + EE↔目标物体距离。

    为什么要记距离:「物体大近」是一个**阶段性**条件——几何诊断实测同一 episode 里,
    腕部 Ω_sup 在**最近接近时刻**可达 25/49 格,但在均匀 stride 采样点上往往只有 ~2 格
    (机械臂还没靠近物体时,腕部相机里同样什么都没有)。若把「近」与「远」的点混在一起
    平均,「大近」条件在多数点上根本不成立,会把对照稀释成**假阴性**。故按 EE↔目标距离
    分层报告。距离是被检验机制的**原因**(几何),不是**结果**(ISS 集中度),按它分层
    不构成循环论证或挑数。
    """
    env = SegmentationRenderEnv(bddl_file_name=str(bddl),
                                camera_segmentations="instance",
                                camera_heights=SEG_RESOLUTION,
                                camera_widths=SEG_RESOLUTION,
                                camera_depths=False)
    try:
        env.seed(args.seed); env.reset()
        obs = env.set_init_state(inits[args.episode_index])
        seg_meta = {"obj_of_interest": list(env.obj_of_interest),
                    "instance_to_id": dict(env.instance_to_id)}
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
        tname = _target_name(obs, seg_meta)
        seg_front, seg_wrist, dists = {}, {}, {}
        want = set(sample_steps)
        t = 0
        for a in action_seq:
            if t in want:
                seg_front[t] = obs["agentview_segmentation_instance"].copy()
                seg_wrist[t] = obs["robot0_eye_in_hand_segmentation_instance"].copy()
                if tname is not None and f"{tname}_pos" in obs:
                    dists[t] = float(np.linalg.norm(
                        np.asarray(obs[f"{tname}_pos"], dtype=float)
                        - np.asarray(obs["robot0_eef_pos"], dtype=float)))
                else:
                    dists[t] = None
            obs, _, _, _ = env.step(a)
            t += 1
            if sample_steps and t >= max(sample_steps) + 1:
                break
        return seg_meta, seg_front, seg_wrist, dists, tname
    finally:
        env.close()


def _nmr4(iss, seg, seg_meta, grid, k_frac):
    """该视角下的三区 NMR(act/sup/nuis)。ISS 全零 → 全 0(与第 4 章约定一致)。"""
    act_m, sup_m, nuis_m = _seg_to_region_masks(seg, seg_meta, grid)
    if np.allclose(iss, 0):
        return {"nmr_act": 0.0, "nmr_sup": 0.0, "nmr_nuis": 0.0,
                "sup_cells": int(sup_m.sum()), "nuis_cells": int(nuis_m.sum())}
    return {
        "nmr_act": iss_grid_to_region_mass(iss, act_m, k_frac),
        "nmr_sup": iss_grid_to_region_mass(iss, sup_m, k_frac),
        "nmr_nuis": iss_grid_to_region_mass(iss, nuis_m, k_frac),
        "sup_cells": int(sup_m.sum()),
        "nuis_cells": int(nuis_m.sum()),
    }


def _con(iss):
    """集中度 max/median(§4.1.4 同一量,前视图基线 1.1–1.3)。"""
    iss = np.asarray(iss, dtype=float)
    if iss.max() <= 0:
        return None
    med = float(np.median(iss))
    return float(iss.max() / med) if med > 0 else None


def run(args: Args):
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    client = _w.WebsocketClientPolicy(args.host, args.port)

    # Phase1:单趟 rollout(两视角共用,保证同轨迹)
    sample_frames, action_seq, done, collide, total_steps, desc, obstacle_name = \
        rollout_offscreen(client, args, bddl, inits, task.language)
    steps = sorted(sample_frames.keys())
    logging.info(f"rollout: steps={total_steps} done={done} collide={collide} n_samples={len(steps)}")

    # Phase2:两路 seg + EE↔目标距离(供近/远分层)
    seg_meta, seg_front, seg_wrist, dists, tname = replay_seg_dual(
        args, bddl, inits, action_seq, steps)
    logging.info(f"target_object={tname}")

    # Phase3:同一批掩码 + 同一采样点,分别掩两路图
    masks = make_rise_masks(args.n_masks, args.grid, args.keep_p)
    noise = np.zeros((args.action_horizon, args.action_dim), dtype=np.float32)
    rows = []
    for st in steps:
        rimg, wimg, state = sample_frames[st]
        if st not in seg_front or st not in seg_wrist:
            logging.warning(f"seg 缺失 @t={st},跳过")
            continue
        rec = {"step": st, "dist_ee_target": dists.get(st)}
        for view, seg in (("front", seg_front[st]), ("wrist", seg_wrist[st])):
            rng = np.random.default_rng(args.iss_seed)   # 两视角用同一 rng 种子,消除采样差异
            iss, _ = iss_for_timestep(
                client, rimg, wimg, state, desc, masks, noise, args.keep_p,
                args.replan_steps, args.n_keep, args.action_horizon, args.action_dim,
                rng, args.deterministic, mask_view=view)
            rec[view] = {"iss": [round(float(x), 6) for x in iss],
                         "concentration": _con(iss),
                         **_nmr4(iss, seg, seg_meta, args.grid, args.k_frac)}
        rows.append(rec)
        f, w = rec["front"], rec["wrist"]
        logging.info(
            f"  t={st} front(max/med={f['concentration']}, sup={f['nmr_sup']:.3f}, "
            f"nuis={f['nmr_nuis']:.3f}, sup_cells={f['sup_cells']}) | "
            f"wrist(max/med={w['concentration']}, sup={w['nmr_sup']:.3f}, "
            f"nuis={w['nmr_nuis']:.3f}, sup_cells={w['sup_cells']})")

    # top-k 的 k(= round(k_frac * 49) = 5):**结构性下限**——若某视角在该点的 sup_cells < k,
    # 则 NMR_sup 必然 < 1 且极可能为 0,与「有没有因果信号」无关,纯粹是格子不够。故除全点
    # 平均外,必须单列 `wrist_active`(wrist sup_cells ≥ k)子集,否则「大近」条件在多数点
    # 不成立会把对照稀释成假阴性(smoke 实测:stride 采样点上 wrist sup_cells≈2,而几何诊断
    # 在最近接近时刻可达 25)。
    k_tok = max(1, int(round(args.k_frac * args.grid * args.grid)))

    def _m(view, key, subset=None):
        src = rows if subset is None else subset
        vals = [r[view][key] for r in src if r[view].get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    near = [r for r in rows
            if r.get("dist_ee_target") is not None and r["dist_ee_target"] < 0.15]
    wactive = [r for r in rows if r["wrist"].get("sup_cells", 0) >= k_tok]

    out = {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "language": desc, "done": done, "collide": collide, "steps": total_steps,
        "obstacle": obstacle_name, "target_object": tname, "n_points": len(rows),
        "paired_same_trajectory": True,
        "topk_tokens": k_tok,
        # 全点平均(与第 4 章口径直接可比)
        "front_concentration_mean": _m("front", "concentration"),
        "wrist_concentration_mean": _m("wrist", "concentration"),
        "front_nmr_sup_mean": _m("front", "nmr_sup"),
        "wrist_nmr_sup_mean": _m("wrist", "nmr_sup"),
        "front_nmr_nuis_mean": _m("front", "nmr_nuis"),
        "wrist_nmr_nuis_mean": _m("wrist", "nmr_nuis"),
        "front_sup_cells_mean": _m("front", "sup_cells"),
        "wrist_sup_cells_mean": _m("wrist", "sup_cells"),
        # 分层 1:EE 靠近目标物体(<0.15m)的点 —— 「大近」条件成立的阶段
        "n_near": len(near),
        "near_front_concentration": _m("front", "concentration", near),
        "near_wrist_concentration": _m("wrist", "concentration", near),
        "near_front_nmr_sup": _m("front", "nmr_sup", near),
        "near_wrist_nmr_sup": _m("wrist", "nmr_sup", near),
        "near_wrist_sup_cells": _m("wrist", "sup_cells", near),
        # 分层 2:wrist sup_cells ≥ k —— 腕部格子足够多、NMR_sup 才**有可能**为正的点
        "n_wrist_active": len(wactive),
        "wactive_front_concentration": _m("front", "concentration", wactive),
        "wactive_wrist_concentration": _m("wrist", "concentration", wactive),
        "wactive_front_nmr_sup": _m("front", "nmr_sup", wactive),
        "wactive_wrist_nmr_sup": _m("wrist", "nmr_sup", wactive),
        "wactive_wrist_nmr_nuis": _m("wrist", "nmr_nuis", wactive),
        "wactive_wrist_sup_cells": _m("wrist", "sup_cells", wactive),
        "points": rows,
    }
    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "points"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import tyro
    logging.basicConfig(level=logging.INFO, force=True)
    run(tyro.cli(Args))
