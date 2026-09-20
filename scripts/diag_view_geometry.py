"""§4.1.4「物体小远 → ISS 扁平」机制的视角几何直检(P4 的几何前置诊断)。

第 4 章把归因扁平的真因锁定为「SafeLIBERO 前视图任务物体小、远 → Ω_sup 在 7×7 网格
仅占 1 格 → ISS 一扁平 top-k 几乎必然落 Ω_nuis」。该断言此前只用 `iss_diagnose.py`
在**前视图**上测过,**从未与「物体大近」的视角做同一场景内对照** —— 跨 benchmark 重锚定
(AGNOSTOS 物体大近)被推给 future work(§7.2.4)。

但 LIBERO 观测本就含**腕部相机**(`robot0_eye_in_hand`),且它同样被送进 π0.5
(`observation/wrist_image`,见 run_iss_rollout.py)。腕部视角下同一物体**又大又近**,
故「前视图 vs 腕部视图」是一个**同 benchmark、同 episode、同时刻**的天然对照组,
不需要引入外部 benchmark 即可检验「小远」这一几何前提。

本脚本只测**视角几何**(各 Ω 区在 grid×grid 的占格数 + 像素占比),不算 ISS、
**不需要 policy server**:用 ground-truth 物体位置做 P 控制器趋近(测的是相机成像
几何,与策略行为无关),在「最近接近时刻」取两视角实例分割。
ISS 层面的配对对照见 `run_iss_wrist_rollout.py`。

用法:
  python scripts/diag_view_geometry.py --task-suite-name safelibero_spatial \
      --safety-level I --task-index 0 1 2 3 --out-json results/view_geom/spatial_I.json
"""
import dataclasses
import json
import logging
import pathlib
import sys
from typing import List

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import SegmentationRenderEnv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_iss_rollout import _seg_to_region_masks  # 复用完全相同的四区/三区归属逻辑

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
SEG_RES = 256


@dataclasses.dataclass
class Args:
    task_suite_name: str = "safelibero_spatial"
    safety_level: str = "I"
    task_index: List[int] = dataclasses.field(default_factory=lambda: [0, 1, 2, 3])
    episode_index: int = 0
    grid: int = 7
    num_steps_wait: int = 20
    max_steps: int = 160          # P 控制器趋近的步数上限(只需接近,不需完成任务)
    gain: float = 20.0            # P 控制器增益(归一化 action 空间)
    seed: int = 7
    out_json: str = "results/view_geom/summary.json"


def _target_pos(obs, seg_meta):
    """从 obj_of_interest 解析出一个在 obs 里有 _pos 的目标物体名 + 位置。

    obj_of_interest 可能是 BDDL region 名(goal/long,如 wooden_cabinet_1_top_region),
    与 §4.1.4 / _seg_to_region_masks 同样先精确再子串匹配。
    """
    for o in seg_meta["obj_of_interest"]:
        if f"{o}_pos" in obs:
            return o, np.asarray(obs[f"{o}_pos"], dtype=float)
    # 退化:子串匹配 obs 里的 *_pos 键
    for o in seg_meta["obj_of_interest"]:
        for k in obs:
            if not k.endswith("_pos"):
                continue
            base = k[:-4]
            if (o in base or base in o) and "eef" not in base and "gripper" not in base:
                return base, np.asarray(obs[k], dtype=float)
    return None, None


def _region_stats(seg, seg_meta, grid):
    """返回该视角下 act/sup/nuis 的占格数与像素占比。"""
    act_m, sup_m, nuis_m = _seg_to_region_masks(seg, seg_meta, grid)
    total_cells = grid * grid
    # 像素级占比(与占格数互补:占格数是 mode 投票后的结果,像素占比是原始面积)
    i2i = seg_meta["instance_to_id"]
    sup_id = set()
    for o in seg_meta["obj_of_interest"]:
        if o in i2i:
            sup_id.add(i2i[o]); continue
        for k, v in i2i.items():
            if o in k or k in o:
                sup_id.add(v); break
    act_id = set(v for k, v in i2i.items()
                 if "Panda" in k or "Gripper" in k or "Rethink" in k)
    flat = seg.reshape(-1)
    n_px = flat.shape[0]
    sup_px = float(np.isin(flat, list(sup_id)).sum()) / n_px if sup_id else 0.0
    act_px = float(np.isin(flat, list(act_id)).sum()) / n_px if act_id else 0.0
    return {
        "sup_cells": int(sup_m.sum()),
        "act_cells": int(act_m.sum()),
        "nuis_cells": int(nuis_m.sum()),
        "total_cells": total_cells,
        "sup_cell_frac": round(float(sup_m.sum()) / total_cells, 4),
        "nuis_cell_frac": round(float(nuis_m.sum()) / total_cells, 4),
        "sup_pixel_frac": round(sup_px, 4),
        "act_pixel_frac": round(act_px, 4),
    }


def probe_task(args, bench, task_id):
    task = bench.get_task(task_id)
    inits = bench.get_task_init_states(task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = SegmentationRenderEnv(bddl_file_name=str(bddl), camera_segmentations="instance",
                                camera_heights=SEG_RES, camera_widths=SEG_RES,
                                camera_depths=False)
    try:
        env.seed(args.seed)
        env.reset()
        seg_meta = {"obj_of_interest": list(env.obj_of_interest),
                    "instance_to_id": dict(env.instance_to_id)}
        obs = env.set_init_state(inits[args.episode_index])
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

        tname, tpos = _target_pos(obs, seg_meta)
        if tpos is None:
            logging.warning(f"task {task_id}: 无法解析目标物体位置,跳过")
            return None

        # P 控制器趋近目标物体,记录「最近接近时刻」的两视角分割
        best = None
        best_d = np.inf
        for t in range(args.max_steps):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
            # 目标物体可能被移动(被抓起),每步重读
            cur = obs.get(f"{tname}_pos")
            tp = np.asarray(cur, dtype=float) if cur is not None else tpos
            d = float(np.linalg.norm(tp - eef))
            if d < best_d:
                best_d = d
                best = (t, d,
                        obs["agentview_segmentation_instance"].copy(),
                        obs["robot0_eye_in_hand_segmentation_instance"].copy())
            act = np.zeros(7, dtype=float)
            act[:3] = np.clip(args.gain * (tp - eef), -1.0, 1.0)
            act[6] = -1.0
            obs, _, done, _ = env.step(act)
            if done:
                break

        t_best, d_best, seg_front, seg_wrist = best
        front = _region_stats(seg_front, seg_meta, args.grid)
        wrist = _region_stats(seg_wrist, seg_meta, args.grid)
        logging.info(
            f"task {task_id} ({task.language[:42]}...) target={tname} "
            f"closest t={t_best} d={d_best:.3f}m | "
            f"front sup_cells={front['sup_cells']} sup_px={front['sup_pixel_frac']:.3f} "
            f"| wrist sup_cells={wrist['sup_cells']} sup_px={wrist['sup_pixel_frac']:.3f}")
        return {
            "task_index": task_id,
            "language": task.language,
            "target_object": tname,
            "closest_step": t_best,
            "closest_dist_m": round(d_best, 4),
            "front": front,
            "wrist": wrist,
        }
    finally:
        env.close()


def main(args: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    out = {"task_suite": args.task_suite_name, "safety_level": args.safety_level,
           "grid": args.grid, "episode_index": args.episode_index, "tasks": []}
    for tid in args.task_index:
        try:
            r = probe_task(args, bench, tid)
        except Exception as e:  # 单任务失败不阻断全批
            logging.exception(f"task {tid} 失败: {e}")
            r = None
        if r is not None:
            out["tasks"].append(r)

    if out["tasks"]:
        for view in ("front", "wrist"):
            out[f"{view}_sup_cells_mean"] = round(
                float(np.mean([t[view]["sup_cells"] for t in out["tasks"]])), 3)
            out[f"{view}_sup_pixel_frac_mean"] = round(
                float(np.mean([t[view]["sup_pixel_frac"] for t in out["tasks"]])), 4)
            out[f"{view}_nuis_cell_frac_mean"] = round(
                float(np.mean([t[view]["nuis_cell_frac"] for t in out["tasks"]])), 4)
    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
