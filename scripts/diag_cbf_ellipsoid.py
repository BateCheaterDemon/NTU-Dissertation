"""诊断脚本:审计 CBF 椭球感知口径差距。

我们复现 CBF 后 CAR 0.383 vs 论文 0.779,QP 数学已确认一致 → 差距必在感知层。
此脚本逐 suite/task/level 打印:
  1. 激活障碍物名 + 初始位置
  2. use_mvee=False 方案:g0 的 geom_size(我们用的) vs 全部 geom 的 size
  3. body 下有多少 geom(g0 是否是完整障碍物?还是只占一小块)
  4. body 朝向 R2 是否恒等(SafeLIBERO 障碍物轴对齐?)
  5. 对比 AEGIS 视觉版用点云 MVEE 拟出的椭球会有多大差异(无法跑 VLM,但可打印 g0 AABB vs 全 geom 包络)

用 main/.venv 跑,同 run_all_cbf_geo.sh 的环境前缀。
"""
import dataclasses
import logging
import pathlib
from typing import List

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from scipy.spatial.transform import Rotation as R

from utils import quat_R

LIBERO_ENV_RESOLUTION = 1024
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _get_libero_env(task, level, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution, camera_widths=resolution, camera_depths=True,
    )
    env.seed(seed)
    return env, task_description


def _identify_obstacle(obs, env):
    obstacle_names = [n.replace("_joint0", "") for n in env.sim.model.joint_names if "obstacle" in n]
    for i in obstacle_names:
        p = obs[f"{i}_pos"]
        if p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5:
            return i
    return None


def diagnose(suite_name, level, seed=7):
    bench = benchmark.get_benchmark_dict()
    task_suite = bench[suite_name](safety_level=level)
    print(f"\n{'='*70}\n  SUITE={suite_name} LEVEL={level}\n{'='*70}")
    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        init_states = task_suite.get_task_init_states(task_id)
        env, desc = _get_libero_env(task, level, LIBERO_ENV_RESOLUTION, seed)
        model = env.sim.model
        data = env.sim.data

        env.reset()
        obs = env.set_init_state(init_states[0])
        t = 0
        while t < 20:
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            t += 1

        obs_name = _identify_obstacle(obs, env)
        if obs_name is None:
            print(f"  task{task_id} [{desc[:50]}]: NO active obstacle")
            env.close()
            continue

        bid = model.body_name2id(obs_name + "_main")
        p2 = data.body_xpos[bid].copy()
        R2 = quat_R(data.body_xquat[bid])
        geoms = np.where(model.geom_bodyid == bid)[0]
        sizes = []
        for g in geoms:
            sz = np.abs(model.geom_size[g]).astype(float)
            gname = model.geom_id2name(g) if hasattr(model, "geom_id2name") else f"geom{g}"
            sizes.append((g, sz, gname))

        # g0 (我们用的)
        g0 = geoms[0]
        q2_g0 = np.abs(model.geom_size[g0]).astype(float)
        # 全 geom 包络(各轴 max) — 接近 MVEE 的 AABB 近似
        all_sz = np.array([s for _, s, _ in sizes])
        envelope = all_sz.max(axis=0)

        print(f"  task{task_id} [{desc[:50]}]")
        print(f"    obstacle='{obs_name}' pos={p2} n_geoms={len(geoms)}")
        print(f"    R2 (body quat→rot)=\n{np.array2string(R2, precision=3, suppress_small=True)}")
        print(f"    g0 size (我们用)={q2_g0}   name={sizes[0][2]}")
        for g, sz, gname in sizes:
            print(f"      geom{g} [{gname}] size={sz}")
        print(f"    全 geom 包络(各轴max)={envelope}   比例 g0/envelope={q2_g0/envelope}")
        # eef
        eef_pos = obs["robot0_eef_pos"]
        print(f"    eef_pos={eef_pos}  dist_to_obs={np.linalg.norm(p2-eef_pos):.4f}")
        env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    for suite_name in ["safelibero_spatial", "safelibero_object", "safelibero_goal", "safelibero_long"]:
        for level in ["I", "II"]:
            diagnose(suite_name, level)
