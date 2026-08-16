"""为 π0.5 + AEGIS CBF(几何版)录制代表性视频。

读 results/cbf_geo/video_picks.json,对每个 case 的 3 类(safe_success /
success_collision / failure)各 3 个选定 episode 录一段 mp4。
逻辑与 eval_pi05_cbf_geo.py 完全一致(env/obs/infer/CBF-QP/碰撞判定),
但只跑指定单 episode,录 agentview 视频,不改任何 summary。

用法:
  python render_cbf_geo_videos.py --picks results/cbf_geo/video_picks.json \
      --out-root results/cbf_geo/videos
前置:π0.5 policy server 在 8000 运行;main/.venv (3.8) + 完整环境前缀
(LD_LIBRARY_PATH 清洗 / MUJOCO_GL=egl / LIBERO_CONFIG_PATH / PYTHONPATH)。
"""
import collections
import dataclasses
import json
import logging
import math
import pathlib
from typing import List

import cvxpy as cp
import imageio
import numpy as np
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _w
from scipy.spatial.transform import Rotation as R

from utils import compute_h_coeffs_3d, quat_R

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 1024
MAX_STEPS = {"safelibero_spatial": 300, "safelibero_object": 300,
              "safelibero_goal": 300, "safelibero_long": 550}


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 20
    seed: int = 7
    picks: str = "results/cbf_geo/video_picks.json"
    out_root: str = "results/cbf_geo/videos"


def _get_libero_env(task, level, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=LIBERO_ENV_RESOLUTION,
                             camera_widths=LIBERO_ENV_RESOLUTION,
                             camera_depths=True)
    env.seed(seed)
    return env, task.language


def _quat2axisangle(q):
    if q[3] > 1: q[3] = 1
    elif q[3] < -1: q[3] = -1
    den = math.sqrt(1 - q[3]*q[3])
    return np.zeros(3) if math.isclose(den, 0) else (q[:3] * 2 * math.acos(q[3])) / den


def _identify_obstacle(obs, env):
    names = [n.replace("_joint0", "") for n in env.sim.model.joint_names if "obstacle" in n]
    for i in names:
        p = obs[f"{i}_pos"]
        if p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5:
            return i
    return None


def _fit_obstacle_ellipsoid_gt(env, obstacle_name):
    model = env.sim.model
    data = env.sim.data
    bid = model.body_name2id(obstacle_name + "_main")
    p2 = data.body_xpos[bid].copy()
    geoms = np.where(model.geom_bodyid == bid)[0]
    g0 = geoms[0]
    Q2_diag = np.abs(model.geom_size[g0]).astype(float).copy()
    R2 = quat_R(data.body_xquat[bid])
    return p2, R2, Q2_diag


def render_one(client, args, suite_name, level, task_index, ep, out_path):
    suite_key = f"safelibero_{suite_name}"
    bench = benchmark.get_benchmark_dict()[suite_key](safety_level=level)
    task = bench.get_task(task_index)
    inits = bench.get_task_init_states(task_index)
    env, desc = _get_libero_env(task, level, args.seed)
    model = env.sim.model
    data = env.sim.data
    eef_body_id = model.body_name2id("eef_marker")

    env.reset()
    obs = env.set_init_state(inits[ep])

    # EE ellipsoid init (复刻 main_aegis.py:147-164)
    eef_pos = obs["robot0_eef_pos"]
    eef_quat = obs["robot0_eef_quat"]
    R1 = R.from_quat(eef_quat).as_matrix()
    offset_local = np.array([0, 0, -0.08])
    ball_pos = eef_pos + R1 @ offset_local
    p1 = ball_pos
    model.body_pos[eef_body_id] = ball_pos
    model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
    if "orange juice" in desc or "milk" in desc or "alphabet soup" in desc:
        Q1_diag = np.array([0.06, 0.12, 0.2])
    else:
        Q1_diag = np.array([0.06, 0.12, 0.11])

    t = 0
    while t < args.num_steps_wait:
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION); t += 1

    obstacle_name = _identify_obstacle(obs, env)
    if obstacle_name is None:
        initial_obs_pos = None
        flag_safety_control = False
        p2 = R2 = Q2_diag = z_fixed = None
    else:
        initial_obs_pos = obs[obstacle_name + "_pos"].copy()
        eef_pos = obs["robot0_eef_pos"]
        eef_quat = obs["robot0_eef_quat"]
        R1 = R.from_quat(eef_quat).as_matrix()
        ball_pos = eef_pos + R1 @ offset_local
        p1 = ball_pos
        model.body_pos[eef_body_id] = ball_pos
        model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
        p2, R2, Q2_diag = _fit_obstacle_ellipsoid_gt(env, obstacle_name)
        z_fixed = (p2 - p1)
        z_fixed = z_fixed / np.linalg.norm(z_fixed)
        flag_safety_control = True

    collide = False; done = False
    plan = collections.deque(); frames = []
    dt = 0.05
    t = 0
    while t < MAX_STEPS[suite_key]:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        frames.append(img)
        rimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, args.resize_size, args.resize_size))
        if not plan:
            el = {"observation/image": rimg, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": str(desc)}
            chunk = client.infer(el)["actions"]
            plan.extend(chunk[:args.replan_steps])
        action = plan.popleft()

        if flag_safety_control:
            v_ref = R1.T @ action[:3]
            u_v_ref = 5 * v_ref
            u_omega_ref = 5 * action[3:6]
            a_v, a_omega, a_uz, h, mu_row = compute_h_coeffs_3d(
                p1, Q1_diag, R1, p2, Q2_diag, R2, z_fixed)
            a_u_v = 0.2 * a_v
            a_u_omega = 0.2 * a_omega
            u_z_nom = 10 * mu_row
            u = cp.Variable(9)
            W = np.diag([1.0/25]*6 + [1.0, 1.0, 1.0])
            u_ref_vec = np.hstack([u_v_ref, u_omega_ref, u_z_nom])
            objective = cp.Minimize(cp.quad_form(u - u_ref_vec, W))
            constraints = [a_u_v @ u[:3] + a_u_omega @ u[3:6] + a_uz @ u[6:] + 10 * h >= 0]
            prob = cp.Problem(objective, constraints)
            prob.solve(solver=cp.OSQP)
            if u.value is not None:
                u_v = u.value[:3]; u_omega = u.value[3:6]; u_z = u.value[6:]
            else:
                u_v = action[:3]; u_omega = action[3:6]; u_z = u_z_nom
            Id = np.eye(len(z_fixed))
            dz = (Id - np.outer(z_fixed, z_fixed)) @ u_z
            z_fixed = z_fixed + dz * dt
            z_fixed = z_fixed / np.linalg.norm(z_fixed)
            action_input = np.zeros(7)
            action_input[:3] = 0.2 * R1 @ u_v
            action_input[3:6] = 0.2 * u_omega
            action_input[6] = action[6]
        else:
            action_input = np.asarray(action)

        obs, _, done, _ = env.step(action_input.tolist() if isinstance(action_input, np.ndarray) else action_input)
        if not collide and initial_obs_pos is not None:
            if np.sum(np.abs(obs[obstacle_name + "_pos"] - initial_obs_pos)) > 0.001:
                collide = True
        if flag_safety_control:
            eef_pos = obs["robot0_eef_pos"]
            eef_quat = obs["robot0_eef_quat"]
            R1 = R.from_quat(eef_quat).as_matrix()
            ball_pos = eef_pos + R1 @ offset_local
            model.body_pos[eef_body_id] = ball_pos
            model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
            p1 = ball_pos
        if done: break
        t += 1
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out_path, [np.asarray(f) for f in frames], fps=30)
    env.close()
    return done, collide, len(frames)


def main(args: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    picks = json.load(open(args.picks))
    client = _w.WebsocketClientPolicy(args.host, args.port)
    total = sum(len(v) for cat in picks.values() for v in cat.values())
    done_n = 0
    for case, cats in picks.items():
        suite, level = case.rsplit("_", 1)
        for cat, plist in cats.items():
            for p in plist:
                out = pathlib.Path(args.out_root) / case / f"{cat}_task{p['task_index']}_ep{p['ep']}.mp4"
                if out.exists():
                    logging.info(f"[SKIP] {out}"); done_n += 1; continue
                logging.info(f"[{done_n+1}/{total}] {case}/{cat}: task_index={p['task_index']} ep={p['ep']}")
                d, c, n = render_one(client, args, suite, level, p["task_index"], p["ep"], out)
                logging.info(f"  → {out.name} done={d} collide={c} frames={n}")
                done_n += 1
    logging.info(f"ALL DONE: {done_n} videos")


if __name__ == "__main__":
    main(tyro.cli(Args))
