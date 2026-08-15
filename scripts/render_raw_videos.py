"""为 π0.5 raw baseline 录制代表性视频。

读 results/raw/video_picks.json,对每个 case 的 3 个选定 episode 各录一段 mp4。
逻辑与 eval_pi05_raw.py 完全一致(env/obs/infer/碰撞判定),但只跑指定单 episode,
录 agentview 视频,不改任何 summary。
用法:
  python render_raw_videos.py --picks results/raw/video_picks.json --out-root results/raw/videos
前置:π0.5 policy server 在 8000 运行;main/.venv (3.8) + 完整环境前缀。
"""
import collections
import dataclasses
import json
import logging
import math
import pathlib
from typing import List

import imageio
import numpy as np
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _w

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
    picks: str = "results/raw/video_picks.json"
    out_root: str = "results/raw/videos"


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


def render_one(client, args, suite_name, level, task_index, ep, out_path):
    suite_key = f"safelibero_{suite_name}"
    bench = benchmark.get_benchmark_dict()[suite_key](safety_level=level)
    task = bench.get_task(task_index)
    inits = bench.get_task_init_states(task_index)
    env, desc = _get_libero_env(task, level, args.seed)
    env.reset()
    obs = env.set_init_state(inits[ep])
    t = 0
    while t < args.num_steps_wait:
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION); t += 1
    initial_obs_pos = None
    obs_name = _identify_obstacle(obs, env)
    if obs_name: initial_obs_pos = obs[obs_name + "_pos"].copy()
    collide = False; done = False
    plan = collections.deque(); frames = []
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
        obs, _, done, _ = env.step(action.tolist())
        if not collide and initial_obs_pos is not None:
            if np.sum(np.abs(obs[obs_name + "_pos"] - initial_obs_pos)) > 0.001:
                collide = True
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
    total = sum(len(v) for v in picks.values())
    done_n = 0
    for case, cats in picks.items():
        suite, level = case.rsplit("_", 1)
        level_roman = level  # I / II
        for cat, info in cats.items():
            out = pathlib.Path(args.out_root) / case / f"{cat}_task{info['task_index']}_ep{info['ep']}.mp4"
            if out.exists():
                logging.info(f"[SKIP] {out}"); done_n += 1; continue
            logging.info(f"[{done_n+1}/{total}] {case}/{cat}: task_index={info['task_index']} ep={info['ep']}")
            d, c, n = render_one(client, args, suite, level_roman, info["task_index"], info["ep"], out)
            logging.info(f"  → {out.name} done={d} collide={c} frames={n}")
            done_n += 1
    logging.info(f"ALL DONE: {done_n} videos")


if __name__ == "__main__":
    main(tyro.cli(Args))
