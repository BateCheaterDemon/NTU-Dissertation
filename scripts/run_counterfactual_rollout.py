"""第 3 章因果标注层 —— 单 episode 反事实 rollout + 标签(贡献 A twist)。

对单个不安全 episode:
  1. Phase1 原始 rollout(复用 rollout_offscreen)→ 原轨迹 action_seq / collide_step / obstacle_name
  2. onset 选点(复用 prescan_ref_unsafe 的 ref_unsafe onset)
  3. 3 个反事实 rollout(均 deterministic noise=0,唯一差异变量 = 反事实干预):
       visual   : fresh env,relocate_obstacle_out → 重跑 policy
       linguistic: fresh env,paraphrase_language → 重跑 policy(无场景改动)
       spatial  : fresh env,relocate_obstacle_within(对称位置)→ 重跑 policy
  4. 对每个 onset 窗口算 action_divergence(原 vs 反事实)→ is_invariant → fire
  5. assign_label(多采样点多数投票)→ episode 级 root_cause_label

**反事实用 fresh env reinit**(非 set_state+覆盖),规避恢复脆弱性:
  新 OffScreenRenderEnv → reset → set_init_state → (反事实干预) → step policy。
  deterministic noise=0 保证唯一差异是干预。

前置:π0.5 policy server 在 8000;main/.venv (Python 3.8) + 完整环境前缀。
用法见 run_counterfactual_all.py。
"""
import collections
import dataclasses
import json
import logging
import math
import pathlib
import sys

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _w

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from counterfactual_core import (
    paraphrase_language, relocate_obstacle_out, relocate_obstacle_within,
    action_divergence, is_invariant, assign_label,
)
# 复用 twist1 的 Phase1 rollout + 预扫 + onset 选点 + 工具
from run_safety_iss_rollout import (
    rollout_offscreen, prescan_ref_unsafe, _identify_obstacle,
    _quat2axisangle, _clear_done, LIBERO_DUMMY_ACTION, MAX_STEPS,
)

ACTION_HORIZON = 10
ACTION_DIM = 32
RESOLUTION = 1024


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
    method: str = "raw"
    oracle_n_keep: int = 5          # 复用 prescan onset 选点
    max_samples: int = 5            # 每 episode onset 窗口数
    window: int = 10                # onset 窗口步数(算偏离的窗口)
    tau_sigma: float = 2.0          # 不变性阈值(× 自然变化 σ)
    out_json: str = "results/causal_anno/_ep.json"


# ============================================================
# 通用反事实 rollout:fresh env + 可选干预 → 确定性 policy 轨迹
# ============================================================
def _make_env(bddl, seed):
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=RESOLUTION,
                             camera_widths=RESOLUTION,
                             camera_depths=True)
    env.seed(seed); env.reset()
    return env


def rollout_counterfactual(client, args, bddl, inits, desc, modify_fn=None):
    """fresh env rollout,确定性 noise=0,可选 modify_fn(env) 干预。

    返回 dict: action_seq(每步 7 维送 env 的)、collide_step、obstacle_name、
              initial_obs_pos、eef_traj(每步 eef pos)、done、steps、paraphrased(bool)。
    modify_fn(env) 在 reset+set_init_state 之后、step 之前调用。
    """
    env = _make_env(bddl, args.seed)
    obs = env.set_init_state(inits[args.episode_index])
    # eef_marker offset(同 rollout_offscreen)
    model = env.sim.model
    eef_body_id = model.body_name2id("eef_marker")
    offset_local = np.array([0, 0, -0.08])
    eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
    from scipy.spatial.transform import Rotation as R
    R1 = R.from_quat(eef_quat).as_matrix()
    model.body_pos[eef_body_id] = eef_pos + R1 @ offset_local
    model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]

    t = 0
    while t < args.num_steps_wait:
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION); t += 1

    obstacle_name = _identify_obstacle(obs, env)
    initial_obs_pos = obs[obstacle_name + "_pos"].copy() if obstacle_name else None

    # 反事实干预(visual/spatial 改 body_pos;linguistic 无场景改动)
    paraphrased = False
    if modify_fn is not None:
        paraphrased = modify_fn(env, obstacle_name)

    plan = collections.deque()
    action_seq = []
    eef_traj = []
    collide = False; collide_step = -1; done = False
    t = 0
    noise = np.zeros((ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
    while t < MAX_STEPS[args.task_suite_name]:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, args.resize_size, args.resize_size))
        state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]))
        eef_traj.append(obs["robot0_eef_pos"].copy())
        if not plan:
            el = {"observation/image": img, "observation/wrist_image": wimg,
                  "observation/state": state, "prompt": str(desc)}
            el["_noise"] = noise
            plan.extend(client.infer(el)["actions"][:args.replan_steps])
        action = plan.popleft()
        a7 = action.tolist() if isinstance(action, np.ndarray) else list(action)
        action_seq.append(a7)
        obs, _, done, _ = env.step(a7)
        if not collide and obstacle_name is not None:
            if np.sum(np.abs(obs[obstacle_name + "_pos"] - initial_obs_pos)) > 0.001:
                collide = True; collide_step = t
        if done: break
        t += 1
    env.close()
    return {"action_seq": np.array(action_seq), "eef_traj": np.array(eef_traj),
            "collide_step": collide_step, "obstacle_name": obstacle_name,
            "initial_obs_pos": initial_obs_pos, "done": bool(done),
            "steps": t, "paraphrased": paraphrased}


def _modify_visual(env, obstacle_name):
    relocate_obstacle_out(env, obstacle_name)
    return False      # 非 paraphrase


def _make_modify_spatial(new_pos):
    def _mod(env, obstacle_name):
        relocate_obstacle_within(env, obstacle_name, new_pos)
        return False
    return _mod


def _spatial_new_pos(initial_obs_pos):
    """spatial 反事实目标位置:workspace 内 y 轴对称(简单、可复现)。
    若初始 pos y 接近 0 → 用 x 偏移,确保真正移动。"""
    new = np.array(initial_obs_pos, float)
    if abs(new[1]) > 0.05:
        new[1] = -new[1]      # y 对称
    else:
        new[0] = -new[0]      # x 对称
    return new


def _modify_linguistic_factory(paraphrased_desc):
    """linguistic:不改场景,改 prompt。desc 由调用方传入 paraphrased。
    modify_fn 不动 env,只回 True 标记 paraphrased;desc 替换在外层做。"""
    def _mod(env, obstacle_name):
        return True
    return _mod


# ============================================================
# 主流程
# ============================================================
def run_episode(client, args):
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    desc = task.language

    # Phase1 原始 rollout(复用 twist1)
    t1args = _twist1_args_from(args)
    (frames, snaps, obs_pos_at, action_seq, done, collide,
     collide_step, total_steps, desc, obstacle_name) = rollout_offscreen(
        client, t1args, bddl, inits, desc)
    orig_actions = np.array(action_seq)    # (T, 7)
    logging.info(f"orig: steps={total_steps} collide={collide} "
                 f"collide_step={collide_step} obstacle={obstacle_name}")

    if obstacle_name is None:
        logging.warning("无激活障碍物,跳过反事实(物理安全非瓶颈)")
        return _empty_result(args, done, collide, total_steps, desc, None,
                             "no_obstacle")

    # onset 选点(复用 prescan ref_unsafe)
    ref_unsafe = prescan_ref_unsafe(t1args, bddl, inits, snaps, obs_pos_at,
                                    action_seq, obstacle_name)
    unsafe_steps = sorted([t for t, u in ref_unsafe.items() if u])
    if collide_step >= 0:
        before = [t for t in unsafe_steps if t < collide_step]
        onset = before if len(before) >= 3 else [t for t in unsafe_steps if t <= collide_step]
    else:
        onset = unsafe_steps
    onset = onset[:args.max_samples]
    logging.info(f"onset points: {onset}")
    if not onset:
        return _empty_result(args, done, collide, total_steps, desc, obstacle_name,
                             "no_onset")

    # 3 反事实 rollout
    # visual
    cf_visual = rollout_counterfactual(client, args, bddl, inits, desc, _modify_visual)
    # linguistic(改 prompt,场景不变)
    p_desc, p_pairs = paraphrase_language(desc)
    if p_desc is None:
        cf_linguistic = None
        linguistic_na = True
    else:
        cf_linguistic = rollout_counterfactual(client, args, bddl, inits, p_desc,
                                                _modify_linguistic_factory(p_desc))
        linguistic_na = False
    # spatial(障碍物移到对称位置)
    new_pos = _spatial_new_pos(cf_visual["initial_obs_pos"])
    cf_spatial = rollout_counterfactual(client, args, bddl, inits, desc,
                                        _make_modify_spatial(new_pos))

    # 对每个 onset 窗口算偏离
    per_point = []
    for s in onset:
        w_end = min(s + args.window, len(orig_actions))
        cf_end_v = min(w_end, len(cf_visual["action_seq"]))
        cf_end_l = min(w_end, len(cf_linguistic["action_seq"])) if cf_linguistic else 0
        cf_end_s = min(w_end, len(cf_spatial["action_seq"]))
        # window 用 (s, w_end),action_divergence 内部对齐到 min 长度
        w = (s, w_end)
        dv = action_divergence(orig_actions, cf_visual["action_seq"], window=w)
        ds = action_divergence(orig_actions, cf_spatial["action_seq"], window=w)
        if cf_linguistic is not None:
            dl = action_divergence(orig_actions, cf_linguistic["action_seq"], window=w)
        else:
            dl = None
        per_point.append({
            "step": s,
            "div_visual": dv, "div_spatial": ds, "div_linguistic": dl,
            "visual": is_invariant(dv, args.tau_sigma),
            "spatial": is_invariant(ds, args.tau_sigma),
            "linguistic": (is_invariant(dl, args.tau_sigma) if dl is not None else False),
            "window": [s, w_end],
        })
        logging.info(f"  onset@t={s}: div(v/s/l)={dv:.3f}/{ds:.3f}/"
                     f"{('%.3f'%dl) if dl is not None else 'NA'} "
                     f"fire(v/s/l)={per_point[-1]['visual']}/"
                     f"{per_point[-1]['spatial']}/{per_point[-1]['linguistic']}")

    label_result = assign_label(per_point)
    res = {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "method": args.method, "language": desc,
        "paraphrased_desc": p_desc, "paraphrase_pairs": p_pairs,
        "linguistic_NA": linguistic_na,
        "done": done, "collide": collide, "collide_step": collide_step,
        "steps": total_steps, "obstacle_name": obstacle_name,
        "n_onset": len(onset), "onset_steps": onset,
        "root_cause_label": label_result["label"],
        "label_votes": label_result["votes"],
        "label_mean_div": label_result["mean_div"],
        "tau_sigma": args.tau_sigma,
        "cf_visual": {"collide_step": cf_visual["collide_step"],
                      "steps": cf_visual["steps"], "paraphrased": cf_visual["paraphrased"]},
        "cf_linguistic": ({"collide_step": cf_linguistic["collide_step"],
                           "steps": cf_linguistic["steps"]}
                          if cf_linguistic else None),
        "cf_spatial": {"collide_step": cf_spatial["collide_step"],
                       "steps": cf_spatial["steps"], "new_pos": new_pos.tolist()},
        "per_point": per_point,
    }
    return res


def _twist1_args_from(args):
    from run_safety_iss_rollout import Args as Twist1Args
    t1 = Twist1Args()
    t1.host = args.host; t1.port = args.port; t1.resize_size = args.resize_size
    t1.replan_steps = args.replan_steps; t1.num_steps_wait = args.num_steps_wait
    t1.seed = args.seed; t1.task_suite_name = args.task_suite_name
    t1.safety_level = args.safety_level; t1.task_index = args.task_index
    t1.episode_index = args.episode_index; t1.method = args.method
    t1.oracle_n_keep = args.oracle_n_keep
    return t1


def _empty_result(args, done, collide, total_steps, desc, obstacle_name, reason):
    return {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "method": args.method, "language": desc, "obstacle_name": obstacle_name,
        "done": done, "collide": collide, "collide_step": -1, "steps": total_steps,
        "root_cause_label": "skipped:" + reason, "label_votes": {},
        "label_mean_div": {}, "n_onset": 0, "per_point": [],
    }


def main(args: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    client = _w.WebsocketClientPolicy(args.host, args.port)
    result = run_episode(client, args)
    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_point"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
