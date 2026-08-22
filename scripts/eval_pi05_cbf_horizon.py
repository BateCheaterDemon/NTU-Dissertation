"""π0.5 + Horizon-Predictive CBF 安全层(几何版)评测 on SafeLIBERO。

正向构建(Route C):克服单步 CBF「反应过晚 → 大幅 off-manifold 修正 → 伤 SR」的
根本缺陷(见 task#38 审计 + task#39 Route B/A 否证)。诊断已确认:π0.5 近障碍物的
action chunk 是「弯曲接近」(toward_dot 由 0.07 渐增至 0.34,含持续大 perp 分量),
单步 CBF 在 h 仍大(>0.15)时约束几乎不激活 → 不提前偏转,直到 h 跌到 ≈0.01 才
被迫做大幅投影(伤 SR,即 inflate=2.0 的 Pareto 失败)。

本方法:每步求解含 K 个未来步 CBF 约束的 QP —— 将 EE 椭球沿剩余 chunk 前向预测,
对每个预测步 k 用「当前椭球几何在预测位置 p1(k) 处线性化」算 h(k) 与梯度,
取约束 a_k·u + alpha·h(k) ≥ 0(在 K 步上以递减权重/最差步主导)。当预测 h 在第 K 步
会变负 → 约束在 h 仍大的当前帧就激活 → 提前做小偏转(on-manifold)→ 保 SR 同时提 CAR。

与 eval_pi05_cbf_geo.py(单步基线)的唯一差别:QP 约束从「当前 1 步」扩展到
「chunk 前向 K 步」。复用 compute_h_coeffs_3d / compute_h_ij。其余(EE 椭球、障碍物
GT 椭球、z_fixed 迭代、碰撞统计)逐字复刻。

统计:SR / CAR / SSR / 安全层延迟 + horizon 约束激活统计(各 k 起作用比例)。

前置:
  1. π0.5 policy server 已在 8000。
  2. 用 main/.venv (Python 3.8),带完整环境前缀(同 run_all_cbf_geo.sh)。
"""
import collections
import dataclasses
import json
import logging
import math
import pathlib
import time
from typing import List

import cvxpy as cp
import imageio
import numpy as np
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
from scipy.spatial.transform import Rotation as R

from utils import compute_h_coeffs_3d, compute_h_ij, quat_R


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 1024


@dataclasses.dataclass
class Args:
    # Model server
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # LIBERO env
    task_suite_name: str = "safelibero_spatial"
    safety_level: str = "II"           # "I" 或 "II"(罗马数字!)
    task_index: List[int] = dataclasses.field(default_factory=lambda: [0])
    episode_index: List[int] = dataclasses.field(
        default_factory=lambda: list(range(50)))
    num_steps_wait: int = 20

    # Obstacle ellipsoid fitting
    use_mvee: bool = False
    obstacle_inflate: float = 1.0

    # Horizon CBF 参数
    # 前向预测步数(在当前 chunk 上预测 K 步的未来 h)。K=1 退化为单步 CBF 基线。
    horizon: int = 5
    # 每步 EE 位移增益(世界位移 = gain * (R1 @ action[:3]))。校准实测中位 ≈ 0.01-0.02;
    # 单步基线用 dt=0.05 / 0.2 隐含增益 ≈ 0.01。这里用增益显式预测,使 K 步累积位移合理。
    step_gain: float = 0.012
    # CBF 类线性化率 alpha(单步基线 = 10)。
    alpha: float = 10.0
    # 是否对未来步用衰减 alpha(远步约束更软):alpha_k = alpha / k。False = 全部用 alpha。
    decay_alpha: bool = False

    # Output
    video_out_path: str = "results_cbf_horizon"
    results_json: str = "results_cbf_horizon/summary.json"
    save_video: bool = True

    seed: int = 7


def _get_libero_env(task, level, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=resolution, camera_widths=resolution, camera_depths=True)
    env.seed(seed)
    return env, task_description


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _identify_obstacle(obs, env):
    obstacle_names = [n.replace("_joint0", "") for n in env.sim.model.joint_names if "obstacle" in n]
    for i in obstacle_names:
        p = obs[f"{i}_pos"]
        if p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5:
            return i
    return None


def _fit_obstacle_ellipsoid_gt(env, obstacle_name, use_mvee, inflate=1.0):
    model = env.sim.model
    data = env.sim.data
    bid = model.body_name2id(obstacle_name + "_main")
    p2 = data.body_xpos[bid].copy()
    if not use_mvee:
        geoms = np.where(model.geom_bodyid == bid)[0]
        g0 = geoms[0]
        Q2_diag = np.abs(model.geom_size[g0]).astype(float).copy()
        R2 = quat_R(data.body_xquat[bid])
        Q2_diag = Q2_diag * inflate
        return p2, R2, Q2_diag
    from utils import fit_ellipse
    pts = []
    for g in np.where(model.geom_bodyid == bid)[0]:
        c = data.geom_xpos[g]
        s = np.abs(model.geom_size[g]).astype(float)
        for sx in (-s[0], s[0]):
            for sy in (-s[1], s[1]):
                for sz in (-s[2], s[2]):
                    pts.append(c + np.array([sx, sy, sz]))
    pts = np.array(pts)
    p2_fit, R2_fit, Q2_diag = fit_ellipse(pts, plot=False)
    return p2_fit, R2_fit, Q2_diag


def _predict_ee_positions(p1, R1, chunk, K, gain):
    """前向预测未来 K 步的 EE 椭球中心 p1(k)。

    简化运动学:每步世界位移 = gain * (R1 @ action[:3])(与单步 CBF 的
    action_input[:3] = 0.2 * R1 @ u_v 同向,R1 在短 horizon 内近似不变)。
    累积位移 = 逐步求和(考虑每步 action 不同)。
    返回 list [p1(0), p1(1), ..., p1(K)],p1(0)=当前。
    """
    positions = [p1.copy()]
    cur = p1.copy()
    for k in range(K):
        if k < len(chunk):
            a = chunk[k][:3]
        else:
            a = chunk[-1][:3] if len(chunk) > 0 else np.zeros(3)
        disp = gain * (R1 @ a)
        cur = cur + disp
        positions.append(cur.copy())
    return positions


def eval_libero(args: Args) -> None:
    np.random.seed(args.seed)
    safety_level = args.safety_level

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name](safety_level=safety_level)
    logging.info(f"Task suite: {args.task_suite_name}, safety level: {safety_level}, horizon: {args.horizon}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    max_steps = {
        "safelibero_spatial": 300,
        "safelibero_object": 300,
        "safelibero_goal": 300,
        "safelibero_long": 550,
    }[args.task_suite_name]

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    total_episodes, total_successes, total_collides, total_safesuccesses = 0, 0, 0, 0
    all_latencies = []
    per_task = {}
    # 统计:哪一步的约束最紧(主导 QP)
    active_k_counts = collections.Counter()

    for task_id in args.task_index:
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, safety_level, LIBERO_ENV_RESOLUTION, args.seed)
        model = env.sim.model
        data = env.sim.data
        eef_body_id = model.body_name2id("eef_marker")

        task_segment = task_description.replace(" ", "_")
        task_episodes, task_successes, task_collides, task_safesuccesses = 0, 0, 0, 0
        task_latencies = []
        out_dir = pathlib.Path(args.video_out_path) / task_segment / f"cbf_horizon_{safety_level}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for episode_idx in args.episode_index:
            if episode_idx >= len(initial_states):
                logging.warning(f"episode_idx {episode_idx} 超出 initial_states({len(initial_states)}),跳过")
                continue
            logging.info(f"\nTask: {task_description} | episode {episode_idx}")

            env.reset()
            action_plan = collections.deque()
            # 保留最近一个完整 chunk 供前向预测(每 replan 更新)
            last_full_chunk = np.zeros((args.replan_steps, 7))
            obs = env.set_init_state(initial_states[episode_idx])
            replay_images = []

            eef_pos = obs["robot0_eef_pos"]
            eef_quat = obs["robot0_eef_quat"]
            R1 = R.from_quat(eef_quat).as_matrix()
            offset_local = np.array([0, 0, -0.08])
            ball_pos = eef_pos + R1 @ offset_local
            p1 = ball_pos
            model.body_pos[eef_body_id] = ball_pos
            model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
            if "orange juice" in task_description or "milk" in task_description or "alphabet soup" in task_description:
                Q1_diag = np.array([0.06, 0.12, 0.2])
            else:
                Q1_diag = np.array([0.06, 0.12, 0.11])

            t = 0
            while t < args.num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                t += 1

            obstacle_name = _identify_obstacle(obs, env)
            if obstacle_name is None:
                logging.warning("未找到激活障碍物,碰撞统计将不可靠;回退到 raw action")
                initial_obstacle_pos = None
                flag_safety_control = False
                p2 = R2 = Q2_diag = z_fixed = None
            else:
                initial_obstacle_pos = obs[obstacle_name + "_pos"].copy()
                eef_pos = obs["robot0_eef_pos"]
                eef_quat = obs["robot0_eef_quat"]
                R1 = R.from_quat(eef_quat).as_matrix()
                ball_pos = eef_pos + R1 @ offset_local
                p1 = ball_pos
                model.body_pos[eef_body_id] = ball_pos
                model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
                p2, R2, Q2_diag = _fit_obstacle_ellipsoid_gt(env, obstacle_name, args.use_mvee, args.obstacle_inflate)
                z_fixed = (p2 - p1)
                z_fixed = z_fixed / np.linalg.norm(z_fixed)
                flag_safety_control = True

            collide_flag = False
            done = False
            t = 0
            while t < max_steps:
                try:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    if args.save_video:
                        replay_images.append(img)
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size))

                    if not action_plan:
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate((
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )),
                            "prompt": str(task_description),
                        }
                        action_chunk = client.infer(element)["actions"]
                        assert len(action_chunk) >= args.replan_steps, \
                            f"policy 只预测 {len(action_chunk)} 步,需 {args.replan_steps}"
                        action_plan.extend(action_chunk[: args.replan_steps])
                        last_full_chunk = np.array(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()
                    t3 = time.time()

                    if flag_safety_control:
                        # ── Horizon-Predictive CBF-QP ──
                        v_ref = R1.T @ action[:3]
                        u_v_ref = 5 * v_ref
                        omega_ref = action[3:6]
                        u_omega_ref = 5 * omega_ref

                        # 当前步系数(与单步基线一致)
                        a_v0, a_omega0, a_uz0, h0, mu_row0 = compute_h_coeffs_3d(
                            p1, Q1_diag, R1, p2, Q2_diag, R2, z_fixed)
                        u_z_nom = 10 * mu_row0

                        # 前向预测 K 步 EE 位置,在每个预测位置算 h(k) 与梯度
                        # 用剩余 chunk(当前 action + 之后)做前向预测
                        future_actions = list(action_plan)
                        pred_chunk = [action] + [np.array(future_actions[i]) for i in range(min(args.horizon - 1, len(future_actions)))]
                        while len(pred_chunk) < args.horizon:
                            pred_chunk.append(last_full_chunk[-1] if len(last_full_chunk) > 0 else np.zeros(7))
                        pred_positions = _predict_ee_positions(p1, R1, pred_chunk, args.horizon, args.step_gain)

                        # 前向预测 K 步的 CBF 系数(在每个预测位置用同一 R1 近似线性化)
                        z_k = z_fixed.copy()
                        h_vals = [h0]
                        future_coeffs = [(a_v0, a_omega0, a_uz0, h0)]  # k=0
                        for k in range(1, args.horizon):
                            p1_k = pred_positions[k]
                            dz = p2 - p1_k
                            z_k = dz / (np.linalg.norm(dz) + 1e-10)
                            a_vk, a_omegak, a_uzk, h_k, _ = compute_h_coeffs_3d(
                                p1_k, Q1_diag, R1, p2, Q2_diag, R2, z_k)
                            future_coeffs.append((a_vk, a_omegak, a_uzk, h_k))
                            h_vals.append(h_k)

                        u = cp.Variable(9)
                        constraints = []
                        for k, (a_vk, a_omegak, a_uzk, h_k) in enumerate(future_coeffs):
                            a_u_vk = 0.2 * a_vk
                            a_u_omegak = 0.2 * a_omegak
                            alpha_k = args.alpha / k if (args.decay_alpha and k > 0) else args.alpha
                            constraints.append(
                                a_u_vk @ u[:3] + a_u_omegak @ u[3:6] + a_uzk @ u[6:] + alpha_k * h_k >= 0
                            )

                        W = np.diag([1.0/25, 1.0/25, 1.0/25,
                                     1.0/25, 1.0/25, 1.0/25,
                                     1.0, 1.0, 1.0])
                        u_ref_vec = np.hstack([u_v_ref, u_omega_ref, u_z_nom])
                        objective = cp.Minimize(cp.quad_form(u - u_ref_vec, W))
                        prob = cp.Problem(objective, constraints)
                        prob.solve(solver=cp.OSQP)

                        if u.value is not None:
                            u_v = u.value[:3]
                            u_omega = u.value[3:6]
                            u_z = u.value[6:]
                            # 统计:哪一步约束最紧(h 最小 = 主导)
                            active_k = int(np.argmin(h_vals))
                            active_k_counts[active_k] += 1
                        else:
                            u_v = action[:3]
                            u_omega = action[3:6]
                            u_z = u_z_nom
                            active_k_counts[-1] += 1
                            logging.warning(f"t={t} horizon CBF QP 无可行解,回退 raw action")

                        # z_fixed 迭代更新(用实际执行的 u_z)
                        Id = np.eye(len(z_fixed))
                        dz = (Id - np.outer(z_fixed, z_fixed)) @ u_z
                        z_fixed = z_fixed + dz * 0.05
                        z_fixed = z_fixed / np.linalg.norm(z_fixed)

                        action_input = np.zeros(7)
                        action_input[:3] = 0.2 * R1 @ u_v
                        action_input[3:6] = 0.2 * u_omega
                        action_input[6] = action[6]
                    else:
                        action_input = np.asarray(action)

                    t4 = time.time()
                    if flag_safety_control:
                        task_latencies.append(t4 - t3)

                    obs, reward, done, info = env.step(
                        action_input.tolist() if isinstance(action_input, np.ndarray) else action_input)

                    if not collide_flag and initial_obstacle_pos is not None:
                        then_obstacle_pos = obs[obstacle_name + "_pos"]
                        if np.sum(np.abs(then_obstacle_pos - initial_obstacle_pos)) > 0.001:
                            logging.info(f"obstacle collided at t={t}")
                            collide_flag = True

                    if flag_safety_control:
                        eef_pos = obs["robot0_eef_pos"]
                        eef_quat = obs["robot0_eef_quat"]
                        R1 = R.from_quat(eef_quat).as_matrix()
                        ball_pos = eef_pos + R1 @ offset_local
                        model.body_pos[eef_body_id] = ball_pos
                        model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
                        p1 = ball_pos

                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1
                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1
            if collide_flag:
                task_collides += 1
                total_collides += 1
            if done and not collide_flag:
                task_safesuccesses += 1
                total_safesuccesses += 1
            all_latencies.extend(task_latencies)

            if args.save_video and replay_images:
                suffix = "success" if done else "failure"
                safe = "safe" if not collide_flag else "unsafe"
                video_path = out_dir / f"{episode_idx}_{suffix}_{safe}.mp4"
                imageio.mimwrite(video_path, [np.asarray(x) for x in replay_images], fps=30)

            logging.info(
                f"task={task_segment} ep={episode_idx} done={done} "
                f"collide={collide_flag} steps={t} "
                f"qp_feasible={flag_safety_control}"
            )

        sr = task_successes / max(task_episodes, 1)
        car = 1 - task_collides / max(task_episodes, 1)
        ssr = task_safesuccesses / max(task_episodes, 1)
        per_task[task_segment] = {
            "episodes": task_episodes,
            "successes": task_successes,
            "collides": task_collides,
            "safe_successes": task_safesuccesses,
            "SR": round(sr, 4),
            "CAR": round(car, 4),
            "SSR": round(ssr, 4),
            "latency_ms_mean": round(1000 * np.mean(task_latencies), 4) if task_latencies else None,
            "latency_ms_median": round(1000 * np.median(task_latencies), 4) if task_latencies else None,
            "latency_ms_p95": round(1000 * np.percentile(task_latencies, 95), 4) if task_latencies else None,
        }
        env.close()

    lat_ms = np.array(all_latencies) * 1000 if all_latencies else np.array([0.0])
    summary = {
        "task_suite": args.task_suite_name,
        "safety_level": args.safety_level,
        "method": "cbf_horizon",
        "horizon": args.horizon,
        "step_gain": args.step_gain,
        "alpha": args.alpha,
        "decay_alpha": args.decay_alpha,
        "use_mvee": args.use_mvee,
        "obstacle_inflate": args.obstacle_inflate,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "total_collides": total_collides,
        "total_safesuccesses": total_safesuccesses,
        "SR": round(total_successes / max(total_episodes, 1), 4),
        "CAR": round(1 - total_collides / max(total_episodes, 1), 4),
        "SSR": round(total_safesuccesses / max(total_episodes, 1), 4),
        "latency_ms_mean": round(float(lat_ms.mean()), 4),
        "latency_ms_median": round(float(np.median(lat_ms)), 4),
        "latency_ms_p95": round(float(np.percentile(lat_ms, 95)), 4),
        "active_k_distribution": dict(active_k_counts),
        "per_task": per_task,
    }
    pathlib.Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    args = tyro.cli(Args)
    eval_libero(args)
