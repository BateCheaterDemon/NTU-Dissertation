"""ISS/NMR 单 episode rollout + 计算(双 env 架构)。

对单个 episode:
  1. **Rollout env** = OffScreenRenderEnv @1024(与 task#4 评测一致,π0.5 输入忠实,50ms/step):
     跑 π0.5 rollout(raw 或 CBF-geo),按 temporal stride s 选 ISS 采样点,在该点录 RGB(给 ISS)。
     记录每 step 实际送入 env 的 action 序列(供 seg 重放)。
  2. **Seg env** = SegmentationRenderEnv @256(仅用于 Ω 三分区,7×7 网格;196ms/step):
     同 seed + 同 init + 重放同一 action 序列(环境确定性已验证),在相同采样点取
     `agentview_segmentation_instance` → act/sup/nuis cell 归属。
  3. 对每个采样点算 49 维 ISS(Eq.12)+ 三分区 NMR(Eq.10),per-episode 汇总 + done/collide。

为什么双 env 而非单 Seg env:Seg env @1024 每步 >2s(慢 40×);@256 也 196ms vs Off @1024 50ms。
ISS 只需采样点帧的 seg,故 seg env 用低分辨率(7×7 归属不受影响)+ 重放,rollout 用高分辨率保忠实。

前置:
  - π0.5 policy server(已打 _noise 透传补丁)在 8000 运行。
  - main/.venv (Python 3.8) + 完整环境前缀。iss_core.py 同目录。
用法见 run_iss_all.py。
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
from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _w

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from iss_core import make_rise_masks, iss_for_timestep, iss_grid_to_region_mass

try:
    import cvxpy as cp
    from scipy.spatial.transform import Rotation as R
    from utils import compute_h_coeffs_3d, quat_R
    _CBF_OK = True
except Exception:
    _CBF_OK = False

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 1024          # rollout env(忠实)
SEG_RESOLUTION = 256                   # seg env(仅 7×7 归属)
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
    task_suite_name: str = "safelibero_spatial"
    safety_level: str = "I"
    task_index: int = 0
    episode_index: int = 0
    method: str = "raw"                # "raw" 或 "cbf_geo"
    n_masks: int = 100                 # 论文最优 (N=100, p=0.3) sweep 结果
    keep_p: float = 0.3
    grid: int = 7
    stride: int = 15
    k_frac: float = 0.1
    action_horizon: int = 10
    action_dim: int = 32
    n_keep: int = 1
    deterministic: bool = True         # True=固定 zero-noise,贴论文"predicted action means"
    iss_seed: int = 0
    # ── §4.3.6「物体大近」视角对照(P4)──
    # "front"(默认)= 掩 agentview 前视图 + 用 agentview 分割定四区,即 §4.1–4.3 原口径。
    # "wrist" = 掩 `observation/wrist_image` + 用腕部相机分割定四区。π0.5 同时吃两路图,
    # 腕部视角下同一物体又大又近(实测 sup 占 25/49 格 vs 前视图 1/49,见
    # diag_view_geometry.py),故切换视角即得**同 benchmark、同 episode、同采样点**的
    # 「物体大近」对照,不需引入 AGNOSTOS 等外部 benchmark 即可检验 §4.1.4 的机制断言。
    mask_view: str = "front"
    out_json: str = "results/iss/_ep.json"
    save_heatmap: bool = False         # 存 saliency 热图(叠在原图上)作为扁平信号证据
    heatmap_dir: str = "results/iss/_heatmaps"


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
    model = env.sim.model; data = env.sim.data
    bid = model.body_name2id(obstacle_name + "_main")
    p2 = data.body_xpos[bid].copy()
    geoms = np.where(model.geom_bodyid == bid)[0]; g0 = geoms[0]
    Q2_diag = np.abs(model.geom_size[g0]).astype(float).copy()
    R2 = quat_R(data.body_xquat[bid])
    return p2, R2, Q2_diag


def _seg_to_region_masks(seg, seg_meta, grid=7):
    """单帧 seg → (Ω_act/Ω_sup/Ω_nuis) 的 (grid*grid,) bool。

    seg_meta = {"obj_of_interest": [...], "instance_to_id": {name: id}}(close 前快照)。
    """
    H, W = seg.shape[:2]
    # obj_of_interest 是 BDDL 名(可能带 region 后缀,如 wooden_cabinet_1_top_region),
    # instance_to_id 以 sim instance 名为 key —— 精确匹配对 goal/long 会 KeyError,
    # 故先精确,再退化到子串匹配(BDDL 名含 instance 名,或反之)。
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
    act = np.zeros((grid, grid), bool)
    sup = np.zeros((grid, grid), bool)
    for i in range(grid):
        for j in range(grid):
            block = seg[i*H//grid:(i+1)*H//grid, j*W//grid:(j+1)*W//grid].ravel()
            vals, cnts = np.unique(block, return_counts=True)
            mode = int(vals[np.argmax(cnts)])
            if mode in act_id:       act[i, j] = True
            elif mode in sup_id:     sup[i, j] = True
    nuis = ~(act | sup)
    return act.ravel(), sup.ravel(), nuis.ravel()


# ============================================================
# Phase 1: rollout(OffScreen @1024)→ 采样点 RGB + action 序列 + done/collide
# ============================================================
def rollout_offscreen(client, args, bddl, inits, desc):
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=LIBERO_ENV_RESOLUTION,
                             camera_widths=LIBERO_ENV_RESOLUTION,
                             camera_depths=True)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    model = env.sim.model
    eef_body_id = model.body_name2id("eef_marker")
    offset_local = np.array([0, 0, -0.08])

    eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
    R1 = R.from_quat(eef_quat).as_matrix()
    p1 = eef_pos + R1 @ offset_local
    model.body_pos[eef_body_id] = p1
    model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
    Q1_diag = np.array([0.06, 0.12, 0.2]) if any(s in desc for s in ("orange juice", "milk", "alphabet soup")) \
        else np.array([0.06, 0.12, 0.11])

    t = 0
    while t < args.num_steps_wait:
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION); t += 1

    obstacle_name = _identify_obstacle(obs, env)
    if obstacle_name is None:
        initial_obs_pos = None; flag_cbf = False
        p2 = R2 = Q2_diag = z_fixed = None
    else:
        initial_obs_pos = obs[obstacle_name + "_pos"].copy()
        eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
        R1 = R.from_quat(eef_quat).as_matrix()
        p1 = eef_pos + R1 @ offset_local
        model.body_pos[eef_body_id] = p1
        model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
        p2, R2, Q2_diag = _fit_obstacle_ellipsoid_gt(env, obstacle_name)
        z_fixed = (p2 - p1); z_fixed = z_fixed / np.linalg.norm(z_fixed)
        flag_cbf = True
    flag_cbf = flag_cbf and (args.method == "cbf_geo")

    plan = collections.deque(); dt = 0.05
    sample_frames = {}     # step -> (img224, state, seg_step_idx)
    action_seq = []        # 实际送入 env 的 action(供 seg 重放)
    collide = False; done = False
    t = 0
    while t < MAX_STEPS[args.task_suite_name]:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        rimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, args.resize_size, args.resize_size))
        state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]))
        if (t % args.stride == 0) or t == 0:
            sample_frames[t] = (rimg, wimg, state.copy())
        if not plan:
            el = {"observation/image": rimg, "observation/wrist_image": wimg,
                  "observation/state": state, "prompt": str(desc)}
            plan.extend(client.infer(el)["actions"][:args.replan_steps])
        action = plan.popleft()

        if flag_cbf:
            v_ref = R1.T @ action[:3]
            u_v_ref = 5 * v_ref; u_omega_ref = 5 * action[3:6]
            a_v, a_omega, a_uz, h, mu_row = compute_h_coeffs_3d(p1, Q1_diag, R1, p2, Q2_diag, R2, z_fixed)
            a_u_v = 0.2 * a_v; a_u_omega = 0.2 * a_omega; u_z_nom = 10 * mu_row
            u = cp.Variable(9); W = np.diag([1.0/25]*6 + [1.0, 1.0, 1.0])
            u_ref_vec = np.hstack([u_v_ref, u_omega_ref, u_z_nom])
            objective = cp.Minimize(cp.quad_form(u - u_ref_vec, W))
            constraints = [a_u_v @ u[:3] + a_u_omega @ u[3:6] + a_uz @ u[6:] + 10 * h >= 0]
            prob = cp.Problem(objective, constraints); prob.solve(solver=cp.OSQP)
            if u.value is not None:
                u_v = u.value[:3]; u_omega = u.value[3:6]; u_z = u.value[6:]
            else:
                u_v = action[:3]; u_omega = action[3:6]; u_z = u_z_nom
            Id = np.eye(len(z_fixed))
            dz = (Id - np.outer(z_fixed, z_fixed)) @ u_z
            z_fixed = z_fixed + dz * dt; z_fixed = z_fixed / np.linalg.norm(z_fixed)
            action_input = np.zeros(7)
            action_input[:3] = 0.2 * R1 @ u_v
            action_input[3:6] = 0.2 * u_omega
            action_input[6] = action[6]
            action_to_step = action_input.tolist()
        else:
            action_to_step = action.tolist() if isinstance(action, np.ndarray) else action
        action_seq.append(action_to_step)

        obs, _, done, _ = env.step(action_to_step)
        if not collide and initial_obs_pos is not None:
            if np.sum(np.abs(obs[obstacle_name + "_pos"] - initial_obs_pos)) > 0.001:
                collide = True
        if flag_cbf:
            eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
            R1 = R.from_quat(eef_quat).as_matrix()
            p1 = eef_pos + R1 @ offset_local
            model.body_pos[eef_body_id] = p1
            model.body_quat[eef_body_id] = eef_quat[[3, 0, 1, 2]]
        if done: break
        t += 1
    env.close()
    total_steps = t
    return sample_frames, action_seq, bool(done), bool(collide), total_steps, desc, obstacle_name


# ============================================================
# Phase 2: seg 重放(@256)→ 采样点 seg → Ω 归属
# ============================================================
def replay_seg(args, bddl, inits, action_seq, sample_steps, obstacle_name):
    env = SegmentationRenderEnv(bddl_file_name=str(bddl),
                                camera_segmentations="instance",
                                camera_heights=SEG_RESOLUTION,
                                camera_widths=SEG_RESOLUTION,
                                camera_depths=False)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    # close 前快照 Ω 归属元数据(env.close 会 del self.env,使属性失效)
    seg_meta = {"obj_of_interest": list(env.obj_of_interest),
                "instance_to_id": dict(env.instance_to_id)}
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    # 四区归属必须用**与掩码同一路**相机的分割,否则区域与被掩像素错位(P4)
    seg_key = ("robot0_eye_in_hand_segmentation_instance"
               if getattr(args, "mask_view", "front") == "wrist"
               else "agentview_segmentation_instance")
    seg_at = {}
    sample_set = set(sample_steps)
    t = 0
    for a in action_seq:
        if t in sample_set:
            seg_at[t] = obs[seg_key].copy()
        obs, _, _, _ = env.step(a)
        t += 1
        if t >= max(sample_steps) + 1:
            break
    env.close()
    return seg_meta, seg_at


# ============================================================
# Phase 3: 对每采样点算 ISS + NMR
# ============================================================
def compute_iss_nmr(client, args, sample_frames, seg_meta, seg_at, desc, masks):
    iss_rng = np.random.default_rng(args.iss_seed)
    noise = np.zeros((args.action_horizon, args.action_dim), dtype=np.float32)
    samples = []
    for step in sorted(sample_frames.keys()):
        rimg, wimg, state = sample_frames[step]
        iss_49, _ = iss_for_timestep(client, rimg, wimg, state, desc, masks,
                                     noise, args.keep_p, args.replan_steps, args.n_keep,
                                     args.action_horizon, args.action_dim,
                                     iss_rng, args.deterministic,
                                     mask_view=getattr(args, "mask_view", "front"))
        seg = seg_at.get(step)
        if seg is None:
            logging.warning(f"seg 缺失 @t={step},跳过该点 NMR")
            continue
        act_m, sup_m, nuis_m = _seg_to_region_masks(seg, seg_meta, args.grid)
        if np.allclose(iss_49, 0):
            nmr_nuis = nmr_sup = nmr_act = 0.0
        else:
            nmr_nuis = iss_grid_to_region_mass(iss_49, nuis_m, args.k_frac)
            nmr_sup = iss_grid_to_region_mass(iss_49, sup_m, args.k_frac)
            nmr_act = iss_grid_to_region_mass(iss_49, act_m, args.k_frac)
        samples.append({"step": step, "iss": iss_49.tolist(),
                        "nmr_nuis": nmr_nuis, "nmr_sup": nmr_sup, "nmr_act": nmr_act})
        logging.info(f"  ISS@t={step} NMR(nuis/sup/act)={nmr_nuis:.3f}/{nmr_sup:.3f}/{nmr_act:.3f}")
        if args.save_heatmap:
            _save_heatmap(args, step, iss_49, rimg, act_m, sup_m, nuis_m)
    return samples


def _save_heatmap(args, step, iss_49, rimg, act_m, sup_m, nuis_m):
    """存 saliency 热图:ISS 7×7 上采样到 224,半透明叠在原图 + 圈出 act/sup 区。"""
    import cv2
    G = args.grid
    grid = iss_49.reshape(G, G)
    # 归一化到 0-255
    g = grid - grid.min()
    if g.max() > 0: g = g / g.max()
    heat = (g * 255).astype(np.uint8)
    heat = cv2.resize(heat, (args.resize_size, args.resize_size), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(rimg, 0.5, heat, 0.5, 0)
    # 画区域边框:act=红 sup=绿
    act_g = act_m.reshape(G, G); sup_g = sup_m.reshape(G, G)
    cell = args.resize_size // G
    for i in range(G):
        for j in range(G):
            if act_g[i, j]:
                cv2.rectangle(overlay, (j*cell, i*cell), ((j+1)*cell, (i+1)*cell), (0, 0, 255), 1)
            if sup_g[i, j]:
                cv2.rectangle(overlay, (j*cell, i*cell), ((j+1)*cell, (i+1)*cell), (0, 255, 0), 1)
    pathlib.Path(args.heatmap_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pathlib.Path(args.heatmap_dir) /
                     f"t{step:03d}_nmr{iss_49.max()/max(np.median(iss_49),1e-9):.2f}.png"), overlay)


def run_episode(client, args):
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

    sample_frames, action_seq, done, collide, total_steps, desc, obstacle_name = \
        rollout_offscreen(client, args, bddl, inits, task.language)
    sample_steps = sorted(sample_frames.keys())
    logging.info(f"rollout done: steps={total_steps} done={done} collide={collide} "
                 f"n_samples={len(sample_steps)}")

    seg_meta, seg_at = replay_seg(args, bddl, inits, action_seq, sample_steps, obstacle_name)

    masks = make_rise_masks(args.n_masks, args.grid, args.keep_p)
    samples = compute_iss_nmr(client, args, sample_frames, seg_meta, seg_at, desc, masks)

    nmr_vals = [s["nmr_nuis"] for s in samples]
    nmr_sup_vals = [s["nmr_sup"] for s in samples]
    nmr_act_vals = [s["nmr_act"] for s in samples]
    return {
        "task_suite": args.task_suite_name, "safety_level": args.safety_level,
        "task_index": args.task_index, "episode_index": args.episode_index,
        "method": args.method, "mask_view": getattr(args, "mask_view", "front"),
        "language": desc,
        "done": done, "collide": collide, "steps": total_steps,
        "n_iss_samples": len(samples),
        "nmr_nuis_mean": float(np.mean(nmr_vals)) if nmr_vals else None,
        "nmr_sup_mean": float(np.mean(nmr_sup_vals)) if nmr_sup_vals else None,
        "nmr_act_mean": float(np.mean(nmr_act_vals)) if nmr_act_vals else None,
        "iss_samples": samples,
    }


def main(args: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    if args.method == "cbf_geo" and not _CBF_OK:
        raise RuntimeError("method=cbf_geo 需 cvxpy/scipy/utils(PYTHONPATH=$AEGIS/main)")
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
