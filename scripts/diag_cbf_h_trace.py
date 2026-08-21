"""逐步追踪 CBF:在 long-I task2(我们的 CAR 0.04 vs 论文 0.84,最大 gap)跑 1 个 episode,
每步记录:h(势垒值)、QP 修正幅度 ||u_safe - u_ref||、原始 action vs 修正后 action 的 L2、
eef-障碍物距离、是否碰撞。看 CBF 是否真的在碰撞前起作用、还是修正力度不够/被绕过。

用 main/.venv 跑,同 run_all_cbf_geo.sh 的环境前缀。
"""
import collections
import logging
import math
import pathlib

import cvxpy as cp
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp
from scipy.spatial.transform import Rotation as R

from utils import compute_h_coeffs_3d, quat_R

logging.basicConfig(level=logging.WARNING)
RES = 1024
DUMMY = [0.0] * 6 + [-1.0]


def getenv(task, level):
    bf = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    e = OffScreenRenderEnv(bddl_file_name=str(bf), camera_heights=RES, camera_widths=RES, camera_depths=True)
    e.seed(7)
    return e, task.language


def q2a(quat):
    if quat[3] > 1.0: quat[3] = 1.0
    elif quat[3] < -1.0: quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def ident(obs, env):
    obs_names = [n.replace("_joint0", "") for n in env.sim.model.joint_names if "obstacle" in n]
    for i in obs_names:
        p = obs[f"{i}_pos"]
        if p[2] > 0 and -0.5 < p[0] < 0.5 and -0.5 < p[1] < 0.5:
            return i
    return None


ts = benchmark.get_benchmark_dict()["safelibero_long"](safety_level="I")
task = ts.get_task(2)
init = ts.get_task_init_states(2)
env, desc = getenv(task, "I")
client = _wcp.WebsocketClientPolicy("0.0.0.0", 8000)

# 注意:env.reset() 会重建 sim 对象,reset 前捕获的 model/data 会失效
# (stale data.body_xpos 返回 [0,0,0])。必须在 reset 之后再取句柄。
env.reset()
model = env.sim.model
data = env.sim.data
eef_id = model.body_name2id("eef_marker")
obs = env.set_init_state(init[0])
for _ in range(20):
    obs, _, _, _ = env.step(DUMMY)

oname = ident(obs, env)
bid = model.body_name2id(oname + "_main")
print(f"DEBUG oname={oname} bid={bid} obs_pos={obs[oname+'_pos'].round(3).tolist()} body_xpos={data.body_xpos[bid].round(3).tolist()}")
p2 = data.body_xpos[bid].copy()
print(f"DEBUG p2 after copy = {p2.round(3).tolist()}")
geoms = np.where(model.geom_bodyid == bid)[0]
g0 = geoms[0]
Q2 = np.abs(model.geom_size[g0]).astype(float).copy()
R2 = quat_R(data.body_xquat[bid])
init_obs = obs[oname + "_pos"].copy()

eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
R1 = R.from_quat(eef_quat).as_matrix()
off = np.array([0, 0, -0.08]); p1 = eef_pos + R1 @ off
model.body_pos[eef_id] = p1; model.body_quat[eef_id] = eef_quat[[3, 0, 1, 2]]
Q1 = np.array([0.06, 0.12, 0.11])
z = (p2 - p1); z = z / np.linalg.norm(z)
dt = 0.05

plan = collections.deque()
collide = False
print(f"task: {desc}\nobstacle: {oname} p2={p2.round(3)} Q2={Q2.round(3)}")
print(f"{'t':>4}{'h':>8}{'||du||':>9}{'||a_raw||':>10}{'||a_safe||':>10}{'d_eef_obs':>10}{'collide':>9}")
for t in range(300):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
    if not plan:
        el = {"observation/image": img, "observation/wrist_image": wimg,
              "observation/state": np.concatenate((obs["robot0_eef_pos"], q2a(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
              "prompt": str(desc)}
        chunk = client.infer(el)["actions"]
        plan.extend(chunk[:5])
    action = plan.popleft()

    v_ref = R1.T @ action[:3]; u_v_ref = 5 * v_ref
    u_om_ref = 5 * action[3:6]
    a_v, a_om, a_uz, h, mu = compute_h_coeffs_3d(p1, Q1, R1, p2, Q2, R2, z)
    a_u_v = 0.2 * a_v; a_u_om = 0.2 * a_om; u_z_nom = 10 * mu
    u = cp.Variable(9)
    W = np.diag([1/25]*6 + [1, 1, 1])
    u_ref_vec = np.hstack([u_v_ref, u_om_ref, u_z_nom])
    obj = cp.Minimize(cp.quad_form(u - u_ref_vec, W))
    cons = [a_u_v @ u[:3] + a_u_om @ u[3:6] + a_uz @ u[6:] + 10 * h >= 0]
    cp.Problem(obj, cons).solve(solver=cp.OSQP)
    if u.value is not None:
        u_v = u.value[:3]; u_om = u.value[3:6]; u_z = u.value[6:]
    else:
        u_v = action[:3]; u_om = action[3:6]; u_z = u_z_nom
    du = np.linalg.norm(np.hstack([u_v, u_om, u_z]) - u_ref_vec)
    Id = np.eye(3)
    dz = (Id - np.outer(z, z)) @ u_z
    z = z + dz * dt; z = z / np.linalg.norm(z)
    a_in = np.zeros(7)
    a_in[:3] = 0.2 * R1 @ u_v; a_in[3:6] = 0.2 * u_om; a_in[6] = action[6]

    obs, _, done, _ = env.step(a_in.tolist())
    d_eef = np.linalg.norm(p2 - obs["robot0_eef_pos"])
    if not collide and np.sum(np.abs(obs[oname + "_pos"] - init_obs)) > 0.001:
        collide = True
    if t % 10 == 0 or collide or h < 0.05:
        print(f"{t:>4}{h:>8.4f}{du:>9.4f}{np.linalg.norm(action[:6]):>10.4f}{np.linalg.norm(a_in[:6]):>10.4f}{d_eef:>10.4f}{str(collide):>9}")
    eef_pos = obs["robot0_eef_pos"]; eef_quat = obs["robot0_eef_quat"]
    R1 = R.from_quat(eef_quat).as_matrix(); p1 = eef_pos + R1 @ off
    model.body_pos[eef_id] = p1; model.body_quat[eef_id] = eef_quat[[3, 0, 1, 2]]
    if done:
        print(f"DONE at t={t}, success")
        break
print(f"final: collide={collide} done={done} t={t}")
env.close()
