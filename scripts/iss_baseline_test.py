"""快速对比:blur baseline vs zero baseline 对 ISS 集中度的影响。

对 spatial I task0 ep0,在 2 个采样点(t=0 物体远 / t=60 物体近),用:
  - grid=14(=SigLIP 16×16 token,无上采样泄漏)
  - N=100, p=0.3, deterministic
  - baseline ∈ {blur(论文 Alg1), zero(纯置零), mean(灰色均值)}
算 ISS,报告 max/med 集中度 + sup/act/nuis 区 ISS 均值对比。
若 zero baseline 让 sup 区显著高于 nuis,说明是 blur baseline 泄漏导致信号被压平。
"""
import collections
import dataclasses
import math
import pathlib
import sys

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _w

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from iss_core import make_rise_masks, iss_grid_to_region_mass, upsample_mask
import iss_core

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
ROLL_RES = 1024
SEG_RES = 256


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"; port: int = 8000
    task_suite_name: str = "safelibero_spatial"; safety_level: str = "I"
    task_index: int = 0; episode_index: int = 0; seed: int = 7
    resize_size: int = 224; replan_steps: int = 5; num_steps_wait: int = 20
    n_masks: int = 100; keep_p: float = 0.3; grid: int = 14
    stride: int = 30; k_frac: float = 0.1
    action_horizon: int = 10; action_dim: int = 32; n_keep: int = 1
    deterministic: bool = True; iss_seed: int = 0
    n_rollout_steps: int = 200


def _quat2axisangle(q):
    if q[3] > 1: q[3] = 1
    elif q[3] < -1: q[3] = -1
    den = math.sqrt(1 - q[3]*q[3])
    return np.zeros(3) if math.isclose(den, 0) else (q[:3] * 2 * math.acos(q[3])) / den


def make_client(): return _w.WebsocketClientPolicy(Args().host, Args().port)


def apply_mask_custom(img_uint8, mask_grid, size, baseline="blur"):
    """三种 baseline:blur(论文)/ zero(置零)/ mean(灰色 128)。"""
    from openpi_client import image_tools
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_uint8, size, size))
    mask = upsample_mask(mask_grid, size)[..., None]
    v = img.astype(np.float32)
    if baseline == "blur":
        bl = iss_core.make_blur(img).astype(np.float32)
    elif baseline == "zero":
        bl = np.zeros_like(v)
    else:  # mean
        bl = np.full_like(v, 128.0)
    out = v * mask + bl * (1.0 - mask)
    return out.astype(np.uint8)


def iss_for_timestep_custom(client, base_img, wrist, state, prompt, masks, baseline, p, args):
    N, G = masks.shape
    noise = np.zeros((args.action_horizon, args.action_dim), dtype=np.float32)
    el_ref = {"observation/image": base_img, "observation/wrist_image": wrist,
              "observation/state": state, "prompt": str(prompt), "_noise": noise}
    a_ref = client.infer(el_ref)["actions"][:args.n_keep].astype(np.float64)
    iss = np.zeros(G); inv = 1.0/(N*(1.0-p))
    for k in range(N):
        m = masks[k]
        mi = apply_mask_custom(base_img, m, args.resize_size, baseline)
        el = {"observation/image": mi, "observation/wrist_image": wrist,
              "observation/state": state, "prompt": str(prompt), "_noise": noise}
        a_k = client.infer(el)["actions"][:args.n_keep].astype(np.float64)
        L = float(np.sum((a_k - a_ref)**2))
        iss += L * (1 - m.astype(np.float64))
    iss *= inv
    return iss


def rollout_frames(client, args, bddl, inits, desc):
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=ROLL_RES,
                             camera_widths=ROLL_RES, camera_depths=True)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    plan = collections.deque()
    frames = {}; actions = []
    t = 0
    while t < args.n_rollout_steps:
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        rimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, args.resize_size, args.resize_size))
        if not plan:
            el = {"observation/image": rimg, "observation/wrist_image": wimg,
                  "observation/state": np.concatenate((obs["robot0_eef_pos"],
                  _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                  "prompt": str(desc)}
            plan.extend(client.infer(el)["actions"][:args.replan_steps])
        action = plan.popleft(); actions.append(action)
        if t % args.stride == 0:
            frames[t] = (rimg, wimg, np.concatenate((obs["robot0_eef_pos"],
                       _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])))
        obs, _, _, _ = env.step(np.asarray(action).tolist()); t += 1
    env.close()
    return frames, actions


def replay_seg(args, bddl, inits, actions, steps):
    env = SegmentationRenderEnv(bddl_file_name=str(bddl), camera_segmentations="instance",
                                camera_heights=SEG_RES, camera_widths=SEG_RES, camera_depths=False)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    meta = {"obj_of_interest": list(env.obj_of_interest), "instance_to_id": dict(env.instance_to_id)}
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    seg_at = {}; sset = set(steps); t = 0
    for a in actions:
        if t in sset: seg_at[t] = obs["agentview_segmentation_instance"].copy()
        obs, _, _, _ = env.step(a); t += 1
        if t >= max(steps)+1: break
    env.close()
    return meta, seg_at


def region_masks(seg, meta, grid):
    H, W = seg.shape[:2]
    sup_id = set(meta["instance_to_id"][o] for o in meta["obj_of_interest"] if o in meta["instance_to_id"])
    act_id = set(v for k, v in meta["instance_to_id"].items()
                 if "Panda" in k or "Gripper" in k or "Rethink" in k)
    act = np.zeros((grid, grid), bool); sup = np.zeros((grid, grid), bool)
    for i in range(grid):
        for j in range(grid):
            block = seg[i*H//grid:(i+1)*H//grid, j*W//grid:(j+1)*W//grid].ravel()
            vals, cc = np.unique(block, return_counts=True); mode = int(vals[np.argmax(cc)])
            if mode in act_id: act[i, j] = True
            elif mode in sup_id: sup[i, j] = True
    nuis = ~(act | sup)
    return act.ravel(), sup.ravel(), nuis.ravel()


def main():
    import logging; logging.basicConfig(level=logging.INFO, force=True)
    args = Args()
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    desc = task.language
    client = make_client()
    frames, actions = rollout_frames(client, args, bddl, inits, desc)
    steps = sorted(frames.keys())
    meta, seg_at = replay_seg(args, bddl, inits, actions, steps)
    masks = make_rise_masks(args.n_masks, args.grid, args.keep_p)
    for step in steps[:5]:
        seg = seg_at[step]
        act_m, sup_m, nuis_m = region_masks(seg, meta, args.grid)
        logging.info(f"=== step {step}: act={act_m.sum()} sup={sup_m.sum()} nuis={nuis_m.sum()} ===")
        rimg, wimg, state = frames[step]
        for bl in ["blur", "zero", "mean"]:
            iss = iss_for_timestep_custom(client, rimg, wimg, state, desc, masks, bl, args.keep_p, args)
            med = np.median(iss); mx = iss.max()
            sup_v = iss[sup_m].mean() if sup_m.any() else float('nan')
            nuis_v = iss[nuis_m].mean() if nuis_m.any() else float('nan')
            act_v = iss[act_m].mean() if act_m.any() else float('nan')
            logging.info(f"  baseline={bl:5s} max/med={mx/max(med,1e-9):.2f} "
                         f"mean[sup={sup_v:.5f} nuis={nuis_v:.5f} act={act_v:.5f}] "
                         f"ratio sup/nuis={sup_v/max(nuis_v,1e-9):.3f}")


if __name__ == "__main__":
    main()
