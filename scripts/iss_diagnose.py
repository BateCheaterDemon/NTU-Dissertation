"""ISS 区域分区诊断:为什么 Ω_sup NMR 始终为 0?

针对 spatial I task0 ep0,重放 seg env,在几个采样点 dump:
  - seg_meta: obj_of_interest 名字 + instance_to_id 映射 + sup_id/act_id 是否命中
  - 每采样点 act/sup/nuis 三区的 cell 计数(7×7)
  - 同一帧 ISS(top-5 落在哪个区)与 cell 归属对比
  - 测试更细网格(14×14)时 sup 是否有非零 cell

用法(需 main/.venv 前缀 + policy server):
  python iss_diagnose.py [--grid 7|14] [--stride 30] [--n-masks 100] --deterministic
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
from iss_core import make_rise_masks, iss_for_timestep, iss_grid_to_region_mass, upsample_mask, apply_mask

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
ROLL_RES = 1024
SEG_RES = 256


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    task_suite_name: str = "safelibero_spatial"
    safety_level: str = "I"
    task_index: int = 0
    episode_index: int = 0
    seed: int = 7
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 20
    n_masks: int = 100
    keep_p: float = 0.3
    grid: int = 7
    stride: int = 30
    k_frac: float = 0.1
    action_horizon: int = 10
    action_dim: int = 32
    n_keep: int = 1
    deterministic: bool = True
    iss_seed: int = 0
    n_rollout_steps: int = 200


def _quat2axisangle(q):
    if q[3] > 1: q[3] = 1
    elif q[3] < -1: q[3] = -1
    den = math.sqrt(1 - q[3]*q[3])
    return np.zeros(3) if math.isclose(den, 0) else (q[:3] * 2 * math.acos(q[3])) / den


def rollout(client, args, bddl, inits, desc):
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=ROLL_RES,
                             camera_widths=ROLL_RES, camera_depths=True)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    plan = collections.deque()
    sample_frames = {}
    action_seq = []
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
            chunk = client.infer(el)["actions"]
            plan.extend(chunk[:args.replan_steps])
        action = plan.popleft()
        action_seq.append(action)
        if t % args.stride == 0:
            sample_frames[t] = (rimg, wimg,
                np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"])))
        obs, _, _, _ = env.step(np.asarray(action).tolist())
        t += 1
    env.close()
    return sample_frames, action_seq


def replay_seg(args, bddl, inits, action_seq, sample_steps):
    env = SegmentationRenderEnv(bddl_file_name=str(bddl), camera_segmentations="instance",
                                camera_heights=SEG_RES, camera_widths=SEG_RES, camera_depths=False)
    env.seed(args.seed); env.reset()
    obs = env.set_init_state(inits[args.episode_index])
    meta = {"obj_of_interest": list(env.obj_of_interest),
            "instance_to_id": dict(env.instance_to_id)}
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    seg_at = {}
    sset = set(sample_steps)
    t = 0
    for a in action_seq:
        if t in sset:
            seg_at[t] = obs["agentview_segmentation_instance"].copy()
        obs, _, _, _ = env.step(a)
        t += 1
        if t >= max(sample_steps) + 1:
            break
    env.close()
    return meta, seg_at


def region_masks(seg, meta, grid):
    H, W = seg.shape[:2]
    ooi = meta["obj_of_interest"]
    i2id = meta["instance_to_id"]
    logging.info(f"  obj_of_interest={ooi}")
    logging.info(f"  instance_to_id={i2id}")
    # 哪些 obj_of_interest 名字能在 instance_to_id 里找到?
    for o in ooi:
        hit = o in i2id
        logging.info(f"    OOI '{o}' in instance_to_id? {hit}  "
                     f"(try fuzzy: {[k for k in i2id if o.split()[0] in k]})")
    sup_id = set()
    for o in ooi:
        if o in i2id:
            sup_id.add(i2id[o])
        else:
            # 模糊匹配:ooi 常带描述词,instance_to_id key 可能是物体类名
            for k, v in i2id.items():
                if o.split()[0].lower() in k.lower():
                    sup_id.add(v)
                    logging.info(f"    fuzzy match OOI '{o}' -> key '{k}' id={v}")
    act_id = set(v for k, v in i2id.items()
                 if "Panda" in k or "Gripper" in k or "Rethink" in k)
    logging.info(f"  sup_id={sup_id} act_id={act_id}")
    # 列出所有非零 instance id 及其出现占比
    uniq, cnt = np.unique(seg, return_counts=True)
    tot = seg.size
    logging.info(f"  seg instance ids present (id: frac):")
    for u, c in sorted(zip(uniq, cnt), key=lambda x: -x[1]):
        name = [k for k, v in i2id.items() if v == u]
        logging.info(f"    id={u} frac={c/tot:.3f} name={name if name else '(unknown)'}")
    act = np.zeros((grid, grid), bool)
    sup = np.zeros((grid, grid), bool)
    for i in range(grid):
        for j in range(grid):
            block = seg[i*H//grid:(i+1)*H//grid, j*W//grid:(j+1)*W//grid].ravel()
            vals, cc = np.unique(block, return_counts=True)
            mode = int(vals[np.argmax(cc)])
            if mode in act_id:
                act[i, j] = True
            elif mode in sup_id:
                sup[i, j] = True
    nuis = ~(act | sup)
    return act.ravel(), sup.ravel(), nuis.ravel(), sup_id, act_id


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    bench = benchmark.get_benchmark_dict()[args.task_suite_name](safety_level=args.safety_level)
    task = bench.get_task(args.task_index)
    inits = bench.get_task_init_states(args.task_index)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    desc = task.language
    logging.info(f"task={args.task_suite_name} I task{args.task_index} ep{args.episode_index}: {desc}")

    client = _w.WebsocketClientPolicy(args.host, args.port)
    sample_frames, action_seq = rollout(client, args, bddl, inits, desc)
    sample_steps = sorted(sample_frames.keys())
    logging.info(f"rollout: {len(action_seq)} steps, {len(sample_steps)} samples @ {sample_steps}")

    meta, seg_at = replay_seg(args, bddl, inits, action_seq, sample_steps)
    masks = make_rise_masks(args.n_masks, args.grid, args.keep_p)
    noise = np.zeros((args.action_horizon, args.action_dim), dtype=np.float32)
    iss_rng = np.random.default_rng(args.iss_seed)

    for step in sample_steps[:4]:
        logging.info(f"===== step {step} =====")
        seg = seg_at[step]
        act_m, sup_m, nuis_m, sup_id, act_id = region_masks(seg, meta, args.grid)
        logging.info(f"  cell counts: act={act_m.sum()} sup={sup_m.sum()} nuis={nuis_m.sum()} (grid={args.grid}, total={args.grid*args.grid})")
        rimg, wimg, state = sample_frames[step]
        iss_49, _ = iss_for_timestep(client, rimg, wimg, state, desc, masks, noise,
                                    args.keep_p, args.replan_steps, args.n_keep,
                                    args.action_horizon, args.action_dim, iss_rng, args.deterministic)
        iss = np.array(iss_49)
        med = np.median(iss); mx = iss.max(); mn = iss.min()
        top = np.argsort(iss)[::-1][:max(1, int(round(args.k_frac*len(iss))))]
        logging.info(f"  ISS: min={mn:.5f} med={med:.5f} max={mx:.5f} max/med={mx/max(med,1e-9):.2f}")
        # top-k 落在哪个区?
        in_act = sum(1 for idx in top if act_m[idx])
        in_sup = sum(1 for idx in top if sup_m[idx])
        in_nuis = sum(1 for idx in top if nuis_m[idx])
        logging.info(f"  top-{len(top)} idx={top.tolist()} -> act={in_act} sup={in_sup} nuis={in_nuis}")
        logging.info(f"  NMR: nuis={iss_grid_to_region_mass(iss, nuis_m, args.k_frac):.3f} "
                     f"sup={iss_grid_to_region_mass(iss, sup_m, args.k_frac):.3f} "
                     f"act={iss_grid_to_region_mass(iss, act_m, args.k_frac):.3f}")
        # sup 区域的 ISS 值 vs nuis 区域的 ISS 值(看 sup cell 是否真的更低)
        if sup_m.any() and nuis_m.any():
            logging.info(f"  ISS mean: sup={iss[sup_m].mean():.5f} nuis={iss[nuis_m].mean():.5f} act={iss[act_m].mean() if act_m.any() else float('nan'):.5f}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
