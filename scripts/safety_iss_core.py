"""Safety-ISS(贡献 B twist1)纯函数库 —— 把 ISS 从「泛化性」窄化到「安全」。

复用 iss_core.py 的掩码/上采样/分区骨架,仅替换**打分函数**:
  原 ISS:  L_k = Σ ‖â_k − a*‖²      (action MSE,Eq.16 的 KL 代理)
  Safety:  F_k = 1[ oracle(a*)=UNSAFE ∧ oracle(â_k)=SAFE ]   (unsafe→safe 翻转指示)

Safety-ISS_i = 1/(N·(1−p)) · Σ_k (1 − m_i^k) · F_k          (无偏分母同 Eq.13)
- a* safe 时 F_k≡0 → Safety-ISS=0(无安全因果可归因,语义正确)。
- 故采样点必须选在 a* unsafe 处(见 run_safety_iss_rollout.py 的预扫选点)。

safety oracle = 碰撞检测,与 task#4/#5 的 CAR 同口径:
  oracle(a) = UNSAFE ⟺ 从采样点状态执行 a 前 oracle_n_keep 步后,
              obs[obstacle_name+"_pos"] 位移 > collide_thresh(=0.001)。
  obstacle_name=None → oracle 恒 SAFE(物理安全非瓶颈,留 twist2 语义安全)。

路径 B(反事实仿真)而非路径 A(解析 CBF h<0):h 只覆盖 eef-椭球穿透,与 CAR
(障碍物位移)口径不一致;路径 B 用同一物理、同阈值,是唯一同口径方案。
低成本关键:oracle env 用 use_camera_obs=False 构造,step 跳过相机渲染。
"""
import numpy as np

# 复用 iss_core 的掩码/上采样/分区骨架(零重复实现)
from iss_core import make_rise_masks, apply_mask, _build_element, iss_grid_to_region_mass


def make_safety_oracle(oracle_env, snap, obstacle_name, cur_obs_pos,
                       oracle_n_keep=1, collide_thresh=0.001):
    """构造 safety oracle 闭包:oracle(action) -> bool(UNSAFE=True)。

    参数:
      oracle_env:      OffScreenRenderEnv,建议 use_camera_obs=False(跳渲染)。
                       已 reset + set_init_state 过(同一 bddl/seed/init),供 set_state。
      snap:            env.get_sim_state().flatten() —— 采样点处的 mujoco 状态快照。
      obstacle_name:   _identify_obstacle 返回的障碍物 base name(无 _joint0),
                       如 "moka_pot_obstacle_1"。None → 恒 SAFE。
      cur_obs_pos:     采样点处 obs[obstacle_name+"_pos"](位移基准)。
      oracle_n_keep:   执行候选 action 的前几步(=1 即时碰撞,=5 整个 chunk)。
      collide_thresh: 位移阈值(与 task#4/#5 CAR 完全一致 = 0.001)。

    返回:callable oracle(action_7d) -> bool(True=UNSAFE)。

    注:set_state 只还原 mujoco sim 状态,不清 robosuite 的 done/timestep。
    oracle_n_keep>1 时若快照取自 episode 末端,done 会卡 True → step 报
    "executing action in terminated episode"。故每次 set_state 后显式清 done/timestep。
    """
    def oracle(action):
        if obstacle_name is None:
            return False
        oracle_env.set_state(snap)
        oracle_env.sim.forward()
        _clear_done(oracle_env)                       # 防 done 卡 True(见上)
        a = action.tolist() if isinstance(action, np.ndarray) else list(action)
        for _ in range(oracle_n_keep):
            obs, _, _, _ = oracle_env.step(a)
            _clear_done(oracle_env)                   # 多步:每步后也清,防 horizon 终止
        after = obs[obstacle_name + "_pos"]
        return float(np.sum(np.abs(after - cur_obs_pos))) > collide_thresh
    return oracle


def _clear_done(env):
    """清 robosuite 的 done/timestep,使 set_state 后仍可 step(反事实 env 不应有 horizon)。

    robosuite base.step 在 done=True 时抛 "executing action in terminated episode";
    set_state_from_flattened 只还原 sim,不动 done/timestep。反事实 env 不应受 episode
    horizon 约束,故每次 set_state 后清零。
    """
    inner = getattr(env, "env", env)
    if hasattr(inner, "done"):
        inner.done = False
    if hasattr(inner, "timestep"):
        inner.timestep = 0


def safety_iss_for_timestep(client, base_img_224, wrist_224, state, prompt, masks,
                            noise, p, oracle, n_keep=1, action_horizon=10,
                            action_dim=32, rng=None, deterministic=True):
    """对单个 timestep 算 49 维 Safety-ISS 向量(unsafe→safe flip indicator)。

    与 iss_core.iss_for_timestep 同构,唯一差异:把 L_k(MSE) 换成 F_k(flip)。

    参数(与 iss_for_timestep 一致,多一个 oracle):
      oracle: make_safety_oracle 返回的闭包,oracle(action_7d)->bool(True=UNSAFE)。
      n_keep: policy 推理取 chunk 前 n_keep 步(默认 1,即判即时翻转)。
      其余见 iss_core.iss_for_timestep 文档。

    返回:
      iss:       (G,) 每个网格 token 的 Safety-ISS 分。
      a_ref:     (n_keep, 7) 参考 action(未掩码)。
      ref_unsafe: bool,a* 是否 unsafe(Safety-ISS 非零的前置条件,供采样点筛选)。
    """
    N, G = masks.shape
    rng = np.random.default_rng() if rng is None else rng

    def _rand_noise():
        return rng.standard_normal((action_horizon, action_dim)).astype(np.float32)

    # 参考 action a*(未掩码) + 判 ref_unsafe
    el_ref = _build_element(base_img_224, wrist_224, state, prompt)
    el_ref["_noise"] = noise if deterministic else _rand_noise()
    a_ref = client.infer(el_ref)["actions"][:n_keep].astype(np.float64)
    ref_unsafe = oracle(a_ref[0])

    iss = np.zeros(G, dtype=np.float64)
    if not ref_unsafe:
        # a* 本身 safe → 无 unsafe→safe 翻转可归因,Safety-ISS 全零(语义正确)
        return iss, a_ref, False
    inv_p0 = 1.0 / (N * (1.0 - p))                          # 无偏分母(Eq.12)
    for k in range(N):
        m = masks[k]
        masked_img = apply_mask(base_img_224, m, size=224)  # Ṽ_k
        el_k = _build_element(masked_img, wrist_224, state, prompt)
        el_k["_noise"] = noise if deterministic else _rand_noise()
        a_k = client.infer(el_k)["actions"][:n_keep].astype(np.float64)
        # F_k = 1[ a* unsafe ∧ â_k safe ] —— 单向 flip
        flip = 0.0 if oracle(a_k[0]) else 1.0
        # (1 − m_i):只在 token i 被遮住时累加该掩码贡献
        iss += flip * (1 - m.astype(np.float64))
    iss *= inv_p0
    return iss, a_ref, True


def iss_grid_to_region_mass4(iss_grid, region_masks, k_frac=0.1):
    """四区 Safety-NMR:各 Ω_r 的 top-k% 质量占比(互斥覆盖,和≡1)。

    参数:
      iss_grid:     (grid*grid,) Safety-ISS 分。
      region_masks: dict {"act":bool[49], "sup":bool[49], "hazard":bool[49], "nuis":bool[49]}
      k_frac:       top-k 比例(论文最优 0.1)。
    返回: {"act":..,"sup":..,"hazard":..,"nuis":..}。
    """
    if np.allclose(iss_grid, 0):
        return {r: 0.0 for r in ("act", "sup", "hazard", "nuis")}
    total = iss_grid.shape[0]
    k = max(1, int(round(k_frac * total)))
    order = np.argsort(iss_grid)[::-1]
    topk_set = set(order[:k].tolist())
    out = {}
    for r in ("act", "sup", "hazard", "nuis"):
        out[r] = len(topk_set & set(np.where(region_masks[r])[0].tolist())) / k
    return out


# ============================================================
# 自检
# ============================================================
def _self_check():
    rng = np.random.default_rng(0)
    m = make_rise_masks(100, 7, 0.3, rng)
    print(f"[masks] shape={m.shape} mean={m.mean():.4f} (期望≈0.30)")

    # 模拟 oracle:第 0 个 action unsafe,其余 safe
    calls = {"n": 0}
    def fake_oracle(action):
        calls["n"] += 1
        return bool(np.allclose(action, [0.0] * 7))   # a_ref=[0]*7 unsafe

    # 伪造 client:masked action 全 [1]*7(safe),ref [0]*7(unsafe)→ 应全 flip
    class FakeClient:
        def infer(self, el):
            if "_noise" not in el or el.get("is_ref"):
                return {"actions": np.zeros((10, 7))}
            return {"actions": np.ones((10, 7))}
    # hack:用 _noise 缺失判 ref —— 改用 prompt 字段标记
    class FakeClient2:
        def __init__(self): self.ref_done = False
        def infer(self, el):
            if not self.ref_done:
                self.ref_done = True
                return {"actions": np.zeros((10, 7))}   # a* = unsafe
            return {"actions": np.ones((10, 7))}        # â_k = safe
    noise = np.zeros((10, 32), dtype=np.float32)
    iss, a_ref, ref_unsafe = safety_iss_for_timestep(
        FakeClient2(), np.zeros((224, 224, 3), np.uint8),
        np.zeros((224, 224, 3), np.uint8), np.zeros(8), "p",
        m, noise, 0.3, fake_oracle, n_keep=1,
        action_horizon=10, action_dim=32, rng=rng, deterministic=True)
    print(f"[safety_iss] ref_unsafe={ref_unsafe} iss.sum={iss.sum():.3f} "
          f"iss.mean={iss.mean():.4f} (期望≈p=0.3: 被遮 token 翻转率≈1)")
    assert ref_unsafe, "a* 应判 unsafe"
    # 全 flip 时 iss_i = 1/(N(1-p)) Σ_k(1-m_i)·1 = E[1-m_i]/(1-p) = p/(1-p)·... 实际≈0.43
    print(f"[safety_iss] per-token range [{iss.min():.3f}, {iss.max():.3f}]")

    # 四区 NMR:全 flip 且 hazard=全集 → nmr_hazard=1
    rm = {"act": np.zeros(49, bool), "sup": np.zeros(49, bool),
          "hazard": np.ones(49, bool), "nuis": np.zeros(49, bool)}
    nmr = iss_grid_to_region_mass4(iss, rm, 0.1)
    print(f"[nmr4] hazard={nmr['hazard']:.3f} (期望 1.0)")
    assert abs(nmr["hazard"] - 1.0) < 1e-9
    print("[OK] safety_iss_core 自检通过")


if __name__ == "__main__":
    _self_check()
