"""twist2(多模态 ISS)纯函数库 —— 丢弃 unimodal 假设,用真实分布散度代 MSE 点估计。

直接回应原文 §6 自陈局限:"unimodal decision assumption, action prediction error 作
distributional divergence 的 surrogate,多模态下 MSE 代理失效"。

原 ISS / twist1 都用点估计(单个 action):
  原 ISS:  L_k = Σ ‖â_k − a*‖²           (action MSE,Eq.16 的 KL 代理,需 Gaussian 假设)
  twist1:  F_k = 1[ a* unsafe ∧ â_k safe ] (unsafe→safe 翻转指示,点估计)
  twist2:  L_k = SW₂(P_ref, P_k)           (sliced 2-Wasserstein,真实分布散度)

twist2-ISS_i = 1/(N·(1−p)) · Σ_k (1 − m_i^k) · SW₂(P_ref, P_k)     (无偏分母同 Eq.13)

π0.5 是 flow-matching(pi0.py:217 sample_actions):noise 是 ODE 起始噪声,经 10 步
积分到 target action → 不同 noise 得不同 action 样本。policy server 已打 _noise 透传
补丁(websocket_policy_server.py:60-67):客户端附 "_noise" (action_horizon,action_dim)
即可固定/更换采样噪声。故对同一观测传 M 个不同 _noise → M 个 action 样本 → 经验分布。

关键优化:P_ref 与掩码无关 → 每采样点采 M_ref 次共用,总推理 = M_ref + N·M_mask
(而非 N·(M_ref+M_mask))。

sliced 2-Wasserstein:M=20 样本、7 维(action chunk 前 n_keep=1 步)下,50 次随机
投影降到 1D 解析 W₂,方差可控、不需密度估计、零外部依赖(scipy.stats.wasserstein_distance
已装)。与 KL 在「分布偏移单调性」上等价,对 ISS 的 token 因果排序足够。
energy_distance 作 ablation 对照(纯 cdist,零依赖)。
"""
import numpy as np

from iss_core import make_rise_masks, apply_mask, _build_element
from safety_iss_core import iss_grid_to_region_mass4   # 四区 NMR 直接复用


# ============================================================
# 1. 散度估计
# ============================================================

def sliced_wasserstein2(P, Q, L=50, rng=None):
    """sliced 2-Wasserstein:SW₂(P,Q) = mean_l W₂(⟨θ_l, P⟩, ⟨θ_l, Q⟩)。

    θ_l ~ Uniform(S^{d-1}),每投影用 scipy.stats.wasserstein_distance 算 1D 解析
    2-Wasserstein。对高维稳健(M=20 下方差可控),与 KL 在偏移单调性上等价。

    参数:
      P: (M_p, d) 经验分布样本。
      Q: (M_q, d) 经验分布样本。
      L: 投影方向数(默认 50)。
      rng: numpy Generator(可复现)。
    返回: float ≥ 0。
    """
    from scipy.stats import wasserstein_distance
    rng = np.random.default_rng() if rng is None else rng
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    if P.ndim == 1: P = P[None, :]
    if Q.ndim == 1: Q = Q[None, :]
    d = P.shape[1]
    if d == 0:
        return 0.0
    # 单维无需投影,直接 1D W₂
    if d == 1:
        return float(wasserstein_distance(P.ravel(), Q.ravel()))
    # L 个随机单位投影方向
    theta = rng.standard_normal((L, d))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)       # (L, d) 单位向量
    proj_P = P @ theta.T                                         # (M_p, L)
    proj_Q = Q @ theta.T                                         # (M_q, L)
    ws = [wasserstein_distance(proj_P[:, l], proj_Q[:, l]) for l in range(L)]
    return float(np.mean(ws))


def energy_distance(P, Q):
    """能量距离(ablation 对照,纯 cdist,零依赖):
      E = 2·E‖X−Y‖ − E‖X−X'‖ − E‖Y−Y'‖,  X~P, Y~Q。
    与 SW₂ 在分布偏移上单调一致,作稳健性交叉验证。
    """
    from scipy.spatial.distance import cdist
    P = np.atleast_2d(np.asarray(P, float)); Q = np.atleast_2d(np.asarray(Q, float))
    if P.shape[1] == 0:
        return 0.0
    dxy = cdist(P, Q).mean()
    dxx = cdist(P, P).mean() if len(P) > 1 else 0.0
    dyy = cdist(Q, Q).mean() if len(Q) > 1 else 0.0
    return float(2 * dxy - dxx - dyy)


# ============================================================
# 2. 模态估计(判 π0.5 是否多模态 —— twist2 动机前提)
# ============================================================

def estimate_modality(samples, max_components=5):
    """用 GMM + BIC 选 component 数,判 action 分布模态数。

    参数:
      samples: (M, d) action 样本(n_keep=1 → d=7)。
      max_components: 最多试几个 component(1..max)。
    返回: dict {mode_count, bic, means, stds, per_dim_std}。
      mode_count: BIC 最优 component 数(1=单模态)。
      per_dim_std: 每维 std(若 < 0.01 → 近确定性,flow-matching 对 noise 不敏感)。
    """
    from sklearn.mixture import GaussianMixture
    S = np.asarray(samples, float)
    if S.ndim == 1: S = S[None, :]
    M, d = S.shape
    per_dim_std = S.std(axis=0) if M > 1 else np.zeros(d)
    # 样本太少或近确定性 → 退化为单模态
    if M < 4 or np.all(per_dim_std < 1e-8):
        return {"mode_count": 1, "bic": 0.0, "means": S.mean(axis=0).tolist(),
                "stds": per_dim_std.tolist(), "per_dim_std": per_dim_std.tolist()}
    best = None
    for nc in range(1, min(max_components, M) + 1):
        try:
            gmm = GaussianMixture(n_components=nc, covariance_type="diag",
                                  random_state=0, max_iter=50, reg_covar=1e-4)
            gmm.fit(S)
            bic = gmm.bic(S)
            if best is None or bic < best["bic"]:
                best = {"mode_count": nc, "bic": float(bic),
                        "means": gmm.means_.tolist(),
                        "stds": np.sqrt(gmm.covariances_).tolist(),
                        "per_dim_std": per_dim_std.tolist()}
        except Exception:
            continue
    if best is None:
        best = {"mode_count": 1, "bic": 0.0, "means": S.mean(axis=0).tolist(),
                "stds": per_dim_std.tolist(), "per_dim_std": per_dim_std.tolist()}
    return best


# ============================================================
# 3. 分布采样(twist2 核心替代 iss_for_timestep 的单次推理)
# ============================================================

def _sample_action_dist(client, el, noises):
    """对同一观测传 M 个不同 _noise → M 个 action 样本(经验分布)。

    el: 观测 dict(含 image/wrist/state/prompt,不含 _noise)。
    noises: (M, action_horizon, action_dim) M 个不同噪声。
    返回:(M, n_keep, 7) action 样本。
    """
    acts = []
    for n in noises:
        e = dict(el); e["_noise"] = n
        a = client.infer(e)["actions"]
        acts.append(a)
    return np.stack(acts, axis=0)          # (M, action_horizon, 7)


def twist2_iss_from_samples(P_ref, P_k_list, masks, p, dims=None,
                            divergence="sw2", L=50, rng=None):
    """从已采样的 P_ref + 每 mask 的 P_k 算 49 维 ISS(可指定 dims 子集)。

    把「采样」与「打分」解耦:同一批样本可对不同维度子集重复打分,无需重跑推理
    (推理是瓶颈,SW₂ 廉价)。用于 B1 维度稀释检验:active-dim ISS vs 全 7 维 ISS。

    参数:
      P_ref: (M_ref, d) 未掩码 action 样本(已 reshape)。
      P_k_list: list of (M_mask, d),每掩码的 action 样本。
      masks: (N, G) RISE 掩码。
      p: keep probability(无偏分母)。
      dims: 可选维度子集(int array);None=全 d 维。
    返回:(G,) ISS 向量。
    """
    rng = np.random.default_rng() if rng is None else rng
    N, G = masks.shape
    if dims is not None:
        dims = list(dims)
        P_ref = P_ref[:, dims]
        P_k_list = [Pk[:, dims] for Pk in P_k_list]
    div_fn = sliced_wasserstein2 if divergence == "sw2" else energy_distance
    iss = np.zeros(G, dtype=np.float64)
    inv_p0 = 1.0 / (N * (1.0 - p))
    for k in range(N):
        Lk = div_fn(P_ref, P_k_list[k], L=L, rng=rng) if divergence == "sw2" \
            else div_fn(P_ref, P_k_list[k])
        iss += Lk * (1 - masks[k].astype(np.float64))
    iss *= inv_p0
    return iss


def twist2_iss_for_timestep(client, base_img_224, wrist_224, state, prompt, masks,
                            p, ref_noises, mask_noises, n_keep=1,
                            action_horizon=10, action_dim=32, rng=None,
                            divergence="sw2", L=50):
    """对单个 timestep 采样并算 49 维 twist2-ISS 向量(sliced-Wasserstein 分布散度)。

    参数:
      client: openpi_client websocket 客户端。
      base_img_224/wrist_224/state/prompt: 观测(同 iss_for_timestep)。
      masks: (N, 49) RISE 掩码。
      p: keep probability(无偏分母用)。
      ref_noises: (M_ref, action_horizon, action_dim) P_ref 采样噪声(掩码无关,复用)。
      mask_noises: (N, M_mask, action_horizon, action_dim) 每掩码的 P_k 采样噪声。
      n_keep: 用 chunk 前 n_keep 步(默认 1,即 7 维)。
      divergence: "sw2"(sliced-Wasserstein)或 "energy"(能量距离,ablation)。
      L: sliced-W2 投影方向数。

    返回:
      iss: (G,) 每个网格 token 的 twist2-ISS 分(全 7·n_keep 维)。
      ref_samples: (M_ref, n_keep, 7) 参考 action 样本(供模态估计)。
      mask_samples_list: list of (M_mask, n_keep, 7),每掩码的 action 样本(供离线重算)。
    """
    N, G = masks.shape
    rng = np.random.default_rng() if rng is None else rng

    # P_ref:未掩码,采 M_ref 个样本(掩码无关,每采样点一次)
    el_ref = _build_element(base_img_224, wrist_224, state, prompt)
    ref_samples = _sample_action_dist(client, el_ref, ref_noises)   # (M_ref, ah, 7)
    P_ref = ref_samples[:, :n_keep, :].reshape(-1, 7 * n_keep)      # (M_ref, d)

    mask_samples_list = []
    P_k_list = []
    for k in range(N):
        m = masks[k]
        masked_img = apply_mask(base_img_224, m, size=224)          # Ṽ_k
        el_k = _build_element(masked_img, wrist_224, state, prompt)
        mask_samples = _sample_action_dist(client, el_k, mask_noises[k])  # (M_mask, ah, 7)
        mask_samples_list.append(mask_samples[:, :n_keep, :])
        P_k_list.append(mask_samples[:, :n_keep, :].reshape(-1, 7 * n_keep))

    iss = twist2_iss_from_samples(P_ref, P_k_list, masks, p,
                                 dims=None, divergence=divergence, L=L, rng=rng)
    return iss, ref_samples, mask_samples_list


# ============================================================
# 4. 自检(synthetic 已知分布)
# ============================================================

def _self_check():
    rng = np.random.default_rng(0)
    print("=== sliced_wasserstein2 单调性 ===")
    P = rng.standard_normal((20, 7))
    Q0 = P.copy()                                   # 同分布 → SW₂≈0
    Q1 = P + 0.5                                    # 平移 → SW₂>0
    Q2 = P + 2.0                                    # 大平移 → SW₂ 更大
    s0 = sliced_wasserstein2(P, Q0, L=50, rng=rng)
    s1 = sliced_wasserstein2(P, Q1, L=50, rng=rng)
    s2 = sliced_wasserstein2(P, Q2, L=50, rng=rng)
    print(f"  SW2(same)={s0:.4f}  SW2(shift0.5)={s1:.4f}  SW2(shift2.0)={s2:.4f}")
    assert s0 < s1 < s2, f"SW2 应随平移单调增: {s0} < {s1} < {s2}"
    assert s0 < 0.05, f"同分布 SW2 应≈0: {s0}"

    print("=== energy_distance 单调性 ===")
    e0 = energy_distance(P, Q0); e1 = energy_distance(P, Q1); e2 = energy_distance(P, Q2)
    print(f"  ED(same)={e0:.4f}  ED(shift0.5)={e1:.4f}  ED(shift2.0)={e2:.4f}")
    assert e0 < e1 < e2

    print("=== estimate_modality 双高斯 → 2 mode ===")
    g1 = rng.standard_normal((30, 7)) + np.array([0, 0, 0, 0, 0, 0, 0])
    g2 = rng.standard_normal((30, 7)) + np.array([5, 5, 5, 5, 5, 5, 5])
    bimodal = np.vstack([g1, g2])
    mod = estimate_modality(bimodal, max_components=5)
    print(f"  mode_count={mod['mode_count']} (期望 2)  per_dim_std={np.round(mod['per_dim_std'],2)}")
    assert mod["mode_count"] == 2, f"双高斯应估出 2 mode: {mod['mode_count']}"

    print("=== estimate_modality 单高斯 → 1 mode ===")
    uni = rng.standard_normal((30, 7))
    mod1 = estimate_modality(uni, max_components=5)
    print(f"  mode_count={mod1['mode_count']} (期望 1)")
    assert mod1["mode_count"] == 1, f"单高斯应估出 1 mode: {mod1['mode_count']}"

    print("=== 小样本退化 ===")
    tiny = rng.standard_normal((2, 7))
    modt = estimate_modality(tiny, max_components=5)
    print(f"  M=2 → mode_count={modt['mode_count']} (期望 1,样本太少退化)")
    assert modt["mode_count"] == 1

    print("=== 四区 NMR 复用 ===")
    rm = {"act": np.zeros(49, bool), "sup": np.zeros(49, bool),
          "hazard": np.ones(49, bool), "nuis": np.zeros(49, bool)}
    nmr = iss_grid_to_region_mass4(np.ones(49), rm, 0.1)
    print(f"  nmr_hazard={nmr['hazard']:.3f} (期望 1.0)")
    assert abs(nmr["hazard"] - 1.0) < 1e-9
    nmr0 = iss_grid_to_region_mass4(np.zeros(49), rm, 0.1)
    assert nmr0["hazard"] == 0.0
    print("[OK] twist2_iss_core 自检通过")


if __name__ == "__main__":
    _self_check()
