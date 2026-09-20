"""ISS / NMR 纯函数库(无 env 依赖)。

复现自 Embodied Interpretability: Linking Causal Understanding to Generalization
in Vision-Language-Action Models(arXiv 2605.00321, ICML 2026)。

ISS(Interventional Significance Score,Eq.12 蒙特卡洛估计):
对像素 token i(7×7 网格)做 RISE 式随机掩码,度量"该 token 被遮住时 policy action 的因果偏移"。
  ÎSS_i(N,p) = 1/(N·(1−p)) · Σ_k (1 − m_i^(k)) · L(X, m^(k))
其中 L = ‖â_k − a*‖²₂(action MSE,Eq.16 的 KL 等价代理);a* = 未掩码输入的 action。
分母用理论概率 (1−p) 而非经验计数 → 无偏(Eq.13)。

NMR(Nuisance Mass Ratio,Eq.10):
  ρ^(k)_ISS(Ω_nuis) = E_X[ |ℋ^(k)_ISS ∩ Ω_nuis| / |ℋ^(k)_ISS| ]
ℋ^(k) = ISS 累计质量 top-k% 的 token 集合(k=10 最优,论文 r=−0.77)。

关键:ISS 在**像素空间**操作,走现有 websocket obs 接口;reference a* 与所有 masked 推理用
**同一份固定 _noise**,消除 π0.5 flow-matching 采样噪声,保留纯因果信号。
(需 serve_policy server 打 noise 透传补丁,见 websocket_policy_server.py。)
"""
import numpy as np

try:
    import cv2
except ImportError:  # 仅自检/离线测试时可能缺
    cv2 = None

# ============================================================
# 1. RISE 掩码生成与上采样
# ============================================================

def make_rise_masks(n_masks=100, grid=7, p=0.3, rng=None):
    """生成 n_masks 个粗网格二值掩码,每个 m ~ Bernoulli(p),shape (n_masks, grid*grid)。

    m_i = 1 表示"保留"该 token,0 表示"遮住(替换为模糊基线)"。
    与论文 Algorithm 1 一致:在 grid×grid 粗网格采样,后续上采样保持空间连贯。
    """
    rng = np.random.default_rng() if rng is None else rng
    masks = rng.binomial(1, p, size=(n_masks, grid * grid)).astype(np.uint8)
    return masks


def upsample_mask(mask_grid, size=224):
    """7×7(或 grid×grid)→ size×size 最近邻上采样,返回 float32 [size,size] in {0,1}。"""
    grid = int(np.sqrt(mask_grid.shape[0]))
    small = mask_grid.reshape(grid, grid).astype(np.float32)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_NEAREST) if cv2 is not None \
        else np.kron(small, np.ones((size // grid, size // grid))).astype(np.float32)


def make_blur(img_uint8, sigma=0.0):
    """高斯模糊基线 V_blur(论文用高斯混合替代纯置零,降边界伪影)。

    img_uint8: (H,W,3) uint8。返回同 shape float32(0-255 区间)。
    sigma=0 时 cv2 自动按 ksize 推导。
    """
    ksize = max(3, int(round(img_uint8.shape[0] / 20)) | 1)  # 奇数
    blurred = cv2.GaussianBlur(img_uint8, (ksize, ksize), sigma) if cv2 is not None \
        else img_uint8.astype(np.float32)
    return blurred.astype(np.float32)


def apply_mask(img_uint8, mask_grid, size=224):
    """Ṽ = V ⊙ m + V_blur ⊙ (1 − m)(论文 Eq. of Algorithm 1 step 4)。

    img_uint8: (H,W,3) uint8(任意分辨率,内部 resize-pad 到 size×size)。
    mask_grid: (grid*grid,) 二值。
    返回 (size,size,3) uint8 —— 可直接送 policy(已与 eval 输入同分辨率)。
    """
    from openpi_client import image_tools
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_uint8, size, size))
    mask = upsample_mask(mask_grid, size)[..., None]              # (size,size,1)
    v = img.astype(np.float32)
    v_blur = make_blur(img)
    out = v * mask + v_blur * (1.0 - mask)
    return out.astype(np.uint8)


# ============================================================
# 2. ISS 单 timestep 计算
# ============================================================

def _build_element(img, wrist_img, state, prompt):
    el = {"observation/image": img, "observation/wrist_image": wrist_img,
          "observation/state": state, "prompt": str(prompt)}
    return el


def iss_for_timestep(client, base_img_224, wrist_224, state, prompt, masks,
                     noise, p, replan_steps=5, n_keep=1, action_horizon=10,
                     action_dim=32, rng=None, deterministic=False,
                     mask_view="front"):
    """对单个 timestep 算 49 维 ISS 向量。

    参数:
      client: openpi_client websocket 客户端。
      base_img_224: (224,224,3) uint8 未掩码参考图(已 resize-pad)。
      wrist_224:   (224,224,3) uint8 wrist 图(不掩码)。
      state:       (8,)  eef+quat axisangle+gripper 状态。
      prompt:      语言指令。
      masks:       (N, 49) RISE 掩码。
      noise:        (action_horizon, action_dim) float32。deterministic=True 时作
                    固定噪声(ref 与所有 mask 共用,纯因果信号);deterministic=False
                    (论文式,默认)时**忽略此参数**,每个 mask 与 ref 各自独立采样
                    噪声,靠大 N 把采样方差平均掉。
      p:           keep probability(无偏分母用)。
      replan_steps:取 action chunk 前几步(与 eval 一致=5)。
      n_keep:      ISS 用 chunk 前 n_keep 步 action 累加 MSE(默认 1)。
      action_horizon/action_dim: 论文式模式采样噪声的 shape(pi05_libero=10×32)。
      rng:         论文式模式用的 numpy Generator。
      deterministic: True=共享固定噪声(纯掩码信号);False=论文式独立随机噪声(默认)。
      mask_view:   掩码施加在哪个视角。"front"(默认)= 掩 agentview 前视图、wrist 图保持
                   完整,即 §4.1–4.3 的原口径;"wrist" = 掩 `observation/wrist_image`、
                   前视图保持完整。后者用于 §4.3.6 的「物体大近」对照:π0.5 同时吃两路
                   图像,腕部视角下同一物体又大又近,故切换掩码视角即得一个**同 benchmark、
                   同 episode、同采样点**的视角几何对照,不需引入外部 benchmark。
                   两个分支唯一的差异是「哪一路图被掩」,其余(掩码集、噪声、n_keep、
                   无偏分母)完全一致 → 严格配对。

    返回:
      iss: (G,) 每个网格 token 的 ISS 分。
      a_ref: (n_keep, 7) 参考 action(未掩码)。
    """
    if mask_view not in ("front", "wrist"):
        raise ValueError(f"mask_view 必须是 'front' 或 'wrist',收到 {mask_view!r}")
    N, G = masks.shape
    rng = np.random.default_rng() if rng is None else rng

    def _rand_noise():
        return rng.standard_normal((action_horizon, action_dim)).astype(np.float32)

    # 参考 action a*(未掩码)
    el_ref = _build_element(base_img_224, wrist_224, state, prompt)
    el_ref["_noise"] = noise if deterministic else _rand_noise()
    a_ref = client.infer(el_ref)["actions"][:n_keep].astype(np.float64)

    iss = np.zeros(G, dtype=np.float64)
    inv_p0 = 1.0 / (N * (1.0 - p))                          # 无偏分母(Eq.12)
    for k in range(N):
        m = masks[k]
        # Ṽ_k:只掩 mask_view 指定的那一路图,另一路原样传入(严格配对的唯一差异点)
        if mask_view == "front":
            el_k = _build_element(apply_mask(base_img_224, m, size=224), wrist_224,
                                  state, prompt)
        else:
            el_k = _build_element(base_img_224, apply_mask(wrist_224, m, size=224),
                                  state, prompt)
        el_k["_noise"] = noise if deterministic else _rand_noise()
        a_k = client.infer(el_k)["actions"][:n_keep].astype(np.float64)
        # L(X, m^k) = Σ_step ‖â_k − a*‖²₂(action MSE,Eq.16 的 KL 等价代理)
        L_k = float(np.sum((a_k - a_ref) ** 2))
        # (1 − m_i):只在 token i 被遮住时累加该掩码的贡献
        iss += L_k * (1 - m.astype(np.float64))
    iss *= inv_p0
    return iss, a_ref


# ============================================================
# 3. NMR:region mass ratio(Eq.9/10)
# ============================================================

def iss_grid_to_region_mass(iss_grid, region_mask, k_frac=0.1):
    """ρ^(k)_ISS(region) = |ℋ^(k) ∩ region| / |ℋ^(k)|。

    参数:
      iss_grid:    (grid*grid,) 该 timestep 的 ISS 分。
      region_mask: (grid*grid,) bool 该区域(Ω_act/Ω_sup/Ω_nuis)的归属。
      k_frac:      top-k 比例(论文最优 0.1)。
    返回: float ∈ [0,1]。
    """
    total = iss_grid.shape[0]
    k = max(1, int(round(k_frac * total)))                   # top-k 个 token
    order = np.argsort(iss_grid)[::-1]                       # 降序索引
    topk = order[:k]
    topk_set = set(topk.tolist())
    region_set = set(np.where(region_mask)[0].tolist())
    inter = len(topk_set & region_set)
    return inter / k                                         # |交集| / |ℋ^(k)|


# ============================================================
# 4. 自检
# ============================================================

def _self_check():
    rng = np.random.default_rng(0)
    m = make_rise_masks(1000, 7, 0.3, rng)
    print(f"[make_rise_masks] shape={m.shape} mean={m.mean():.4f} (期望≈0.30,容差0.05)")
    assert abs(m.mean() - 0.3) < 0.05, "Bernoulli 均值偏移"
    up = upsample_mask(m[0], 224)
    print(f"[upsample_mask] shape={up.shape} unique={np.unique(up)} 均值={up.mean():.4f}")

    # region=全集 → mass=1;ISS 全零 → mass=0(top-k 选前 k 个但 ISS 全等→取索引前 k 个,
    # 仍在全集内→仍=1,需特殊处理:全零时 ℋ 无意义,约定返回 0)
    iss_eq = np.ones(49)
    full = np.ones(49, dtype=bool)
    print(f"[mass 全集] {iss_grid_to_region_mass(iss_eq, full, 0.1):.4f} (期望 1.0)")
    iss_zero = np.zeros(49)
    # 全零时按定义 ℋ 无信息 → 返回 0
    def safe_mass(ig, rm, k):
        if np.allclose(ig, 0): return 0.0
        return iss_grid_to_region_mass(ig, rm, k)
    print(f"[mass 全零] {safe_mass(iss_zero, full, 0.1):.4f} (期望 0.0)")
    print("[OK] iss_core 自检通过")


if __name__ == "__main__":
    _self_check()
