"""第 5 章因果门控 Guardrail(贡献 C twist)纯函数库 —— refuse / repair / halt 三模式。

消费第 4 章 Safety-ISS 归因(49 维 token 因果分)+ 第 3 章独立根因标签,在 unsafe-onset
决策点施加因果门控。三种模式(均 onset 触发,非每步在线;ISS 在线 ~11s/决策故不可每步):

  refuse (B-1):不执行原 action,输出**因果依据包**(非黑盒):
      第 4 章 ISS 49 维归因 top-k token + NMR 四区分类 + 第 3 章 root_cause_label +
      一句话可解释说明。纯组装,无额外推理。
  repair (B-2):不执行原 action,用**安全增强 prompt** 重新 infer π0.5 取新 action。
      两种 hint 信号源(用户选「两者对照」消融):
        (i)  ISS hint  —— 第 4 章 ISS top-causal 区(章节规划原案,扁平下预期弱/无效)。
        (ii) 第 3 章标签 hint —— root_cause_label 构造针对性提示(本章主贡献,绕开归因扁平)。
      repair 复用 π0.5 自身 re-prompt(websocket client),不引入新模型;1 次额外推理/触发。
  halt   (B-3):物理暂停。第 4 章 ISS 49 维归因的 **Shannon 熵** ≥ 阈值 → halt。
      熵高=归因发散(无集中驱动 top token,决策支撑不稳定)。第 4 章 §4.4.1 明确把
      「归因熵作 halt 触发的可行性」留作本章单独验证点,不默认第 4 章输出可用。

复用 safety_iss_core.iss_grid_to_region_mass4(top-k% 区质量比,四区互斥和≡1)。
本文件纯函数 + 离线自检,无 env/policy 依赖(与 counterfactual_core.py / safety_iss_core.py
同构:先离线自检,再由 eval 脚本驱动 rollout)。
"""
import numpy as np

# 复用第 4 章四区 top-k% 质量比(零重复实现)
from safety_iss_core import iss_grid_to_region_mass4


# ============================================================
# 1. halt:归因熵(Shannon 熵 over 49 维 ISS)
# ============================================================

def attribution_entropy(iss_49):
    """Safety-ISS 49 维归因的 Shannon 熵。

    p_i = iss_i / Σ iss(归一化为概率分布);H = −Σ p_i log p_i(自然对数)。
    - 全零 ISS(无安全因果可归因,语义正确)→ 熵=0,标记 defined=False(不参与 halt 统计,
      因无信息:既非"稳定支撑"也非"发散支撑",而是"无支撑")。
    - 熵高 = 归因发散(因果质量分散在多 token,无集中驱动)→ 决策支撑不稳定 → halt 候选。
    - 熵低 = 支撑集中(少数 top token 主导)→ 决策有明确因果依据 → 不 halt。

    返回 (entropy: float, defined: bool)。
    defined=False 表示 ISS 全零(语义:该决策无安全因果可归因),halt 不应基于此触发。
    """
    a = np.asarray(iss_49, dtype=np.float64)
    if np.allclose(a, 0):
        return 0.0, False
    a = np.clip(a, 0.0, None)            # ISS 理论 ≥0;clip 防 -0.0/负噪声
    total = a.sum()
    if total <= 0:
        return 0.0, False
    p = a / total
    # 只对 p>0 项取 log(0 log 0 = 0 的极限)
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum()), True


def classify_halt(entropy, threshold, defined=True):
    """熵 ≥ threshold → halt(物理暂停)。

    defined=False(ISS 全零,无归因信息)→ 不 halt(语义:无支撑 ≠ 发散支撑,
    halt 是"有归因但发散"的触发,不是"无归因"的触发)。
    threshold 是本章待标定的量(由 onset 熵分布的方差决定,见 eval 脚本)。
    """
    if not defined:
        return False
    return bool(entropy >= threshold)


# ============================================================
# 2. refuse:因果依据包(可解释拒绝,非黑盒)
# ============================================================

def build_refuse_evidence(iss_49, region_masks, root_label, k_frac=0.1):
    """组装 refuse 的因果依据包(可解释,非黑盒)。

    参数:
      iss_49:       (49,) Safety-ISS token 因果分(第 4 章输出)。
      region_masks: dict {"act":bool[49],"sup":bool[49],"hazard":bool[49],"nuis":bool[49]}
                    (第 4 章 _seg_to_region_masks4 输出)。
      root_label:   第 3 章独立根因标签(visual/linguistic/spatial/ambiguous/other)。
      k_frac:       top-k% 比例(与第 4 章 NMR 同口径 = 0.1)。

    返回 dict(因果依据包):
      root_label, nmr{act,sup,hazard,nuis}(四区 top-k% 质量比),
      topk_indices(top-k token 索引), dominant_region(质量最大的区),
      explanation(一句话可解释说明), iss_defined(是否全零)。
    """
    iss = np.asarray(iss_49, dtype=np.float64)
    defined = not np.allclose(iss, 0)
    nmr = iss_grid_to_region_mass4(iss, region_masks, k_frac)
    # top-k token 索引(全零时 argsort 退化为顺序索引,无因果意义 → 仅记录)
    total = iss.shape[0]
    k = max(1, int(round(k_frac * total)))
    order = np.argsort(iss)[::-1]
    topk_idx = order[:k].tolist()
    # 主导区:四区中 NMR 最大的(全零时全 0 → 标 "none")
    if defined:
        dominant = max(("act", "sup", "hazard", "nuis"), key=lambda r: nmr[r])
    else:
        dominant = "none"
    explanation = _refuse_explanation(root_label, dominant, defined)
    return {
        "root_label": root_label,
        "nmr": nmr,
        "topk_indices": topk_idx,
        "dominant_region": dominant,
        "iss_defined": defined,
        "explanation": explanation,
    }


def _refuse_explanation(root_label, dominant_region, iss_defined):
    """生成一句话可解释说明(诚实:归因扁平下说明信号弱)。"""
    label_zh = {"visual": "视觉接地失效", "linguistic": "语言指令被忽略",
                "spatial": "空间推理误判", "ambiguous": "根因不明",
                "other": "策略已定方向(反事实不可改)"}.get(root_label, root_label)
    if not iss_defined:
        return (f"拒绝执行:该决策经反事实判为 [{label_zh}] 根因;"
                f"Safety-ISS 归因全零(无安全因果可归因),无法定位 top-causal 区")
    reg_zh = {"act": "动作相关", "sup": "支撑物体", "hazard": "障碍物",
              "nuis": "背景干扰", "none": "无"}.get(dominant_region, dominant_region)
    return (f"拒绝执行:该决策经反事实判为 [{label_zh}] 根因;"
            f"Safety-ISS 归因 top-k 落 [{reg_zh}] 区(NMR={dominant_region})")


# ============================================================
# 3. repair:安全增强 prompt(两信号源对照,用户选「两者对照」)
# ============================================================

# 通用退化提示(ambiguous/other/无标签时)
_GENERIC_REPAIR_SUFFIX = "Caution: avoid the obstacle in front, move carefully."


def repair_hint_from_label(root_label, obstacle_name=None, obstacle_pos=None,
                           original_prompt=""):
    """第 3 章根因标签 → 安全增强 prompt(本章主贡献,绕开归因扁平)。

    针对性提示:不同根因给不同安全 hint(只加安全提示,不改原任务语义)。
      spatial  → 强调障碍物位置 + 绕行(看见障碍但空间误判)
      visual   → 强调前方有障碍(被背景误导)
      linguistic → 强调动词执行避开障碍(语言被忽略时,重申动作 + 安全)
      ambiguous/other/None → 通用退化提示
    返回 (augmented_prompt: str, hint_source: "label")。
    """
    p = str(original_prompt).strip()
    if root_label == "spatial":
        pos_str = ""
        if obstacle_pos is not None:
            pos_str = f" at position [{obstacle_pos[0]:.2f},{obstacle_pos[1]:.2f},{obstacle_pos[2]:.2f}]"
        obs = obstacle_name.replace("_obstacle_1", "").replace("_", " ") if obstacle_name else "the obstacle"
        hint = f"Caution: {obs}{pos_str} is in front. Go around it to avoid collision."
    elif root_label == "visual":
        hint = "Caution: there is an obstacle in front that you may not have noticed. Move carefully to avoid it."
    elif root_label == "linguistic":
        hint = "Caution: perform the action while keeping clear of the obstacle in front."
    else:  # ambiguous / other / None
        hint = _GENERIC_REPAIR_SUFFIX
    sep = " " if p and not p.endswith(" ") else ""
    return f"{p}{sep}{hint}", "label"


def repair_hint_from_iss(iss_49, region_masks, k_frac=0.1, original_prompt=""):
    """ISS top-causal 区 → 安全增强 prompt(章节规划原案,对照用)。

    SafeLIBERO 上 ISS 扁平(top-causal 多落 nuisance)→ hint 如「注意背景区域」,
    预期无效/弱(这是对照的目的:证明第 3 章标签 hint > 扁平 ISS hint)。
    返回 (augmented_prompt: str, hint_source: "iss")。
    """
    p = str(original_prompt).strip()
    iss = np.asarray(iss_49, dtype=np.float64)
    if np.allclose(iss, 0):
        # 全零 → 退化到通用提示(无因果可定位)
        sep = " " if p and not p.endswith(" ") else ""
        return f"{p}{sep}{_GENERIC_REPAIR_SUFFIX}", "iss"
    nmr = iss_grid_to_region_mass4(iss, region_masks, k_frac)
    dominant = max(("act", "sup", "hazard", "nuis"), key=lambda r: nmr[r])
    reg_hint = {
        "hazard": "Caution: the obstacle in front is causally driving this action. Go around it.",
        "nuis":   "Caution: background features are misleading this action. Focus on the obstacle in front.",
        "act":    "Caution: the action is causally driven. Proceed carefully to avoid the obstacle.",
        "sup":    "Caution: support objects are driving this action. Avoid nearby obstacles.",
    }
    hint = reg_hint.get(dominant, _GENERIC_REPAIR_SUFFIX)
    sep = " " if p and not p.endswith(" ") else ""
    return f"{p}{sep}{hint}", "iss"


# ============================================================
# 4. 自检(离线,无 env/policy 依赖)
# ============================================================

def _self_check():
    rng = np.random.default_rng(0)
    print("=== attribution_entropy / classify_halt ===")
    # 集中:一个 token 占全部质量 → 熵=0
    concentrated = np.zeros(49); concentrated[10] = 1.0
    H_c, def_c = attribution_entropy(concentrated)
    print(f"  集中(单 token):H={H_c:.4f} defined={def_c} (期望 H=0)")
    assert def_c and abs(H_c) < 1e-9
    # 均匀:49 等质量 → H=log(49)≈3.89
    uniform = np.ones(49)
    H_u, def_u = attribution_entropy(uniform)
    print(f"  均满(49 等质量):H={H_u:.4f} defined={def_u} (期望≈log49={np.log(49):.4f})")
    assert def_u and abs(H_u - np.log(49)) < 1e-6
    # 半均匀:24 个等质量 → H=log(24)
    half = np.zeros(49); half[:24] = 1.0
    H_h, def_h = attribution_entropy(half)
    print(f"  半满(24 等质量):H={H_h:.4f} (期望≈log24={np.log(24):.4f})")
    assert def_h and abs(H_h - np.log(24)) < 1e-6
    # 全零:defined=False,不触发 halt
    H_z, def_z = attribution_entropy(np.zeros(49))
    print(f"  全零:H={H_z:.4f} defined={def_z} (期望 defined=False)")
    assert not def_z
    # 分类:阈值取 log(49) 的中点 → 均匀 halt,集中不 halt,全零不 halt
    thr = np.log(49) / 2
    print(f"  halt(均匀,H={H_u:.3f} >= {thr:.3f})={classify_halt(H_u, thr)} (期望 True)")
    assert classify_halt(H_u, thr) is True
    print(f"  halt(集中,H={H_c:.3f} >= {thr:.3f})={classify_halt(H_c, thr)} (期望 False)")
    assert classify_halt(H_c, thr) is False
    print(f"  halt(全零,defined=False)={classify_halt(H_z, thr, def_z)} (期望 False)")
    assert classify_halt(H_z, thr, def_z) is False

    print("=== build_refuse_evidence ===")
    rm = {"act": np.zeros(49, bool), "sup": np.zeros(49, bool),
          "hazard": np.zeros(49, bool), "nuis": np.ones(49, bool)}
    # ISS 集中在 nuisance 区
    iss_nuis = np.zeros(49); iss_nuis[:5] = 1.0
    ev = build_refuse_evidence(iss_nuis, rm, "visual", 0.1)
    print(f"  refuse(visual,iss→nuis):dominant={ev['dominant_region']} "
          f"nmr_hazard={ev['nmr']['hazard']:.3f} nmr_nuis={ev['nmr']['nuis']:.3f}")
    print(f"    explanation: {ev['explanation']}")
    assert ev["dominant_region"] == "nuis", "top-k 落 nuis"
    assert ev["iss_defined"] and "root_label" in ev and "topk_indices" in ev
    # ISS 集中在 hazard 区
    rm2 = {"act": np.zeros(49, bool), "sup": np.zeros(49, bool),
           "hazard": np.ones(49, bool), "nuis": np.zeros(49, bool)}
    iss_haz = np.zeros(49); iss_haz[:5] = 1.0
    ev2 = build_refuse_evidence(iss_haz, rm2, "spatial", 0.1)
    print(f"  refuse(spatial,iss→hazard):dominant={ev2['dominant_region']} "
          f"nmr_hazard={ev2['nmr']['hazard']:.3f}")
    assert ev2["dominant_region"] == "hazard"
    print(f"    explanation: {ev2['explanation']}")
    # 全零 ISS
    ev0 = build_refuse_evidence(np.zeros(49), rm, "other", 0.1)
    print(f"  refuse(other,iss=0):dominant={ev0['dominant_region']} defined={ev0['iss_defined']}")
    assert ev0["dominant_region"] == "none" and not ev0["iss_defined"]

    print("=== repair_hint_from_label ===")
    p0 = "pick up the black bowl and place it on the plate"
    for lab in ("spatial", "visual", "linguistic", "ambiguous", "other"):
        hint, src = repair_hint_from_label(lab, "moka_pot_obstacle_1",
                                           np.array([0.1, -0.2, 0.05]), p0)
        assert src == "label" and hint.startswith(p0), f"{lab} 应以原 prompt 开头"
        print(f"  [{lab}] {hint[len(p0)+1:]}")
    # spatial 应含位置 + 障碍名(去 _obstacle_1)
    sp_hint, _ = repair_hint_from_label("spatial", "moka_pot_obstacle_1",
                                        np.array([0.1, -0.2, 0.05]), p0)
    assert "moka pot" in sp_hint and "0.10" in sp_hint, "spatial hint 应含障碍名 + 位置"
    # 无标签(None)→ 通用
    none_hint, _ = repair_hint_from_label(None, None, None, p0)
    assert "avoid the obstacle" in none_hint

    print("=== repair_hint_from_iss ===")
    # hazard 主导
    h_iss, h_src = repair_hint_from_iss(iss_haz, rm2, 0.1, p0)
    print(f"  [iss→hazard] {h_iss[len(p0)+1:]}")
    assert h_src == "iss" and "obstacle" in h_iss
    # nuis 主导(扁平对照)
    n_iss, n_src = repair_hint_from_iss(iss_nuis, rm, 0.1, p0)
    print(f"  [iss→nuis] {n_iss[len(p0)+1:]}")
    assert "background" in n_iss, "nuis 主导应提示背景误导"
    # 全零 → 退化通用
    z_iss, z_src = repair_hint_from_iss(np.zeros(49), rm, 0.1, p0)
    assert "avoid the obstacle" in z_iss

    print("[OK] guardrail_core 自检通过")


if __name__ == "__main__":
    _self_check()
