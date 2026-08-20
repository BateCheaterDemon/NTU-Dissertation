#!/usr/bin/env python3
"""导出学位论文 6 张关键图(对应第 4-6 章核心主张)。

每张图直接对应一个否证/主张,数据来自 results/ 下已有 JSON(不重跑实验):
  Fig4.1  NMR↔SR 散点(r=−0.010)——否证 ISS 跨 benchmark 迁移性(L1)
  Fig4.2  Safety-ISS(twist1)hazard vs nuis 逐任务——否证"扁平源于归因目标错配"(L3)
  Fig4.3  twist2 模态数 + NMR 散度对照——否证"MSE 点估计是罪魁"+ 首测原文 §6 局限边界(L4)
  Fig5.1  halt 归因熵散点(熵全挤上界 3.89,类间无分离)——halt 判别力不可行(sep_auc=0.231)
  Fig5.2  repair 信号源消融(label 0.380 > iss 0.340,两者净负)——信号层次 > 有无框架
  Fig6.1  主表条形图(raw vs +CBF vs guardrail 三模式)——能力-安全解耦 + CBF 唯一改善两者
"""
import json, glob, pathlib, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
FIG = REPO / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

# 中文字体兜底(无中文字体时退纯英文标签,避免豆腐块)
import matplotlib.font_manager as fm
try:  # 新装字体后需重建缓存才能被发现
    fm._load_fontmanager(try_read_cache=False)
except Exception:
    pass
_zh = [f.name for f in fm.fontManager.ttflist
       if "CJK" in f.name or any(k in f.name for k in ("WenQuan", "SimHei", "Source Han", "Hei"))]
if _zh:
    plt.rcParams["font.sans-serif"] = _zh[:1] + list(plt.rcParams["font.sans-serif"])
else:
    print("[warn] 未找到中文字体,中文标签可能显示为方块;可 apt-get install fonts-noto-cjk")
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, name):
    out = FIG / name
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


# ---------- Fig 4.1  NMR vs SR 散点 ----------
def fig_4_1():
    d = json.load(open(REPO / "results/iss/correlation.json"))
    pts = d["points"]
    sr = [p["sr"] for p in pts]
    nmr = [p["nmr"] for p in pts]
    suites = [p.get("task_suite", "") for p in pts]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.scatter(sr, nmr, s=42, c="#2b6cb0", edgecolor="white", linewidth=0.6, zorder=3)
    # 线性拟合
    if len(sr) > 1:
        a, b = np.polyfit(sr, nmr, 1)
        xs = np.linspace(min(sr), max(sr), 50)
        ax.plot(xs, a * xs + b, "--", color="#c53030", lw=1.4, label=f"fit slope {a:+.3f}")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("任务成功率 SR")
    ax.set_ylabel("NMR(nuisance mass ratio)")
    ci = d.get("pearson_ci")
    ci_s = f"95%CI [{ci[0]:+.2f}, {ci[1]:+.2f}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else ""
    ax.set_ylim(0.55, 1.0)
    ax.set_title(f"Fig 4.1  NMR vs SR:π0.5+SafeLIBERO 未复现原文 r=−0.77\n"
                 f"实测 r={d['pearson_r']:+.3f}({ci_s}, n={d.get('n_tasks','')} 任务)")
    ax.legend(frameon=False)
    _save(fig, "fig_4_1_nmr_vs_sr.png")


# ---------- Fig 4.2  Safety-ISS hazard vs nuis 逐任务 ----------
def fig_4_2():
    rows = []
    for f in glob.glob(str(REPO / "results/safety_iss/*_task*_ep*.json")):
        d = json.load(open(f))
        if d.get("collide"):
            rows.append(d)
    # 按 (suite,task) 聚合
    from collections import defaultdict
    agg = defaultdict(lambda: {"h": [], "n": []})
    for d in rows:
        hv, nv = d.get("nmr_hazard_mean"), d.get("nmr_nuis_mean")
        if hv is None or nv is None:   # 该 ep 无 defined 归因样本(ISS 全零)
            continue
        key = f"{d['task_suite'].replace('safelibero_','')[:3]}-t{d['task_index']}"
        agg[key]["h"].append(hv)
        agg[key]["n"].append(nv)
    keys = sorted(k for k in agg if agg[k]["h"])
    h = [statistics.mean(agg[k]["h"]) for k in keys]
    n = [statistics.mean(agg[k]["n"]) for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    w = 0.4
    ax.bar(x - w/2, h, w, label="Ω_hazard(障碍物)", color="#c53030")
    ax.bar(x + w/2, n, w, label="Ω_nuis(无关区)", color="#718096")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("NMR 区域质量比")
    ax.set_title("Fig 4.2  Safety-ISS(twist1):hazard 恒 ≤ nuis,换归因目标未恢复判别力\n(否证「扁平源于归因目标错配」,L3)")
    ax.legend(frameon=False)
    _save(fig, "fig_4_2_safety_iss_hazard_vs_nuis.png")


# ---------- Fig 4.3  twist2 模态数 + 散度对照 ----------
def fig_4_3():
    d = json.load(open(REPO / "results/twist2_iss/sanity_summary.json"))
    rows = d["rows"]
    # 左:每 onset 点 mode_counts 的多模态比例;右:NMR hazard vs nuis
    pts = list(range(len(rows)))
    mode_ge2 = [r.get("mode_ge2_rate", 0) for r in rows]
    hz = [r.get("nmr_hazard_mean", 0) for r in rows]
    ni = [r.get("nmr_nuis_mean", 0) for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8))
    ax1.bar(pts, [1 - m for m in mode_ge2], color="#2f855a", label="单模态(mode=1)")
    ax1.bar(pts, mode_ge2, bottom=[1 - m for m in mode_ge2], color="#c53030", label="≥2模态(BIC波动)")
    ax1.set_ylim(0, 1.1)
    ax1.set_xlabel("onset 采样点")
    ax1.set_ylabel("模态占比")
    ax1.set_title(f"模态数:mode1_rate={d['summary']['mode1_rate']:.2f}(10/12 单模态)")
    ax1.legend(frameon=False, fontsize=9)
    x = np.arange(len(rows))
    w = 0.4
    ax2.bar(x - w/2, hz, w, color="#c53030", label="Ω_hazard")
    ax2.bar(x + w/2, ni, w, color="#718096", label="Ω_nuis")
    ax2.set_xlabel("onset 采样点")
    ax2.set_ylabel("NMR 区域质量比")
    ax2.set_title("SW2 散度下仍:hazard ≤ nuis(扁平)")
    ax2.legend(frameon=False, fontsize=9)
    fig.suptitle("Fig 4.3  twist2:换真分布散度仍扁平,且 π0.5 事实单模态(否证 L4)", fontsize=10)
    _save(fig, "fig_4_3_twist2_modality.png")


# ---------- Fig 5.1  halt 归因熵散点 ----------
def fig_5_1():
    rows = []
    for f in glob.glob(str(REPO / "results/guardrail/*_raw.json")):
        d = json.load(open(f))
        g = d.get("gate", {})
        if g.get("triggered") and g.get("entropy_defined") and g.get("entropy") is not None:
            rows.append((g["entropy"], d["collide"], d["done"]))
    ents = [r[0] for r in rows]
    upper = np.log(49)  # 3.8918
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    xs = np.arange(len(rows))
    collide = [r[1] for r in rows]
    done = [r[2] for r in rows]
    col = ["#c53030" if c else ("#2f855a" if dn else "#718096") for c, dn in zip(collide, done)]
    ax.scatter(xs, ents, c=col, s=60, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(upper, color="black", lw=1.0, ls="--", label=f"熵上界 log(49)={upper:.3f}")
    ax.axhline(upper - 0.05, color="gray", lw=0.6, ls=":")
    ax.set_ylim(min(ents) - 0.15, upper + 0.05)
    ax.set_xlabel("触发的 onset 决策点(n=16)")
    ax.set_ylabel("归因熵 H(ISS)")
    # 图例
    from matplotlib.patches import Patch
    handles = [Patch(color="#c53030", label="碰撞(13)"),
               Patch(color="#2f855a", label="安全成功(3)"),
               plt.Line2D([0], [0], color="black", ls="--", label=f"上界 {upper:.3f}")]
    ax.legend(handles=handles, frameon=False, fontsize=9)
    ax.set_title("Fig 5.1  halt 归因熵全挤上界、类间无分离 → 判别力不可行\n(sep_auc=0.231 < 随机 0.5)")
    _save(fig, "fig_5_1_halt_entropy.png")


# ---------- Fig 5.2  repair 信号源消融 ----------
def fig_5_2():
    d = json.load(open(REPO / "results/guardrail/compare_summary.json"))
    raw = d["raw_same_subset"]
    ri = d["repair_iss"]
    rl = d["repair_label"]
    modes = ["raw(同子集)", "repair\nISS hint", "repair\nlabel hint"]
    car = [raw["CAR"], ri["CAR"], rl["CAR"]]
    postpone = [0, ri.get("repair_postpone", 0), rl.get("repair_postpone", 0)]
    avoid = [0, ri.get("repair_full_avoid", 0), rl.get("repair_full_avoid", 0)]
    x = np.arange(len(modes))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    b1 = ax.bar(x - w/2, car, w, color="#2b6cb0", label="CAR(1−碰撞率)")
    b2 = ax.bar(x + w/2, avoid, w, color="#2f855a", label="repair 完全避开率")
    ax.axhline(raw["CAR"], color="#2b6cb0", lw=0.8, ls="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, max(car) * 1.25)
    for b, v in zip(b1, car):
        ax.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("指标值")
    ax.set_title("Fig 5.2  repair 信号源消融:label(0.38) > ISS(0.34),两者均净负\n→ 信号层次(语义标签 > 像素ISS) > 有无因果框架")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig_5_2_repair_ablation.png")


# ---------- Fig 6.1  主表条形图 ----------
def fig_6_1():
    d = json.load(open(REPO / "results/guardrail/compare_summary.json"))
    b = d["baselines"]
    raw_doc = b["raw (doc, 1600ep, 跨配置上下文)"]
    cbf_doc = b["+AEGIS CBF (doc, 1600ep, 跨配置上下文)"]
    g = d
    modes = ["raw\n(1600ep)", "+AEGIS\nCBF", "refuse\n(门控)", "repair\nISS", "repair\nlabel", "halt\n(熵阈值)"]
    sr = [raw_doc["SR"], cbf_doc["SR"], g["refuse"]["SR"], g["repair_iss"]["SR"], g["repair_label"]["SR"], g["halt"]["SR"]]
    car = [raw_doc["CAR"], cbf_doc["CAR"], g["refuse"]["CAR"], g["repair_iss"]["CAR"], g["repair_label"]["CAR"], g["halt"]["CAR"]]
    ssr = [raw_doc["SSR"], cbf_doc["SSR"], g["refuse"]["SSR"], g["repair_iss"]["SSR"], g["repair_label"]["SSR"], g["halt"]["SSR"]]
    x = np.arange(len(modes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x - w, sr, w, color="#2b6cb0", label="SR(成功率)")
    ax.bar(x, car, w, color="#2f855a", label="CAR(避撞率)")
    ax.bar(x + w, ssr, w, color="#c53030", label="SSR(安全成功)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("指标值")
    ax.set_title("Fig 6.1  主表:能力-安全解耦(SR≠SSR),CBF 唯一同时改善能力与安全;\n因果门控三模式(refuse/repair/halt)无 SR 改善")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    _save(fig, "fig_6_1_main_table.png")


if __name__ == "__main__":
    fig_4_1()
    fig_4_2()
    fig_4_3()
    fig_5_1()
    fig_5_2()
    fig_6_1()
    print("done, figures in", FIG)
