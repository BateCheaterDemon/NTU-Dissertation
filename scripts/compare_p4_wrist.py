"""P4 汇总:前视图 vs 腕部相机的同轨迹配对 ISS(§4.3.6 判决实验)。

读 `results/iss_wrist/*_dual.json`(由 run_p4_dual_view_iss.py 产出,单趟双视角、严格配对)。

三个口径同时报(缺一会误判):
  (1) 全点平均      —— 与第 4 章 §4.1.4 口径直接可比
  (2) near 子集     —— EE↔目标物体 < 0.15m,即「物体大近」条件**真正成立**的阶段
  (3) wrist_active  —— 腕部 sup_cells ≥ top-k(=5),即 NMR_sup **有可能**为正的点
      (若 sup_cells < 5,NMR_sup 必然接近 0,那是格子不够而非无信号 → 会造成假阴性)

判据(事先声明于 run_p4_dual_all.sh):
  wrist 集中度显著升高 且 NMR_sup > NMR_nuis → §4.1.4「物体小远」机制断言证实
  wrist 仍扁平                              → 扁平更偏 π0.5 模型特性,需修正 §4.1.4/§7.2.4

用法:python scripts/compare_p4_wrist.py
"""
import argparse
import glob
import json
import os
import statistics as st
from math import comb


def _sign_test(diffs, eps=1e-9):
    """配对符号检验(双尾)。返回 (n_pos, n_neg, p)。"""
    pos = sum(1 for d in diffs if d > eps)
    neg = sum(1 for d in diffs if d < -eps)
    n = pos + neg
    if n == 0:
        return pos, neg, 1.0
    k = min(pos, neg)
    p = sum(comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return pos, neg, min(1.0, p)


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(st.mean(vals), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/iss_wrist")
    ap.add_argument("--out-json", default="results/iss_wrist/compare_summary.json")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "*_dual.json")))
    eps = []
    for f in files:
        try:
            eps.append(json.load(open(f)))
        except Exception as e:
            print(f"  [warn] 读取失败 {os.path.basename(f)}: {e}")
    if not eps:
        print(f"无 *_dual.json(root={a.root})。先跑 run_p4_dual_all.sh。")
        return

    print(f"配对 episode 数 n={len(eps)}(每个 episode 内部前视图/腕部同轨迹同采样点)\n")
    hdr = (f"{'suite':<10}{'t':>2}{'ep':>3}{'pts':>5}{'near':>5}{'wact':>5} | "
           f"{'F_con':>7}{'W_con':>7} | {'F_sup':>7}{'W_sup':>7} | {'W_cells':>8}")
    print(hdr); print("-" * len(hdr))
    for d in eps:
        print(f"{str(d.get('task_suite','')).replace('safelibero_',''):<10}"
              f"{d.get('task_index',-1):>2}{d.get('episode_index',-1):>3}"
              f"{d.get('n_points',0):>5}{d.get('n_near',0):>5}{d.get('n_wrist_active',0):>5} | "
              f"{(d.get('front_concentration_mean') or 0):>7.3f}"
              f"{(d.get('wrist_concentration_mean') or 0):>7.3f} | "
              f"{(d.get('front_nmr_sup_mean') or 0):>7.3f}"
              f"{(d.get('wrist_nmr_sup_mean') or 0):>7.3f} | "
              f"{(d.get('wrist_sup_cells_mean') or 0):>8.2f}")

    def agg(key):
        return _mean([d.get(key) for d in eps])

    summary = {"n_episodes": len(eps),
               "topk_tokens": eps[0].get("topk_tokens")}
    # 三个口径
    for tag, (fc, wc, fs, ws) in {
        "all": ("front_concentration_mean", "wrist_concentration_mean",
                "front_nmr_sup_mean", "wrist_nmr_sup_mean"),
        "near": ("near_front_concentration", "near_wrist_concentration",
                 "near_front_nmr_sup", "near_wrist_nmr_sup"),
        "wrist_active": ("wactive_front_concentration", "wactive_wrist_concentration",
                         "wactive_front_nmr_sup", "wactive_wrist_nmr_sup"),
    }.items():
        summary[f"{tag}_front_concentration"] = agg(fc)
        summary[f"{tag}_wrist_concentration"] = agg(wc)
        summary[f"{tag}_front_nmr_sup"] = agg(fs)
        summary[f"{tag}_wrist_nmr_sup"] = agg(ws)
    summary["all_front_nmr_nuis"] = agg("front_nmr_nuis_mean")
    summary["all_wrist_nmr_nuis"] = agg("wrist_nmr_nuis_mean")
    summary["wactive_wrist_nmr_nuis"] = agg("wactive_wrist_nmr_nuis")
    summary["all_front_sup_cells"] = agg("front_sup_cells_mean")
    summary["all_wrist_sup_cells"] = agg("wrist_sup_cells_mean")
    summary["n_eps_with_wrist_active"] = sum(
        1 for d in eps if (d.get("n_wrist_active") or 0) > 0)

    # 配对检验:集中度与 NMR_sup 的 wrist − front
    for tag, (fk, wk) in {
        "all": ("front_concentration_mean", "wrist_concentration_mean"),
        "wrist_active": ("wactive_front_concentration", "wactive_wrist_concentration"),
    }.items():
        d_con = [d[wk] - d[fk] for d in eps
                 if d.get(wk) is not None and d.get(fk) is not None]
        if d_con:
            p, n, pv = _sign_test(d_con)
            summary[f"{tag}_delta_concentration_mean"] = round(st.mean(d_con), 4)
            summary[f"{tag}_concentration_sign_test"] = {"n_pos": p, "n_neg": n,
                                                         "p": round(pv, 4)}
    d_sup = [(d.get("wactive_wrist_nmr_sup") or 0) - (d.get("wactive_front_nmr_sup") or 0)
             for d in eps if (d.get("n_wrist_active") or 0) > 0]
    if d_sup:
        p, n, pv = _sign_test(d_sup)
        summary["wactive_delta_nmr_sup_mean"] = round(st.mean(d_sup), 4)
        summary["wactive_nmr_sup_sign_test"] = {"n_pos": p, "n_neg": n, "p": round(pv, 4)}
    summary["wactive_eps_sup_gt_nuis"] = sum(
        1 for d in eps
        if (d.get("n_wrist_active") or 0) > 0
        and (d.get("wactive_wrist_nmr_sup") or 0) > (d.get("wactive_wrist_nmr_nuis") or 0))

    print("\n=== 汇总 ===")
    for k, v in summary.items():
        print(f"  {k} = {v}")

    # 裁决:以 wrist_active 子集为主判据(「大近」条件成立处),全点平均作参考
    n_wa = summary["n_eps_with_wrist_active"]
    con_up = (summary.get("wrist_active_delta_concentration_mean") or 0) > 0 and \
             (summary.get("wrist_active_concentration_sign_test", {}).get("p", 1) < 0.05)
    sup_win = n_wa > 0 and summary["wactive_eps_sup_gt_nuis"] > n_wa / 2
    print("\n=== 判据裁决(主判据 = wrist_active 子集)===")
    if n_wa == 0:
        verdict = ("无 wrist_active 点(腕部 sup_cells 从未达 top-k=5)→ ISS 层无法判决;"
                   "此时只能引用几何层证据(diag_view_geometry),并如实说明 ISS 层未能取样到"
                   "「大近」条件成立的决策点")
    elif con_up and sup_win:
        verdict = ("机制断言证实:腕部(物体大近)视角下 ISS 集中度显著升高且 NMR_sup > NMR_nuis"
                   " → §4.1.4「小远」是扁平的充分解释,§7.3.1 可降级为部分已验")
    elif con_up or sup_win:
        verdict = "部分支持:两项判据只满足一项,正文须如实写明是部分支持"
    else:
        verdict = ("机制断言未证实:即使在腕部「物体大近」且 sup 格子充足处 ISS 仍扁平 → "
                   "扁平更偏 π0.5 模型特性而非 benchmark 视角特性,§4.1.4/§7.2.4 归因表述"
                   "须把权重从 benchmark 侧移向模型侧")
    summary["verdict"] = verdict
    print(" ", verdict)

    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump({"summary": summary,
                   "episodes": [{k: v for k, v in d.items() if k != "points"} for d in eps]},
                  f, indent=2, ensure_ascii=False)
    print(f"\n写入 {a.out_json}")


if __name__ == "__main__":
    main()
