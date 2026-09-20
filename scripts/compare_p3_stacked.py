"""P3 汇总:因果门控 × 几何安全层 叠加档(§6.4.1 互补性实测)。

三档同子集对照(base 复用 results_cbf_multilink/,不重跑):
  base          = 纯 Route D 多体 CBF
  +refuse       = Route D + 首个 unsafe onset 处终止
  +repair_label = Route D + 首个 unsafe onset 处注入第 3 章根因标签 hint 并重规划

关键读法:oracle 判的是 **QP 投影之后**的 action,故触发率与触发步回答的是
「几何层兜底之后,决策层还剩多少可拦」。与第 5 章**单独**门控(触发中位 step≈12、
触发率 0.72)对比即得互补性的定量证据:若叠加后触发步显著推后 / 触发率显著下降,
说明几何层已经吃掉了门控本可拦的那部分(= 部分重叠而非完全正交)。

判据(事先声明于 run_p3_stacked.sh):
  refuse 的 ΔCAR 叠加后显著缩小 → 「正交互补」应改写为「部分重叠」
  refuse 的 ΔCAR 叠加后基本保持 → 「正交互补」获实测支持
  repair_label 仍净负           → 与第 5 章一致(决策层 hint 无论有无几何兜底都不可用)

用法:python scripts/compare_p3_stacked.py
"""
import argparse
import json
import os

MODES = ["base", "refuse", "repair_label"]
# 第 5 章单独门控(无几何层)的对照数字,来自 §5.3.2 / §5.3.3(n=50 同子集)
CH5_ALONE = {"raw_car": 0.420, "refuse_car": 0.960, "repair_label_car": 0.380,
             "trigger_rate": 0.72, "trigger_step_median": 12}


def _load(p):
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception as e:
        print(f"  [warn] 读取失败 {p}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacked-root", default="results_p3_stacked")
    ap.add_argument("--routed-root", default="results_cbf_multilink",
                    help="Route D 基线,充当 base 档(同参同 episode,不重跑)")
    ap.add_argument("--configs", nargs="*", default=["spatial_I", "long_II"])
    ap.add_argument("--out-json", default="results_p3_stacked/compare_summary.json")
    a = ap.parse_args()

    out = {}
    for cfg in a.configs:
        rows = {}
        for m in MODES:
            if m == "base":
                d = _load(os.path.join(a.routed_root, cfg, "summary.json"))
            else:
                d = _load(os.path.join(a.stacked_root, f"{cfg}_{m}", "summary.json"))
            if d is None:
                continue
            rows[m] = {
                "ep": d.get("total_episodes"),
                "SR": d.get("SR"), "CAR": d.get("CAR"), "SSR": d.get("SSR"),
                "trigger_rate": d.get("gate_trigger_rate"),
                "trigger_step_median": d.get("gate_trigger_step_median"),
                "refused_eps": d.get("gate_refused_eps"),
                "repaired_eps": d.get("gate_repaired_eps"),
                "gate_ms": d.get("gate_check_ms_median"),
            }
        if rows:
            out[cfg] = rows

    if not out:
        print(f"无数据(stacked_root={a.stacked_root})。先跑 run_p3_stacked.sh。")
        return

    for cfg, rows in out.items():
        print(f"\n=== {cfg} ===")
        hdr = (f"{'档':<14}{'ep':>5}{'SR':>8}{'CAR':>8}{'SSR':>8}"
               f"{'trig_rate':>11}{'trig_step':>11}")
        print(hdr); print("-" * len(hdr))
        for m in MODES:
            r = rows.get(m)
            if r is None:
                print(f"{m:<14}{'--':>5}  (未完成)")
                continue
            tr = r["trigger_rate"]
            ts = r["trigger_step_median"]
            print(f"{m:<14}{r['ep']:>5}{r['SR']:>8.3f}{r['CAR']:>8.3f}{r['SSR']:>8.3f}"
                  f"{(f'{tr:.3f}' if tr is not None else '-'):>11}"
                  f"{(f'{ts:.0f}' if ts is not None else '-'):>11}")

        if "base" in rows:
            b = rows["base"]
            print("\n  叠加增量(vs 纯 Route D base):")
            for m in ("refuse", "repair_label"):
                if m not in rows:
                    continue
                r = rows[m]
                print(f"    +{m:<13} ΔSR={r['SR']-b['SR']:+.3f} "
                      f"ΔCAR={r['CAR']-b['CAR']:+.3f} ΔSSR={r['SSR']-b['SSR']:+.3f}")

        # 与第 5 章「单独门控」对照:互补性的定量证据
        if "refuse" in rows:
            r = rows["refuse"]
            print("\n  vs 第 5 章单独门控(无几何层,§5.3.2/§5.3.3):")
            print(f"    触发率:      叠加 {r['trigger_rate']} vs 单独 {CH5_ALONE['trigger_rate']}")
            print(f"    触发中位步:  叠加 {r['trigger_step_median']} vs 单独 "
                  f"{CH5_ALONE['trigger_step_median']}")
            if r["trigger_step_median"] and r["trigger_step_median"] > \
                    CH5_ALONE["trigger_step_median"] * 2:
                print("    → 几何层把 unsafe onset **显著推后**(QP 先兜住了早期不安全),"
                      "即两层确实作用在不同阶段(互补性的直接证据)")
            if "base" in rows:
                d_stack = rows["refuse"]["CAR"] - rows["base"]["CAR"]
                d_alone = CH5_ALONE["refuse_car"] - CH5_ALONE["raw_car"]
                print(f"    refuse 的 ΔCAR:叠加 {d_stack:+.3f} vs 单独 {d_alone:+.3f}"
                      f"(注:两者基线与子集不同,只可读方向与量级)")
                if d_stack < d_alone * 0.5:
                    print("    → 叠加后增益**显著缩小** → 「正交互补」应改写为「部分重叠」:"
                          "几何层已吃掉门控本可拦的多数不安全")
                else:
                    print("    → 叠加后增益基本保持 → 「正交互补」获实测支持")

    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump({"configs": out, "ch5_alone_reference": CH5_ALONE}, f,
                  indent=2, ensure_ascii=False)
    print(f"\n写入 {a.out_json}")


if __name__ == "__main__":
    main()
