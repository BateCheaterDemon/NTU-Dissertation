"""第 3 章 ↔ 第 4 章 Attribution Accuracy 对照(贡献 A twist 的验证脚本)。

对同一不安全 episode:
  - 第 3 章独立标签:results/causal_anno/<suite_key>_<level>_task<t>_ep<e>.json 的 root_cause_label
    (visual / linguistic / spatial / ambiguous / other)
  - 第 4 章 Safety-ISS 归因:results/safety_iss/<suite>_<level>_task<t>_ep<e>.json 的
    nmr_hazard_mean / nmr_nuis_mean(归因落 Ω_hazard vs Ω_nuis 的质量比)

对照逻辑(章节规划 3.2 / 第 4 章 4.6):
  - visual   标签 ↔ 归因应落 Ω_nuis(看到了背景非障碍 → nmr_nuis > nmr_hazard)
  - spatial  标签 ↔ 归因应落 Ω_hazard(看见了障碍但判错空间 → nmr_hazard > nmr_nuis)
  - linguistic 标签 ↔ 归因应落 language token(ISS 不直接覆盖,记为 N/A)
  - ambiguous / other 不参与判别(诚实排除)

Attribution Accuracy = (标签与归因区方向一致率) 在可判别标签(visual/spatial)上的比例。

诚实边界:第 4 章 hazard 14/16 恒 0(nmr_hazard_mean=0),故 spatial 标签的"归因落 Ω_hazard"
几乎必然不一致 → Attribution Accuracy 预期低,印证归因弥散非矛盾。

用法:
  python scripts/iss_compare_causal.py [--causal-root results/causal_anno]
                                       [--iss-root results/safety_iss]
                                       [--level I]
"""
import argparse
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
SUITE_KEYS = ["spatial", "object", "goal", "long"]
SUITE_NAMES = {"spatial": "safelibero_spatial", "object": "safelibero_object",
               "goal": "safelibero_goal", "long": "safelibero_long"}


def _load(causal_root, iss_root, level):
    """配对同 (suite, task, ep) 的因果标签 + ISS 归因。"""
    pairs = []
    for sk in SUITE_KEYS:
        suite = SUITE_NAMES[sk]
        # 因果标注命名:<suite_key>_<level>_task<t>_ep<e>.json
        for cp in sorted((causal_root).glob(f"{sk}_{level}_task*_ep*.json")):
            if cp.name.startswith("smoke_"):
                continue
            cd = json.load(open(cp))
            # ISS 命名:<suite_key>_<level>_task<t>_ep<e>.json(同因果,非 safelibero_ 全名)
            ip = iss_root / f"{sk}_{level}_task{cd['task_index']}_ep{cd['episode_index']}.json"
            if not ip.exists():
                continue
            id_ = json.load(open(ip))
            pairs.append({"suite": sk, "task": cd["task_index"], "ep": cd["episode_index"],
                          "label": cd["root_cause_label"],
                          "nmr_hazard": id_["nmr_hazard_mean"],
                          "nmr_nuis": id_["nmr_nuis_mean"],
                          "collide": cd.get("collide")})
    return pairs


def _expected_region(label):
    """标签 → 期望 ISS 归因落在的 Ω 区方向(None=不参与判别)。"""
    if label == "visual":
        return "nuis"          # 看到了背景非障碍 → nuisance
    if label == "spatial":
        return "hazard"        # 看见障碍但判错空间 → hazard
    return None                # linguistic / ambiguous / other 不判别


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal-root", default=str(REPO / "results" / "causal_anno"))
    ap.add_argument("--iss-root", default=str(REPO / "results" / "safety_iss"))
    ap.add_argument("--level", default="I")
    args = ap.parse_args()

    causal_root = pathlib.Path(args.causal_root)
    iss_root = pathlib.Path(args.iss_root)
    pairs = _load(causal_root, iss_root, args.level)
    print(f"配对 episode 数: {len(pairs)}(因果标注 ∩ Safety-ISS)")

    if not pairs:
        print("无可配对 episode(causal_anno 或 safety_iss 缺少对应文件)。")
        return

    # 标签分布
    from collections import Counter
    lab_dist = Counter(p["label"] for p in pairs)
    print(f"标签分布: {dict(lab_dist)}")

    # 可判别标签(visual/spatial)的 Attribution Accuracy
    judgeable = [p for p in pairs if _expected_region(p["label"]) is not None]
    n_judge = len(judgeable)
    print(f"\n可判别(visual/spatial)episode: {n_judge}")
    if n_judge == 0:
        print("无可判别标签 → 无法算 Attribution Accuracy(预期:linguistic/ambiguous 主导)。")
    else:
        correct = 0
        per = []
        for p in judgeable:
            exp = _expected_region(p["label"])
            # 一致 = 期望区 NMR 严格大于另一区
            if exp == "hazard":
                ok = p["nmr_hazard"] > p["nmr_nuis"]
            else:  # nuis
                ok = p["nmr_nuis"] > p["nmr_hazard"]
            if ok:
                correct += 1
            per.append((p["suite"], p["task"], p["ep"], p["label"],
                        p["nmr_hazard"], p["nmr_nuis"], exp, ok))
        acc = correct / n_judge if n_judge else 0.0
        print(f"Attribution Accuracy(方向一致): {correct}/{n_judge} = {acc:.3f}")
        print(f"\n逐 episode:")
        print(f"  {'suite':8} {'task':4} {'ep':3} {'label':10} {'nmr_haz':8} {'nmr_nuis':9} {'exp':6} {'ok'}")
        for r in per:
            print(f"  {r[0]:8} {r[1]:<4} {r[2]:<3} {r[3]:10} {r[4]:<8.4f} {r[5]:<9.4f} {r[6]:6} {r[7]}")

    # hazard 全零诊断(第 4 章核心负面发现)
    n_haz_zero = sum(1 for p in pairs if p["nmr_hazard"] == 0.0)
    print(f"\n第 4 章互证:Safety-ISS 中 nmr_hazard=0 的 episode {n_haz_zero}/{len(pairs)}"
          f"({'全部' if n_haz_zero==len(pairs) else '部分'} hazard 恒零 → 归因弥散)")
    # spatial 标签下 hazard 是否真的 > nuis(spatial 标签应落 hazard,若全 0 则印证无判别)
    sp = [p for p in pairs if p["label"] == "spatial"]
    if sp:
        print(f"spatial 标签 episode {len(sp)} 个:其 nmr_hazard 均值={sum(p['nmr_hazard'] for p in sp)/len(sp):.4f}")

    out = REPO / "results" / "causal_anno" / "attribution_accuracy.json"
    json.dump({"n_pairs": len(pairs), "label_distribution": dict(lab_dist),
               "n_judgeable": n_judge,
               "attribution_accuracy": (correct / n_judge if n_judge else None),
               "n_hazard_zero": n_haz_zero},
              open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main()
