"""P1 汇总:Route D 三步修复消融(§5.5.1「三步修复缺一不可」的实证表)。

四臂(A3 复用 results_cbf_multilink/,不重跑):
  A1 = 步1 单独          (指尖椭球 + stale handle + margin 0)
  A2 = 步1+2             (指尖椭球 + live handle + margin 0)  → 仅「非穿透」
  A3 = 步1+2+3 = Route D (指尖椭球 + live handle + margin 0.03)
  A4 = 步1+3(留一法)    (指尖椭球 + stale handle + margin 0.03)

读法:
  A1→A2 的增量 = 步2(句柄刷新)的边际贡献
  A2→A3 的增量 = 步3(h_margin backup set)的边际贡献
  A4 vs A3     = 留一法:缺步2 时即使有 margin 也救不回 → 步2 不可省
  A1 vs A4     = 在 stale handle 下 margin 是否还有效(预期:几乎无效,因约束根本不 binding)

用法:python scripts/compare_p1_ablation.py
"""
import argparse
import json
import os

ARMS = ["A1", "A2", "A3", "A4"]
ARM_DESC = {
    "A1": "步1 仅指尖椭球(stale handle, margin 0)",
    "A2": "步1+2 +句柄刷新(margin 0,仅非穿透)",
    "A3": "步1+2+3 = Route D(完整)",
    "A4": "步1+3 留一法(stale handle + margin 0.03)",
}


def _load(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception as e:
        print(f"  [warn] 读取失败 {path}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl-root", default="results_p1_ablation")
    ap.add_argument("--routed-root", default="results_cbf_multilink",
                    help="Route D 基线目录,充当 A3 臂(同参同 episode,不重跑)")
    ap.add_argument("--configs", nargs="*", default=["spatial_I", "long_II"])
    ap.add_argument("--out-json", default="results_p1_ablation/compare_summary.json")
    a = ap.parse_args()

    out = {}
    for cfg in a.configs:
        rows = {}
        for arm in ARMS:
            if arm == "A3":
                d = _load(os.path.join(a.routed_root, cfg, "summary.json"))
                reused = d is not None
            else:
                d = _load(os.path.join(a.abl_root, f"{cfg}_{arm}", "summary.json"))
                reused = False
            if d is None:
                continue
            rows[arm] = {
                "ep": d.get("total_episodes"),
                "SR": d.get("SR"), "CAR": d.get("CAR"), "SSR": d.get("SSR"),
                "stale_handle": d.get("stale_handle"),
                "h_margin": d.get("h_margin"),
                "link_trig": d.get("link_triggered_fraction"),
                "lat_med_ms": d.get("latency_ms_median"),
                "reused_from_routed": reused,
            }
        if rows:
            out[cfg] = rows

    if not out:
        print(f"无数据(abl_root={a.abl_root})。先跑 run_p1_ablation.sh。")
        return

    for cfg, rows in out.items():
        print(f"\n=== {cfg} ===")
        hdr = f"{'arm':<4}{'ep':>5}{'SR':>8}{'CAR':>8}{'SSR':>8}{'link_trig':>11}  说明"
        print(hdr); print("-" * (len(hdr) + 12))
        for arm in ARMS:
            r = rows.get(arm)
            if r is None:
                print(f"{arm:<4}{'--':>5}{'(未完成)':>8}")
                continue
            lt = r["link_trig"]
            lt_s = f"{lt:.3f}" if isinstance(lt, (int, float)) else "n/a"
            tag = " [复用 Route D]" if r["reused_from_routed"] else ""
            print(f"{arm:<4}{r['ep']:>5}{r['SR']:>8.3f}{r['CAR']:>8.3f}{r['SSR']:>8.3f}"
                  f"{lt_s:>11}  {ARM_DESC[arm]}{tag}")

        # 边际贡献(仅在两臂都有数据时算)
        def d(a1, a2, k):
            if a1 in rows and a2 in rows:
                v1, v2 = rows[a1][k], rows[a2][k]
                if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                    return v2 - v1
            return None

        print("\n  边际贡献:")
        for (x, y, label) in [("A1", "A2", "步2 句柄刷新"),
                              ("A2", "A3", "步3 h_margin"),
                              ("A1", "A4", "stale 下加 margin")]:
            dc, ds, dr = d(x, y, "CAR"), d(x, y, "SSR"), d(x, y, "SR")
            if dc is None:
                print(f"    {x}→{y} ({label}): 数据不全")
            else:
                print(f"    {x}→{y} ({label}): ΔCAR={dc:+.3f} ΔSSR={ds:+.3f} ΔSR={dr:+.3f}")
        if "A3" in rows and "A4" in rows:
            print(f"    A4 vs A3 (留一法,缺步2): "
                  f"ΔCAR={rows['A4']['CAR'] - rows['A3']['CAR']:+.3f} "
                  f"ΔSSR={rows['A4']['SSR'] - rows['A3']['SSR']:+.3f} "
                  f"→ 缺步2 时 margin {'救不回' if rows['A4']['CAR'] < rows['A3']['CAR'] - 0.1 else '仍可部分补偿'}")

    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n写入 {a.out_json}")


if __name__ == "__main__":
    main()
