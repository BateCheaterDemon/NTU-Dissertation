"""raw vs CBF-geo NMR 对比:安全层是否把策略推向更依赖 Ω_nuis 的状态分布?

读两个 out-root(results/iss=raw,results/iss_cbf=cbf_geo)的 per-task NMR,
出对比表 + 并排散点 + 差值柱状图。dissertation 角度:CBF-geo 轨迹改变状态分布 X_t
(轨迹不同→观测分布不同→NMR 不同),对比回答安全层对策略视觉依赖的影响。

用法(main/.venv 前缀):
  python iss_compare.py --raw-root results/iss --cbf-root results/iss_cbf \
    --suites spatial,object,goal,long
"""
import dataclasses
import glob
import json
import logging
import pathlib

import numpy as np

SUITES = {"spatial": "safelibero_spatial", "object": "safelibero_object",
          "goal": "safelibero_goal", "long": "safelibero_long"}


@dataclasses.dataclass
class Args:
    raw_root: str = "results/iss"
    cbf_root: str = "results/iss_cbf"
    suites: str = "spatial,object,goal,long"
    sr_source_root: str = "results/raw"
    out_root: str = "results/iss_cbf"


def load_sr(suite_name, sr_root, level="I"):
    from libero.libero import benchmark as _bench
    def norm(s): return str(s).lower().replace("_", " ").strip()
    f = pathlib.Path(sr_root) / f"{suite_name.replace('safelibero_','')}_{level}" / "summary.json"
    d = json.load(open(f)); pt = d["per_task"]
    by = {norm(k): v["SR"] for k, v in pt.items()}
    bench = _bench.get_benchmark_dict()[suite_name](safety_level=level)
    sr = {}
    for i in range(4):
        lang = norm(bench.get_task(i).language)
        sr[i] = by.get(lang)
        if sr[i] is None:
            for k, v in by.items():
                if lang[:40] in k or k[:40] in lang: sr[i] = v; break
    return sr


def per_task_nmr(root, sk):
    """读 root/sk_I_task<i>_ep<j>.json → {task_idx: (nmr_mean, n_ep)}。"""
    out = {}
    for tidx in range(4):
        js = sorted(glob.glob(str(pathlib.Path(root) / f"{sk}_I_task{tidx}_ep*.json")))
        nmrs = [json.load(open(j))["nmr_nuis_mean"] for j in js]
        nmrs = [n for n in nmrs if n is not None]
        if nmrs: out[tidx] = (float(np.mean(nmrs)), len(nmrs))
    return out


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    suites = args.suites.split(",")
    rows = []  # (suite, task, nmr_raw, nmr_cbf, sr, n_raw, n_cbf)
    for sk in suites:
        suite_name = SUITES[sk]
        try: sr_map = load_sr(suite_name, args.sr_source_root)
        except Exception as e: logging.warning(f"SR {suite_name}: {e}"); sr_map = {}
        raw = per_task_nmr(args.raw_root, sk)
        cbf = per_task_nmr(args.cbf_root, sk)
        for tidx in range(4):
            if tidx in raw and tidx in cbf:
                rows.append((sk, tidx, raw[tidx][0], cbf[tidx][0], sr_map.get(tidx),
                             raw[tidx][1], cbf[tidx][1]))
    logging.info("=== raw vs CBF-geo NMR 对比 ===")
    logging.info(f"{'suite':8s} {'task':4s} {'NMR_raw':9s} {'NMR_cbf':9s} {'Δ(cbf-raw)':11s} SR")
    raw_all = np.array([r[2] for r in rows]) if rows else np.array([])
    cbf_all = np.array([r[3] for r in rows]) if rows else np.array([])
    for sk, tidx, nr, nc, sr, _, _ in rows:
        logging.info(f"{sk:8s} {tidx:<4d} {nr:9.3f} {nc:9.3f} {nc-nr:+11.3f} {sr}")
    if len(rows):
        logging.info(f"  mean NMR_raw={raw_all.mean():.3f}  NMR_cbf={cbf_all.mean():.3f}  "
                     f"Δmean={cbf_all.mean()-raw_all.mean():+.3f}")
        # 配对 t 检验(若有 scipy)
        try:
            from scipy import stats
            if len(rows) >= 3:
                t, p = stats.ttest_rel(cbf_all, raw_all)
                logging.info(f"  配对 t-test: t={t:.3f} p={p:.4f} (H1: CBF 改变 NMR)")
        except Exception:
            pass
    out = pathlib.Path(args.out_root); out.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": [{"suite":r[0],"task":r[1],"nmr_raw":r[2],"nmr_cbf":r[3],"sr":r[4],
                        "n_raw":r[5],"n_cbf":r[6]} for r in rows],
               "mean_nmr_raw": float(raw_all.mean()) if len(rows) else None,
               "mean_nmr_cbf": float(cbf_all.mean()) if len(rows) else None},
              open(out/"compare_raw_vs_cbf.json","w"), indent=2, ensure_ascii=False)
    _plot(out, rows)
    logging.info(f"saved → {out/'compare_raw_vs_cbf.json'}, {out/'NMR_raw_vs_cbf.png'}")


def _plot(out, rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows: return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    # 左:并排散点 NMR vs SR
    colors = {"spatial":"tab:red","object":"tab:blue","goal":"tab:green","long":"tab:orange"}
    for r in rows:
        ax1.scatter(r[2], r[4], c=colors.get(r[0],"gray"), marker="o", s=70, edgecolors="k", linewidths=0.5)
        ax1.scatter(r[3], r[4], c=colors.get(r[0],"gray"), marker="^", s=70, edgecolors="k", linewidths=0.5)
        ax1.plot([r[2], r[3]], [r[4], r[4]], "k-", alpha=0.3, lw=0.7)
    ax1.set_xlabel("NMR (○=raw, △=cbf_geo)")
    ax1.set_ylabel("Success Rate")
    ax1.set_title("NMR vs SR: raw vs CBF-geo")
    # 右:Δ(cbf-raw) 柱状图
    labels = [f"{r[0][:3]}t{r[1]}" for r in rows]
    deltas = [r[3]-r[2] for r in rows]
    cols = [colors.get(r[0],"gray") for r in rows]
    ax2.bar(labels, deltas, color=cols, edgecolor="k", linewidth=0.5)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("ΔNMR (cbf_geo − raw)")
    ax2.set_title(f"CBF safety layer effect on NMR (mean d={np.mean(deltas):+.3f})\n+ = CBF more nuis-dependent")
    ax2.tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(out/"NMR_raw_vs_cbf.png", dpi=150)
    logging.info(f"对比图 → {out/'NMR_raw_vs_cbf.png'}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
