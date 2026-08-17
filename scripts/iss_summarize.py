"""汇总已完成的 Stage B episode JSON → per-task NMR + NMR↔SR Pearson + 散点图。

扫描 results/iss/<suite>_I_task<i>_ep<j>.json,按 (suite, task) 聚合 NMR 均值,
与 task #4 per-task SR(language 串反查)做 Pearson + bootstrap 95% CI,出散点图。
独立于 run_iss_all.py(后者需完整跑完才汇总),可随时对部分结果跑。
用法(main/.venv 前缀):
  python iss_summarize.py --out-root results/iss --suites spatial,object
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
    out_root: str = "results/iss"
    suites: str = "spatial,object"
    sr_source_root: str = "results/raw"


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


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    root = pathlib.Path(args.out_root)
    suites = args.suites.split(",")
    points = []  # (suite_short, task_idx, nmr_mean, sr, n_ep)
    for sk in suites:
        suite_name = SUITES[sk]
        try:
            sr_map = load_sr(suite_name, args.sr_source_root)
        except Exception as e:
            logging.warning(f"SR 加载失败 {suite_name}: {e}"); sr_map = {}
        for tidx in range(4):
            js = sorted(glob.glob(str(root / f"{sk}_I_task{tidx}_ep*.json")))
            if not js: continue
            nmrs = [json.load(open(j))["nmr_nuis_mean"] for j in js]
            nmrs = [n for n in nmrs if n is not None]
            if not nmrs: continue
            nmr = float(np.mean(nmrs)); sr = sr_map.get(tidx)
            points.append((sk, tidx, nmr, sr, len(nmrs)))
            logging.info(f"  {sk} task{tidx}: NMR={nmr:.3f} SR={sr} (n_ep={len(nmrs)})")

    valid = [p for p in points if p[3] is not None]
    xs = [p[2] for p in valid]; ys = [p[3] for p in valid]
    r = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 1 else None
    # bootstrap 95% CI
    ci = (None, None)
    if len(xs) > 1:
        rng = np.random.default_rng(0); bs = []
        for _ in range(5000):
            idx = rng.integers(0, len(xs), len(xs))
            if len(np.unique(idx)) > 1:
                c = np.corrcoef(np.array(xs)[idx], np.array(ys)[idx])[0, 1]
                if not np.isnan(c): bs.append(c)
        if bs: ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    logging.info(f"=== Pearson(NMR,SR) r={r} CI={ci}  paper r≈−0.77  n={len(xs)} ===")

    out = {"points": [{"suite": p[0], "task": p[1], "nmr": p[2], "sr": p[3], "n_ep": p[4]} for p in points],
           "pearson_r": r, "pearson_ci": ci, "paper_r": -0.77, "n_tasks": len(xs)}
    json.dump(out, open(root/"correlation.json","w"), indent=2, ensure_ascii=False)
    _plot(root, valid, r, ci)
    logging.info(f"saved → {root/'correlation.json'}, {root/'NMR_vs_SR.png'}")


def _plot(root, pts, r, ci):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"spatial": "tab:red", "object": "tab:blue", "goal": "tab:green", "long": "tab:orange"}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for p in pts:
        ax.scatter(p[2], p[3], c=colors.get(p[0], "gray"), s=70, zorder=3,
                   edgecolors="k", linewidths=0.5, label=p[0])
        ax.annotate(f"{p[0][:3]}t{p[1]}", (p[2], p[3]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    # regression line
    x = np.array([p[2] for p in pts]); y = np.array([p[3] for p in pts])
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1); xx = np.array([x.min(), x.max()])
        ax.plot(xx, m*xx+b, "k--", lw=1, alpha=0.7)
    # dedup legend
    h, l = ax.get_legend_handles_labels()
    seen = {}
    hh, ll = [], []
    for hi, li in zip(h, l):
        if li not in seen: seen[li]=1; hh.append(hi); ll.append(li)
    ax.legend(hh, ll, title="suite", fontsize=8)
    ax.set_xlabel("NMR@k=10% (Ω_nuis mass)")
    ax.set_ylabel("Success Rate (task #4)")
    ci_s = f"[{ci[0]:.2f},{ci[1]:.2f}]" if ci[0] is not None else "n/a"
    ax.set_title(f"NMR vs SR  r={r:.3f} {ci_s}  (paper r≈−0.77)\nπ0.5 on LIBERO · n={len(pts)} tasks · I")
    fig.tight_layout(); fig.savefig(root/"NMR_vs_SR.png", dpi=150)


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
