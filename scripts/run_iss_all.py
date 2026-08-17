"""ISS/NMR 调度 + 汇总(task #6 阶段A/B)。

阶段A(sanity):spatial I task0 × N ep,raw,记 NMR + 存 saliency 热图证据。
阶段B(相关性):spatial/object/goal/long 各 4 task × 5 ep(I 级),汇总 per-task NMR,
  与 task #4 已有 per-task SR 做 Pearson 相关,出 NMR_vs_SR 散点。

**本任务的核心结论是负面发现**:π0.5 在 LIBERO 上 ISS 近乎扁平 → NMR≈0.95-1.0,
无法复现论文 r≈-0.77。本脚本产出该负面对比的证据:per-task (NMR, SR) 散点 + Pearson r,
预期 |r| 小、方向不定,与论文 -0.77 对照,记入 dissertation 作局限分析。

用法(需 main/.venv 前缀 + policy server):
  阶段A:  python run_iss_all.py --stage A --n-eps 3 --save-heatmap
  阶段B:  python run_iss_all.py --stage B --n-eps 5
"""
import dataclasses
import json
import logging
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
AEGIS = pathlib.Path("/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis")
VENV_PY = str(AEGIS / "main/.venv/bin/python")

ENV = {
    "LD_LIBRARY_PATH": "/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    "MUJOCO_GL": "egl",
    "LIBERO_CONFIG_PATH": "/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config",
    "PYTHONPATH": f"{AEGIS/'safelibero'}:{AEGIS/'main'}",
}

SUITES = {"spatial": "safelibero_spatial", "object": "safelibero_object",
          "goal": "safelibero_goal", "long": "safelibero_long"}


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"; port: int = 8000
    stage: str = "A"            # "A" sanity(spatial I task0) / "B" 相关性
    n_eps: int = 3
    out_root: str = "results/iss"
    method: str = "raw"         # "raw" / "cbf_geo"
    n_masks: int = 100
    grid: int = 7
    stride: int = 15
    save_heatmap: bool = False
    sr_source_root: str = "results/raw"   # task #4 per-task SR 数据源


def run_one(args, suite_name, level, task_idx, ep, out_json, heatmap_dir):
    cmd = [VENV_PY, str(HERE/"run_iss_rollout.py"),
           "--task-suite-name", suite_name, "--safety-level", level,
           "--task-index", str(task_idx), "--episode-index", str(ep),
           "--method", args.method, "--n-masks", str(args.n_masks),
           "--grid", str(args.grid), "--stride", str(args.stride),
           "--host", args.host, "--port", str(args.port),
           "--out-json", out_json]
    if args.save_heatmap:
        cmd += ["--save-heatmap", "--heatmap-dir", heatmap_dir]
    # 增量补跑:已存在的 episode JSON 直接复用(跳过重跑)
    if pathlib.Path(out_json).exists():
        logging.info(f"  SKIP (exists): {suite_name} L{level} task{task_idx} ep{ep}")
        return json.load(open(out_json))
    logging.info(f"  run: {suite_name} L{level} task{task_idx} ep{ep}")
    r = subprocess.run(cmd, env={**ENV, "PATH": __import__("os").environ["PATH"]},
                       capture_output=True, text=True)
    if r.returncode != 0:
        logging.error(f"  FAIL: {r.stderr[-500:]}"); return None
    return json.load(open(out_json))


def load_per_task_sr(args, suite_name, level):
    """从 task #4 summary.json 读 per-task SR,返回 {task_idx: SR}。

    per_task 以**语言指令字符串**为 key(非 task index),故用 benchmark 的 task.language 反查。
    """
    from libero.libero import benchmark as _bench
    summary = pathlib.Path(args.sr_source_root) / f"{suite_name.replace('safelibero_','')}_{level}" / "summary.json"
    if not summary.exists():
        logging.warning(f"SR 源缺失: {summary}"); return {}
    d = json.load(open(summary))
    pt = d.get("per_task") or d.get("tasks") or {}
    # 语言 -> SR 的查找表(key 带下划线/空格混杂,做归一化匹配)
    def _norm(s): return str(s).lower().replace("_", " ").strip()
    sr_by_lang = {}
    for k, v in pt.items():
        sr_by_lang[_norm(k)] = v.get("SR", v.get("success_rate")) if isinstance(v, dict) else v
    bench = _bench.get_benchmark_dict()[suite_name](safety_level=level)
    sr = {}
    for i in range(4):  # 4 tasks per suite (与 task #4 评测一致)
        lang = _norm(bench.get_task(i).language)
        if lang in sr_by_lang:
            sr[i] = sr_by_lang[lang]
        else:
            # 退化:前缀匹配
            for kl, v in sr_by_lang.items():
                if lang[:40] in kl or kl[:40] in lang: sr[i] = v; break
    return sr


def pearson(x, y):
    x = np.array(x, float); y = np.array(y, float)
    if len(x) < 2: return None, None
    r = np.corrcoef(x, y)[0, 1]
    # bootstrap 95% CI
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(x), len(x))
        if len(np.unique(idx)) > 1: bs.append(np.corrcoef(x[idx], y[idx])[0, 1])
    bs = np.array([b for b in bs if not np.isnan(b)])
    ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (None, None)
    return float(r), ci


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    out_root = pathlib.Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "A":
        # sanity: spatial I task0 × n_eps
        suite = "safelibero_spatial"; level = "I"
        nmr_all = []
        for ep in range(args.n_eps):
            oj = str(out_root / f"sanity_task0_ep{ep}.json")
            hd = str(out_root / "heatmaps_sanity")
            r = run_one(args, suite, level, 0, ep, oj, hd)
            if r: nmr_all.append((ep, r["nmr_nuis_mean"], r["nmr_sup_mean"], r["nmr_act_mean"], r.get("done"), r.get("collide")))
        logging.info("=== 阶段A sanity 汇总 ===")
        for ep, n, s, a, d, c in nmr_all:
            logging.info(f"  ep{ep}: NMR(nuis/sup/act)={n:.3f}/{s:.3f}/{a:.3f} done={d} collide={c}")
        if nmr_all:
            n = np.array([x[1] for x in nmr_all])
            logging.info(f"  NMR_nuis mean={n.mean():.3f} std={n.std():.3f} (论文 front-view 0.24-0.56)")
        json.dump({"stage": "A", "method": args.method, "eps": [{"ep":e,"nmr_nuis":n,"nmr_sup":s,"nmr_act":a,"done":d,"collide":c} for e,n,s,a,d,c in nmr_all]},
                  open(out_root/"sanity_summary.json","w"), indent=2, ensure_ascii=False)
        return

    # 阶段B: 4 suite × 4 task × n_eps
    points = []  # (suite, task_idx, nmr_mean, sr)
    for suite_key, suite_name in SUITES.items():
        level = "I"
        sr_map = load_per_task_sr(args, suite_name, level)
        for tidx in range(4):
            nmrs = []
            for ep in range(args.n_eps):
                oj = str(out_root / f"{suite_key}_{level}_task{tidx}_ep{ep}.json")
                r = run_one(args, suite_name, level, tidx, ep, oj, "")
                if r and r["nmr_nuis_mean"] is not None:
                    nmrs.append(r["nmr_nuis_mean"])
            if not nmrs: continue
            nmr = float(np.mean(nmrs))
            sr = sr_map.get(tidx)
            points.append((suite_key, tidx, nmr, sr))
            logging.info(f"  {suite_key} task{tidx}: NMR={nmr:.3f} SR={sr} (n_ep={len(nmrs)})")

    # Pearson NMR vs SR
    xs = [p[2] for p in points if p[3] is not None]
    ys = [p[3] for p in points if p[3] is not None]
    r, ci = pearson(xs, ys) if xs else (None, None)
    logging.info(f"=== 阶段B: Pearson(NMR,SR) r={r} CI={ci} (论文 r≈-0.77, n={len(xs)}) ===")

    json.dump({"stage": "B", "method": args.method, "points": points,
               "pearson_r": r, "pearson_ci": ci, "paper_r": -0.77, "n_tasks": len(xs)},
              open(out_root/"correlation.json","w"), indent=2, ensure_ascii=False)
    _plot(out_root, points, r, ci)


def _plot(out_root, points, r, ci):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib 缺失,跳过绘图"); return
    ps = [p for p in points if p[3] is not None]
    if not ps: return
    x = [p[2] for p in ps]; y = [p[3] for p in ps]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y, c="tab:red", s=60, zorder=3)
    for p in ps: ax.annotate(f"{p[0][:3]}t{p[1]}", (p[2], p[3]), fontsize=7)
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1); xx = np.array([min(x), max(x)])
        ax.plot(xx, m*xx+b, "k--", lw=1)
    ax.set_xlabel("NMR (Ω_nuis mass @k=10%)")
    ax.set_ylabel("Success Rate")
    ax.set_title(f"NMR vs SR  r={r:.3f}  [{ci[0]:.2f},{ci[1]:.2f}]  (paper r≈−0.77)\n"
                 f"π0.5 on LIBERO · {len(ps)} tasks · {ps[0][0].split('_')[0] if ps else ''}")
    fig.tight_layout(); fig.savefig(out_root/"NMR_vs_SR.png", dpi=150)
    logging.info(f"散点图 → {out_root/'NMR_vs_SR.png'}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
