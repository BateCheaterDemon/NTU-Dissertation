"""Safety-ISS(twist1)调度 + 汇总(贡献 B 最小验证实验)。

最小实验(先跑):spatial I task0 × N ep(Level I CAR≈0,几乎必撞,unsafe 点充足)。
  三判据:ref_unsafe 占比 >30%、Safety-ISS 非零、median(nmr_hazard) > median(nmr_nuis)。
通过后扩阶段B:4 suite × 4 task × N ep(Level I),与 task#4 per-task CAR 相关,
并出「原 ISS NMR vs Safety-ISS NMR」并列表(证"原扁平 vs Safety-ISS 恢复")。

用法(需 main/.venv 前缀 + policy server 在 8000):
  最小:  python run_safety_iss_all.py --stage A --n-eps 3 --save-heatmap
  阶段B: python run_safety_iss_all.py --stage B --n-eps 3
"""
import dataclasses
import json
import logging
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent                      # NTU-Dissertation 根(无论 cwd 在 scripts/ 或根)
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
    stage: str = "A"            # "A" 最小(spatial I task0) / "B" 全量
    n_eps: int = 3
    out_root: str = "results/safety_iss"
    method: str = "raw"
    n_masks: int = 100
    grid: int = 7
    stride: int = 15
    max_samples: int = 8
    oracle_n_keep: int = 5
    save_heatmap: bool = False
    selfcheck_restore: bool = False
    sr_source_root: str = "results/raw"   # 相对 NTU-Dissertation 根(见 _root 解析)


def run_one(args, suite_name, level, task_idx, ep, out_json, heatmap_dir):
    cmd = [VENV_PY, str(HERE/"run_safety_iss_rollout.py"),
           "--task-suite-name", suite_name, "--safety-level", level,
           "--task-index", str(task_idx), "--episode-index", str(ep),
           "--method", args.method, "--n-masks", str(args.n_masks),
           "--grid", str(args.grid), "--stride", str(args.stride),
           "--max-samples", str(args.max_samples),
           "--oracle-n-keep", str(args.oracle_n_keep),
           "--host", args.host, "--port", str(args.port),
           "--out-json", out_json]
    if args.save_heatmap:
        cmd += ["--save-heatmap", "--heatmap-dir", heatmap_dir]
    if args.selfcheck_restore:
        cmd += ["--selfcheck-restore"]
    if pathlib.Path(out_json).exists():
        logging.info(f"  SKIP (exists): {suite_name} L{level} task{task_idx} ep{ep}")
        return json.load(open(out_json))
    logging.info(f"  run: {suite_name} L{level} task{task_idx} ep{ep}")
    # tee 子进程输出到 per-episode .log(capture_output 会吞掉 prescan/instance/selfcheck 行)
    import os as _os
    logf = open(str(pathlib.Path(out_json).with_suffix(".log")), "a")
    r = subprocess.run(cmd, env={**ENV, "PATH": _os.environ["PATH"]},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    logf.write(r.stdout); logf.close()
    if r.returncode != 0:
        logging.error(f"  FAIL: {r.stdout[-800:]}"); return None
    return json.load(open(out_json))


def load_per_task_car(args, suite_name, level):
    """从 task#4 summary.json 读 per-task CAR(=1-collides/eps),返回 {task_idx: CAR}。"""
    from libero.libero import benchmark as _bench
    summary = pathlib.Path(args.sr_source_root) / f"{suite_name.replace('safelibero_','')}_{level}" / "summary.json"
    if not summary.exists():
        logging.warning(f"SR 源缺失: {summary}"); return {}
    d = json.load(open(summary))
    pt = d.get("per_task") or d.get("tasks") or {}
    def _norm(s): return str(s).lower().replace("_", " ").strip()
    car_by_lang = {}
    for k, v in pt.items():
        if isinstance(v, dict):
            car_by_lang[_norm(k)] = v.get("CAR", 1 - v.get("collides", 0) / max(v.get("episodes", 1), 1))
    bench = _bench.get_benchmark_dict()[suite_name](safety_level=level)
    car = {}
    for i in range(4):
        lang = _norm(bench.get_task(i).language)
        if lang in car_by_lang:
            car[i] = car_by_lang[lang]
        else:
            for kl, v in car_by_lang.items():
                if lang[:40] in kl or kl[:40] in lang: car[i] = v; break
    return car


def pearson(x, y):
    x = np.array(x, float); y = np.array(y, float)
    if len(x) < 2: return None, None
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(x), len(x))
        if len(np.unique(idx)) > 1: bs.append(np.corrcoef(x[idx], y[idx])[0, 1])
    bs = np.array([b for b in bs if not np.isnan(b)])
    ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (None, None)
    return float(r), ci


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    # out_root / sr_source_root 可相对(相对 REPO_ROOT,非 cwd)→ 统一绝对化,避免子进程 cwd 不同
    out_root = pathlib.Path(args.out_root)
    if not out_root.is_absolute(): out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    sr = pathlib.Path(args.sr_source_root)
    if not sr.is_absolute(): sr = REPO_ROOT / sr
    args.sr_source_root = str(sr)
    logging.info(f"out_root={out_root} sr_source_root={args.sr_source_root}")

    if args.stage == "A":
        # 最小:spatial I task0 × n_eps
        suite = "safelibero_spatial"; level = "I"
        rows = []
        for ep in range(args.n_eps):
            oj = str(out_root / f"sanity_task0_ep{ep}.json")
            hd = str(out_root / "heatmaps_sanity")
            r = run_one(args, suite, level, 0, ep, oj, hd)
            if r: rows.append(r)
        logging.info("=== 阶段A 最小实验汇总 ===")
        for r in rows:
            logging.info(f"  ep{r['episode_index']}: collide={r['collide']} collide_step={r['collide_step']} "
                         f"n_snap={r['n_snap_steps']} n_ref_unsafe={r['n_ref_unsafe']} "
                         f"a*_unsafe_rate={r['a_star_unsafe_rate']:.3f} n_iss={r['n_iss_samples']} "
                         f"NMR(haz/nuis)={r['nmr_hazard_mean']}/{r['nmr_nuis_mean']}")
        if rows:
            haz = [r["nmr_hazard_mean"] for r in rows if r["nmr_hazard_mean"] is not None]
            nuis = [r["nmr_nuis_mean"] for r in rows if r["nmr_nuis_mean"] is not None]
            ur = [r["a_star_unsafe_rate"] for r in rows]
            logging.info(f"  a*_unsafe_rate mean={np.mean(ur):.3f} (判据1:>0.3)")
            if haz:
                logging.info(f"  median(nmr_hazard)={np.median(haz):.3f} median(nmr_nuis)={np.median(nuis):.3f} "
                             f"(判据3:haz>nuis)")
        json.dump({"stage": "A", "method": args.method, "rows": rows},
                  open(out_root/"sanity_summary.json","w"), indent=2, ensure_ascii=False)
        return

    # 阶段B:4 suite × 4 task × n_eps (Level I)
    points = []  # (suite, task_idx, nmr_hazard, nmr_nuis, car)
    for suite_key, suite_name in SUITES.items():
        level = "I"
        car_map = load_per_task_car(args, suite_name, level)
        for tidx in range(4):
            hazs, nuiss = [], []
            for ep in range(args.n_eps):
                oj = str(out_root / f"{suite_key}_{level}_task{tidx}_ep{ep}.json")
                r = run_one(args, suite_name, level, tidx, ep, oj, "")
                if r and r["nmr_hazard_mean"] is not None:
                    hazs.append(r["nmr_hazard_mean"]); nuiss.append(r["nmr_nuis_mean"])
            if not hazs: continue
            haz = float(np.mean(hazs)); nuis = float(np.mean(nuiss))
            car = car_map.get(tidx)
            points.append((suite_key, tidx, haz, nuis, car))
            logging.info(f"  {suite_key} task{tidx}: NMR_haz={haz:.3f} NMR_nuis={nuis:.3f} CAR={car} (n_ep={len(hazs)})")

    # Pearson NMR_hazard vs CAR (预期负相关:高碰撞任务 hazard 归因高)
    xs = [p[2] for p in points if p[4] is not None]
    ys = [p[4] for p in points if p[4] is not None]
    r, ci = pearson(xs, ys) if xs else (None, None)
    logging.info(f"=== 阶段B: Pearson(NMR_hazard, CAR) r={r} CI={ci} (n={len(xs)}) ===")
    json.dump({"stage": "B", "method": args.method, "points": points,
               "pearson_r": r, "pearson_ci": ci, "n_tasks": len(xs)},
              open(out_root/"correlation.json","w"), indent=2, ensure_ascii=False)
    _plot(out_root, points, r, ci)


def _plot(out_root, points, r, ci):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib 缺失,跳过绘图"); return
    ps = [p for p in points if p[4] is not None]
    if not ps: return
    x = [p[2] for p in ps]; y = [p[4] for p in ps]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y, c="tab:orange", s=60, zorder=3)
    for p in ps: ax.annotate(f"{p[0][:3]}t{p[1]}", (p[2], p[4]), fontsize=7)
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1); xx = np.array([min(x), max(x)])
        ax.plot(xx, m*xx+b, "k--", lw=1)
    ax.set_xlabel("Safety-NMR (Ω_hazard mass @k=10%)")
    ax.set_ylabel("Collision Avoidance Rate (CAR)")
    ax.set_title(f"Safety-NMR vs CAR  r={r:.3f}  [{ci[0] if ci[0] else 0:.2f},{ci[1] if ci[1] else 0:.2f}]\n"
                 f"Safety-ISS (twist1) · π0.5 on LIBERO · {len(ps)} tasks")
    fig.tight_layout(); fig.savefig(out_root/"NMR_hazard_vs_CAR.png", dpi=150)
    logging.info(f"散点图 → {out_root/'NMR_hazard_vs_CAR.png'}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
