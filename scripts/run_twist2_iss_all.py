"""twist2(多模态 ISS)调度 + 汇总(贡献 B 第二支)。

镜像 run_safety_iss_all.py 结构,增 twist2 专属诊断:
  - ref 分布模态数(GMM BIC):判 π0.5 是否多模态(twist2 动机前提)
  - mode_ge2_rate:多模态采样点占比
  - Pearson(NMR_hazard, CAR):与 task#4 per-task CAR 相关(同 twist1 口径)

Stage A(最小):spatial I task0 × N ep —— 三分支判别:
  (a) mode=1 占 >70% → π0.5 单模态 → twist2≈原ISS 仍扁平 → 负面升级(不扩 Stage B)
  (b) mode≥2 但 nmr_hazard≤nmr_nuis → 多模态成立但因果仍弥散
  (c) mode≥2 且 nmr_hazard>nmr_nuis 且 max/med>1.3 → 恢复判别力 → 扩 Stage B
Stage A 第一步先看 ref per-dim std:<0.01 → 近确定性,直接判分支(a)。

Stage B(扩):4 suite × 4 task × N ep(Level I),与 task#4 per-task CAR Pearson。

用法(需 main/.venv 前缀 + policy server 在 8000):
  最小:  python run_twist2_iss_all.py --stage A --n-eps 3
  阶段B: python run_twist2_iss_all.py --stage B --n-eps 3
"""
import dataclasses
import json
import logging
import pathlib
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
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
    out_root: str = "results/twist2_iss"
    method: str = "raw"
    n_masks: int = 100
    grid: int = 7
    stride: int = 15
    max_samples: int = 8
    oracle_n_keep: int = 5      # 仅供复用 twist1 onset 选点(不参与打分)
    m_ref: int = 20; m_mask: int = 20
    divergence: str = "sw2"     # "sw2" 或 "energy"(ablation)
    L: int = 50
    n_keep: int = 1
    save_heatmap: bool = False
    sr_source_root: str = "results/raw"   # 相对 NTU-Dissertation 根


def run_one(args, suite_name, level, task_idx, ep, out_json, heatmap_dir):
    cmd = [VENV_PY, str(HERE/"run_twist2_iss_rollout.py"),
           "--task-suite-name", suite_name, "--safety-level", level,
           "--task-index", str(task_idx), "--episode-index", str(ep),
           "--method", args.method, "--n-masks", str(args.n_masks),
           "--grid", str(args.grid), "--max-samples", str(args.max_samples),
           "--oracle-n-keep", str(args.oracle_n_keep),
           "--m-ref", str(args.m_ref), "--m-mask", str(args.m_mask),
           "--divergence", args.divergence, "--L", str(args.L),
           "--n-keep", str(args.n_keep),
           "--host", args.host, "--port", str(args.port),
           "--out-json", out_json]
    if args.save_heatmap:
        cmd += ["--save-heatmap", "--heatmap-dir", heatmap_dir]
    if pathlib.Path(out_json).exists():
        logging.info(f"  SKIP (exists): {suite_name} L{level} task{task_idx} ep{ep}")
        return json.load(open(out_json))
    logging.info(f"  run: {suite_name} L{level} task{task_idx} ep{ep}")
    import os as _os
    logf = open(str(pathlib.Path(out_json).with_suffix(".log")), "a")
    r = subprocess.run(cmd, env={**ENV, "PATH": _os.environ["PATH"]},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    logf.write(r.stdout); logf.close()
    if r.returncode != 0:
        logging.error(f"  FAIL: {r.stdout[-800:]}"); return None
    return json.load(open(out_json))


def load_per_task_car(args, suite_name, level):
    """从 task#4 summary.json 读 per-task CAR(同 run_safety_iss_all.py)。"""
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


def _summarize_stageA(rows):
    """三分支判别:mode 占比 + max/med + nmr_hazard vs nmr_nuis。"""
    all_modes = [m for r in rows for m in r.get("mode_counts", [])]
    all_maxmed = [r.get("max_over_median_mean") for r in rows if r.get("max_over_median_mean") is not None]
    haz = [r["nmr_hazard_mean"] for r in rows if r["nmr_hazard_mean"] is not None]
    nuis = [r["nmr_nuis_mean"] for r in rows if r["nmr_nuis_mean"] is not None]
    # 分支判定
    if not all_modes:
        branch = "no_samples"
    else:
        mode1_rate = float(np.mean([m == 1 for m in all_modes]))
        multi_rate = float(np.mean([m >= 2 for m in all_modes]))
        haz_le_nuis = (np.median(haz) <= np.median(nuis)) if haz and nuis else True
        if mode1_rate > 0.7:
            branch = "a_unimodal"
        elif multi_rate > 0.3 and not haz_le_nuis:
            branch = "c_recovered"
        else:
            branch = "b_multimodal_diffuse"
    return {
        "mode_counts_all": all_modes,
        "mode1_rate": float(np.mean([m == 1 for m in all_modes])) if all_modes else None,
        "mode_ge2_rate": float(np.mean([m >= 2 for m in all_modes])) if all_modes else None,
        "max_over_median_mean": float(np.mean(all_maxmed)) if all_maxmed else None,
        "median_nmr_hazard": float(np.median(haz)) if haz else None,
        "median_nmr_nuis": float(np.median(nuis)) if nuis else None,
        "branch": branch,
    }


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    out_root = pathlib.Path(args.out_root)
    if not out_root.is_absolute(): out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    sr = pathlib.Path(args.sr_source_root)
    if not sr.is_absolute(): sr = REPO_ROOT / sr
    args.sr_source_root = str(sr)
    logging.info(f"out_root={out_root} sr_source_root={args.sr_source_root}")

    if args.stage == "A":
        suite = "safelibero_spatial"; level = "I"
        rows = []
        for ep in range(args.n_eps):
            oj = str(out_root / f"sanity_task0_ep{ep}.json")
            hd = str(out_root / "heatmaps_sanity")
            r = run_one(args, suite, level, 0, ep, oj, hd)
            if r: rows.append(r)
        logging.info("=== 阶段A twist2 最小实验汇总 ===")
        for r in rows:
            mc = r.get("mode_counts", [])
            logging.info(f"  ep{r['episode_index']}: modes={mc} "
                         f"max/med={r.get('max_over_median_mean')} "
                         f"NMR(haz/nuis)={r['nmr_hazard_mean']}/{r['nmr_nuis_mean']} "
                         f"| active max/med={r.get('max_over_median_active_mean')} "
                         f"haz/nuis={r.get('nmr_hazard_active_mean')}/{r.get('nmr_nuis_active_mean')}")
        summary = _summarize_stageA(rows)
        logging.info(f"  mode1_rate={summary['mode1_rate']} mode_ge2_rate={summary['mode_ge2_rate']}")
        logging.info(f"  median(nmr_hazard)={summary['median_nmr_hazard']} "
                     f"median(nmr_nuis)={summary['median_nmr_nuis']}")
        logging.info(f"  max_over_median_mean={summary['max_over_median_mean']}")
        # B1 维度稀释对照:active-dim(仅末端平移)vs 全 7 维
        act_haz = [r.get("nmr_hazard_active_mean") for r in rows
                   if r.get("nmr_hazard_active_mean") is not None]
        act_nuis = [r.get("nmr_nuis_active_mean") for r in rows
                    if r.get("nmr_nuis_active_mean") is not None]
        act_mm = [r.get("max_over_median_active_mean") for r in rows
                  if r.get("max_over_median_active_mean") is not None]
        if act_haz:
            logging.info(f"  [B1 维度稀释] active-dim median(haz)={np.median(act_haz):.3f} "
                         f"median(nuis)={np.median(act_nuis):.3f} "
                         f"max/med={np.mean(act_mm):.3f}  (全维 {summary['max_over_median_mean']:.3f})")
            if np.median(act_haz) > np.median(act_nuis):
                logging.info("  [B1] active-dim 恢复 hazard>nuis → 维度稀释成立,信号在平移维")
            else:
                logging.info("  [B1] active-dim 仍 hazard≤nuis → 非维度稀释,扁平=真无信号")
        logging.info(f"  三分支判定: {summary['branch']}")
        logging.info(f"    a_unimodal=π0.5单模态→负面升级(不扩B);"
                     f"b_multimodal_diffuse=多模态但因果弥散;c_recovered=恢复判别力→扩B")
        json.dump({"stage": "A", "method": args.method, "divergence": args.divergence,
                   "rows": rows, "summary": summary},
                  open(out_root/"sanity_summary.json","w"), indent=2, ensure_ascii=False)
        return

    # Stage B:4 suite × 4 task × n_eps (Level I)
    points = []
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
            logging.info(f"  {suite_key} task{tidx}: NMR_haz={haz:.3f} NMR_nuis={nuis:.3f} CAR={car}")

    xs = [p[2] for p in points if p[4] is not None]
    ys = [p[4] for p in points if p[4] is not None]
    r, ci = pearson(xs, ys) if xs else (None, None)
    logging.info(f"=== 阶段B: Pearson(NMR_hazard, CAR) r={r} CI={ci} (n={len(xs)}) ===")
    json.dump({"stage": "B", "method": args.method, "divergence": args.divergence,
               "points": points, "pearson_r": r, "pearson_ci": ci, "n_tasks": len(xs)},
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
    ax.scatter(x, y, c="tab:purple", s=60, zorder=3)
    for p in ps: ax.annotate(f"{p[0][:3]}t{p[1]}", (p[2], p[4]), fontsize=7)
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1); xx = np.array([min(x), max(x)])
        ax.plot(xx, m*xx+b, "k--", lw=1)
    ax.set_xlabel("twist2-NMR (Ω_hazard mass @k=10%, sliced-W2)")
    ax.set_ylabel("Collision Avoidance Rate (CAR)")
    ax.set_title(f"twist2 NMR vs CAR  r={r:.3f}  [{ci[0] if ci[0] else 0:.2f},{ci[1] if ci[1] else 0:.2f}]\n"
                 f"multimodal-ISS · π0.5 · {len(ps)} tasks")
    fig.tight_layout(); fig.savefig(out_root/"NMR_hazard_vs_CAR.png", dpi=150)
    logging.info(f"散点图 → {out_root/'NMR_hazard_vs_CAR.png'}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
