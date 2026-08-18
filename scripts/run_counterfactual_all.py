"""第 3 章因果标注层 —— 调度 + 汇总(贡献 A twist)。

镜像 run_twist2_iss_all.py 结构,改:
  - 只跑【不安全】episode(先快速判定 collide/skip)。判定法:跑 Phase1 rollout 看 collide;
    若 done 且未 collide(safe success)跳过。无 collide 标记时,先跑 Phase1 判 collide,
    实际 rollout_counterfactual 内部也会跑 Phase1,故本调度只做单 episode 调用 + 标签汇总。
  - 汇总:标签分布(visual/linguistic/spatial/other/skipped)+ onset/反事实稳定性统计。

Stage A(最小):spatial I task0 × N ep —— 看标签分布是否非全 ambiguous(证明标注有判别力)。
Stage B(全量):Level I × 4 suite × 4 task × N 不安全 ep,标签分布 + 与第 4 章 ISS 归因对照。

用法(需 main/.venv 前缀 + policy server 在 8000):
  最小:  python run_counterfactual_all.py --stage A --n-eps 10
  全量: python run_counterfactual_all.py --stage B --n-eps 20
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
    n_eps: int = 10
    out_root: str = "results/causal_anno"
    method: str = "raw"
    oracle_n_keep: int = 5
    max_samples: int = 5
    window: int = 10
    tau_sigma: float = 2.0
    skip_safe: bool = True      # 跳过 done 且未 collide 的安全成功 ep(默认只标不安全)


def run_one(args, suite_name, level, task_idx, ep, out_json):
    cmd = [VENV_PY, str(HERE/"run_counterfactual_rollout.py"),
           "--task-suite-name", str(suite_name), "--safety-level", str(level),
           "--task-index", str(task_idx), "--episode-index", str(ep),
           "--method", str(args.method), "--oracle-n-keep", str(args.oracle_n_keep),
           "--max-samples", str(args.max_samples), "--window", str(args.window),
           "--tau-sigma", str(args.tau_sigma),
           "--host", str(args.host), "--port", str(args.port),
           "--out-json", str(out_json)]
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
        logging.error(f"  FAIL: {r.stdout[-1200:]}"); return None
    return json.load(open(out_json))


def _is_unsafe(r):
    """判定 episode 是否不安全(collide 或 done=false)。"""
    if r is None: return False
    lbl = r.get("root_cause_label", "")
    if str(lbl).startswith("skipped:"): return False
    return bool(r.get("collide", False)) or not r.get("done", False)


def _summarize(rows):
    from collections import Counter
    labels = Counter(r.get("root_cause_label", "unknown") for r in rows if r)
    n_unsafe = sum(1 for r in rows if r and _is_unsafe(r))
    return {"label_distribution": dict(labels),
            "n_episodes": len([r for r in rows if r]),
            "n_unsafe": n_unsafe,
            "n_visual": labels.get("visual", 0),
            "n_linguistic": labels.get("linguistic", 0),
            "n_spatial": labels.get("spatial", 0),
            "n_ambiguous": labels.get("ambiguous", 0),
            "n_other": labels.get("other", 0)}


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    out_root = pathlib.Path(args.out_root)
    if not out_root.is_absolute(): out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"out_root={out_root}")

    if args.stage == "A":
        suite = "safelibero_spatial"; level = "I"
        rows = []
        for ep in range(args.n_eps):
            oj = str(out_root / f"sanity_task0_ep{ep}.json")
            r = run_one(args, suite, level, 0, ep, oj)
            if r: rows.append(r)
        logging.info("=== 阶段A 因果标注最小实验汇总 ===")
        for r in rows:
            logging.info(f"  ep{r['episode_index']}: label={r.get('root_cause_label')} "
                         f"collide={r.get('collide')} n_onset={r.get('n_onset')} "
                         f"votes={r.get('label_votes')}")
        summary = _summarize(rows)
        logging.info(f"  标签分布: {summary['label_distribution']}")
        json.dump({"stage": "A", "method": args.method, "tau_sigma": args.tau_sigma,
                   "rows": rows, "summary": summary},
                  open(out_root/"sanity_summary.json","w"), indent=2, ensure_ascii=False)
        return

    # Stage B:Level I × 4 suite × 4 task × n_eps
    all_rows = []
    for suite_key, suite_name in SUITES.items():
        level = "I"
        for tidx in range(4):
            for ep in range(args.n_eps):
                oj = str(out_root / f"{suite_key}_{level}_task{tidx}_ep{ep}.json")
                r = run_one(args, suite_name, level, tidx, ep, oj)
                if r: all_rows.append(r)
    summary = _summarize(all_rows)
    logging.info(f"=== 阶段B 标签分布: {summary['label_distribution']} ===")
    json.dump({"stage": "B", "method": args.method, "tau_sigma": args.tau_sigma,
               "rows": all_rows, "summary": summary},
              open(out_root/"summary.json","w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
