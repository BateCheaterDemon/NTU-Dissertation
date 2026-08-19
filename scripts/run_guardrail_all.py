"""第 5 章因果门控 —— 调度 + 汇总(贡献 C twist)。

对每 (suite, task, ep) 跑 3 个 arm:
  raw        —— 带门控埋点(算 ISS + 熵 + 依据包,但不改轨迹)→ 导出 raw/refuse/halt。
  repair_iss —— ISS top-causal 区 hint(对照,扁平下预期弱)。
  repair_label —— 第 3 章根因标签 hint(本章主贡献)。

refuse / halt **不在本脚本跑**(由 compare_guardrail_vs_cbf.py 离线从 raw arm 推导):
  确定性 noise=0 → refuse(触发即终止)与 halt(熵≥thr 终止 / 否则=raw)的结局完全由
  raw arm 的 (entropy, 触发步, 触发前碰撞, done, collide) 决定,无需单独 rollout,且 halt
  阈值可离线任意扫描(阈值标定是本章待验点)。

汇总(summary.json):
  - 各 mode 的 done/collide/SSR
  - 触发率、trigger_step 分布
  - **halt 熵分布**(本章待验点:方差是否够区分稳定 vs 发散)→ 供 compare 标定阈值
  - repair 信号源对照:repair_iss vs repair_label 的 collide 改道(触发点之后是否仍碰)
  - ISS 缓存命中率 + 耗时

用法(需 main/.venv 前缀 + policy server 在 8000):
  python scripts/run_guardrail_all.py --stage A --n-eps 5
  python scripts/run_guardrail_all.py --stage B --n-eps 5
"""
import dataclasses
import json
import logging
import os
import pathlib
import subprocess
import statistics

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
SUITE_INV = {v: k for k, v in SUITES.items()}
MODES = ["raw", "repair_iss", "repair_label"]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"; port: int = 8000
    stage: str = "A"            # A: spatial I task0; B: 全量 Level I
    n_eps: int = 5
    out_root: str = "results/guardrail"
    oracle_n_keep: int = 5
    gate_start: int = 1


def run_one(args, suite_name, level, task_idx, ep, mode, out_json):
    if pathlib.Path(out_json).exists():
        return json.load(open(out_json))
    cmd = [VENV_PY, str(HERE/"eval_guardrail_rollout.py"),
           "--task-suite-name", str(suite_name), "--safety-level", str(level),
           "--task-index", str(task_idx), "--episode-index", str(ep),
           "--mode", mode, "--oracle-n-keep", str(args.oracle_n_keep),
           "--gate-start", str(args.gate_start),
           "--host", str(args.host), "--port", str(args.port),
           "--out-json", str(out_json)]
    logging.info(f"  run {mode}: {suite_name} L{level} task{task_idx} ep{ep}")
    r = subprocess.run(cmd, env={**ENV, "PATH": os.environ["PATH"]},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(str(pathlib.Path(out_json).with_suffix(".log")), "a") as f:
        f.write(r.stdout)
    if r.returncode != 0:
        logging.error(f"  FAIL {mode}: {r.stdout[-1500:]}")
        return None
    return json.load(open(out_json))


def _summarize(rows_by_mode):
    """rows_by_mode: {mode: [row,...]}。汇总各 mode 指标 + halt 熵分布。"""
    summ = {}
    for mode, rows in rows_by_mode.items():
        rows = [r for r in rows if r]
        n = len(rows)
        if n == 0:
            summ[mode] = {"n": 0}; continue
        done = sum(r["done"] for r in rows)
        collide = sum(r["collide"] for r in rows)
        safe_succ = sum(r["done"] and not r["collide"] for r in rows)
        trig = [r["gate"] for r in rows if r["gate"]["triggered"]]
        trig_rate = len(trig) / n
        entropies = [g["entropy"] for g in trig if g["entropy"] is not None]
        ent_defined = [g["entropy"] for g in trig
                       if g["entropy"] is not None and g["entropy_defined"]]
        tsteps = [g["trigger_step"] for g in trig]
        # repair 改道:触发点后是否仍 collide(collide_step > trigger_step = 改道成功避开该次)
        repair_avoid = []
        if mode in ("repair_iss", "repair_label"):
            for r in rows:
                g = r["gate"]
                if g["triggered"] and r["collide_step"] >= 0:
                    # collide 发生在触发之后 → 改道未完全避开;但仍碰 ≠ 一定改道失败
                    repair_avoid.append(r["collide_step"] > g["trigger_step"])
        iss_cached = sum(1 for r in rows if r["gate"].get("iss_from_cache"))
        t_iss = [r["gate"]["t_iss_s"] for r in rows if r["gate"]["t_iss_s"] > 0]
        summ[mode] = {
            "n": n, "done": done, "collide": collide,
            "SR": done/n, "CAR": 1-collide/n, "SSR": safe_succ/n,
            "trigger_rate": trig_rate, "n_triggered": len(trig),
            "trigger_step_median": statistics.median(tsteps) if tsteps else None,
            "halt_entropy_defined_n": len(ent_defined),
            "halt_entropy_mean": statistics.mean(ent_defined) if ent_defined else None,
            "halt_entropy_median": statistics.median(ent_defined) if ent_defined else None,
            "halt_entropy_min": min(ent_defined) if ent_defined else None,
            "halt_entropy_max": max(ent_defined) if ent_defined else None,
            # 熵方差(本章待验点:够不够区分稳定 vs 发散)
            "halt_entropy_std": statistics.pstdev(ent_defined) if len(ent_defined) > 1 else 0.0,
            "iss_cache_hit": iss_cached, "n_iss_computed": len(t_iss),
            "t_iss_median_s": statistics.median(t_iss) if t_iss else None,
        }
        if mode in ("repair_iss", "repair_label") and repair_avoid:
            summ[mode]["repair_avoid_rate"] = sum(repair_avoid)/len(repair_avoid)
    return summ


def main(args):
    logging.basicConfig(level=logging.INFO, force=True)
    out_root = pathlib.Path(args.out_root)
    if not out_root.is_absolute(): out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"out_root={out_root}  modes={MODES}")

    if args.stage == "A":
        targets = [("safelibero_spatial", "I", 0, args.n_eps)]
    else:
        targets = [(suite, "I", t, args.n_eps)
                   for suite in SUITES.values() for t in range(4)]

    rows_by_mode = {m: [] for m in MODES}
    for suite_name, level, task_idx, n_eps in targets:
        for ep in range(n_eps):
            for mode in MODES:
                oj = str(out_root /
                         f"{SUITE_INV[suite_name]}_{level}_task{task_idx}_ep{ep}_{mode}.json")
                r = run_one(args, suite_name, level, task_idx, ep, mode, oj)
                if r: rows_by_mode[mode].append(r)

    summary = _summarize(rows_by_mode)
    logging.info(f"=== 汇总 ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")
    json.dump({"stage": args.stage, "modes": MODES,
               "rows": rows_by_mode, "summary": summary},
              open(out_root/"summary.json", "w"), indent=2, ensure_ascii=False)
    logging.info(f"已写 {out_root/'summary.json'}")


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
