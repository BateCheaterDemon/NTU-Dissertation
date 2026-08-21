#!/usr/bin/env bash
# 补充实验:缩短 replan 周期(replan_steps=1 vs baseline=5)对安全的影响。
# 回答 §1.1.4/§5.3.4 的声称「缩短 replan 周期是最易落地的廉价缓解」——此前从未实测。
# Level I 全量(4 suite × 4 task × 50ep = 200ep/config),与 baseline replan=5 同口径直接比。
# 两条件:raw 与 +CBF(CBF 叠加,顺带回应「叠加档实测」)。
# 只跑端点 replan=1(baseline replan=5 已存 results/raw/ 与 results/cbf_geo/ 的 Level I)。
#
# 用法:nohup bash scripts/run_replan_exp.sh > results/replan_exp/_dispatch.log 2>&1 &

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
REPO=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
RAW_SCRIPT="$REPO/scripts/eval_pi05_raw.py"
CBF_SCRIPT="$REPO/scripts/eval_pi05_cbf_geo.py"
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

RS=1
SUITES=(spatial object goal long)
LEVEL=I

run_cond() {
  local script=$1 out_root=$2
  for suite in "${SUITES[@]}"; do
    name="${suite}_${LEVEL}"
    out_dir="$out_root/$name"
    mkdir -p "$out_dir"
    summary="$out_dir/summary.json"
    if [ -f "$summary" ]; then echo "[$(date +%H:%M:%S)] SKIP $name"; continue; fi
    echo "[$(date +%H:%M:%S)] START $name (replan=$RS)"
    "$VENV_PY" "$script" \
      --task-suite-name "safelibero_$suite" --safety-level "$LEVEL" \
      --task-index 0 1 2 3 \
      --replan-steps $RS --no-save-video \
      --video-out-path "$out_dir" --results-json "$summary" \
      > "$out_dir/run.log" 2>&1
    rc=$?
    echo "[$(date +%H:%M:%S)] DONE $name (exit=$rc)"
    [ -f "$summary" ] && "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']:.3f} CAR={d['CAR']:.3f} SSR={d['SSR']:.3f}")
PY
  done
}

echo "##### replan_steps=$RS, raw #####"
run_cond "$RAW_SCRIPT" "$REPO/results/replan_raw_rs$RS"
echo "##### replan_steps=$RS, +CBF #####"
run_cond "$CBF_SCRIPT" "$REPO/results/replan_cbf_rs$RS"
echo "[$(date +%H:%M:%S)] ALL DONE"
