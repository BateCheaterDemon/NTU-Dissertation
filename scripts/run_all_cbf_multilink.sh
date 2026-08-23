#!/usr/bin/env bash
# π0.5 + 多点/臂体 CBF(Route D)全量泛化调度脚本。
# 固定参数(task3 最优):h_margin=0.03 link_inflate=0.06 alpha=25 keep_ee
# 4 suite × 2 level = 8 配置 × 4 task × 50 episode = 1600 ep。
# 与 run_all_cbf_geo.sh(单步基线)同口径,直接对比。
# 每个 config 的 summary 写到 results_cbf_multilink/<suite>_<level>/summary.json。
# 用法:nohup bash scripts/run_all_cbf_multilink.sh \
#        > results_cbf_multilink/_dispatch.log 2>&1 &
# 已在跑/已完成的配置会被跳过(检测 summary.json 存在)。

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_multilink
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

SUITES=(spatial object goal long)
LEVELS=(I II)

# Route D 固定参数(task3 最优,全场景统一)
HMARGIN=0.03
LINK_INFLATE=0.06
ALPHA=25

for suite in "${SUITES[@]}"; do
  for level in "${LEVELS[@]}"; do
    name="${suite}_${level}"
    out_dir="$OUT_ROOT/$name"
    mkdir -p "$out_dir"
    summary="$out_dir/summary.json"

    if [ -f "$summary" ]; then
      echo "[$(date +%H:%M:%S)] SKIP $name (summary 已存在)"
      continue
    fi

    echo "[$(date +%H:%M:%S)] START $name (suite=safelibero_$suite level=$level)"
    "$VENV_PY" "$SCRIPT" \
      --task-suite-name "safelibero_$suite" \
      --safety-level "$level" \
      --task-index 0 1 2 3 \
      --no-save-video \
      --link-inflate "$LINK_INFLATE" \
      --alpha "$ALPHA" \
      --h-margin "$HMARGIN" \
      --video-out-path "$out_dir" \
      --results-json "$summary" \
      > "$out_dir/run.log" 2>&1
    rc=$?
    echo "[$(date +%H:%M:%S)] DONE $name (exit=$rc)"
    if [ -f "$summary" ]; then
      "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} lat_med={d['latency_ms_median']}ms link_trig={d.get('link_triggered_fraction')}")
PY
    fi
  done
done
echo "[$(date +%H:%M:%S)] ALL DONE"
