#!/usr/bin/env bash
# π0.5 + AEGIS CBF 安全层(几何版)全量复现调度脚本。
# 顺序跑 4 suite × 2 level = 8 个配置,每个 4 task × 50 episode = 200 ep。
# 共 1600 ep。关视频(--no-save-video)以加速。
# 障碍物几何用 sim ground-truth(AABB 半轴 + body 朝向),非视觉感知。
# 每个 config 的 summary 写到 results/cbf_geo/<suite>_<level>/summary.json。
# 用法:nohup bash run_all_cbf_geo.sh > results/cbf_geo/_dispatch.log 2>&1 &
#
# 已在跑的配置会被跳过(检测 summary.json 存在)。

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_geo.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results/cbf_geo
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

SUITES=(spatial object goal long)
LEVELS=(I II)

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
      --video-out-path "$out_dir" \
      --results-json "$summary" \
      > "$out_dir/run.log" 2>&1
    rc=$?
    echo "[$(date +%H:%M:%S)] DONE $name (exit=$rc)"
    if [ -f "$summary" ]; then
      "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} lat_med={d['latency_ms_median']}ms")
PY
    fi
  done
done
echo "[$(date +%H:%M:%S)] ALL DONE"
