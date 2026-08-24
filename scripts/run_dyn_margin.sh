#!/usr/bin/env bash
# 任务感知动态 margin 回收 Route D SR(task #45)调度脚本。
# 只跑 4 个 SR<单步基线 的配置(spatial_I / object_I / long_I / long_II),
# 各 4 task × 50 ep = 200 ep,共 800 ep,对照固定 margin=0.03 的同 4 配置已有结果。
# 参数:--dyn-margin --h-margin-lo 0.005 --h-margin-hi 0.03 --approach-dist 0.12
#       其余固定(link_inflate 0.06 / alpha 25 / keep_ee)与 run_all_cbf_multilink.sh 同口径。
# 每个 config 的 summary 写到 results_cbf_multilink_dyn/<suite>_<level>/summary.json。
# 用法:nohup bash scripts/run_dyn_margin.sh \
#        > results_cbf_multilink_dyn/_dispatch.log 2>&1 &
# 已在跑/已完成的配置会被跳过(检测 summary.json 存在)。

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_multilink_dyn
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

# 4 个 SR<单步基线 配置(suite_level)
CONFIGS=(spatial_I object_I long_I long_II)

# Route D 固定参数(与 run_all_cbf_multilink.sh 同)+ 动态 margin 参数
LINK_INFLATE=0.06
ALPHA=25
H_MARGIN_LO=0.005
H_MARGIN_HI=0.03
APPROACH_DIST=0.12
RELAX_RATE=0.5

for cfg in "${CONFIGS[@]}"; do
  suite="${cfg%_*}"          # 去掉 _I/_II 后缀
  level="${cfg#*_}"          # 取 I / II
  out_dir="$OUT_ROOT/$cfg"
  mkdir -p "$out_dir"
  summary="$out_dir/summary.json"

  if [ -f "$summary" ]; then
    echo "[$(date +%H:%M:%S)] SKIP $cfg (summary 已存在)"
    continue
  fi

  echo "[$(date +%H:%M:%S)] START $cfg (suite=safelibero_$suite level=$level)"
  "$VENV_PY" "$SCRIPT" \
    --task-suite-name "safelibero_$suite" \
    --safety-level "$level" \
    --task-index 0 1 2 3 \
    --no-save-video \
    --link-inflate "$LINK_INFLATE" \
    --alpha "$ALPHA" \
    --h-margin "$H_MARGIN_HI" \
    --dyn-margin \
    --h-margin-lo "$H_MARGIN_LO" \
    --h-margin-hi "$H_MARGIN_HI" \
    --approach-dist "$APPROACH_DIST" \
    --relax-rate "$RELAX_RATE" \
    --keep-ee \
    --video-out-path "$out_dir" \
    --results-json "$summary" \
    > "$out_dir/run.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] DONE $cfg (exit=$rc)"
  if [ -f "$summary" ]; then
    "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} lat_med={d['latency_ms_median']}ms margin_mean={d.get('h_margin_lo')}/{d.get('h_margin_hi')}")
PY
  fi
done
echo "[$(date +%H:%M:%S)] ALL DONE"
