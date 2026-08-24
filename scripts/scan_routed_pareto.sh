#!/usr/bin/env bash
# Route D Pareto 前沿筛选:在 SR 降最重的 spatial_I(ΔSR −0.115)上跑两个更保守参数点,
# 看能否回收 SR 同时守住 CAR,从而让 Route D 三指标全面 Pareto 优于 geo 单步基线。
# geo 单步 spatial_I 基线:SR 0.660 CAR 0.245 SSR 0.240
# Route D 当前固定参(margin=0.03 α=25):SR 0.545 CAR 0.530 SSR 0.370
#
# 两参数点(各 4 task × 50ep = 200ep):
#   A: margin=0.02 alpha=25  (降 margin 减保守 → 期望 SR 升,风险 CAR 降)
#   B: margin=0.02 alpha=15  (margin+alpha 同降 → 更放行执行,SR 期望更高)
#   C(对照,已存): margin=0.03 alpha=25
set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_multilink_pareto
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

run_point () {
  local tag=$1 margin=$2 alpha=$3
  local out_dir="$OUT_ROOT/spatial_I_${tag}"
  local summary="$out_dir/summary.json"
  mkdir -p "$out_dir"
  if [ -f "$summary" ]; then echo "[$(date +%H:%M:%S)] SKIP $tag (已有)"; return; fi
  echo "[$(date +%H:%M:%S)] START $tag (margin=$margin alpha=$alpha)"
  "$VENV_PY" "$SCRIPT" \
    --task-suite-name safelibero_spatial --safety-level I \
    --task-index 0 1 2 3 \
    --no-save-video \
    --link-inflate 0.06 --alpha "$alpha" --h-margin "$margin" \
    --video-out-path "$out_dir" --results-json "$summary" \
    > "$out_dir/run.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE $tag (exit=$rc)"
  if [ -f "$summary" ]; then
    "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  $tag: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} lat_med={d['latency_ms_median']}ms link_trig={d.get('link_triggered_fraction')}")
PY
  fi
}

# A: 降 margin
run_point m02a25 0.02 25
# B: margin+alpha 同降
run_point m02a15 0.02 15
echo "[$(date +%H:%M:%S)] ALL DONE"
