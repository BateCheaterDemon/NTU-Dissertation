#!/usr/bin/env bash
# P1: Route D 三步修复消融(§5.5.1「三步修复缺一不可」的实证支撑)
#
# 背景:第5章 §5.5.1 宣称三步修复(指尖椭球 / 每步刷新 sim.data 句柄 / h_margin
# backup set)「均必要,缺一不可」,但此前只有轶事级证据(首版 CAR 全 0.0)。
# 贡献 D 是全篇唯一跨任务集正面结果,其消融缺失是最大单点答辩风险。
#
# 消融臂(A3 复用已有 results_cbf_multilink/,无需重跑):
#   A1 = 步1 单独        (指尖椭球 + stale handle + margin 0)
#   A2 = 步1+2           (指尖椭球 + live handle + margin 0)   → 仅「非穿透」
#   A3 = 步1+2+3 = RouteD(指尖椭球 + live handle + margin 0.03) → 已有
#   A4 = 步1+3(留一法)  (指尖椭球 + stale handle + margin 0.03)
#        A4 是关键:证明「缺步2 时即使加 margin 也救不回」,即步2 不可省。
#
# 用法(单 GPU/单 server):
#   bash scripts/run_p1_ablation.sh <PORT> <CONFIG_LIST>
#   CONFIG_LIST 形如 "spatial_I:A1 spatial_I:A2 spatial_I:A4"
set -u

PORT="${1:?need port}"
shift
JOBS="$*"

AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
SCRIPT="$ROOT/scripts/eval_pi05_cbf_multilink.py"
OUT_ROOT="$ROOT/results_p1_ablation"
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

# Route D 固定几何参数(与 run_all_cbf_multilink.sh 完全一致,唯一变量是消融开关)
LINK_INFLATE=0.06
ALPHA=25

mkdir -p "$OUT_ROOT"

for job in $JOBS; do
  cfg="${job%%:*}"      # e.g. spatial_I
  arm="${job##*:}"      # e.g. A1
  suite="${cfg%_*}"     # spatial
  level="${cfg##*_}"    # I

  case "$arm" in
    A1) HM=0.0;  STALE="--stale-handle" ;;
    A2) HM=0.0;  STALE="--no-stale-handle" ;;
    A4) HM=0.03; STALE="--stale-handle" ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac

  out_dir="$OUT_ROOT/${cfg}_${arm}"
  summary="$out_dir/summary.json"
  mkdir -p "$out_dir"

  if [ -f "$summary" ]; then
    echo "[$(date +%H:%M:%S)] SKIP ${cfg}_${arm} (summary 已存在)"
    continue
  fi

  echo "[$(date +%H:%M:%S)] START ${cfg}_${arm} (suite=$suite level=$level h_margin=$HM $STALE port=$PORT)"
  "$VENV_PY" "$SCRIPT" \
    --host 0.0.0.0 --port "$PORT" \
    --task-suite-name "safelibero_$suite" \
    --safety-level "$level" \
    --task-index 0 1 2 3 \
    --episode-index $(seq 0 49 | tr '\n' ' ') \
    --link-inflate "$LINK_INFLATE" \
    --alpha "$ALPHA" \
    --h-margin "$HM" \
    $STALE \
    --keep-ee \
    --no-save-video \
    --video-out-path "$out_dir" \
    --results-json "$summary" \
    > "$out_dir/run.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] DONE ${cfg}_${arm} (exit=$rc)"
  if [ -f "$summary" ]; then
    "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']} $arm: ep={d['total_episodes']} "
      f"SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} "
      f"stale={d.get('stale_handle')} hm={d.get('h_margin')} "
      f"link_trig={d.get('link_triggered_fraction')}")
PY
  fi
done
echo "[$(date +%H:%M:%S)] ALL DONE (port $PORT)"
