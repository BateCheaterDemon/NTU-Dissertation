#!/usr/bin/env bash
# 被夹持物体椭球消除 Route D 覆盖盲区碰撞(task #46)调度脚本。
# 诊断(task#45 否证过程涌现):Route D 剩余碰撞根因 = CBF 覆盖盲区——机器人夹着
# 目标物体(mug/bowl)撞障碍物,QP 护住了 4 个指尖椭球但被夹物体本身无椭球。
# 本脚本:给被夹物体加一个各向同性包围球椭球(夹持门控),其余参数与 Route D 固定
# margin 基线**完全同参**,构成干净 A/B。不动 margin → 不重蹈 task#45 Pareto 横移。
# 各 config summary 写到 results_cbf_obj/<suite>_<level>/summary.json。
# 用法:nohup bash scripts/run_obj_ellipsoid.sh \
#        > results_cbf_obj/_dispatch.log 2>&1 &
# 已在跑/已完成的配置会被跳过(检测 summary.json 存在)。

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_obj
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

# 4 个配置(与 task#45 同口径,便于对比)
CONFIGS=(long_I spatial_I object_I long_II)

# Route D 固定参数(与 run_all_cbf_multilink.sh 同)+ 物体椭球参数
LINK_INFLATE=0.06
ALPHA=25
H_MARGIN=0.03
OBJ_INFLATE=1.0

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
    --h-margin "$H_MARGIN" \
    --obj-ellipsoid \
    --obj-inflate "$OBJ_INFLATE" \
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
pt=d.get("per_task",{})
hs=sum(v.get("held_obj_steps",0) for v in pt.values())
ha=sum(v.get("held_obj_active_steps",0) for v in pt.values())
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} lat_med={d['latency_ms_median']}ms held_steps={hs} held_active={ha}")
PY
  fi
done
echo "[$(date +%H:%M:%S)] ALL DONE"
