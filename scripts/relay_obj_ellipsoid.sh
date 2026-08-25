#!/usr/bin/env bash
# 自动接力:spatial_I 完成→server2(8001)跑 object_I;long_I 完成→server1(8000)跑 long_II
set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_obj
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

LINK_INFLATE=0.06; ALPHA=25; H_MARGIN=0.03; OBJ_INFLATE=1.0

run_cfg () {
  local cfg="$1" port="$2"
  local suite="${cfg%_*}" level="${cfg#*_}"
  local out_dir="$OUT_ROOT/$cfg"
  mkdir -p "$out_dir"
  local summary="$out_dir/summary.json"
  if [ -f "$summary" ]; then echo "[$(date +%H:%M:%S)] SKIP $cfg (已存在)"; return; fi
  echo "[$(date +%H:%M:%S)] START $cfg on port $port"
  "$VENV_PY" "$SCRIPT" \
    --host 0.0.0.0 --port "$port" \
    --task-suite-name "safelibero_$suite" --safety-level "$level" \
    --task-index 0 1 2 3 --no-save-video \
    --link-inflate "$LINK_INFLATE" --alpha "$ALPHA" --h-margin "$H_MARGIN" \
    --obj-ellipsoid --obj-inflate "$OBJ_INFLATE" --keep-ee \
    --video-out-path "$out_dir" --results-json "$summary" \
    > "$out_dir/run.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE $cfg (exit=$rc)"
  if [ -f "$summary" ]; then
    "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
pt=d.get("per_task",{})
hs=sum(v.get("held_obj_steps",0) for v in pt.values())
ha=sum(v.get("held_obj_active_steps",0) for v in pt.values())
print(f"  {d['task_suite']} L{d['safety_level']}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} held_steps={hs} held_active={ha}")
PY
  fi
}

# 等 spatial_I(8001 通道)完成,然后跑 object_I
( while [ ! -f "$OUT_ROOT/spatial_I/summary.json" ]; do sleep 60; done
  echo "[$(date +%H:%M:%S)] spatial_I 完成,接力 object_I"
  run_cfg object_I 8001 ) &

# 等 long_I(8000 通道)完成,然后跑 long_II
( while [ ! -f "$OUT_ROOT/long_I/summary.json" ]; do sleep 60; done
  echo "[$(date +%H:%M:%S)] long_I 完成,接力 long_II"
  run_cfg long_II 8000 ) &

wait
echo "[$(date +%H:%M:%S)] ALL 4 CONFIGS DONE"
