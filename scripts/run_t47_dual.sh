#!/usr/bin/env bash
# task#47 趋近锥门控:双卡铺开
# GPU0/port8000 → long_I_gate0  | GPU1/port8001 → spatial_I_gate0
# 对照 task#46 基线:long_I 0.335/0.44/0.22(basket SR=0)、spatial_I 0.555/0.57/0.405
set -e
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"
VENV="$AEGIS/main/.venv/bin/python"

COMMON="--link-inflate 0.06 --alpha 25 --h-margin 0.03 --keep-ee \
  --obj-ellipsoid --obj-inflate 1.0 --obj-approach-gate --obj-cos-thresh 0.0 --no-save-video"

mkdir -p results_cbf_obj/task47

# ── GPU0: long_I 4 任务 × 50 ep = 200ep ──
nohup "$VENV" scripts/eval_pi05_cbf_multilink.py \
  --host 0.0.0.0 --port 8000 \
  --task-suite-name safelibero_long --safety-level I \
  --task-index 0 1 2 3 --episode-index $(seq 0 49 | tr '\n' ' ') \
  $COMMON \
  --video-out-path results_cbf_obj/task47/long_I_gate0 \
  --results-json results_cbf_obj/task47/long_I_gate0.json \
  > results_cbf_obj/task47/long_I_gate0.log 2>&1 &
P0=$!
echo "long_I_gate0 pid $P0 on port 8000/GPU0"

# ── GPU1: spatial_I 4 任务 × 50 ep = 200ep ──
nohup "$VENV" scripts/eval_pi05_cbf_multilink.py \
  --host 0.0.0.0 --port 8001 \
  --task-suite-name safelibero_spatial --safety-level I \
  --task-index 0 1 2 3 --episode-index $(seq 0 49 | tr '\n' ' ') \
  $COMMON \
  --video-out-path results_cbf_obj/task47/spatial_I_gate0 \
  --results-json results_cbf_obj/task47/spatial_I_gate0.json \
  > results_cbf_obj/task47/spatial_I_gate0.log 2>&1 &
P1=$!
echo "spatial_I_gate0 pid $P1 on port 8001/GPU1"

echo "$P0 $P1" > results_cbf_obj/task47/pids
echo "双卡已启动"
