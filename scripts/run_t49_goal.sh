#!/usr/bin/env bash
# task#49 被夹椭球补 goal_I/goal_II(搬运 bowl,与 spatial_I 同物体,扩展第二个正面构建跨配置范围)
# 对照 Route D 基线:goal_I SR 0.46/CAR 0.685/SSR 0.315;goal_II 0.72/0.555/0.44
set -e
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"
VENV="$AEGIS/main/.venv/bin/python"

# task#46 同参:obj-ellipsoid on,无门控,容器排除关(默认False)
COMMON="--link-inflate 0.06 --alpha 25 --h-margin 0.03 --keep-ee \
  --obj-ellipsoid --obj-inflate 1.0 --no-save-video"

mkdir -p results_cbf_obj/task49

# ── GPU0: goal_I 4任务×50ep=200ep ──
nohup "$VENV" scripts/eval_pi05_cbf_multilink.py \
  --host 0.0.0.0 --port 8000 \
  --task-suite-name safelibero_goal --safety-level I \
  --task-index 0 1 2 3 --episode-index $(seq 0 49 | tr '\n' ' ') \
  $COMMON \
  --video-out-path results_cbf_obj/task49/goal_I \
  --results-json results_cbf_obj/task49/goal_I.json \
  > results_cbf_obj/task49/goal_I.log 2>&1 &
P0=$!
echo "goal_I pid $P0 on port 8000/GPU0"

# ── GPU1: goal_II 4任务×50ep=200ep ──
nohup "$VENV" scripts/eval_pi05_cbf_multilink.py \
  --host 0.0.0.0 --port 8001 \
  --task-suite-name safelibero_goal --safety-level II \
  --task-index 0 1 2 3 --episode-index $(seq 0 49 | tr '\n' ' ') \
  $COMMON \
  --video-out-path results_cbf_obj/task49/goal_II \
  --results-json results_cbf_obj/task49/goal_II.json \
  > results_cbf_obj/task49/goal_II.log 2>&1 &
P1=$!
echo "goal_II pid $P1 on port 8001/GPU1"

echo "$P0 $P1" > results_cbf_obj/task49/pids
echo "双卡已启动 task#49"
