#!/usr/bin/env bash
# task#46 视频采样:对最漂亮的正面 task(long_I task3 put_white_mug_on_plate)跑少量 ep 并存视频。
# 用途:论文展示被夹持物体椭球消除盲区碰撞的视觉效果。
# 产出:results_cbf_obj/_video/<task>/<ep>_<success>_<safe>.mp4
set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_obj/_video
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

mkdir -p "$OUT_ROOT"
# long_I task3 = put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding...
# 跑 8 个 ep 存视频(足以展示成功+碰撞各类)
echo "[$(date +%H:%M:%S)] START video sampling long_I task3 (8 ep, --save-video)"
"$VENV_PY" "$SCRIPT" \
  --host 0.0.0.0 --port 8001 \
  --task-suite-name safelibero_long --safety-level I \
  --task-index 3 --episode-index 0 1 2 3 4 5 6 7 \
  --save-video \
  --link-inflate 0.06 --alpha 25 --h-margin 0.03 --keep-ee \
  --obj-ellipsoid --obj-inflate 1.0 \
  --video-out-path "$OUT_ROOT/long_I_task3" \
  --results-json "$OUT_ROOT/long_I_task3/summary.json" \
  > "$OUT_ROOT/long_I_task3_run.log" 2>&1
echo "[$(date +%H:%M:%S)] DONE video sampling"
ls -la "$OUT_ROOT/long_I_task3/"*.mp4 2>/dev/null
