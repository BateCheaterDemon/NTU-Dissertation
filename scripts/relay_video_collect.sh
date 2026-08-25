#!/usr/bin/env bash
# task#46 视觉证据自动接力采集:两台 policy server(8000/8001)被 long_II/long_I_cap10 占用,
# 本脚本等服务器空出(summary.json 生成)后,按顺序采集各实验配置的代表性视频。
# 每个 task 跑 8 ep 存视频,输出 results_cbf_obj/_video/<tag>/<task>/cbf_multilink_<level>/*.mp4
# 跑完后更新 evidence.md 的 ⏳ 标记(手动或后续脚本)。
set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
SCRIPT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/scripts/eval_pi05_cbf_multilink.py
OUT_ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation/results_cbf_obj/_video
VENV_PY="$AEGIS/main/.venv/bin/python"
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

mkdir -p "$OUT_ROOT"

# ── 单个视频采集任务 ──
# 参数:tag suite level task idx... [extra args...]
collect() {
  local tag="$1" suite="$2" level="$3" task="$4"; shift 4
  local idxs="$1"; shift;  # 留下 extra args
  local out="$OUT_ROOT/$tag"
  local sum="$out/summary.json"
  if [ -f "$sum" ]; then
    echo "[$(date +%H:%M:%S)] SKIP $tag (summary 已存在)"
    return
  fi
  mkdir -p "$out"
  echo "[$(date +%H:%M:%S)] START $tag (suite=$suite L=$level task=$task extra=$*)"
  "$VENV_PY" "$SCRIPT" \
    --host 0.0.0.0 --port "$PORT" \
    --task-suite-name "$suite" --safety-level "$level" \
    --task-index "$task" --episode-index $idxs \
    --save-video \
    --link-inflate 0.06 --alpha 25 --h-margin 0.03 --keep-ee \
    "$@" \
    --video-out-path "$out" \
    --results-json "$sum" \
    > "$out/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE $tag"
  ls "$out"/**/*.mp4 "$out"/*/*.mp4 2>/dev/null | head
}

# ── 等待服务器空出:指定配置的 summary.json 出现即代表该 server 的 200ep 跑完 ──
wait_server() {
  local cfg="$1"  # 等 long_II 或 long_I_cap10 完成
  local sum="$ROOT/results_cbf_obj/$cfg/summary.json"
  echo "[$(date +%H:%M:%S)] 等待 $cfg 完成(占 server)..."
  while [ ! -f "$sum" ]; do sleep 60; done
  echo "[$(date +%H:%M:%S)] $cfg 完成,服务器空出"
  sleep 5  # 等 server 释放连接
}

# ── 采集序列(串行,因为两台 server 可能同时空出,先占一台跑全部)──
# 优先用先空出的 server。这里策略:等 long_II 完成 → 用 8000 采全部;同时若 long_I_cap10 先完成 → 8001 并行。
# 简化:两台 server 各等各的,先空出的采前 3 个,后空出的采后 2 个。

# 等任一 server 空出
wait_any() {
  local s1="$ROOT/results_cbf_obj/long_II/summary.json"
  local s2="$ROOT/results_cbf_obj/long_I_cap10/summary.json"
  while [ ! -f "$s1" ] && [ ! -f "$s2" ]; do sleep 60; done
}

# 采集清单(tag suite level task idxs extra...)
# 实验1补充:long_I task2 mug 强正面 (SR0.82/CAR0.78/SSR0.72)
# 实验2:long_I task0 basket 负面 (SR0)
# 实验3:spatial_I task3 正面 (act=69)
# 实验4:object_I task0 中性 (act=0, CAR=1.0)
# 实验5:long_I task3 基线 (无 --obj-ellipsoid)

IDXS="0 1 2 3 4 5 6 7"

echo "[$(date +%H:%M:%S)] 视频采集调度启动,等待 server 空出..."

# 用 8000 端口(server1,long_II 完成后)采集前 3 个
( wait_server long_II
  PORT=8000
  collect "long_I_task2_mug"   safelibero_long    I 2 "$IDXS" --obj-ellipsoid --obj-inflate 1.0
  collect "long_I_task0_basket" safelibero_long  I 0 "$IDXS" --obj-ellipsoid --obj-inflate 1.0
  collect "spatial_I_task3"    safelibero_spatial I 3 "$IDXS" --obj-ellipsoid --obj-inflate 1.0
) &

# 用 8001 端口(server2,long_I_cap10 完成后)采集后 2 个
( wait_server long_I_cap10
  PORT=8001
  collect "object_I_task0"     safelibero_object  I 0 "$IDXS" --obj-ellipsoid --obj-inflate 1.0
  # 实验5 基线:不加 --obj-ellipsoid
  collect "long_I_task3_base"  safelibero_long    I 3 "$IDXS"
) &

wait
echo "[$(date +%H:%M:%S)] 全部视频采集完成"
echo "=== 视频清单 ==="
find "$OUT_ROOT" -name "*.mp4" | sort
