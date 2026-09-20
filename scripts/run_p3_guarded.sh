#!/usr/bin/env bash
# P3 带守护的重跑:policy server 掉线自动重启并续跑。
#
# 为什么需要:P3 已因 server 掉线中断两次(第二次在 spatial 57/200、long 38/200 处)。
# eval 脚本只在**全部 episode 跑完**后才写 summary.json,中途挂掉则整个配置白跑。
# 本脚本在每个配置前检查 server,不在就按 memory 记录的正确顺序重启(绑单卡、错开)。
#
# 幂等:run_p3_stacked.sh 检测 summary.json 存在即 skip,故可反复执行。
#
# 用法:bash scripts/run_p3_guarded.sh <PORT> <CONFIG> <MODE...>
set -u

PORT="${1:?need port}"; CFG="${2:?need config}"; shift 2
MODES="$*"

AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
CKPT=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/openpi/openpi-assets/checkpoints/pi05_libero
cd "$ROOT"

case "$PORT" in
  8000) GPU=0 ;;
  8001) GPU=1 ;;
  *) echo "未知端口 $PORT"; exit 1 ;;
esac

ensure_server() {
  if pgrep -f "serve_policy.*--port $PORT" > /dev/null 2>&1; then
    return 0
  fi
  echo "[$(date +%H:%M:%S)] guard: server :$PORT 不在,重启(GPU$GPU)"
  ( cd "$AEGIS" && CUDA_VISIBLE_DEVICES=$GPU setsid nohup .aegis_venv/bin/python \
      scripts/serve_policy.py --env LIBERO --port "$PORT" policy:checkpoint \
      --policy.config pi05_libero --policy.dir "$CKPT" \
      > "/tmp/serve_${PORT}.log" 2>&1 < /dev/null & )
  for i in $(seq 1 24); do
    sleep 10
    if grep -q "server listening" "/tmp/serve_${PORT}.log" 2>/dev/null; then
      echo "[$(date +%H:%M:%S)] guard: server :$PORT 就绪(~$((i*10))s)"
      sleep 5     # 给 JAX 占显存留一点余量
      return 0
    fi
  done
  echo "[$(date +%H:%M:%S)] guard: server :$PORT 启动超时"
  return 1
}

for mode in $MODES; do
  summary="$ROOT/results_p3_stacked/${CFG}_${mode}/summary.json"
  # 每档最多重试 3 次(每次都会跳过已完成的档,故重试只针对未完成者)
  for attempt in 1 2 3; do
    [ -f "$summary" ] && break
    ensure_server || { echo "[$(date +%H:%M:%S)] guard: 放弃 ${CFG}_${mode}"; break; }
    echo "[$(date +%H:%M:%S)] guard: 跑 ${CFG}_${mode}(第 $attempt 次)"
    bash scripts/run_p3_stacked.sh "$PORT" "$CFG" "$mode" \
      >> "results_p3_stacked/_dispatch_${PORT}.log" 2>&1
    if [ -f "$summary" ]; then
      echo "[$(date +%H:%M:%S)] guard: ${CFG}_${mode} 完成"
    else
      # 未写出 summary = 中断。抢救已有 episode 供参考,然后重试(重试会从头跑,
      # 因为 eval 脚本不支持断点续跑;抢救数据仅用于「万一最终跑不完」时兜底)
      log="results_p3_stacked/${CFG}_${mode}/run.log"
      [ -f "$log" ] && python3 scripts/salvage_run_log.py "$log" 2>/dev/null | tail -2
      echo "[$(date +%H:%M:%S)] guard: ${CFG}_${mode} 中断,准备重试"
    fi
  done
done
echo "[$(date +%H:%M:%S)] guard: $CFG 全部结束"
