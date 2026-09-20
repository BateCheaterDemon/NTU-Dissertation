#!/usr/bin/env bash
# 补完备性实验的串行链:等本端口上的前一批跑完,再依次跑后续,避免 GPU 空转。
#
# 为什么要链:P1(承重消融)占满双卡数小时,P3/P4 若人工等待会浪费 GPU;而两台 server
# 各绑一卡,同一端口上并发跑多个 eval 会触发连接退化(见 memory: policy-server-dual-gpu-startup
# 「eval 串行 steps=0 集中爆发=连接退化」),故**同端口必须串行**。
#
# 用法:bash scripts/run_p_chain.sh <PORT> <DISPATCH_LOG_TO_WAIT>
#   port 8000:等 P1 spatial 链 → 跑 P3 spatial_I 两档 → 跑 P4 wrist ISS(spatial+goal)
#   port 8001:等 P1 long 链    → 跑 P3 long_II 两档   → 跑 P4 wrist ISS(object+long)
set -u

PORT="${1:?need port}"
WAIT_LOG="${2:?need dispatch log to wait on}"

ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
cd "$ROOT"

# ── 1) 等前一批(P1)结束 ──
echo "[$(date +%H:%M:%S)] chain(port $PORT): 等 $WAIT_LOG 出现 ALL DONE ..."
while true; do
  if grep -q "ALL DONE" "$WAIT_LOG" 2>/dev/null; then
    echo "[$(date +%H:%M:%S)] chain(port $PORT): 前一批完成"
    break
  fi
  # 兜底:若该端口上已无 eval 进程且日志超过 20 分钟未更新,视为异常退出,继续后续任务
  if ! pgrep -f "eval_pi05_cbf_multilink.*--port $PORT" > /dev/null 2>&1; then
    if [ -f "$WAIT_LOG" ]; then
      last=$(( $(date +%s) - $(stat -c %Y "$WAIT_LOG") ))
      if [ "$last" -gt 1200 ]; then
        echo "[$(date +%H:%M:%S)] chain(port $PORT): 警告——无进程且日志 ${last}s 未更新,继续后续任务"
        break
      fi
    fi
  fi
  sleep 60
done

# ── 2) P3 叠加档 ──
case "$PORT" in
  8000) P3_CFG=spatial_I ;;
  8001) P3_CFG=long_II ;;
  *) P3_CFG="" ;;
esac
if [ -n "$P3_CFG" ]; then
  echo "[$(date +%H:%M:%S)] chain(port $PORT): 开始 P3 $P3_CFG"
  bash scripts/run_p3_stacked.sh "$PORT" "$P3_CFG" refuse repair_label \
    >> "results_p3_stacked/_dispatch_${PORT}.log" 2>&1
  echo "[$(date +%H:%M:%S)] chain(port $PORT): P3 $P3_CFG 结束"
fi

# ── 3) P4 wrist ISS ──
# 按 P4 几何诊断的对照强度排序跑:spatial(1→25 格,最强)与 goal(1→12)最能判决机制断言;
# object 次之;long(t0/t1 几乎无差)最后 —— 若时间不够被截断,已完成的恰是最有信息量的。
case "$PORT" in
  8000) P4_SUITES="spatial goal" ;;
  8001) P4_SUITES="object long" ;;
  *) P4_SUITES="" ;;
esac
mkdir -p results/iss_wrist
for s in $P4_SUITES; do
  echo "[$(date +%H:%M:%S)] chain(port $PORT): 开始 P4 dual-view ISS suite=$s"
  bash scripts/run_p4_dual_all.sh "$PORT" "$s" I 0 1 2 3 \
    >> "results/iss_wrist/_dispatch_${PORT}.log" 2>&1
  echo "[$(date +%H:%M:%S)] chain(port $PORT): P4 suite=$s 结束"
done

echo "[$(date +%H:%M:%S)] chain(port $PORT): 全链结束"
