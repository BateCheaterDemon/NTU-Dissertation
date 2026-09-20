#!/usr/bin/env bash
# P1 已完成后的续跑:P3 叠加档 → P4 双视角 ISS。
#
# 与 run_p_chain.sh 的区别:**不等 P1**(P1 已于 2026-09-06 完成,且其 dispatch 日志因
# 会话中断没有写出 "ALL DONE" 标记,chain 会一直空等)。两个 run_*.sh 都有 summary/json
# 存在即 skip 的逻辑,故本脚本可重复执行、天然幂等。
#
# 用法:bash scripts/run_p_resume.sh <PORT>
#   8000 → P3 spatial_I(refuse 已完成会自动跳过)+ P4 spatial/goal
#   8001 → P3 long_II                          + P4 object/long
set -u

PORT="${1:?need port}"
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
cd "$ROOT"
mkdir -p results_p3_stacked results/iss_wrist

case "$PORT" in
  8000) P3_CFG=spatial_I; P4_SUITES="spatial goal" ;;
  8001) P3_CFG=long_II;   P4_SUITES="object long" ;;
  *) echo "未知端口 $PORT"; exit 1 ;;
esac

echo "[$(date +%H:%M:%S)] resume(port $PORT): P3 $P3_CFG 开始"
bash scripts/run_p3_stacked.sh "$PORT" "$P3_CFG" refuse repair_label \
  >> "results_p3_stacked/_dispatch_${PORT}.log" 2>&1
echo "[$(date +%H:%M:%S)] resume(port $PORT): P3 $P3_CFG 结束"

# P4 按几何对照强度排序:spatial(1→25 格,最强)与 goal(1→12)最能判决机制断言;
# object 次之;long(t0/t1 几乎无差)最后 —— 若被截断,已完成的恰是最有信息量的。
for s in $P4_SUITES; do
  echo "[$(date +%H:%M:%S)] resume(port $PORT): P4 dual-view suite=$s 开始"
  bash scripts/run_p4_dual_all.sh "$PORT" "$s" I 0 1 2 \
    >> "results/iss_wrist/_dispatch_${PORT}.log" 2>&1
  echo "[$(date +%H:%M:%S)] resume(port $PORT): P4 suite=$s 结束"
done

echo "[$(date +%H:%M:%S)] resume(port $PORT): 全部结束"
