#!/usr/bin/env bash
# P4 调度:前视图 vs 腕部相机的**同轨迹配对** ISS(§4.3.6)。
#
# 用 run_p4_dual_view_iss.py(单趟双视角)而**不是**分两次跑:ISS rollout 的 Phase1 轨迹推理
# 不传 `_noise`,两次独立 run 的采样噪声不同 → 轨迹不同 → 采样点不同 → **配不成对**。
# 单趟双视角在同轨迹/同采样点/同掩码上算两个视角,严格配对且更省(省一次 rollout + 一次 seg 重放)。
#
# 几何前置(diag_view_geometry.py 实测,n=14 排除 P 控制器未趋近的 2 个任务):
#   Ω_sup 占格数 front 2.57/49 vs wrist 10.07/49(3.9×);像素占比 0.062 vs 0.203(3.3×)
# 即腕部视角确实是同 benchmark 内的「物体大近」对照。
#
# 判据(事先声明,防事后挑数):
#   wrist 下集中度 max/med 显著升高 **且** NMR_sup > NMR_nuis
#     → §4.1.4「物体小远 → ISS 扁平」机制断言**证实**,扁平确是 benchmark 视角特性
#     → §7.3.1/§7.2.4 可从纯展望降级为「部分已在本课题内验证」
#   wrist 下仍扁平(max/med≈1.1–1.3 且 NMR_sup ≤ NMR_nuis)
#     → 「小远」不是充分解释,扁平更偏 **π0.5 模型特性**
#     → 必须**修正** §4.1.4/§7.2.4 的归因表述,把权重从 benchmark 侧移向模型侧
# 两个方向都是有价值的结论,故这是真正的判决实验而非确认性实验。
#
# 用法:bash scripts/run_p4_dual_all.sh <PORT> <SUITE> <LEVEL> <TASKS...>
set -u

PORT="${1:?need port}"; SUITE="${2:?need suite}"; LEVEL="${3:?need level}"
shift 3
TASKS="$*"

AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
OUT="$ROOT/results/iss_wrist"
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

mkdir -p "$OUT"

for tid in $TASKS; do
  for ep in 0 1 2; do
    f="$OUT/${SUITE}_${LEVEL}_task${tid}_ep${ep}_dual.json"
    if [ -f "$f" ]; then
      echo "[$(date +%H:%M:%S)] SKIP $(basename "$f")"
      continue
    fi
    echo "[$(date +%H:%M:%S)] RUN dual-view suite=$SUITE L=$LEVEL task=$tid ep=$ep"
    "$VENV_PY" "$ROOT/scripts/run_p4_dual_view_iss.py" \
      --host 0.0.0.0 --port "$PORT" \
      --task-suite-name "safelibero_$SUITE" \
      --safety-level "$LEVEL" \
      --task-index "$tid" \
      --episode-index "$ep" \
      --out-json "$f" \
      >> "$OUT/_run_${SUITE}_${LEVEL}.log" 2>&1
    rc=$?
    [ $rc -ne 0 ] && echo "  WARN exit=$rc(见 _run_${SUITE}_${LEVEL}.log)"
  done
done
echo "[$(date +%H:%M:%S)] P4 dual DONE suite=$SUITE level=$LEVEL"
