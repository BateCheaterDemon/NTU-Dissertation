#!/usr/bin/env bash
# P3: 因果门控 × 几何安全层 叠加档实测(§6.4.1 从结构论证升级为实测)
#
# 背景:章节规划 §120 把「+AEGIS+因果门控」列为主对比之一,答辩要点称「与 AEGIS 正交互补
# 是核心卖点」。但 §6.4.1 此前只有结构论证(作用层不重叠),叠加档**未实测**,理由是
# 「门控三模式 SR/SSR 无判别力」——该理由不成立:互补性的判别面本就是 CAR/避开/引入
# (§5.3.2 自己就是这么论证的),而这三量有判别力。
#
# 三档同子集对照(全部 4 task × 50 ep = 200 ep,与 Route D 基线同一批 episode):
#   base         = 纯 Route D 多体 CBF(**复用** results_cbf_multilink/<cfg>/summary.json,不重跑)
#   +refuse      = Route D + 首个 unsafe onset 处终止
#   +repair_label= Route D + 首个 unsafe onset 处注入第 3 章根因标签 hint 并重规划
#
# 关键语义:oracle 判的是 **QP 投影之后**的 action → 回答「几何层兜底之后,决策层还能
# 再拦下多少」。若判 QP 之前的 raw action,测的只是门控单独效果(第 5 章已有)。
#
# 事先声明的判据(避免事后挑数):
#   refuse 的 CAR 增益在叠加后**显著缩小** → 说明几何层已经吃掉了门控本可拦的那部分
#     → 「正交互补」被削弱,应改写为「部分重叠」,门控的边际价值主要在几何层覆盖不到处
#   refuse 的 CAR 增益在叠加后**基本保持** → 「正交互补」得到实测支持
#   repair_label 叠加后仍净负 → 与第 5 章结论一致,决策层 hint 无论有无几何兜底都不可用
#
# 用法:bash scripts/run_p3_stacked.sh <PORT> <CONFIG> <MODE...>
#   例:bash scripts/run_p3_stacked.sh 8000 spatial_I refuse repair_label
set -u

PORT="${1:?need port}"; CFG="${2:?need config like spatial_I}"
shift 2
MODES="$*"

AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
ROOT=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
SCRIPT="$ROOT/scripts/eval_pi05_cbf_multilink.py"
OUT_ROOT="$ROOT/results_p3_stacked"
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

# Route D 固定参数(与 run_all_cbf_multilink.sh 逐字一致,唯一变量 = guardrail_mode)
LINK_INFLATE=0.06
ALPHA=25
HMARGIN=0.03

SUITE="${CFG%_*}"
LEVEL="${CFG##*_}"
mkdir -p "$OUT_ROOT"

for mode in $MODES; do
  out_dir="$OUT_ROOT/${CFG}_${mode}"
  summary="$out_dir/summary.json"
  mkdir -p "$out_dir"
  if [ -f "$summary" ]; then
    echo "[$(date +%H:%M:%S)] SKIP ${CFG}_${mode} (summary 已存在)"
    continue
  fi
  echo "[$(date +%H:%M:%S)] START ${CFG}_${mode} (port=$PORT)"
  "$VENV_PY" "$SCRIPT" \
    --host 0.0.0.0 --port "$PORT" \
    --task-suite-name "safelibero_$SUITE" \
    --safety-level "$LEVEL" \
    --task-index 0 1 2 3 \
    --episode-index $(seq 0 49 | tr '\n' ' ') \
    --link-inflate "$LINK_INFLATE" \
    --alpha "$ALPHA" \
    --h-margin "$HMARGIN" \
    --keep-ee \
    --guardrail-mode "$mode" \
    --causal-root "$ROOT/results/causal_anno" \
    --no-save-video \
    --video-out-path "$out_dir" \
    --results-json "$summary" \
    > "$out_dir/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE ${CFG}_${mode} (exit=$?)"
  if [ -f "$summary" ]; then
    "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  ${CFG}_${mode}: ep={d['total_episodes']} SR={d['SR']} CAR={d['CAR']} SSR={d['SSR']} "
      f"trig_rate={d.get('gate_trigger_rate')} trig_med_step={d.get('gate_trigger_step_median')} "
      f"refused={d.get('gate_refused_eps')} repaired={d.get('gate_repaired_eps')} "
      f"gate_ms={d.get('gate_check_ms_median')}")
PY
  fi
done
echo "[$(date +%H:%M:%S)] P3 DONE $CFG"
