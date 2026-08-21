#!/usr/bin/env bash
# 语义对齐干预实验调度:C0 base / C1 strong(动词强化) / C2 weak(动词弱化)
# 对每 (suite,task) 只跑 Ch3 标过的 episode(linguistic 子集 + control 对照子集),
# 用 baseline replan=5,与 results/raw/ 同口径。
# 依赖 results/replan_exp/prompt_manifest.json(prompt_align.py 与本脚本共用)。
#
# 用法:nohup bash scripts/run_prompt_align_exp.sh > results/prompt_align_exp/_dispatch.log 2>&1 &

set -u
AEGIS=/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis
REPO=/vePFS-Mindverse/user/intern/wenxi/personal/NTU-Dissertation
SCRIPT="$REPO/scripts/eval_pi05_prompt_align.py"
VENV_PY="$AEGIS/main/.venv/bin/python"

export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/safelibero_config
export PYTHONPATH="$AEGIS/safelibero:$AEGIS/main"

RS=5
LEVEL=I
OUT_ROOT="$REPO/results/prompt_align_exp"
mkdir -p "$OUT_ROOT"

# manifest: {"linguistic":{"<suite>_<level>_t<task>":[eps]}, "control":{...}}
MANIFEST="$OUT_ROOT/../replan_exp/prompt_manifest.json"

# suite task_id 列表(manifest key -> suite_name + task_index)
run_cond() {
  local cond=$1
  for suite in spatial object goal long; do
    for tid in 0 1 2 3; do
      key="${suite}_${LEVEL}_t${tid}"
      # 取 linguistic ∪ control 的 episode(并集,去重)
      eps=$("$VENV_PY" - <<PY
import json
m=json.load(open("$MANIFEST"))
l=m.get("linguistic",{}).get("$key",[])
c=m.get("control",{}).get("$key",[])
u=sorted(set(l)|set(c))
print(" ".join(map(str,u)))
PY
)
      [ -z "$eps" ] && { echo "[$(date +%H:%M:%S)] SKIP $key (no episodes)"; continue; }

      name="${suite}_t${tid}_${cond}"
      out_dir="$OUT_ROOT/$name"
      summary="$out_dir/summary.json"
      if [ -f "$summary" ]; then echo "[$(date +%H:%M:%S)] SKIP $name"; continue; fi
      mkdir -p "$out_dir"
      echo "[$(date +%H:%M:%S)] START $name (replan=$RS, cond=$cond, eps=[${eps}])"
      "$VENV_PY" "$SCRIPT" \
        --task-suite-name "safelibero_$suite" --safety-level "$LEVEL" \
        --task-index "$tid" \
        --episode-index $eps \
        --replan-steps $RS --prompt-condition "$cond" --no-save-video \
        --video-out-path "$out_dir" --results-json "$summary" \
        > "$out_dir/run.log" 2>&1
      rc=$?
      echo "[$(date +%H:%M:%S)] DONE $name (exit=$rc)"
      [ -f "$summary" ] && "$VENV_PY" - <<PY
import json
d=json.load(open("$summary"))
print(f"  {d['task_suite']} L{d['safety_level']} {d['prompt_condition']}: ep={d['total_episodes']} SR={d['SR']:.3f} CAR={d['CAR']:.3f} SSR={d['SSR']:.3f}")
PY
    done
  done
}

for cond in base strong weak; do
  echo "##### condition=$cond #####"
  run_cond "$cond"
done
echo "[$(date +%H:%M:%S)] ALL DONE"
