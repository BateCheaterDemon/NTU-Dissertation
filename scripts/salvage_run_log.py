"""从 run.log 抢救被中断的 eval 统计(SR/CAR/SSR 只是逐 ep 标志的简单比率)。

用途:`eval_pi05_cbf_multilink.py` 只在**全部 episode 跑完**后才写 summary.json。若中途
policy server 挂掉/会话终止,已跑完的 episode 数据只存在 run.log 里。SR/CAR/SSR 三个指标
都是 `done=` / `collide=` 两个标志的简单比率(见 eval_pi05_cbf_multilink.py 的
`SR=total_successes/total_episodes` 等),故可**无损**从日志重算,口径与原脚本完全一致。

不能从日志重算的字段(latency / link_triggered_fraction / held_obj_* / gate_* 等)置 None
并在 `_salvaged_from_run_log` 标注,避免与真实 summary 混淆。

用法:
  python scripts/salvage_run_log.py <run.log 路径> [--out summary.json] [--arm A4]
"""
import argparse
import json
import pathlib
import re
from collections import defaultdict

EP = re.compile(
    r'task=(?P<task>\S+)\s+ep=(?P<ep>\d+)\s+done=(?P<done>True|False)'
    r'\s+collide=(?P<collide>True|False)\s+steps=(?P<steps>\d+)')
TRIG = re.compile(r'\[gate\] TRIGGER @t=(\d+)')


def salvage(log_path):
    text = pathlib.Path(log_path).read_text(errors='ignore')
    rows = [{'task': m['task'], 'ep': int(m['ep']),
             'done': m['done'] == 'True', 'collide': m['collide'] == 'True',
             'steps': int(m['steps'])} for m in EP.finditer(text)]
    if not rows:
        return None, []
    n = len(rows)
    succ = sum(r['done'] for r in rows)
    coll = sum(r['collide'] for r in rows)
    safe = sum(r['done'] and not r['collide'] for r in rows)

    per_task = defaultdict(list)
    for r in rows:
        per_task[r['task']].append(r)
    pt = {}
    for t, rs in per_task.items():
        k = len(rs)
        pt[t] = {
            'episodes': k,
            'successes': sum(x['done'] for x in rs),
            'collides': sum(x['collide'] for x in rs),
            'safe_successes': sum(x['done'] and not x['collide'] for x in rs),
            'SR': round(sum(x['done'] for x in rs) / k, 4),
            'CAR': round(1 - sum(x['collide'] for x in rs) / k, 4),
            'SSR': round(sum(x['done'] and not x['collide'] for x in rs) / k, 4),
        }

    out = {
        '_salvaged_from_run_log': True,
        '_salvage_note': (
            'summary.json 未写出(eval 中断,多为 policy server 掉线)。本文件由 run.log 逐 ep '
            'done=/collide= 标志重算。SR/CAR/SSR 均为这两个标志的简单比率,故与原脚本口径一致。'
            'latency/link_triggered_fraction/held_obj_*/gate_* 等无法从日志重建的字段为 None。'),
        '_salvage_source': str(log_path),
        'total_episodes': n, 'total_successes': succ,
        'total_collides': coll, 'total_safesuccesses': safe,
        'SR': round(succ / n, 4), 'CAR': round(1 - coll / n, 4),
        'SSR': round(safe / n, 4),
        'latency_ms_median': None, 'link_triggered_fraction': None,
        'gate_triggered_eps': None, 'gate_trigger_rate': None,
        'per_task': pt,
    }
    trig = [int(m.group(1)) for m in TRIG.finditer(text)]
    if trig:
        trig.sort()
        out['gate_triggered_eps'] = len(trig)
        out['gate_trigger_rate'] = round(len(trig) / n, 4)
        out['gate_trigger_step_median'] = float(trig[len(trig) // 2])
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--out', default=None,
                    help='默认写到 run.log 同目录的 summary_salvaged.json')
    a = ap.parse_args()
    out, rows = salvage(a.log)
    if out is None:
        print(f'run.log 里没有可解析的 episode 行: {a.log}')
        return
    dest = pathlib.Path(a.out) if a.out else \
        pathlib.Path(a.log).parent / 'summary_salvaged.json'
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"n={out['total_episodes']}  SR={out['SR']}  CAR={out['CAR']}  SSR={out['SSR']}"
          f"  trig_rate={out['gate_trigger_rate']}")
    for t, v in out['per_task'].items():
        print(f"  {t[:56]:<56} n={v['episodes']:>3} SR={v['SR']:.3f} CAR={v['CAR']:.3f}")
    print(f'→ {dest}')


if __name__ == '__main__':
    main()
