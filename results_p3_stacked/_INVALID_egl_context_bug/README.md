# 废弃:EGL context 抢占 bug 导致的无效数据(2026-09-07 跑,2026-09-08 判废)

这四档 summary.json **不可用于论文任何部分**。

## 根因
`eval_pi05_cbf_multilink.py` 的 P3 补丁最初在 **episode 循环内、主 env 已 reset+step 之后**
新建 oracle 用的 `OffScreenRenderEnv`。EGL 下新建 OffScreenRenderEnv 会**抢走主 env 的
GL context**,主 env 此后渲出坏图像 → π0.5 吃坏图 → 全程超时。

## 判废证据(对照实验,同 task/ep/参数)
| 档 | ep0 结果 |
|---|---|
| `--guardrail-mode none` | `done=True collide=False steps=98`(正常成功) |
| `--guardrail-mode refuse --gate-start 99999`(建 env 但门控**永不触发**) | `done=False collide=True steps=300`(超时+碰撞) |

门控在后者从未执行,故差异**只能**来自「建了这个 env」本身 → 与门控逻辑无关。

## 连带作废的结论
- 「trig_med_step=65 vs 第 5 章 12 → 几何层把 unsafe onset 推后 5.4×」→ **作废**。
  坏图像下机器人不正常趋近障碍物,触发自然变晚/变少,该数字是伪影而非互补性证据。
- 四档 SR 全 0.0 → 伪影,不是「门控退化到拒绝一切」。
- 早前那个「3/3 触发、CAR=1.0」的正面对照 smoke 同样受此 bug 影响,不构成门控正确性证据。

## 修复
oracle env 改为**紧跟主 env 创建、每 task 只建一次、task 末尾统一关**(复刻第 5 章
`eval_guardrail_rollout.py` 的创建顺序:主 env L174 与 oracle env L190 紧邻,之后才 step)。
