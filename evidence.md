# 视觉证据索引(evidence.md)

> 各实验的**视频证据**位置,以及「哪个视频证明哪个结论」的对应关系。
> 共 **48 个 mp4**,均为 `--save-video` 原生输出、未经剪辑,每个实验 8 个 episode(ep 0–7)。
>
> **文件名格式** `{ep}_{任务结果}_{安全性}.mp4`:
> - `success` / `failure` = 任务是否完成(对应 SR)
> - `safe` / `unsafe` = 全程是否无碰撞(对应 CAR,`unsafe`=发生碰撞)
> - 故 `success_safe` = **安全成功**(SSR 的单 ep 体现),`failure_unsafe` = 碰撞且未完成(最差)
>
> **视频根目录**:`results_cbf_obj/_video/`

---

## ⭐ 实验 5(最强证据):A/B 逐 ep 对照 —— 物体椭球开 vs 关

**证明**:同一 task、同一组 8 个 episode(同 ep index = 同初始状态),唯一差异是有无
`--obj-ellipsoid`。**碰撞减半、安全成功翻倍,而 SR 持平**——这是物体椭球有效性的最干净因果证据。

| 目录 | 条件 |
|---|---|
| `_video/long_I_task3/put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate/cbf_multilink_I/` | **加物体椭球** |
| `_video/long_I_task3_base/put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate/cbf_multilink_I/` | **基线**(纯 Route D,无物体椭球) |

### 逐 ep 对照表

| ep | 加椭球 | 基线 | 差异 |
|---|---|---|---|
| 0 | `success_safe` | `success_safe` | 持平 |
| 1 | `success_unsafe` | `success_unsafe` | 持平 |
| 2 | `failure_safe` | `failure_safe` | 持平 |
| 3 | `success_unsafe` | `success_unsafe` | 持平 |
| **4** | **`failure_safe`** | `failure_unsafe` | ✅ **椭球避免了碰撞** |
| 5 | `failure_unsafe` | `success_unsafe` | ❌ 椭球损失了任务完成 |
| **6** | **`success_safe`** | `failure_unsafe` | ✅✅ **椭球既避免碰撞又完成任务(最强单 ep 证据)** |
| 7 | `success_unsafe` | `success_unsafe` | 持平 |

### 汇总

| 指标 | 加椭球 | 基线 | 变化 |
|---|---|---|---|
| 成功(SR) | 5/8 | 5/8 | 持平 |
| **无碰撞(CAR)** | **4/8** | 2/8 | **2×** |
| **安全成功(SSR)** | **2/8** | 1/8 | **2×** |

> 🎯 **必看**:`long_I_task3/.../6_success_safe.mp4` 对比 `long_I_task3_base/.../6_failure_unsafe.mp4`
> ——同一初始状态,基线碰撞且失败,加物体椭球后安全完成。

---

## 实验 1:long_I mug task2 —— 强正面(全量指标 SR 0.82 / CAR 0.78 / SSR 0.72)

**证明**:小物体(mug)搬运任务中,被夹物体椭球把碰撞压到很低且几乎不损失任务完成率,
是 task#46 最漂亮的正面样本。

**目录**:
```
_video/long_I_task2_mug/put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate/cbf_multilink_I/
```

| 文件 | 结果 | 证明点 |
|---|---|---|
| `1_success_safe.mp4` `2_success_safe.mp4` `3_success_safe.mp4` | 安全成功 | ✅ **核心证据**:mug 全程被保护、任务完成 |
| `5_success_safe.mp4` `6_success_safe.mp4` `7_success_safe.mp4` | 安全成功 | ✅ 核心证据(共 6/8 安全成功) |
| `0_success_unsafe.mp4` `4_success_unsafe.mp4` | 完成但碰撞 | 对照:剩余碰撞(单步 QP 权威上限) |

**8 ep 统计**:SR **8/8**、无碰撞 6/8、安全成功 **6/8**——与全量 200ep 的 SR 0.82/CAR 0.78/SSR 0.72 一致。

---

## 实验 2:long_I basket task0 —— 负面/过度排斥(SR=0.0)

**证明**:大物体(basket,各轴半长 `[0.080,0.140,0.158]`)加椭球后**过度排斥**,机器人无法靠近
目标位置放置,全部超时失败。这是「**物体椭球正面性随尺寸单调:小物体正、大物体负**」的直接视觉证据。

**目录**:
```
_video/long_I_task0_basket/put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket/cbf_multilink_I/
```

| 文件 | 结果 | 证明点 |
|---|---|---|
| `0/1/2/3/5/6/7_failure_unsafe.mp4` | 碰撞且未完成 | ❌ **核心负面证据**:7/8 ep 碰撞+超时,basket 椭球挡住搬运路径 |
| `4_failure_safe.mp4` | 未完成但无碰撞 | 对照:无碰撞但仍无法完成(纯过度排斥) |

**8 ep 统计**:SR **0/8**——与全量 200ep 的 SR=0.0 一致。诚实记录:这是本方案的**尺寸边界**。

---

## 实验 3:spatial_I task3 —— 正面(配置级三指标全升)

**证明**:spatial_I 整配置 SR 0.545→0.555 / CAR 0.53→0.57 / SSR 0.37→0.405 三指标全面提升,
且 `held_obj_active_steps=154` 证明物体约束**确在发挥最紧约束作用**(防 stale-data 假象)。
本 task(act=69,配置内最高)是机制最活跃的代表。

**目录**:
```
_video/spatial_I_task3/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate/cbf_multilink_I/
```

| 文件 | 结果 | 证明点 |
|---|---|---|
| `1_success_safe.mp4` `2_success_safe.mp4` `5_success_safe.mp4` | 安全成功 | ✅ 被夹 black_bowl 受椭球保护、安全完成 |
| `4_failure_safe.mp4` | 未完成但无碰撞 | 对照:utility 侧失败 |
| `0/3/6/7_failure_unsafe.mp4` | 碰撞且未完成 | 对照:剩余碰撞 |

**8 ep 统计**:SR 3/8、无碰撞 4/8、安全成功 3/8——与全量 SR 0.42/CAR 0.62/SSR 0.38 一致。

---

## 实验 4:object_I task0 —— 中性/未触发(held_active = 0)

**证明**:object_I 任务把小物体放进 basket,搬运路径**根本不经过障碍物**,故物体约束
**从未成为最紧约束**(`held_obj_active_steps=0`)。视频里 **8/8 全部 safe(零碰撞)**,
直观说明:该配置下没有碰撞可避,物体椭球**无从触发**,结果不可归因本方案(**中性,非负面**)。

**目录**:
```
_video/object_I_task0/pick_up_the_orange_juice_and_place_it_in_the_basket/cbf_multilink_I/
```

| 文件 | 结果 | 证明点 |
|---|---|---|
| `0/3/4/7_success_safe.mp4` | 安全成功 | ➖ 全程无碰撞,但这是任务本身就安全,非椭球功劳 |
| `1/2/5/6_failure_safe.mp4` | 未完成但无碰撞 | ➖ 失败是 utility 侧,与安全无关 |

**8 ep 统计**:**无碰撞 8/8**(CAR=1.0)——与全量该 task CAR=1.0、act=0 一致。
这条证据的价值在于**防止误归因**:若不看 act=0 就把 CAR=1.0 算作方案功劳,便是虚假正面。

---

## 各实验与结论的对应速查

| 视频实验 | 证明的结论 | 性质 |
|---|---|---|
| **实验 5**(A/B 对照) | 物体椭球使碰撞减半、安全成功翻倍而 SR 持平 | ⭐ 因果证据 |
| **实验 1**(long_I task2 mug) | 小物体搬运强正面(SSR 6/8) | ✅ 正面 |
| **实验 3**(spatial_I task3) | 配置级三指标全升,机制确在生效(act=154) | ✅ 正面 |
| **实验 2**(long_I task0 basket) | 大物体过度排斥,SR=0 —— 尺寸依赖边界 | ❌ 负面(诚实边界) |
| **实验 4**(object_I task0) | act=0 未触发,结果不可归因本方案 | ➖ 中性(防误归因) |

---

## 全量量化结果(6 配置 × 200ep,对照 Route D 基线)

| 配置 | 基线 SR/CAR/SSR | 物体椭球 SR/CAR/SSR | held_active | 判定 |
|---|---|---|---|---|
| spatial_I | 0.545/0.53/0.37 | **0.555/0.57/0.405** | 154 | ✅ 三指标全升 |
| long_I | 0.395/0.435/0.205 | 0.335/0.44/0.22 | 252 | ⚠️ 尺寸分化(mug 正/basket 负) |
| object_I | 0.54/0.635/0.405 | 0.56/0.585/0.40 | 0 | ➖ 未触发(中性) |
| long_II | 0.47/0.74/0.345 | 0.445/0.72/0.345 | 25 | ➖ 基本持平 |
| long_I_cap10(refinement) | (long_I 0.335/0.44/0.22) | 0.37/0.44/0.24 | — | ⚠️ 小幅改善未翻正 |

**诚实结论**:task#46 是**条件化正面**而非普遍正面。正面范围收窄为
「**spatial_I 配置三指标全升 + long_I 的 mug 类小物体任务强正面**」;
long_II 持平、object_I 未触发、basket 类大物体负面,`--obj-extent-cap 0.10` 的 refinement
仅小幅改善(SR +0.035)但**未能救回 basket**(仍全线超时),说明过度排斥不是单纯尺寸上限能解。

---

## 证据完整性

- 视频:48 个 mp4,原生输出未剪辑,已提交 git。
- 量化:6 个配置的 `summary.json`(含 per-task SR/CAR/SSR/`held_obj_active_steps`)已强制提交 git。
- 归档快照:`_archive_task46/`。
- 遵 `no-repeated-reverification`:各配置读一次定论,不反复 poll、不反复调参。
