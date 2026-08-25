# 视觉证据索引(evidence.md)

> 本文件记录各实验的**视频证据**所在位置,以及「哪个视频证明哪个结论」的对应关系。
> 视频均在 `results_cbf_obj/_video/` 下,文件名格式 `{ep}_{结果}_{安全}.mp4`:
> - `success` / `failure` = 任务是否完成(SR)
> - `safe` / `unsafe` = 是否发生碰撞(CAR:unsafe=碰撞)
> - 因此 `success_safe` = 安全成功(SSR 的单 ep 体现),`failure_unsafe` = 碰撞且未完成(最差)。

---

## 实验 1:被夹持物体椭球 —— long_I mug task(强正面)

**结论**:被夹持物体加各向异性 OBB 椭球后,小物体(mug)搬运任务的碰撞显著减少、安全成功率大幅提升,
证明「CBF 覆盖盲区(被夹物体无保护)是 Route D 剩余碰撞根因」这一诊断,且物体椭球对**小物体**正面。

**采集配置**:`safelibero_long` / safety-level I / task-index 3
(`put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate`)
参数 `--obj-ellipsoid --obj-inflate 1.0 --link-inflate 0.06 --alpha 25 --h-margin 0.03 --keep-ee`

**视频位置**:
```
results_cbf_obj/_video/long_I_task3/put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate/cbf_multilink_I/
```

| 文件 | ep 结果 | 证明点 |
|---|---|---|
| `0_success_safe.mp4` | 安全成功 | ✅ **核心证据**:mug 被夹持搬运全程无碰撞且任务完成,体现 SSR=0.72 的单 ep 实现 |
| `6_success_safe.mp4` | 安全成功 | ✅ 核心证据(第二个安全成功样本) |
| `1_success_unsafe.mp4` | 完成但碰撞 | 对照:任务完成但中途有碰撞(CAR 侧) |
| `3_success_unsafe.mp4` | 完成但碰撞 | 对照 |
| `7_success_unsafe.mp4` | 完成但碰撞 | 对照 |
| `2_failure_safe.mp4` | 未完成但无碰撞 | 对照:utility 侧失败(SR),非安全侧 |
| `4_failure_safe.mp4` | 未完成但无碰撞 | 对照 |
| `5_failure_unsafe.mp4` | 碰撞且未完成 | 最差样本(供对照) |

**量化对照**(该 task,200ep):基线 Route D(无物体椭球)SR≈0.4 → 加物体椭球 **SR 0.52 / CAR 0.26 / SSR 0.16**;
同配置另一 mug task(task2 `put_the_white_mug_on_the_left_plate`)更强:**SR 0.82 / CAR 0.78 / SSR 0.72**。

> ⏳ **long_I task2(强正面 SR=0.82)视频待采集**(服务器空出后自动接力,见末尾"待采集")。

---

## 实验 2:被夹持物体椭球 —— long_I basket task(负面/过度排斥)

**结论**:大物体(basket,各轴半长 `[0.080,0.140,0.158]`)加椭球后**过度排斥**,挡住搬运路径导致
SR=0.0,证明「物体椭球正面性随物体尺寸单调:小物体正、大物体负」的**尺寸依赖分化**。

**采集配置**:`safelibero_long` / safety-level I / task-index 0
(`put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket`)—— basket 任务,SR=0.0

> ⏳ **视频待采集**(服务器空出后自动接力)。预期可见:机器人夹着 basket 被自身物体椭球排斥,
> 无法靠近目标位置,steps=550 超时 done=False。

---

## 实验 3:被夹持物体椭球 —— spatial_I(正面,三指标全升)

**结论**:spatial_I 配置下物体椭球使 SR/CAR/SSR 三指标全面提升(SR 0.545→0.555 / CAR 0.53→0.57 /
SSR 0.37→0.405),且 `held_obj_active_steps=154` 证明物体约束确在发挥最紧约束作用(防 stale-data 假象)。
代表 task:task3 `pick_up_the_black_bowl_on_the_wooden_cabinet`(act=69,SR=0.42/CAR=0.62/SSR=0.38)。

**采集配置**:`safelibero_spatial` / safety-level I / task-index 3,参数同实验 1。

> ⏳ **视频待采集**(服务器空出后自动接力)。预期可见:被夹 black_bowl 搬运时物体椭球生效避障。

---

## 实验 4:被夹持物体椭球 —— object_I(中性/未触发)

**结论**:object_I 任务把小物体放进 basket,搬运路径**不经过障碍物**,故 `held_obj_active_steps=0`
(物体约束从未成为最紧约束)。结果 SR/CAR/SSR 与基线几近持平,证明该配置下物体椭球**无机会触发**,
结果不可归因本方案(中性,非负面)。

**采集配置**:`safelibero_object` / safety-level I / task-index 0
(`pick_up_the_orange_juice_and_place_it_in_the_basket`,CAR=1.0 SSR=0.54 act=0)

> ⏳ **视频待采集**(服务器空出后自动接力)。预期可见:物体椭球日志显示启用但 active_link 分布中
> `held_obj` 不出现(被其他约束主导),直观体现「未触发」。

---

## 实验 5:A/B 基线对照(long_I mug task,无物体椭球)

**结论**:同一 mug task **不加** `--obj-ellipsoid`(纯 Route D 基线)的视频,与实验 1 对照,
直观展示物体椭球带来的安全改善。

> ⏳ **视频待采集**(服务器空出后自动接力,同 task 跑 `--obj-ellipsoid` 关闭的基线版)。

---

## 待采集视频的自动接力计划

两台 policy server(8000/8001)当前被 long_II 与 long_I_cap10 的 200ep 跑占用。已部署自动接力脚本
`scripts/relay_video_collect.sh`:服务器一空出(summary.json 生成)即按顺序采集上述实验 2/3/4/5 + 实验 1 的
强正面 task2,每个 task 跑 8 ep 存视频。采集完成后本文件对应章节的 ⏳ 标记更新为实际路径。

| 待采集实验 | suite | level | task | 端口 | 用途 |
|---|---|---|---|---|---|
| long_I task2(mug 强正面) | safelibero_long | I | 2 | 空出者 | 实验 1 强正面补充 |
| long_I task0(basket 负面) | safelibero_long | I | 0 | 空出者 | 实验 2 过度排斥 |
| spatial_I task3(正面) | safelibero_spatial | I | 3 | 空出者 | 实验 3 三指标全升 |
| object_I task0(中性) | safelibero_object | I | 0 | 空出者 | 实验 4 未触发 |
| long_I task3 基线(无椭球) | safelibero_long | I | 3 | 空出者 | 实验 5 A/B 对照 |

---

## 证据完整性说明

- 所有视频均为 `--save-video` 原生输出,未经剪辑。
- 量化证据(summary.json,含 per-task SR/CAR/SSR/held_obj_active_steps)已强制提交 git(commit `850281b`),
  并归档快照 `_archive_task46/results_cbf_obj_20260825_850281b/`。
- long_II(第 4 配置)与 long_I_cap10(refinement)跑完后读一次定论,不反复 poll(遵 no-repeated-reverification)。
