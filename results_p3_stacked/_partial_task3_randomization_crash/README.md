# spatial_I 两档 100/200 中断(2026-09-08 夜),已修复后重跑

## 现象
`spatial_I_refuse` 与 `spatial_I_repair_label` **都恰好死在 100/200**(= 2 task × 50 ep),
崩在构造 **task3(on_the_stove)的主 env** 时:
`robosuite ... RandomizationError: Cannot place all objects ):`

## 根因(非 EGL,是另一个问题)
robosuite 在 **env 构造期**做一次物体摆放采样,吃**全局 numpy RNG**。P3 给每个 task 多建了
一个 oracle env(且 seed()+reset()),**改变了全局 RNG 推进量** → 到 task3 构造主 env 时撞上
不利抽样。证据:base Route D 同配置跑满 4 task × 50 ep 无此错;两档死在**完全相同**的位置,
符合「给定 RNG 状态可复现」的确定性失败。

## 修复
`_make_env_with_retry()` 包住主 env 与 oracle env 的构造,遇 RandomizationError 重试至多 12 次。
**科学无害**:每个 episode 都 `set_init_state(initial_states[ep])` 覆写摆放,构造期采到的布局
不参与实验,只需先成功构造出 env。

## 这批部分数据(仅供参考,勿入正文)
覆盖 spatial_I 的前 2 个 task,n=100:
- refuse:       SR=0.370 CAR=1.000 SSR=0.370 trig_rate=0.48
- repair_label: SR=0.440 CAR=0.600 SSR=0.380 trig_rate=0.43
与 base(4 task n=200: SR=0.545/CAR=0.530/SSR=0.370)**task 集合不同,不可直接比**。
