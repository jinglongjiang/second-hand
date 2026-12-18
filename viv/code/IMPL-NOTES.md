# VIV 实现记录（2026-11-22）

标书：/path/to/work/repro2/bid-dawdle/claude/proposal.md

## 改动
- `crowd_nav/policy/sarl.py`（唯一改动的代码文件，相对原工程 p1dyn 的 diff）：
  - `ValueNetwork.__init__` 加 `drop_self_vel=False`；为真时 `input_dim -= 2`、`self_state_dim -= 2`（mlp1 输入 13→11，mlp3 输入 56→54）。
  - `forward` 在去掉 hist 列之后：`state = torch.cat([state[:, :, :4], state[:, :, 6:]], 2)`，即每行删去旋转后第 4、5 列（机器人自身 vx, vy）。
  - `SARL.configure` 读 `[sarl] value_input`，缺省 `full`；只接受 `full`/`invariant`；`invariant` 时 `assert kinematics == 'holonomic'` 并 `logging.info('VIV: value_input = invariant, ...')`。
- 新增 `policy-viv.config` = `policy-nq.config` + 一行 `value_input = invariant`。
- 未改 multi_human_rl.py / explorer.py / train.py / 环境 / 评测。

## 标书未写清的点（取最简做法）
- 文件名用 brief 规定的 `policy-viv.config`（标书写 policy-VIV.config）。
- 与 A（value_head=decomposed）、T（self_hist）可共存：删列在去 hist 列之后做；decomposed 用的 dg 仍在第 0 列，不受影响。未测组合。
- 未知取值直接 assert 失败，不静默回退。

## 检查（脚本在 /path/to/work/repro2/bidrun/viv-check/）
### a) 默认路径不变 —— 通过
命令（CPU，r1dyn-h20.config，test case 0–2 各前 10 步，共 30 个状态，按机器人自身策略前进；对每个状态算 model(transform(JointState))）：
```
cd /path/to/work/repro2/claude/p1dyn && python viv-check/check.py policy-nq.config orig.npy <W>
cd /path/to/work/repro2/bidrun/viv && python viv-check/check.py policy-nq.config viv_nq.npy <W>
W=/path/to/work/repro2/claude/p1dyn/runs/r1dynnqg-h20-10k-s42/rl_model.pth
```
输出：两边都打印各自的 sarl.py 路径；`first vals [0.114389 0.118754 0.118086]` 一致；
`a) n 30 30 max abs diff 0.0`（≤1e-6）。

### b) 新方法前向/反传 —— 通过
`cd viv && python viv-check/check_b.py`（随机初始化，batch 8×20 人）：
```
input_dim 13 mlp1 in 11 mlp3 in 54 self_state_dim 4
out shape (8, 1) nan False
grad finite True nonzero param grads 22 / 22
dV/d(self vx,vy) max 0.0  dV/d(other cols) max 0.010648486204445362
single vs batch max diff 1.4901161193847656e-08
perturb self vel -> max value change 0.0
```

### c) 冒烟训练 + 测试 —— 通过（exit 0）
```
cd /path/to/work/repro2/bidrun/viv && OMP_NUM_THREADS=2 nice -n 19 ~/miniconda3/envs/sarl-env/bin/python -m crowd_nav.train --policy sarl --env_config r1dyn-h20.config --policy_config policy-viv.config --train_config train-smoke.config --output_dir /path/to/work/repro2/bidrun/smoke-viv --gpu --seed 42
```
exit=0；日志：`INFO: VIV: value_input = invariant, robot self velocity (vx, vy) dropped from value input`；无 Traceback；产出 il_model.pth / rl_model.pth。
```
python -m crowd_nav.test --policy sarl --model_dir /path/to/work/repro2/bidrun/smoke-viv --env_config r1dyn-h20.config --policy_config policy-viv.config --gpu
```
exit=0，用时 2m42s，500 局；日志含 VIV 启用行；`TEST has success rate: 0.06, collision rate: 0.94`（冒烟只训 20 局 IL + 6 局 RL，指标无意义）。
完整日志：viv-check/train.log、viv-check/test.log。

### d) 单次 predict 耗时（CPU，OMP=2，nice 19，n=30）
- 母体（原工程 + policy-nq + s42 权重）：中位 9.20 ms，均值 9.47 ms
- 副本 + policy-nq：中位 8.84 ms
- VIV（副本 + policy-viv，随机初始化）：中位 8.94 ms，均值 9.08 ms
差异在噪声内。

## 结论
四项检查全部通过：PASS。未启动正式训练。
