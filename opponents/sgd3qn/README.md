# SG-D3QN（对手，q1nav 协议接入）

- 来源：nubot-nudt/SG-D3QN，commit c749128275557495e7774017b56cc178ae427ea2（2021-12-15）。论文 Zhou et al., "Robot navigation in a crowd by integrating deep reinforcement learning and online planning", Applied Intelligence 2022, DOI 10.1007/s10489-022-03191-2, arXiv 2102.13265。
- 许可证：仓库无 LICENSE 文件（GitHub API license=None）；只在本地评测使用，不再分发。
- 官方无公开预训练权重。
- 配置：用原版 `crowd_nav/configs/icra_benchmark/ts_separate.py`，即 tree_search_rl、depth 1、width 10、GAT_RL concatenation 1 层、Dueling DQN。

## 改动
1. `vendor.sh`：包名改为 `sg_nav`/`sg_sim`，gym id 改为 `sg-CrowdSim-v0`。只改了 import 路径。
2. **运动学由原版默认的 unicycle（rotation_constraint π/6）改为 holonomic**（原 config 中 holonomic 一行被注释掉，代码本身支持 holonomic），这样与我方 holonomic 机器人和 MP-RGL 一致。
   - 这是唯一的行为改动，论文对比时要写明。
   - 如需完全原版，可改回 unicycle，并像 SICNav 那样换算 ActionRot。
3. `GraphRL` 适配层：
   - 按原版 test.py 挂上 Reward_Estimator，用原版 EnvConfig 的 reward：success 0.25、collision -0.25、goal_factor 0.2、discomfort 1.0/0.2；
   - epsilon=epsilon_end，phase=test；
   - 取 `predict` 返回 tuple 的第一项（action）。
4. 环境、case、计分、jsonl 与我方相同（同 MP-RGL README）。

## 冒烟（学校机，q1opp，nice 19，OMP 2）
- `eval_opp.py sgd3qn smoke/sgd3qn --cases 20000:20002 --scenes y05_v15`
- 结果：exit 0，jsonl 两行，字段齐全，summarize 通过。
- **网络是随机初始化，结局没有意义**（C2），只验证链路。
- 每步中位 16 ms，墙钟 3.4 s。

## 公平训练方案（未启动）
- 环境设置同 MP-RGL 方案：我方 CrowdSim、L2-B env.config、20 人、p_yield 0.5、0.5–1.5 m/s。
- 超参用 SG-D3QN 原版：IL 2000 局、100 epochs；RL 10000 局、每局 50 batches、target 500、ε 0.5→0.1/4000。
- 训练用它自己的 Reward_Estimator（planning 用），env 回报用原版 reward 形状。
- 需要写训练脚本：Explorer 依赖 `robot.policy.last_state` 和 action index，要接到适配层上。尚未写。
- 耗时估计（未验证）：
  - 一局约 50 步 × 16 ms ≈ 1 s，再加 50 个 batch 更新；
  - RL 10000 局约 4–10 小时单进程。
  - 先做 10 局 debug 训练实测。
- 12-17: 训练入口 ../train_opp.py（原版 train.py main() 外部补丁），协议见 arch/B2/criteria.md《对手训练协议》。
