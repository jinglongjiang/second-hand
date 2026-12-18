# MP-RGL（对手，q1nav 协议接入）

- 来源：ChanganVR/RelationalGraphLearning，commit 8e87aa5ed8221efd688f8e6857ba4c38637bf6e1（2020-12-23）。论文 Chen et al., "Relational Graph Learning for Crowd Navigation", IROS 2020, arXiv 1909.13165。
- 许可证：仓库无 LICENSE 文件（GitHub API license=None），默认保留所有权利；只在本地评测使用，不再分发代码。
- 官方无公开预训练权重。
- 配置：用原版 `crowd_nav/configs/icra_benchmark/mp_separate_dp.py`，即 model_predictive_rl，planning depth 2、width 2，带 action clip，GCN embedded_gaussian 2 层，holonomic，动作 5 速 × 16 向（指数采样）。

## 改动
1. `vendor.sh`：把包名 `crowd_nav`/`crowd_sim` 重命名为 `rgl_nav`/`rgl_sim`，gym id 改为 `rgl-CrowdSim-v0`，避免和 q1nav 自己的同名包冲突。只改了 import 路径，算法代码一行没动。
2. `eval_opp.py` 中的 `GraphRL` 适配层：
   - 把我方 JointState 转成 RGL 的 FullState/ObservableState，所有 20 人都可观测（和我方一致）；
   - 输出的 ActionXY 原样执行；
   - 按原版 test.py 设置：epsilon=epsilon_end、phase=test、CPU；
   - `predict` 内部的 `np.random.random()` 按原样保留（这会消耗全局 RNG，原版行为如此）。
3. 环境、case、计分与我方完全相同：B2/v2 code-snap CrowdSim，env.config 的 sha 为 9fccdf60，20 人、p_yield、1.5 m/s；`eval_broadnet.episode/summarize` 和 jsonl 格式也与我方一致。

## 冒烟（学校机，jasper_q1opp，nice 19，OMP 2）
- `eval_opp.py mprgl smoke/mprgl --cases 20000:20002 --scenes y05_v15`
- 结果：exit 0，jsonl 两行，字段为 case/outcome/hit/yields/v_pref/step_ns；summarize 通过。
- **网络是随机初始化，结局没有意义**（S0 C1 T1），只验证链路通。
- 每步中位 253 ms（学校机负载约 8 时测得），墙钟 35 s。

## 公平训练方案（未启动）
- 在我方 CrowdSim 上训练，env.config 与 L2-B 相同：20 人、circle、p_yield 0.5、human_speed 0.5–1.5、human_goal_reassign。种子与 case 划分与我方相同。
- 超参用 MP-RGL 原版：IL 2000 局 ORCA、50 epochs；RL 10000 局、batch 100、每局 100 batches、target 1000、ε 0.5→0.1/4000。reward 用原版 legacy（CrowdSim 的 reward_mode=legacy）。RL 局数与我方 10000 局对齐。
- 还需要写一个训练脚本：复用原版 Trainer/Explorer，env 换成我方 CrowdSim 加本适配层。尚未写，也未验证。
- 耗时估计（未验证，仅按冒烟测得的每步时间外推）：
  - 一局约 50 步 × 0.25 s ≈ 12 s，再加每局 100 个 batch 的更新；
  - RL 10000 局 ≈ 35–60 小时单进程（ε 探索步不做规划，实际可能更快）；IL 部分另计；
  - 建议先做 10 局 debug 训练实测后再定机器。
- 12-17: 训练入口 ../train_opp.py（原版 train.py main() 外部补丁），协议见 arch/B2/criteria.md《对手训练协议》。
