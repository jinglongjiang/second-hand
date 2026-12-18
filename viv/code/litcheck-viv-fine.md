# VIV 细查新：去掉 SARL 价值输入中的机器人自身速度

日期：2026-11-24。只做了调研，没有改代码。

查证方式分三档，下文逐条标注：
- **读代码**：读过 crowd nav 官方仓库代码。仓库克隆在会话 scratchpad/lit/ 下，是临时目录。
- **读原文**：读过论文 PDF 的原文。
- **摘要/检索**：只看过摘要或检索结果。

## 结论

1. **crowd nav 状态定义**：在值函数一步前瞻（V(s')）这一系里，查到的方法都含机器人自身速度。唯一不含的是 GA3C-CADRL，但它是策略梯度方法，论文也没有论证为什么不放。没有查到任何工作刻意去掉自身速度，并把它当作一种捷径来论证。
2. **最接近的通用文献**是模仿学习里的因果混淆、copycat 和 inertia，以及自动驾驶里的 ego-status 捷径；RL 里有 policy confounding。它们说的现象相同，都是"自身状态或历史动作泄露了动作，模型学会了保持现状"。但没有一篇讨论"afterstate 值函数里，下一状态的自身速度就等于候选动作"这条具体通路。
3. **中文期刊**：通过网页检索没有找到同样的做法。知网、万方无法直接检索，所以这一项的覆盖面有限。
4. **新颖性：中**。在 crowd nav 值函数系中，"发现问题、提出机制、用一行改动解决"这个组合是新的。但"去掉自身速度"这个操作本身，已有 GA3C-CADRL 的先例；"自身状态造成捷径"这一类问题，在模仿学习和驾驶领域早有大量工作。所以 VIV 只能写成"诊断加最小修正"，不能写成新的范式。

## 1. crowd nav 方法的状态定义

| 方法 | 自身状态里有没有 vx,vy | 类别 | 出处 |
|---|---|---|---|
| CADRL（Chen 2017, ICRA） | 有 | 含自身速度 | 读原文：GA3C-CADRL 论文 §II-B 复述 s^o=[px,py,vx,vy,r]。读代码：mit-acl/gym-collision-avoidance `CADRLPolicy.py:96-102` 的 agent_state 含 v_x,v_y |
| GA3C-CADRL（Everett 2018, IROS；IEEE Access 2021 扩展） | **没有**。s=[d_g, v_pref, ψ, r]，ψ 是朝向 | 本来就不含，论文没有论证 | 读原文：arXiv 1805.01956 式(10)。读代码：`envs/config.py:179` 的 STATES_IN_OBS 里没有速度。注意它是 A3C 策略网络，动作是"速度加转角增量"，不存在"下一状态速度就是动作"这条通路 |
| LSTM-RL（CrowdNav 实现的 Everett 式基线） | 有 | 含自身速度 | 读代码：`vita-epfl/CrowdNav` 的 `cadrl.py:rotate` 输出 [dg,v_pref,theta,radius,vx,vy,…]，`lstm_rl.py` 用 self_state_dim 部分 |
| SARL / LM-SARL（Chen 2019, ICRA） | 有 | 含自身速度 | 读代码：同上 rotate |
| RGL / MP-RGL（Chen 2020, IROS） | 有。robot_state_dim=9，包含 px,py,vx,vy | 含自身速度 | 读代码：`model_predictive_rl.py:32`、`state.py:27 to_tuple` |
| DS-RNN（Liu 2021, ICRA） | robot_node 不含速度（`get_full_state_list_noV`），速度改为走 temporal edge | 含自身速度（换了一个入口） | 读代码：`crowd_sim_dict.py:51,57` |
| CrowdNav++ / Intention-aware（Liu 2023, ICRA） | temporal_edges=[vx,vy] | 含自身速度 | 读代码：`crowd_sim_pred.py:69` 等 |
| SG-D3QN（Zhou 2022, Appl. Intell.） | 有。`robot_velocities` 拼进 new_robot_state | 含自身速度 | 读代码：`critic.py:74-80` |
| AEMCARL（Wang 2022, IROS） | 有 | 含自身速度 | 读代码：沿用 CrowdNav rotate，见 `cadrl.py:254` |
| MeSA-DRL（2024, arXiv 2404.05203） | 有，状态为 [d_g, v_r, r, v_max] | 含自身速度。该文还指出 SARL 存在动作抖动和冻结 | 摘要/检索 |

补充两点：
- RGL 摘要说它"avoids failure cases involving oscillatory and freezing behaviors"。也就是说，一步前瞻会振荡这件事已有人提出，但 RGL 是靠多步规划来解决的，没有动状态（arXiv 1909.13165 摘要）。
- 检索 "ablation robot velocity value network crowd navigation" 没有找到消融自身速度的工作。

## 2. RL 和模仿学习中的相近工作

| 工作 | 与 VIV 相同的地方 | 与 VIV 不同的地方 |
|---|---|---|
| de Haan et al. 2019, Causal Confusion in IL（NeurIPS, arXiv 1905.11979） | 输入里带上一动作，策略就去依赖它，换了分布后失效 | 场景是模仿学习的 BC，泄露来源是专家数据里的时间相关性。解法是学习因果图，再通过干预来选择 |
| Wen et al. 2020, Fighting Copycat Agents（NeurIPS, arXiv 2010.14876） | 观测历史泄露上一动作，模型变成"抄上一步" | 同样是 BC。解法是对抗式信息瓶颈，没有直接删特征 |
| Codevilla et al. 2019, inertia problem（ICCV, arXiv 1904.08980）；机理复述见 arXiv 2310.20650 | **最像 VIV 的症状**：ego 速度作为输入，"低速对应不加速"是伪相关，结果停下后就不再起步 | 场景是驾驶 BC。解法是加一个速度预测辅助头，速度仍保留在输入里 |
| Li et al. 2024, Is Ego Status All You Need?（CVPR, arXiv 2312.03031） | 原文说"maintaining the current velocity… ego status can be easily leveraged as a shortcut"，几乎就是 VIV 说的"保持当前速度偏置" | 场景是开环模仿规划，结论落在评测失真上，不讨论闭环 RL 的值函数 |
| Suau et al. 2024, Bad Habits: Policy Confounding（RLC, arXiv 2306.02419）；续作 Breaking Habits（arXiv 2506.11912） | RL 中，策略自己生成的数据会产生伪相关，智能体学到"习惯"，离开原轨迹就失效 | 这是一般理论加玩具环境，没有给出通用修复；续作认为优势函数能缓解。没有讨论 afterstate 里动作就是特征的情况 |
| Resolving Causal Confusion in RL（OpenReview DKCXncD4Xtq） | 在线 RL 也会出现因果混淆 | 解法是定向探索 |
| 把上一动作放进状态（Real-Time RL，Ramstedt & Pal 2019；延迟 MDP；腿足机器人 RL 常规做法） | 都涉及"动作进入状态" | 方向相反：这些工作放进上一动作，是为了补回执行延迟或动力学带来的马尔可夫性 |

VIV 与以上工作的核心区别有三点：
- **泄露通路不同**。VIV 的泄露不来自历史，也不来自专家数据，而是 afterstate 值函数的结构：V(s') 中 s' 的自身速度就等于候选动作 a，所以值网络实际上是 Q(s,a)，并且含有一个可以直接对 a 打分的旁路。
- **这些维度在本环境里不携带转移信息**。全向机器人、速度直接给定、机器人对行人不可见时，自身速度对未来转移没有任何信息量：下一位置等于 p+a·Δt，行人也不会对机器人作出反应。所以去掉它不损失马尔可夫性，剩下的只有伪相关。这是 VIV 能"零代价删除"的前提，也正是它和 inertia、copycat 那类工作（必须保留该信息）的区别。
- **训练方式不同**。VIV 是 RL 自举，不是 BC。

## 3. 中文期刊

通过网页检索只找到以下几项，都没有采用同样的做法：
- 《华东交通大学学报》2023 年第 1 期《基于深度强化学习的机器人导航算法研究》：改的是双重注意力价值网络和奖励。只看了摘要，没有看到状态定义。
- 南京大学一篇硕士论文：做的是 ORCA 预训练价值网。
- 若干 CSDN 综述。

检索的局限：
- 知网、万方本身不能直接检索，网页检索也没有返回这两个库的条目。所以只能说"在公开网页可检索范围内没有发现"，不能排除有遗漏。
- 正式投稿前，建议用户自己在知网用"人群导航 / 社会导航 + 强化学习 + 速度 + 状态"检索一次。

## 4. 新颖性判断与写法

**判断：中。**

偏高的理由：
- 在值函数一步前瞻的 crowd nav 方法中，找不到删除自身速度并论证其机制的先例。
- 机制是具体的："afterstate 中的自身速度就是动作"。
- 改动极小，效果很大：成功率 78% 到 98%，基本消除了折返超时。

偏低的理由：
- GA3C-CADRL 早就不用自身速度，审稿人可能会说"这只是回到 GA3C 的状态设计"。
- 自身状态造成捷径这一问题，已有 inertia、ego-status、copycat、policy confounding 等成熟文献。
- 收益可能依赖"全向机器人、速度直接给定、机器人对行人不可见"这一设定。

**建议写法：**
- 定位为"对 SARL 式 afterstate 值函数一个失败模式的诊断，以及最小修正"。
- 明确引用 de Haan 2019、Wen 2020、Codevilla 2019、Li 2024、Suau 2024 作为同类现象，并说明我们的通路是"afterstate 值输入里包含了候选动作本身"，而不是历史泄露或专家数据中的相关性。
- 明确交代 GA3C-CADRL 本来就不含自身速度，但它没有论证原因，而且是策略网络，没有这条通路。
- 写明适用条件：动作即速度、没有加速度约束时，自身速度对转移没有信息量。在独轮车模型或有加速度限制时，自身速度是必要状态，不能直接删除；如果 theta 仍在输入里且采用独轮车运动学，theta 也会泄露动作。
- 措辞上，"捷径或因果混淆"只写成解释，不写成已证明的结论。在提供机制证据之前（例如值对 a 的梯度或敏感度分析，或者"把速度置为常数"的干预对照），不要使用"首次发现"或"消除因果混淆"这类说法。
