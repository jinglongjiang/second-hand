# SICNav（T-RO 版 SICNav-np，对手，q1nav 协议接入）

- 来源：sepsamavi/safe-interactive-crowdnav，commit c702fb8ac9ba6439ca61da7dde68b8524bbc6a1f（2025-07-02），MIT 许可（LICENSE 随拷贝保留）。
- 论文：Samavi et al., "SICNav: Safe and Interactive Crowd Navigation using Model Predictive Control and Bilevel Optimization", IEEE T-RO vol. 41 (2024)，DOI 10.1109/TRO.2024.3484634，arXiv 2310.10982。
- 不需要训练。所用策略为 `campc`，配置为 `sicnav/configs/policy.config`，原样不动：
  - hum_model = orca_casadi_kkt，priviledged_info = false（即 -np），horiz 4，orca_kkt_horiz 4；
  - human_v_max_assumption 0.5，max_speed 0.95，pref_speed 0.9，max_rot 60°。
- 只拷贝了 `sicnav/`、`crowd_sim_plus/`、`LICENSE`，以及 `sicnav_diffusion/JMID/MID/models` 的空 `__init__`（crowd_sim_plus/__init__ 会 import 它）。包名与我方不冲突，代码零改动。RA-L 的 acados 变体未接入。

## 适配（eval_opp.py `SICNav`）
- **Shim env**：只提供 campc 读取的属性。
  - config 取原版 `sicnav/configs/env.config`，只用其中 [humans] 段造 dummy ORCA human；
  - sim_env='circle_crossing'；
  - time_step、time_limit 取我方值（0.25 / 25）；
  - global_time 实时读取我方 env，为 0 时 campc 自行重建 MPC；
  - set_human_observability 断言为非特权。
- **状态**：self_state 用 crowd_sim_plus 的 FullState，半径用我方 0.3（原版机器人为 0.25）。human_states 直接传我方的可观测状态（-np 分支只读 px/py/vx/vy/radius），static_obs=[]。
- **运动学**：campc 输出 unicycle 的 ActionRot(v, ω·dt)。适配层按 crowd_sim_plus 的规则自己跟踪朝向（θ ← wrap(θ+r)，速度沿新朝向），换算成世界系 ActionXY 交给我方 holonomic env 执行。轨迹与 unicycle 相同，collided_human 照常可用。冒烟日志中 0 次 "PROBLEM with vel vs. heading"。
- 与我方协议的差别（需在论文中写明）：
  - 最高速 0.95（我方 v_pref 1）；
  - 人速假设 0.5 m/s（原版值，我方人速 1.5 m/s）；
  - 无 HSL MA57，IPOPT 用默认线性求解器（原版 README 允许，启动时会打出警告）。

## 冒烟（学校机，jasper_q1opp，nice 19，OMP 2）
- 命令：`eval_opp.py sicnav smoke/sicnav --cases 20000:20002 --scenes y05_v15`
- 结果：exit 0；墙钟 21:35；峰值 RSS 6.3 GB。jsonl 两行，字段为 case/outcome/hit/yields/v_pref/step_ns，summarize 通过。
- 两局均为碰撞：20000 局第 10 步撞上 13 号，20001 局第 15 步撞上 6 号，两人都不礼让。两局只验证链路，碰撞是方法本身导致还是适配问题，**未核实**。
- 每步中位 20.5 s / 23.7 s；每局第 1 步建 MPC 约 210–230 s。20 人的 KKT 规模很大，又没有 MA57。
- 正式 6×500 规模估算（未验证）：3000 局 × 约 30 步 × 21 s ≈ 500+ 小时单进程，需要多进程分片，或先确认 MA57/HSL 能否装上。
- 12-17: 两局碰撞诊断 tests/diag_sicnav.py（学校机 smoke/sicnav/diag2.jsonl）：机器人位姿预测误差 0，适配层未见 bug；碰撞对象为不礼让行人。
- 12-17: 内部行人模型最大/偏好速度取场景人速上限（eval_opp.py 的 SICNav 参数 human_vmax）；6×100 预登记见 criteria.md。
