# Belief Model–Planner–Generator 代码导读

## 共享核心阅读顺序

1. snapshot/framework/schemas.py：belief、candidate 和 decision schema。
2. snapshot/framework/events.py：正式响应、公开文本和 provenance。
3. snapshot/framework/belief.py：Beta evidence、reservation/aspiration、semantic gate、change point。
4. snapshot/framework/planner.py：response prediction、information value、frontier、terminal planning。
5. snapshot/framework/engine.py：update、rank、validate、locked render。
6. snapshot/framework/conservative_awr_planner.py：ensemble LCB、OOD、fallback。
7. snapshot/framework/trainable_planner.py：candidate-Q head。

## Benchmark 入口

- Simple：snapshot/Simple_Env/buyer/universal_framework.py
- CaSiNo：snapshot/CaSiNo_Env/buyer/belief_usable_planner/
- AgenticPay：snapshot/AgenticPay_Env/buyer/universal_framework.py
- NegotiationArena：snapshot/NegotiationArena/arena_integration/decision_calibrated_agent.py

Simple 和 AgenticPay 接入共享 framework 较深。CaSiNo 与 NegotiationArena 仍保留专用
belief/planner，是下一轮统一 ResponsePrediction 接口的主要迁移对象。AgenticPay 的合同、
routing 和 settlement 应继续留在 adapter/validator。

## 训练入口

- Planner V2：snapshot/Simple_Env/tools/train_decision_boundary_planner_v2.py
- Conservative AWR：snapshot/Simple_Env/tools/train_cross_environment_awr_planner.py
- Belief calibration：snapshot/Simple_Env/tools/train_verified_belief_calibrator.py
- LoRA SFT：snapshot/Simple_Env/tools/build_sft_dataset.py 和 train_lora_sft.py
- AgenticPay gates：snapshot/experiments/train_agenticpay_*_gate.py
