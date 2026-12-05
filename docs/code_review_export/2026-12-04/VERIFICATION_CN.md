# 导出验证记录

状态：PASS。验证对象为最终四个 TXT，无模型/API 调用。

- AST 扫描 15,931 个物理 Python 文件，解析错误 0。
- 817 个自有 Python 逻辑路径/内容修订组合全部有完整源码块；相同副本有 alias 索引。
- active_code/SOURCE_MANIFEST.json 中 698 个 Python/Shell/TOML 源码条目内容覆盖且哈希一致。
- 逐块字节、SHA-256、UTF-8、原始行数和全部 AST 定义范围校验通过。
- 四卷内的自有静态 import 图闭包均完整；跨卷重复源文件为有意保留。
- 用户点名的文件名与要求全文目录已按卷核对，无遗漏。
- AP universal_framework 与 Arena decision_calibrated_agent 先列完整 AST 大纲，再给全文。
- CaSiNo belief_usable_planner 五个实现文件及 __init__.py 全部保留。
- 静态核查报告 175 行；完整源码树、版本别名和注册表达式另列附录。
- 导出目录仅有四个 TXT；没有 .zip/.tar.gz/.env/.jsonl/权重/原始轨迹数据。

| 文件 | 精确字节 | KB (1000 bytes) | 源文件块 |
|---|---:|---:|---:|
| 01_repo_map_protocol_and_z3_controller.txt | 4573022 | 4573.022 | 183 |
| 02_candidate_and_seller_response_model.txt | 1744318 | 1744.318 | 169 |
| 03_universal_framework_and_offline_calibration.txt | 6303418 | 6303.418 | 617 |
| 04_cross_env_response_models_ap_arena_casino_agora.txt | 10746210 | 10746.21 | 798 |

四卷中的第三方 AP/Marketplace 源码来自既有 bundled 版本并附许可证；历史外部上游只列目录，仓库外 Agora/ANL/NegMAS 依赖不冒充已导出。静态审计不能证明运行时动态导入或模型产物兼容性；本导出用于源码审阅，不是独立运行发布包。

复现：先运行 tools/maintenance/audit_code_review.py --output docs/code_review_export/2026-12-04/import_audit.json，再运行 tools/maintenance/export_code_review_20261204.py。导出器只做静态读取和写出，不导入研究模块。
