# 当前源码发布入口（2026-12-03）

请进入 [active_code](active_code/README.md)。先阅读 [中文代码指南](active_code/docs/code_guide/README_CN.md)，再按环境定位实现。该文件夹可单独复制，保留原 Python import 路径。

这次发布来自本地研究工作目录的当前文件，不仅是旧 Git 提交的 checkout。逐文件来源与 SHA-256 见 [SOURCE_MANIFEST.json](active_code/SOURCE_MANIFEST.json)。本地已将 400 个旧文件归档到 `past_code/2026-12-03/`，归档清单和恢复说明随指南提供；历史归档本体、完整 runs、模型权重和账号不上传。

验证：本地归档后 146 项离线测试通过；独立发布副本 62 项核心测试和 25 项 Marketplace 测试通过；11 个当前版本的产物在阻断网络下加载成功。没有新跑谈判或付费模型测试。

AgenticPay/Marketplace 的固定 MIT 上游源码随包；ANL/NegMAS/RUFL 和 Agora 通过固定提交清单获取。并非所有历史 variant 的训练数据或模型权重都随包分发；请按指南检查所需实验输入。
