# 外部 reviewer 交接包

先读仓库根目录 [report.pdf](../../report.pdf)，可检索中文、包含配图、代码地图和完整 Dev62 分性格主表。对应可审查的 [Markdown 正文](REPORT_CN.md)。报告的代码快照是 `8890c7f0cc81107bf4c0654c9c7a657c0cfe9b38`，不是对未来 HEAD 的自动背书。

主仓库为 `/work5/qixint/negotiation_final`；Git 元数据在 `/work5/qixint/negotiation_final/.git`；当前研究分支 `feat/ab-trust-region`。`active_code/` 是旧生成副本。远端配置 `git@github.com:TQXoi/negotiation.git`，本轮文档整理没有推送远端。

## 内容与证据强度

- `REPORT_CN.template.md`：编辑正文的位置，结果表由构建脚本填入。
- `REPORT_CN.md`：填入全部实际指标后的完整可读正文。
- `evidence.json`：精选、可随 Git 带走的指标、来源哈希、文件可用性、离线门禁。它不是全部原始轨迹的替代品。
- `collect_evidence.py`：只读检查 10,872 条既有 Dev78/P0 记录与 3,276 对数值臂重复轨迹；仅写当前目录的汇总。需要本机原始 `runs/` 和已有历史分析文件。
- `build_report.py`：只从上述汇总、模板生成图、正文、HTML、PDF；不需要历史大数据或模型服务。
- `assets/`：可重建 SVG 图，文字转为轮廓避免 PDF 丢字。
- `pdf_validation.json`：当前构建的页数、文字提取与章节位置检查；还应人工抽查代表页面。

这份固定快照记录的是：新 AB-TrustRegion **没有开始整局模型实验**，当时116个测试通过、离线接受率门禁失败。12月6日后续修复及最新离线结果请读[修复报告](../reports/2026-12-06_ab_trust_region_dev78/REPORT_CN.md)和[当前设计](../slm_harness/ab_trust_region/PLAN_CN.md)。旧 Dev78 的结果不能标成新 AB 成果。报告中的历史跨环境结果是有出处的二级证据；最近 Dev78 的奖励、成交和低价事件率在此次交接中重新核对；原配对区间引用历史分析、未重新抽样。

## 重建

需要 `matplotlib`、`numpy`、`markdown-it-py`、`weasyprint`、`pymupdf` 和中文字体。本机已有隔离 PDF 依赖和字体，运行：

```bash
cd /work5/qixint/negotiation_final
PYTHONPATH=/tmp/bpg_pdf_deps_20261203:/work5/qixint/negotiation_final \
  /work5/qixint/miniconda3/envs/research/bin/python docs/reviewer/build_report.py \
  --font /tmp/bpg-NotoSansCJKsc-Regular.otf
```

其他机器安装这些依赖后可直接 `python docs/reviewer/build_report.py --font /path/to/chinese-font.otf`。不要把该 PDF 专用 `PYTHONPATH` 用于推理服务。可选的原始证据复核命令：

```bash
/work5/qixint/miniconda3/envs/research/bin/python docs/reviewer/collect_evidence.py
```

脚本有精确数量和历史哈希断言：若运行目录不完整会失败，不会悄悄产出部分结果。原始证据复核还要求离线审计对应8890c7f快照；当前离线审计已更新，脚本会主动拒绝混用。使用已提交的evidence.json重建PDF不受影响。新实验不应覆盖这份固定历史汇总，应保存独立版本并更新报告中的研究快照。

根目录 PDF 是用户明确要求的版本化交接产物，尽管全局忽略普通 PDF，此文件有意单独纳入 Git；原始模型日志、数据库和大数据仍不纳入。该报告不会自动给外部 agent 授权运行实验、扩大预算或放宽门禁。
