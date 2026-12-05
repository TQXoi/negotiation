# BPG 研究全景报告

请先打开 **BPG谈判框架_背景方法实验与研究问题_CN.md**。这是面向新读者的完整中文报告，配有 7 张图片，覆盖任务背景、BPG 原理、各环境实现与结果、学长提出的两个问题、已有 pilot 的局限和新版消融设计。

**2026-12-03 新增完整 PDF：** [BPG谈判框架_完整图文报告_CN.pdf](BPG谈判框架_完整图文报告_CN.pdf)。正文及全部配图均已嵌入，带可点击目录、章节书签和页码，中文文本可搜索、复制，适合直接交给 plan agent。PDF 仅转换原报告排版，证据仍截至 2026-11-29，未补充新实验。原先的图文 ZIP 包保留不变，不包含此次新增 PDF。

正文图片采用相对路径。分享时请将 Markdown 与 `assets/` 一起发送，或直接发送同目录的 ZIP 包，解压后阅读。PNG 用于正文，SVG 用于放大或复用到幻灯片。正文中的代码、原始结果和历史记录链接指向研究机器上的绝对路径，在其他机器上需对应到同一仓库；阅读报告和图片本身不依赖这些链接。

文件说明：

- `BPG谈判框架_背景方法实验与研究问题_CN.md`：报告正文。
- `assets/`：7 张图，每张均有 PNG 与 SVG。
- `figure_data.json`：绘图使用的保存数据。
- `figure_sources.json`：图表来源哈希及本次 5,120 条 episode 的均值、数量核对记录。
- `report_sources.json`：正文链接的本地证据哈希与外部原始资料地址。
- `build_figures.py`：仓库内运行的绘图脚本，不调用模型、不访问网络。
- `audit_pilot.py`、`pilot_diagnostic_audit.json`：120 局奖励重算、首轮公开回复差异及 9 个同历史决策的离线核验。
- `validation.json`：图片、引用与文件存在性检查结果。
- `build_pdf.py`、`pdf_print.html`：PDF 生成脚本与排版中间文件。
- `pdf_validation.json`、`pdf_extracted_text.txt`：PDF 的正文完整性、实际图片绘制次数、页界检查及文本提取结果。

在当前研究环境重建图表：

```bash
/work5/qixint/miniconda3/envs/research/bin/python \
  /work5/qixint/negotiation_final/docs/reports/2026-11-30_bpg_complete_report/build_figures.py
```

需要 matplotlib、numpy 和系统中文字体 `DroidSansFallbackFull.ttf`。脚本以仓库位置解析原始结果；单独分享包可阅读，但重建需要原研究仓库。图中的置信区间保留原分析结果，没有在报告生成时重新抽样。

重建 PDF 使用临时隔离目录中的 WeasyPrint 70 与 PyMuPDF，以及研究环境已有的 markdown-it-py 和 BeautifulSoup。运行：

```bash
PYTHONPATH=/tmp/bpg_pdf_deps_20261203 \
  /work5/qixint/miniconda3/envs/research/bin/python \
  /work5/qixint/negotiation_final/docs/reports/2026-11-30_bpg_complete_report/build_pdf.py
```

排版优先使用本机临时目录已有的 Noto Sans CJK SC 字体，否则使用系统 Droid Sans Fallback；字体嵌入 PDF，阅读者不需要另装字体。此脚本只读取本地正文、字体与图片，不访问在线内容，不调用模型。

研究状态截至 2026-11-29 的记录；整理日期为北京时间 2026-11-30。新版模块消融是计划，不是已完成结果。此次报告整理未新增模型调用。
