# BPG 中文认知核对材料

优先用浏览器打开 `BPG_中文汇报.html`。这是单文件离线汇报，内嵌数据、样式、交互、完整报告和证据清单，不需要联网、安装依赖或启动模型服务。完整报告在新标签页打开，可打印为 PDF。

- `REPORT_CN.md`：详细中文报告。
- `index.html`：便于继续修改的多文件前端，需与同目录 data.js、app.js、styles.css 等一起保留。
- `report.html`：完整报告的阅读版。
- `evidence.json`：来源路径、SHA-256、逐局数据核对清单。
- `verification.json`：已通过检查与未完成的浏览器排版检查。
- `BPG_理解汇报包.zip`：适合下载后本地核对的材料包。

前端支持切换批次、人设和指标，查看收益分解、AgenticPay 的未完成状态、代码入口与证据来源。六项认知判断可以标记认可或需修正，并填写备注后导出。意见仅保存于当前浏览器的 localStorage，不会自动发送；浏览器限制存储时仍可导出。

更新本目录内容后，在仓库根目录运行：

```bash
python docs/reviews/2026-11-28_bpg_understanding/build_data.py
python docs/reviews/2026-11-28_bpg_understanding/package_review.py
```

构建脚本只读原研究材料，不运行模型、不修改实验输入。SimpleEnv 重算核对了 19,200 局、60 组指标；已有置信区间没有重新 bootstrap。AgenticPay 核对保存的分析文件和停止记录，没有重算原始轨迹。

实际浏览器排版尚未验证：当前环境没有浏览器二进制。JavaScript 的 75 种图表组合、4 个版本面板、3 个 AgenticPay 设置，以及 HTML 链接和锚点检查均已通过。
