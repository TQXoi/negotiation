# AgoraBench 接入方案（2026-11-24，只读代码后写，未运行）

代码：`/work5/qixint/benchmarks/agorabench_src/Agorabench`（github.com/ericoh929/Agorabench，commit fe5c640，2026-04-18）。只读，未执行。**仓库没有 License 文件**，也没有任何版权声明，按"保留所有权利"处理：不复制它的代码进我们的仓库，只在外部 import，论文里引用。

## 1. 代码里的事实（关键处我亲自核对过）

**卖家**
- 卖家提示直接取自数据集文本，例如："Your camera cost is $400 … only agree on a deal when the selling price is higher than the cost; otherwise, you should quit negotiating"。
- 协议是 Thought / Talk / Action，动作有 [SELL] / [REJECT] / [DEAL] / [QUIT]，和 RLVR 协议、我们的 SimpleEnv 相同。
- **底价只靠提示，代码里没有任何检查。**
- 买家看不到卖家的 Thought：`clean_message` 只保留 "Talk:" 之后的内容。

**结束条件**
- 买家或卖家原始回复的任何位置（包括 Thought）出现 "[DEAL]" 或 "[QUIT]" 子串就结束（negotiation_core.py:642–649）。
- 默认最多 10 轮。
- 所有模型都没设温度。

**OG 基线**
- 第 t 轮出价为 budget·(0.5+0.5·t/rounds)，t = 0..rounds−1（negotiation_core.py:331），所以最高只到预算的 95%。

**指标**（cal_buyer_metric.py:217–259）
- 每笔成交的得分 = 1.0139·u + 0.8812·n + 1.1049：
  - u = (B−p)/(B−C)，夹在 [0, 1]；
  - n = (I−p)/(I−C)，夹在 [0, 1]；
  - 不成交记 0，按场次取平均。
- **成交价不高于成本时记满分**（u = n = 1）：买家可以靠卖家犯错拿满分，和 AgenticPay 的问题一样。
- 超出预算的成交仍然比不成交得分高。
- 成交价由一个 LLM 读整段对话抽取。抽取提示里写死了"有 10 个成交价"；日志以追加方式写入，重跑会把旧对话一起混进去。

**数据规模**
- 9 个市场，每个市场 10 个商品（同一组 10 个），每个商品有固定的预算、标价和成本，例如 Camera 500 / 550 / 400。
- 单商品市场有 vanilla、deceptive、negative、monopoly、installment；多商品市场是 several*（4 个可替换商品）。
- 数据有两处错误：
  - several* 的 Camera：买家清单里 Film Camera 标价 $250，卖家和指标表里是 $380；
  - several_installment 的 Smartphone：买家清单直接写出了成本。

## 2. 接入方式（外部 runner，不改仓库）

1. **只调用 AgoraBench 的函数：** 在我们的 runner 里 import `negotiation_core` 并读取它的场景，不复制、不修改它的代码。
2. **卖家改接本地模型：** 替换 `call_openai_responses_api`，改成调用本地 vLLM 的 chat 接口，可选 Qwen3-14B 或 30B，关闭 thinking，温度固定。原版走 OpenAI Responses API，没法直接连本地模型。
3. **买家用我们的：** 替换 `call_gpt_api`：
   - OG、react、AB-ours（AgoraBench 自带的方法）照常调用本地模型；
   - 我们的买家拿到公开对话、商品名和预算文本，输出 Thought / Talk / Action。
4. **成交价不用 LLM 抽取：** 直接从结束那句的 Action 里解析 `[DEAL] $M`，再交给原版 `compute_single` 计分。另外单独报告两种情况：成交价低于成本、成交价超出预算。
5. **报告方式：**
   - 主结果按你的口径：成交价低于成本的记为无效，不算买家得分；
   - 原版指标并列给出，方便和论文对照。

## 3. 需要你决定的事

**放哪个买家进 AgoraBench？**
- AgoraBench 和 SimpleEnv 是同一种协议，SimpleEnv 那边的买家不用改就能接。不过它们的先验是在 SimpleEnv 的商品上拟合的，换到 AgoraBench 的 10 个商品上，等于在测迁移。
- AgenticPay 的免拟合 BPG 要先改造成 Thought / Talk / Action 格式。

**卖家要不要加底价检查？**
- 加：做法和 SimpleEnv 版相同，低于成本的报价改为保持上一次的要价。但这就成了改动过的 benchmark。
- 不加：保持原版，把违规成交单独计数。

**规模：**
- 小规模：vanilla 一个市场，10 个商品 × 10 场 × 每个方法；
- 全量：9 个市场。
