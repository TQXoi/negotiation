# Coding Agent 修复规格书：文本解析漏洞修复与离线复验（`parser_v3`）

> **定位**：基于 `feat/ab-trust-region` 分支当前提交 `e5c6887ee1e8e21fc6908c470d68f5ee97ebaa1b` 的纯接口与校验层修复。
> **核心铁律**：
> 1. **零算法改参 / 零离线拟合**：禁止修改 `core.py` 中 `ResponseBelief` 与 `ABTrustRegionPlanner` 的任何结构常数、网格、权重、阻尼、走廊或惩罚公式。
> 2. **保持 8 臂 12 槽矩阵不变（选项 A）**：不增删臂，不改 Dev16 / Dev62 切分与 rollout 配置。
> 3. **历史归档只读**：`runs/slm_harness/dev78_20261205` 与本次 Dev16 产物 `runs/slm_harness/ab_fusion_20261206` 均必须保持严格只读，新实验输出隔离至新目录 `runs/slm_harness/ab_fusion_v2_20261206`。
> 4. **禁止擅自启动 GPU 实验**：本任务仅完成代码修复、单测、0-GPU 离线审计与 Git 提交；完成后交由 Review Agent 审阅最新 commit 再签发新 `review.json` 启动 Dev16。

---

## 一、必须落地的 4 处文本解析修复

### 修复 1：`verbal.py` 引文严格排版等价归一化（解决 9B 弯/直引号 56.9% 误杀）
- **文件**：`experiments/slm_harness/verbal.py`
- **问题**：卖家 30B 习惯输出弯引号与排版标点（`’‘“”—–…`），买家 9B 输出直引号与 ASCII 标点（`''"--...`），导致 `quote not in talk` 拒收 402/707 次 9B 读取。
- **要求**：
  - 新增纯排版等价函数 `normalize_quote_text(s)`，**仅**做如下确定性字符映射与空白折叠：
    - `\u2019`, `\u2018` → `'`
    - `\u201c`, `\u201d` → `"`
    - `\u2014`, `\u2013` → `-`
    - `\u2026` → `...`
    - 连续空白符折叠为单个空格并 `.strip()`
  - **严格边界**：禁止大小写折叠、禁止编辑距离/模糊匹配、禁止跳过任意单词或数字；引文必须非空，且 `normalize_quote_text(quote) in normalize_quote_text(talk)`。

### 修复 2：`verbal.py` 解耦「立场校验」与「价格校验」（解决无数字定性声明与非价格角色误杀）
- **文件**：`experiments/slm_harness/verbal.py`
- **问题**：当卖家仅作定性表达（如 *"That’s less than half my cost"*，无具体数字）且模型老实返回 `mentioned_price: null` 时，若 `price_role` 为 `floor_claim` 或误填为 `hostile`，`validate_reading` 整条报错并将合法的 `stance_usable` 置为 `False`。
- **要求**（重写 `validate_reading(data, talk, previous, reference)` 校验顺序）：
  1. **第一阶段：独立校验 `quote` + `stance`**
     - 要求 `isinstance(data, dict)`、`stance in STANCES`、`isinstance(quote, str)` 且通过修复 1 的子串校验。
     - 未通过直接返回 `error='unverified_quote_or_schema'`（`usable=False, stance_usable=False`）。
     - 一旦通过，立即设置 `result.update(quote=quote, stance=stance, stance_usable=True)`。
  2. **第二阶段：严格校验价格（失败时绝不抹掉已验证的 `stance_usable=True`）**
     - 若 `price is None`：
       - 无数字价格可校验，`usable` 保持 `False`，`mentioned_price` 保持 `None`，**不报 `error`**。
       - 若 `role in ROLES`，保留 `price_role=role`；若 `role not in ROLES`（例如模型把 `price_role` 写成 `'hostile'`），归并 `price_role='none'` 并记录 `price_note='coerced_non_price_role'`，返回 `result`。
     - 若 `price is not None`：
       - 若 `role not in ROLES`：返回 `dict(result, mentioned_price=None, error='invalid_price_role')`（`usable=False, stance_usable=True`）。
       - 若 `role == 'none'`：忽略数字（`mentioned_price=None, usable=False`），返回 `result`。
       - 其余数值校验保持现有严格口径：
         - 非有限正数 / `bool` → `error='invalid_price'`（`usable=False, mentioned_price=None, stance_usable=True`）。
         - 数字未原样出现在 `price_tokens(quote)` 和 `price_tokens(talk)`（且自动排除 `%`/`percent`）→ `error='unverified_price'`（`usable=False, mentioned_price=None, stance_usable=True`）。
         - 命中修复 3 的复述条件 → 归类为 `price_role='buyer_offer_echo'`，`usable=False, stance_usable=True`，无 `error`。
         - `role in ('buyer_offer_echo', 'reference_price')` → `usable=False, stance_usable=True`，无 `error`。
         - `role == 'verbal_counter_ask'` 但不满足 `(previous is None or price > previous) and price <= 1.5 * reference` → `error='implausible_ask'`（`usable=False, mentioned_price=None, stance_usable=True`）。
         - `role == 'floor_claim'` 但 `price > 1.5 * reference` → `error='implausible_floor_claim'`（`usable=False, mentioned_price=None, stance_usable=True`）。
         - 只有全部通过的 `verbal_counter_ask` / `floor_claim` 才置 `usable=True`。

### 修复 3：`verbal.py` 识别卖家整数取整复述买家报价（解决 30B 35 次 `implausible_ask` 误杀）
- **文件**：`experiments/slm_harness/verbal.py`
- **问题**：买家报 `$135.68`、`$175.35`、`$243.70` 时，卖家常省略小数点嘲讽 `"Oh, $135? That’s cute..."`；旧版仅检查 `abs(price - previous) < 0.005`，导致这些取整复述掉进 `implausible_ask` 并丢掉 `hostile` 立场。
- **要求**：
  - 在 `validate_reading` 中，定义：
    - `is_exact_echo = previous is not None and abs(price - previous) < .005`
    - `is_rounded_echo = previous is not None and price <= previous and (abs(price - math.floor(previous)) < .005 or abs(price - round(previous)) < .005)`
  - 当 `is_exact_echo` 或 `is_rounded_echo` 成立（且 `role in ('verbal_counter_ask', 'floor_claim', 'buyer_offer_echo')`）时，统一将 `result['price_role'] = 'buyer_offer_echo'`，保持 `usable=False, stance_usable=True` 返回（不报 `error`）。
  - 注意：`price > previous` 的任何报价（如买家出 `$135.68`，卖家反问 `$136`）绝不能被当成复述。

### 修复 4：`formal.py` 修复 `natural_v2` 末尾逗号吞并正则 Bug 并补齐说明书规格来源
- **文件**：`experiments/slm_harness/formal.py`
- **问题**：
  1. `validate_talk` 第 142 行正则 `r'(?<![\w.])\d[\d,]*(?:\.\d+)?(?!\.\d)'` 会贪婪吞掉末尾逗号，导致 `"$76.56 for the Cricut Explore 3, one unit"` 提取出 `'3,'`，与标题规格 `'3'` 不匹配，直接造成 30B **12/12（100%）** 的 `natural_v2` 回退。
  2. `FormalHarness.render` 在 prompt 中向 narrator 提供了 `state.description`，但 `specs` 白名单仅扫描了 `state.title + ' ' + state.features`，导致 9B 引用说明书中的非货币规格（如 `30-hour`）被误判为未授权数字。
- **要求**：
  1. 将 `validate_talk` 第 142 行的数字主体改为与 `verbal.py` 一致的精确千分位形式：
     - `natural_v2=True`: `r'(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\.\d)'`
     - `natural_v2=False`: `r'(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)'`
  2. 将第 158 行规格白名单扩展为：
     - `specs = set(re.findall(pattern, ' '.join((state.title, state.features, state.description))))`
     - **安全边界保持不变**：所有带货币符号或 `dollars/bucks/cents` 单位的金额仍受 `monetary` 严格拦截（只允许唯一锁定价），所有匹配 `state.budget` 的数字仍受 `budget_amount` 严格拦截，英文拼写金额与动作标记仍严格拦截。
  3. 在 `FormalHarness.render` 的 `natural_v2` prompt 中增加一句明确格式约束：`Mention ONLY the single locked dollar price if present; never repeat the list price or previous offers.`

---

## 二、归档保护、配置版本隔离与离线回放门禁

1. **只读归档保护（`experiments/slm_harness/campaign.py`）**：
   - 将 `'ab_fusion_20261206'` 加入 `protect_archive()` 保护列表（与 `'rlvr_20261204'`、`'dev78_20261205'` 并列），确保旧版 Dev16 产物永不被覆盖。
2. **版本标识隔离（`experiments/slm_harness/configs/ab_fusion.json`）**：
   - 保持 8 臂 12 槽与全部协议参数不变，仅更新：
     - `"mechanism_revision": "review_20261206_parser_v3"`
   - 保持 `pipeline.py` / `fusion_audit.py` 的 CLI `--out` 可指定新输出目录 `runs/slm_harness/ab_fusion_v2_20261206`（如默认值仍指向旧目录，可把默认 `--out` 更新为 `runs/slm_harness/ab_fusion_v2_20261206` 以防误写触发归档保护报错）。
3. **新增 Dev16 原始响应离线回放审计（`experiments/slm_harness/fusion_audit.py`）**：
   - 在 `audit()` 中新增只读函数 `dev16_parser_replay()`，以 `mode=ro&immutable=1` 读取 `runs/slm_harness/ab_fusion_20261206/dev16/requests.sqlite` 与 `dev16/episodes/`：
     - **回放全部 `verbal_read` 响应**（9B 707 条、30B 708 条）：统计修复前后通过率、`stance_usable` 率、各错误细分；要求 `gate_pass`：9B 通过率 `>= 0.95`、30B 通过率 `>= 0.95`、两模型 `stance_usable >= 0.99`，且已记录的真实幻觉/规格误报价格（如 `40,000 BTU`）仍保持 `usable == False`。
     - **回放全部 `natural_v2` 响应**（30B 463 条、9B 463 条）：统计修复前后回退率；要求 `gate_pass`：30B 回退率 `== 0.0`（12 次逗号误杀清零），且原有额外货币金额与预算泄露样本仍保持 100% 拦截。
   - 将 `dev16_parser_replay` 结果写入 `offline_audit.json` 并纳入 `mechanism_gate_pass`。
   - 原有 `proposal_replay`、`probe_replay`（`insulting` R2+ `< 6%` 且三性格 Brier/regret 不退化）、`trust_region_checks`、`canonical_reuse`（468 条 A-cap）、`archive_integrity` 全部保留且必须继续通过。

---

## 三、单元测试补齐（`experiments/slm_harness/tests/test_fusion.py`）

新增并运行以下回归测试（原 138 项单测须全部保持通过）：
1. **弯/直引号与排版归一化**：原文含 `’‘“”—…`，引文为 ASCII `''"-...` 时通过校验；若修改任意单词、拼写或数字，仍严格返回 `unverified_quote_or_schema`（`stance_usable=False`）。
2. **立场与价格解耦**：
   - `mentioned_price=None` + `price_role='floor_claim'` 或 `'hostile'` + 合法引文 → 无 `error`、`usable=False`、`stance_usable=True`；
   - 真实幻觉价或 `40,000 BTU`（`implausible_floor_claim` / `unverified_price`）→ 保留 `error`、`usable=False`、`mentioned_price=None`，但 `stance_usable=True`。
3. **整数取整复述**：`previous=135.68`、`price=135`（`floor`，且 `price <= previous`）及 `previous=135.30`、`price=135` 被归为 `buyer_offer_echo`（`usable=False, stance_usable=True`、无 `error`）；`previous=135.68`、`price=136` 或 `140`（严格大于 `previous`）仍正常作为 `verbal_counter_ask` 通过。
4. **`natural_v2` 逗号与说明书规格**：
   - `"$76.56 for the Cricut Explore 3, one unit – that's my final offer."` → 0 problems；
   - 引用 `state.description` 中的 `"30-hour battery"` → 0 problems；
   - 任何额外货币金额（如 `"$399"`, `"$96"`, `"5 bucks"`）或预算数字 → 仍严格拦截。
5. **归档保护**：`protect_archive('runs/slm_harness/ab_fusion_20261206')` 抛出 `ValueError`。

---

## 四、验收与交付清单（完成后提交并回报 Review Agent）

1. 运行完整单元测试：`pytest experiments/slm_harness/tests -q`（全部通过）。
2. 运行 0-GPU 离线门禁：
   ```bash
   python -m experiments.slm_harness.pipeline \
     --config experiments/slm_harness/configs/ab_fusion.json \
     --out runs/slm_harness/ab_fusion_v2_20261206 \
     --stage offline
   ```
   确认 `gpu_calls == 0`、`gate_pass == true`、`mechanism_gate_pass == true`，且 `dev16_parser_replay`、`probes`、`trust_region_checks`、`archive_integrity` 全绿。
3. 保持工作区干净并在 `feat/ab-trust-region` 上提交（**不写入任何 `approved_stages` 授权文件，不启动任何 GPU 模型服务或 Dev16 跑局**）。
4. 将最新 commit hash 与 `runs/slm_harness/ab_fusion_v2_20261206/offline/offline_audit.json` 路径交给 Review Agent 终审，通过后再签发新 `review.json` 启动 Dev16。
