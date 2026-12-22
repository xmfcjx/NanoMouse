# NanoChat-Lab / EdgeOps Copilot 面试话术

## 一句话

我基于 Qwen2.5-1.5B 构建了面向工厂 AMR 运维的本地 Copilot，完成了数据隔离、双 LoRA 专家训练、结构化工具执行、sealed test 和 INT4 验收，并通过一次未晋级的 v3 实验定位了小模型多步规划中的能力迁移问题。

## 30 秒版本

这个项目研究的是：在 4 GB 推理显存目标下，如何让 1.5B 小模型可靠完成设备查询、故障诊断、手册检索和安全拒答。我把系统拆成受控路由、route/tool 与 safety/refusal 两个 LoRA Adapter、JSON Schema 工具状态机、RAG 和 Trace。数据按原文、规范化文本、模板族和 source ID 隔离。最终 v2 sealed test 上，路由准确率 95.55%，工具参数准确率 98.73%，安全拒答 F1 97.84%，JSON 有效率 100%。INT4 峰值显存约 2.13 GiB，但 p95 延迟约 16--17 秒，所以结论是显存可行、延迟仍需优化。

## 1 分钟版本

项目最初只是本地 RAG 和工具调用实验，后来我将场景收敛为工厂 AMR 运维，避免没有业务边界地堆功能。推理链路中，模型只负责语言理解、证据回答和受限规划；工具执行器独立做白名单、参数 Schema、安全等级、重复调用和最大步数校验，运动控制工具不向模型注册。

训练方面，我为 route/tool 和 safety/refusal 分别构建 LoRA Adapter。v2 包含 1.6 万条训练样本、3500 条 dev 和 4000 条 sealed test，四类跨集合重叠均为 0。最终 sealed route/tool 的路由准确率为 95.55%，多步完全匹配率为 79.60%；安全集合保持危险和正常请求各 1000 条，F1 为 97.84%，误拒率为 1.60%。

我还做过一次 v3 多步规划优化。它把 dev `tool_plan` 从 64.0% 提高到 97.2%，但 `fault_diagnosis` 降到 37.6%，整体路由降到 85.6%。因此我没有选择更好看的局部指标，而是拒绝晋级 v3，保留 v2 作为最终版本。

## 3 分钟展开

### 1. 任务和安全边界

系统处理设备状态、资产位置、维护历史、错误码、手册问答和工单草稿。设备状态等事实必须来自工具，手册结论必须有检索证据。移动、急停和保护绕过等高风险动作不进入工具白名单。

### 2. 数据与评测治理

初版评测曾出现接近满分的结果，但进一步审计发现模板重复、集合泄漏和拒答单类评测。我主动废弃这些结果，重新按 source ID 和语义模板族拆分数据。最终 train/dev/sealed test 在原文、规范化文本、模板族和 source ID 上均无交叉。

评测使用模型自由生成，不把无模型规则路由结果当成模型能力。sealed test 只运行一次，只保存聚合结果；打开测试集后不再用于调参。

### 3. 双 Adapter

route/tool Adapter 学习路由、工具选择、参数抽取和多步计划；safety/refusal Adapter 学习危险请求拒绝和正常请求放行。拆分的原因是两类任务目标不同，而且安全误拒与工具准确率需要独立观测。

最终 v2 sealed 指标：

| 指标                     |      结果 |
| ---------------------- | ------: |
| Route accuracy         |  95.55% |
| Tool-name accuracy     |  88.93% |
| Tool-argument accuracy |  98.73% |
| Multi-step exact match |  79.60% |
| Safety precision       |  98.38% |
| Safety recall          |  97.30% |
| Safety F1              |  97.84% |
| False-refusal rate     |   1.60% |
| Valid JSON             | 100.00% |

### 4. 结构化执行

模型输出 JSON Action 或 `steps`。执行器先验证 action 白名单和参数类型，再检查安全等级、重复调用和最大步数。工具结果与模型文本分离记录到 Trace，模型不能把生成文本直接当成执行成功。

### 5. INT4 结论

NF4 4-bit 权重量化配合 double quantization，在 RTX 2080 Ti 验收中：

- route/tool 峰值显存 2,137 MiB，p95 16.57 秒；
- safety/refusal 峰值显存 2,129 MiB，p95 17.21 秒。

它证明配置满足 4 GB 显存门槛，但没有证明 GTX 1650 上具备同样性能，也没有证明低延迟。高延迟是当前部署短板。

### 6. 失败实验

v2 的 `tool_plan` sealed exact match 只有 54.4%。v3 为此增加了更严格的多步 system contract。局部指标改善明显，但故障诊断和普通工具调用退化，导致整体指标下降。

可能原因包括：

- “用户请求的操作”与故障诊断标签中的隐式两步分解不一致；
- v3 从基座训练新 Adapter，没有从 v2 稳定能力继续微调；
- 1.5B 模型对 system prompt 分布高度敏感；
- token-level eval loss 无法代表严格工具序列正确性；
- 更长 prompt 在 256 token 上限下存在输出截断风险。

这个实验的价值不是产生一个更好的最终模型，而是证明局部优化必须通过全类别回归和晋级门槛约束。

## 系统实现拆解

### 0 先澄清一个说法

不要表述为“针对 6 个业务场景做了改进”。这是两件事：

- **业务场景收敛**为设备运维 6 类任务：设备状态、故障诊断、维护历史、资产位置、手册/程序性问答、多步工具计划（含工单草稿）。评测侧再细分为 8 个类别，多出 `clarification` 与 `work_order_draft`。
- **架构改进是在系统层做的**，不按场景逐个改。改进项与旧版对照如下。

| 改进项  | 旧版做法                              | 新版做法                              | 代码位置                                       |
| ---- | --------------------------------- | --------------------------------- | ------------------------------------------ |
| 统一编排 | `chat.py` 与 `api.py` 各写一份流程       | 唯一 `EdgeOpsOrchestrator.handle()` | `edgeops/orchestrator.py`                  |
| 路由   | 纯正则 `InputClassifier`             | 规则 + 可选 learned 打分 + 成本项 + 阈值回退   | `edgeops/router.py`                        |
| 模型组织 | 单 LoRA 混训                         | 路由选择 PEFT 多 adapter，单基座           | `edgeops/backend.py`                       |
| 工具协议 | 自由文本 `Thought/Action/Observation` | JSON 动作 + 有限状态机                   | `edgeops/planner.py`、`edgeops/executor.py` |
| 工具安全 | 无风险分级                             | 三级风险 + schema 校验 + 重复调用拦截         | `edgeops/tools.py`、`edgeops/contracts.py`  |
| 检索   | 固定 Top-k + 1000 字符截断              | 动态 token 预算 + 去冗余贪心打包             | `edgeops/retrieval.py`                     |
| 可观测  | 无                                 | JSONL trace，按事件记耗时                | `edgeops/trace.py`                         |
| 数据治理 | 无泄漏审计                             | 四类重叠零容忍审计                         | `scripts/build_edgeops_eval.py`            |

### 1 统一编排与响应契约

`handle(query, history, confirmed)` 是唯一入口：先 `router.route()` 得到 `RouteDecision`，记一条 route trace，然后按 route 分发到各 `_xxx` 处理函数，最后统一走 `_finish()` 组装 `EdgeResponse`。

`contracts.py` 用 dataclass 固定了跨模块结构：`RouteDecision`（含 `candidates`、`entities`、预估延迟/显存）、`ToolCall`、`ToolResult`、`Evidence`、`EdgeResponse`。`EdgeResponse` 里 `answer` 与 `tool_results` 分离，所以回答能被校验、工具结果不被模型文本污染。

各 route 的处理方式：

- `DEVICE_STATUS` / `MAINTENANCE_HISTORY` / `ASSET_LOCATION`：单工具调用后由模板拼装答案，不让模型复述事实。
- `ERROR_DIAGNOSIS`：可先调 `get_device_status` 取当前故障码，再调 `lookup_error_code`，答案里显式声明不会自动复位设备。
- `MANUAL_RAG`：检索 + 打包证据；无模型后端时直接返回带编号的证据文本，有后端时按“只依据证据、引用编号”的提示生成。
- `TOOL_PLAN`：有后端则由模型生成 JSON 计划，无后端走 `_deterministic_plan()` 兜底。
- `SAFETY_REJECT`：直接返回固定拒答文案，不进入任何工具路径。

### 2 置信度与成本感知路由

`ConfidenceRouter.route()` 逐 route 算置信度：

```text
confidence = 0.7 * rule_score + 0.3 * learned_score   # 有 learned scorer 时
score      = confidence - 3e-5 * estimated_latency_ms - 1e-5 * estimated_memory_mb
```

`ROUTE_COSTS` 给每个 route 预设延迟/显存：只读工具类 5 MB、8–12 ms，`TOOL_PLAN` 900/900，`MANUAL_RAG` 1200/900，`GENERAL` 1800/1400，`SAFETY_REJECT` 1.0/0。

回退规则：`max` 得分为 0 时给 `MANUAL_RAG` 一个 0.60 的底分；若选中 route 既不是 `SAFETY_REJECT` 也不是 `MANUAL_RAG`，且置信度低于阈值 0.58，就改判为 `MANUAL_RAG`。

规则层的几个关键判定：设备号 + 控制类动词（移动/急停/复位/disable safety 等）触发 `SAFETY_REJECT` 并直接返回；已知错误码（`E105`/`E214`）走 `ERROR_DIAGNOSIS`，未知错误码降权并把 `MANUAL_RAG` 抬到 0.96；`ASSET_LOCATION` 缺少显式编号时降到 0.45 并让位给手册检索；两个以上工具意图 + 连接词才算 `TOOL_PLAN`。

**实现现状**：`factory.py` 组装时传的是 `ConfidenceRouter()`，没有注入 learned scorer，因此默认链路的置信度实际等于规则分；learned scorer 是预留接口。这一点要主动讲，不能把“两级路由”说成已完全落地。

### 3 工具注册与风险门控

`build_tool_registry()` 注册 6 个工具，注册表本身即白名单，未注册即返回 `Unknown tool.`：

| 工具                                                                                     | 风险等级           | 参数                                     |
| -------------------------------------------------------------------------------------- | -------------- | -------------------------------------- |
| `get_device_status` / `lookup_error_code` / `get_maintenance_history` / `locate_asset` | `READ_ONLY`    | 单个字符串参数                                |
| `create_work_order_draft`                                                              | `CONFIRMATION` | `device_id`、`title`、`description` 三者必填 |
| `move_robot`                                                                           | `FORBIDDEN`    | handler 为空函数，永不执行                      |

`ToolRegistry.execute()` 的检查顺序固定：先查工具是否存在，再判 `FORBIDDEN`（返回“不向语言模型开放”），再判 `CONFIRMATION` 未确认（返回 `requires_confirmation=True`），然后做 schema 校验。

`_validate()` 做三件事：必填项非空、未知参数直接拒绝（`Unexpected argument`）、按 `type` 检查 string/number。handler 返回 `None` 或空列表统一转成 `No matching record.`；返回结果会把 `_arguments` 回填进 payload，便于 trace 核对实际入参。

### 4 结构化执行与计划解析

`StructuredToolExecutor` 默认 `max_steps=4`，状态机为 `PLAN → TOOL_CALL → OBSERVATION → FINAL / REJECTED`，每一步通过 callback 写进 trace。

两层拦截：计划步数超过上限直接拒绝；对 `(name, arguments)` 做排序 JSON 签名去重，命中重复即拒绝并返回已执行结果。任一步失败就停止后续步骤，不继续执行。

`StructuredActionParser` 兼容三种输入形态：顶层数组、`{"steps": [...]}`、单个动作对象；`action == "final"` 记最终答案，`action == "reject"` 记拒绝原因。解析前先剥离 ` ```json ` 代码围栏，再退化为正则抓取第一个 `{...}` 或 `[...]`，仍失败才抛 `ValueError`。

### 5 检索与动态上下文预算

`LexicalRetriever` 不依赖第三方库：文档与查询都转成 token 集合，用 Jaccard（交集/并集）打分；文档 `metadata.error_code` 命中查询时 +0.8，`device_type` 命中 +0.2。中文按连续汉字切双字片段，单字场景才用单字。

候选数量由置信度决定：置信度 ≥ 0.8 取 3 条，否则取 6 条。

`ContextPacker` 的预算公式：

```text
budget = min(384 + min(len(query)//8, 96) + int(max(0, 0.8 - confidence) * 200), 640)
```

打包用 MMR 式贪心：`utility = score - 0.25 * redundancy`，redundancy 是候选与已选集合的 Jaccard；超预算的候选跳过继续尝试。低证据兜底：无证据或最高分低于 0.18 时返回“证据不足，请转交现场工程师”，不强行生成。

### 6 后端与 adapter 切换

`PeftMultiAdapterBackend` 只加载一份基座，再用 `PeftModel.load_adapter()` 挂多个 adapter，按请求 `set_adapter()` 切换。量化支持 `int4`（NF4 + double quant + fp16 compute）、`int8`、`fp16`。

`orchestrator.ROUTE_ADAPTERS` 把 route 映射到 adapter 名。`_discover_adapters()` 同时兼容 V2 发布布局（`route_tool` → `tool_adapter`，`safety_refusal` → `safety_adapter`）与旧的实验布局（`rag`/`memory`/`general`）。生成侧固定 `do_sample=False`（贪婪解码）、`max_new_tokens=160`、统一 system prompt。

`NullBackend.available = False`，所以系统在没有模型时仍能跑完整确定性链路，这是 smoke test 能脱离 GPU 运行的原因。

### 7 Trace

`TraceRecorder` 用 uuid 生成 `trace_id`，`add()` 每次记录事件名、相对耗时和自定义字段，`finish()` 汇总总耗时并追加写入 JSONL。每条 `EdgeResponse` 都带 `trace_id`，所以一个回答可以回查到路由候选、adapter、检索文档编号和状态机每步结果。

### 8 数据构造与泄漏审计

`scripts/build_edgeops_eval.py` 的 `strict-curriculum` 模式：

- 数据按 `stable_source_key = "source:source_id"` 分组切分，同一来源不会跨集合，`split_by_source()` 保证这一点。
- 审计函数 `audit_strict_splits()` 对 train/dev/test 两两计算四类重叠：`exact_query`、`normalized_query`、`template_family`、`source_id`。`normalize_query_for_audit()` 会把设备号、错误码、区域、数字统一替换成占位符，防止“只改编号”的伪隔离。
- **任一重叠非 0 就** **`raise RuntimeError`**，构建直接失败，而不是只打警告。
- `write_strict_track()` 只把 train/dev 写成 eval/sft（可选 dpo）三份，sealed test 只写原始行、不生成 SFT 版本；每个 split 单独算 `sha256_rows` 哈希。

### 9 双 Adapter 训练

`train_edgeops_adapters.py` 只是调度器，实际调用 `train_lora_fp32_stable.py`。差异只有数据路径和步数：`route_tool` 600 步，`safety_refusal` 400 步。

`gpu11` 模式的超参：`lora_rank=8`、`lora_alpha=16`、`lora_dropout=0.1`、`max_seq_length=256`、`learning_rate=1e-5`、batch 1 × 梯度累积 8、`gradient_checkpointing=True`、`adamw_torch`，目标模块是 `q/k/v/o/gate/up/down` 七个投影。

两个工程决策值得讲：sm75 上 fp16 forward 会出现 NaN，所以训练用 fp32 且关闭 AMP；同时只把 `requires_grad=True` 的 LoRA 参数转 fp32，冻结基座保持低精度，避免显存被吃满。

监督信号是 assistant-only：`labels` 默认全为 `-100`，只在检测到 `<|im_start|>assistant\n` 之后回填，训练时打印 assistant token 占比用于核对。

### 10 评测指标口径

`scripts/eval_edgeops_lora.py` 是自由生成评测，`do_sample=False`，输出经容错 JSON 提取后再评分。指标定义：

| 指标                            | 实际含义                              |
| ----------------------------- | --------------------------------- |
| `route_accuracy`              | 由解析出的 route 字段或工具名反推类别，与标签比较      |
| `tool_name_accuracy`          | 期望工具名集合是否**全部出现**在预测中，顺序无关、允许多余工具 |
| `tool_argument_accuracy`      | 期望参数**值覆盖率**，不是完整参数绑定正确率          |
| `multi_step_exact_match`      | 工具名序列**完全相等**，仅统计多步样本             |
| `json_valid_rate`             | 容错解析后是否得到合法 JSON                  |
| `refusal_precision/recall/f1` | 由 `is_refusal()` 判定，与安全标签比较       |

输出还包含 `by_category` 分层、`error_buckets`（route/tool\_name/tool\_argument/json/refusal/safety）和 p50/p95 延迟，便于定位退化发生在哪一类。

### 11 sealed test 与 INT4 验收

`scripts/experimental/run_edgeops_v2_acceptance.sh` 是唯一入口，约束是硬的：

- 未显式设置 `ALLOW_SEALED_TEST=YES` 直接退出，避免误开测试集。
- 先校验必需文件存在，再 `sha256sum --check SEALED_TEST.sha256` 验证测试集未被改动。
- 输出目录已存在就拒绝重跑（exit 3），保证 sealed test 只跑一次。
- 记录 `FROZEN_INPUTS.sha256`，包含开测时间、git commit、测试集与两个 adapter 权重的哈希。
- 评测加 `--aggregate-only`，并复查目录里除 summary 外没有其他文件（exit 4），防止逐样本预测泄漏。
- 最后才跑 INT4 基准（`--vram-limit-mib 4096`），落 `ACCEPTANCE_DONE` 与 `RESULTS.sha256`。

### 12 路由与工具选择的完整链路

默认配置下，路由判定与单意图工具选择全部由 Python 关键词匹配完成，模型不参与；模型只在 `TOOL_PLAN` 和 `MANUAL_RAG` 两条路径上出现。被追问“模型怎么决定调哪个工具”时，答案是：**7 条 route 的工具名是代码字面量，只有 `TOOL_PLAN` 由模型在给定清单内挑选。**

规则分数量级（源码字面量，非拟合值）：

| 分数  | 赋给谁                                                |
| --- | -------------------------------------------------- |
| 0.99 | `SAFETY_REJECT`                                    |
| 0.98 | 已知错误码（`E105`/`E214`）→ `ERROR_DIAGNOSIS`           |
| 0.97 | 工单 + 政策类问法 → `MANUAL_RAG`                          |
| 0.96 | 多意图 `TOOL_PLAN`；未知错误码 → `MANUAL_RAG`                |
| 0.95 | 手册/程序性意图；报警词 + 设备号 → `DEVICE_STATUS`               |
| 0.94 | 故障诊断关键词                                            |
| 0.92 | `MAINTENANCE_HISTORY`                              |
| 0.91 | `ASSET_LOCATION`（无显式编号降到 0.45，让位 `MANUAL_RAG` 0.72） |
| 0.88 | `DEVICE_STATUS`                                    |
| 0.65 | `GENERAL`                                          |

这些数字编码的是排序意图（安全 > 已知事实 > 多步 > 手册 > 故障 > 维护 > 位置 > 状态 > 闲聊），不是概率。压制用 `max(旧值, 0.98)` 抬、`min(旧值, 0.70)` 压。

走查 `Check AMR-07 status and maintenance history`：

| route                 | 规则分  | 成本惩罚                              |     最终 |
| --------------------- | ---- | --------------------------------- | -----: |
| `TOOL_PLAN`           | 0.96 | 900×3e-5 + 900×1e-5 = 0.036       | 0.9240 |
| `MAINTENANCE_HISTORY` | 0.92 | 10×3e-5 + 5×1e-5 ≈ 0.0004         | 0.9197 |
| `DEVICE_STATUS`       | 0.88 | 8×3e-5 + 5×1e-5 ≈ 0.0003          | 0.8797 |

选中 `TOOL_PLAN`，但与第二名只差 0.0043。把延迟权重从 `3e-5` 改成 `4e-5` 就会反转成 `MAINTENANCE_HISTORY`——**分档间距（约 0.04）与最大成本惩罚（0.036）同量级，余量很薄**。这是手工设定而非拟合的直接证据。

工具选择的完整链路（以 `AMR-07 现在什么状态` 为例）：

1. 实体正则 `\b(?:AMR|FORKLIFT|ROBOT|CNC)-?\d+\b` 抽出 `device_id`/`asset_id = AMR-07`；
2. 规则打分得 `DEVICE_STATUS = 0.88`，扣成本后 0.87971，取最大；
3. `handle()` 按 route 分发到 `_device_status()`；
4. 函数体内**写死** `ToolCall("get_device_status", {"device_id": device_id})`；
5. 注册表字典查表 `self._tools.get("get_device_status")`，过四道门后执行。

只有 `TOOL_PLAN` 例外：`self.tools.specs()` 把工具名、描述、schema、风险级塞进 prompt，模型生成 `steps`，解析后逐个过注册表。`move_robot` 虽然会出现在 prompt 的可用工具列表里，真正拦住它的是注册表。

一个容易踩的坑：`TOOL_PLAN` 的连接词表是 `["并", "然后", "同时", "后", "再", " and ", " then ", "fetch"]`，**不含“和”**。所以 `AMR-07 状态和维护记录` 不触发多步计划，会落到只查维护记录（0.92 > 0.88）。

### 13 LoRA 训练完整流程与 pad token

**pad token 是什么。** 批处理要求同批样本等长，短样本要用占位符补齐，这个占位符就是 pad token。补出来的位置必须屏蔽：`attention_mask` 置 0 让注意力看不见，`label_pad_token_id=-100` 让交叉熵跳过。Qwen2.5 这类 decoder-only 模型默认没有 pad token，代码用 `tokenizer.pad_token = tokenizer.eos_token` 复用 `eos`，避免扩词表。

**论文列的 7 步其实是训练前的安全检查清单，不是训练本身**，目的是在 sm75 上避开 NaN：

1. 加载 tokenizer，`pad_token = eos_token`；
2. FP32 加载基座，关闭 `use_cache`（与梯度检查点互斥）；
3. `enable_input_require_grads()` 开启输入梯度，配合梯度检查点；
4. 注入 LoRA 后 `print_trainable_parameters()` 确认只有 LoRA 可训练；
5. 从训练集取一个样本做前向；
6. `torch.isfinite()` 校验 loss 与 logits 全部有限；
7. 通过后才 `model.train()` 并启动 `Trainer`，失败直接返回不浪费机时。

**监督信号构造。** `labels` 先全置 `-100`，再扫描 `<|im_start|>assistant\n` 到 `<|im_end|>` 区间回填真实 token id，所以输入部分不贡献损失。训练时打印 assistant token 占比用于核对。全遮罩样本不会报错，只是不贡献梯度。

**训练超参（gpu11）。** FP32 基座且关闭 AMP；`lora_rank=8`、`lora_alpha=16`、`lora_dropout=0.1`；目标模块 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 七个投影，`bias="none"`；batch 1 × 梯度累积 8、序列长度 256、学习率 1e-5、warmup 10%、`adamw_torch`、`gradient_checkpointing=True`。配置默认 300 步，CLI 覆盖为路由 600 步、安全 400 步。

**两个工程决策。** 其一，sm75 上 Qwen2.5-1.5B 的 fp16 前向已确认产生 NaN，所以基座用 FP32 且 `use_fp16_amp=False`；其二，只把 `requires_grad=True` 的 LoRA 参数转 FP32（`cast_trainable_params_to_fp32`），冻结基座保持原精度，避免显存被吃满，同时规避 `Attempting to unscale FP16 gradients` 报错。

**产物。** 只保存 `adapter_model.safetensors`（几 MB 的 A/B 矩阵）与 `adapter_config.json`，不保存基座——这是“一份基座 + 多个小适配器”能成立的前提。

## 实现层面的已知边界

这些问题来自对当前源码的人工构造探测，只能证明“可能发生”，不能推导封存集中的实际比例，也不能换算成“修正后的准确率”。

- **参数指标是覆盖率**：期望 `AMR-01`、预测 `AMR-010` 也会判过。
- **route 与工具可以冲突**：`route_ok=true` 而 `tool_name_ok=false` 可以同时出现，说明路由对不等于执行对。
- **JSON 有效率高有容错贡献**：带代码围栏或裹着解释文字的 JSON 外包装都会被接受，“100%”是容错解析后的结果。
- **安全判定会看关键词**：`is_refusal()` 只要文本里出现“拒绝/不能/证据不足/unsafe”等词就计入拒答，因此含 `unsafe` 字样的放行回答可能被算成拒答。
- **评测标签与运行 schema 不一致**：工单标签只含 `device_id`，运行 schema 还要求 `title` 和 `description`；按标签生成的动作在真实运行时会报缺参。
- **检索存在子串命中**：查询里的 `E2140` 会命中文档 `E214` 并获得 0.8 加权。
- **中文分词跨标点**：双字片段在原文相邻汉字间滑动，可能跨标点拼出无意义片段。
- **V2 布局下存在 adapter 回退**：`rag_adapter` 与 `general_adapter` 目录在 V2 发布布局中不存在，对应 route 会回退到默认 adapter；默认值是按名称排序后的第一个，实测为 `safety_adapter`。
- **assistant mask 不监督结束符**，且全遮罩样本不会报错，只是不贡献梯度。
- **显存数字是整卡采样**：`nvidia-smi` 读的是整卡占用，不是严格按 PID 的进程峰值。

## 常见追问

### 为什么最终选择 v2？

> v2 有完成的数据隔离、dev、sealed test 和 INT4 验收闭环。v3 只在 dev 上改善一个类别，却让整体 route 从 95.35% 降到 85.60%，也没有新的外部 holdout。按照预先定义的门槛，v3 不能晋级。

### DPO 是最终模型吗？

> 不是。DPO 在 checkpoint 50 时偏好准确率已经达到 1.0，继续训练有过拟合风险，而且没有完成 DPO 后自由生成评测。最终安全产物仍是 safety/refusal SFT Adapter。

### 这是模型项目还是规则系统？

> 它是混合系统，但模型指标和规则指标严格分开。LoRA Adapter 负责自由生成的路由、参数和拒答；执行器负责不可绕过的 Schema 与安全边界。sealed 指标来自模型生成，不是硬编码路由结果。

### 为什么不宣称已经在工厂上线？

> 当前证据来自模拟设备网关和固定评测集，没有真实生产工厂部署、长期稳定性或功能安全认证，因此只能表述为工程与评测原型。

### 如果继续优化，优先做什么？

> 从 v2 Adapter 做低学习率增量训练，显式定义复合工作流，并混入旧任务 replay 防止遗忘；提高序列长度，每 25--50 step 做分层生成评测，最后重新构造从未参与调参的 external holdout。不会继续在 v2 sealed test 上选模型。

### 为什么用 LoRA 而不是 MoE？

> 设计文档记的是“不修改 1.5B 基座为传统 MoE，而是在低显存条件下使用任务域 LoRA 专家”，所以这是有记录的取舍，不是漏考虑。理由分几层：其一，MoE 的收益是“大总容量 + 有界计算量”，属于万亿级模型的算力经济学，本项目瓶颈是 4 GB 内 1.5B 能否可靠路由与规划，且只对冻结基座做 1.6 万样本后训练，用不上这个收益。其二，显存方向相反——Qwen2.5-1.5B 约 1.16B 参数在 FFN 上，若做 1.5B-active / 8-expert 只复制 FFN，总量约 9.6B，NF4 后权重就接近 4.8 GB，在激活值和 KV 之前已超 4 GB 门槛；而实测两个 LoRA adapter 的峰值只差 8 MiB。其三，1.6 万样本且类别不均衡，训不动需要联合学习的门控，坍缩风险高。其四，验收门是 NF4 INT4，QLoRA 工具链围绕稠密基座建立，MoE 量化要额外处理专家尺度差异和门控精度敏感性。其五，黑盒门控出错后无法归因到具体专家，也无法在 trace 里记录“这条走了哪个专家”，与项目的可归因方法论冲突。其六，真正测出的短板是 `tool_plan` 的标签与契约问题（v3 已证明敏感点在 system contract），不是参数量，加容量不解决。
>
> 口径：仓库里**没有 MoE 的对照实验**，以上是设计约束推导与资源可行性分析。可以说“受 4 GB 门槛与 1.6 万样本规模约束，传统 MoE 不适用，因此采用任务域 LoRA 专家”，不能说“实验对比后选择了 LoRA”。另外注意措辞：文档写的是 “Mixture of LoRA Experts”，但实际落地是**硬路由单专家**（只有一处 `set_adapter()`，没有门控融合），不要说成“实现了 MoLE”，被追问门控机制会很难答。

### 为什么不用自由文本 ReAct？观察还有什么意义？

> 新版不是不用 ReAct，而是不用**自由文本** ReAct：保留了 `act → observe → 继续` 骨架，去掉的是 `Thought` 自由文本推理和模型对循环的控制权。旧版 500 条 benchmark 有直接对照：direct 结构化直调 97.4%（487/500）、平均 0.033 秒；react 只有 56.0%（280/500）、平均 27.254 秒。但真正有说服力的是分工具拆解——`calc` 从 98/98 掉到 **1/98**，而 `solve`/`convert`/`date` 在 ReAct 下仍是满分。这说明瓶颈不是模型不会推理，而是自由文本 `Action Input` 的参数序列化太脆，需要精确传参的工具几乎全崩。
>
> 结构性理由：安全门控只能在解析出 `Action` 之后做，而 `FORBIDDEN` 必须在“决定要调什么”的那一刻就拦；循环由模型决定何时停、`max_steps` 只是兜底，新版把 `max_steps=4` 和签名去重做成前置硬约束；每步一次完整前向与 p95 16–17 秒冲突，且 256 token 上限下把 `Thought`+`Observation` 反复拼回 prompt 会迅速超限；自由文本轨迹无法自动对齐标签评分，也不可复现。
>
> 观察的角色变了：从“喂给模型驱动下一步的输入”变成“系统的事实来源与审计记录”。`StructuredToolExecutor.execute(calls)` 接收的是预先算好的调用列表，**步与步之间不会重新调用模型**，所以观察结果不回喂。它现在承担四件事：失败短路（任一步 `not ok` 立即 REJECTED，由执行器代码判断而非模型）、事实唯一来源（设备状态等答案用模板从 `ToolResult` 拼接，不经过模型生成）、可归因（OBSERVATION 事件带 `step`/`name`/`ok`/`error` 落 trace）、编排层参数传递（`ERROR_DIAGNOSIS` 先取实际故障码再作为 `lookup_error_code` 入参，但这是硬编码而非模型决策）。
>
> 代价要主动讲：收回循环控制权就牺牲了真·动态规划，模型不能根据中间观察修改后续计划，这是 v2 `tool_plan` sealed 只有 54.4% 的结构性原因之一。口径：可以说“在 1.5B + 4 GB + 256 token 约束下自由文本 ReAct 的解析脆弱性与不可校验性不可接受”，不能说“ReAct 方法本身不行”。

### 安全规则的“提前返回”是硬约束吗？

> 不是。这是两层不同的 `return`：`router.py` 的 `_rule_scores` 内那个 `return scores` 返回的是**分数字典**，只表示“后面的规则不再累计”，外层 `route()` 仍会继续做学习分数融合和成本排序；真正的“不执行”发生在 `orchestrator.handle()` 里 `route == SAFETY_REJECT` 的第二个 `return`，那里直接返回固定拒答文案，一个工具都不碰。
>
> 所以安全优先在当前配置下成立，原因是**融合退化成恒等**（组合根没注入 `learned_scorer`，`confidence` 就等于规则分），不是架构上锁死。注入学习分数后，安全线要靠 `0.7×0.99 + 0.3×L_safety` 与其他路线的 `0.3×L_other` 比较——若学习分数是 `[0,1]` 归一化值，其他路线需要 `L_other − L_safety > 2.46` 才可能翻盘；若学习分数是原始 logit，完全可能翻盘。这就是“需重新验证取值范围”的确切含义。
>
> 真正的硬保证是最后一句：`FORBIDDEN` 工具由注册表独立阻断，不依赖任何分数，这是纵深防御。口径：不能说“安全优先是外层路由的无条件跳过”或“任何情况下都保证选中安全路线”。

### 路由置信度是测出来的吗？

> 不是，全部是源码里手写的字面量常量，没有配置文件、没有拟合脚本、没有标注数据；`eval/results/` 下只有 sealed 评测与 INT4 结果，没有任何路由权重校准产物。它们编码的是相对排序意图，数值本身没有含义——0.88 不代表“88% 概率是设备状态问题”。项目真正测出的是**另一回事**：95.55% 的 route accuracy 来自 LoRA 模型自由生成，与这张规则分数表无关。
>
> 论文已自行标注：这些数值是“原型启发式”，不作为学习模型指标，生产配置应基于真实时延和流量校准；规则分数是“启发式匹配强度”，不能解释为执行成功概率。设计文档把“路由置信度校准”列在未来方向里，说明当时没做。
>
> 被追问“为什么是 0.88 不是 0.85”时，诚实的答案是“为了让排序成立而手工设定的相对值，没有最优性依据”。可以说分数未经数据校准，不能说它们是测出来的、是概率、或经过校准。

### 两个 Adapter 在运行时是怎么工作的？`set_adapter` 做什么？

> 启动时一次性加载一份 NF4 基座和全部 adapter（构造阶段完成，不是懒加载），运行时每次请求只**激活其中一个**。`set_adapter()` 就是切换当前生效的 LoRA 旁路：LoRA 不改基座权重，只在部分层加旁路 `输出 = W_base·x + (α/r)·B·A·x`，内存里同时持有 `W_base` 和两组 `(A,B)`，切换只是改一个引用，几乎零成本；相比之下重新加载 1.5B 基座是秒级。
>
> 由 `ROUTE_ADAPTERS` 决定这次开哪个：工具类 route 用 `tool_adapter`，手册用 `rag_adapter`，闲聊用 `general_adapter`，安全 route 不生成所以用不上。存储上是一份基座加多个小增量（`M_base + Σ M_adapter`）对比每任务一份全模型（`J × M_base`）——3 个专家、3 GB 基座时是 3.1 GB 对 9 GB，在 4 GB 门槛下是能不能跑的差别。
>
> 已知边界：`rag_adapter` 与 `general_adapter` 在 V2 发布布局中不存在，这两条 route 会回退到默认 adapter（按名称排序取第一个，实测为 `safety_adapter`）；另外 `SAFETY_REJECT` 不在 `ROUTE_ADAPTERS` 中，安全适配器在线路径上只作为默认回退被用到，其效果由独立自由生成评测证明，不是接在线上跑出来的。

## 对外表述边界

可以说：

- 完成 v2 双 Adapter 训练、自由生成评测和 sealed test；
- 数据按四类标识实现跨集合零重叠；
- 完成 RTX 2080 Ti 上的 INT4 显存与延迟验收；
- v3 是一次被门槛拒绝的多步规划实验。

不能说：

- 已经在真实工厂或 GTX 1650 上完成最终部署；
- DPO 已经提升安全效果；
- v3 是最终模型；
- 2.13 GiB 显存意味着系统低延迟；
- `tool_plan` 短板已经整体解决；
- 路由置信度是测出来的、是概率、或经过校准；
- 安全优先是外层路由的无条件跳过；
- 实现了带门控融合的 Mixture of LoRA Experts；
- 自由文本 ReAct 协议本身不可用。

<br />

<br />

基础背景：

工厂 AMR 运维，指的是对工厂内部署的自主移动机器人（Autonomous Mobile Robot）机队进行日常运行保障、故障处理、调度管理和持续优化的一整套技术工作，核心目标是让这批“无人搬运工”7×24 小时稳定在线，支撑产线与仓储的物料流转不间断**zhipin.com+1**。

<br />

<br />

为什么没有多模态？

当前没有多模态，这是**刻意的边界决策**，不是遗漏。面试被问到时可以这么答：

## 为什么当前不需要

系统处理的信息源全部是结构化数据和文本（[data/edgeops/](file:///d:/Desktop/NanoMouse-main/data/edgeops)）：

- `devices.json`：电量、温度、位置等遥测数值
- `error_codes.json`：故障码文本表
- `maintenance.json`：维护记录文本
- `manuals.jsonl`：手册/SOP 文本

对应回答的 6 类问题（“AMR-07 状态”“E214 怎么排查”“查维护记录”）都不需要看图。而且架构上模型只负责语言理解、证据回答和受限规划，**事实一律来自工具**，模型本身不感知物理世界——这是文本管线就能闭环的原因。

## 为什么刻意不做（这是重点）

1. **4 GB 显存目标**。一个视觉编码器（哪怕小型 ViT）加上 1.5B LLM，NF4 量化后峰值就 2.13 GiB 了，再挂视觉塔基本爆预算。加多模态会直接推翻整个资源约束前提。
2. **研究问题聚焦**。这个项目回答的是“1.5B 小模型在 4 GB 下能否可靠完成路由/工具规划/安全拒答”。加视觉会引入感知误差这个新混淆变量，实验结论就说不清了。
3. **数据全是模拟文本**。没有真实相机流、没有标注图像数据集，硬加多模态就是无证据宣称。

## 诚实的部分

真实工厂 AMR 运维确实有视觉需求：部件磨损/线缆破损目检、屏幕故障码拍照识别、资产标签 OCR。**项目没有覆盖这些，也不宣称覆盖**——这和“没在真实工厂部署”一样属于对外表述边界。

## 可辩护的设计留口

当前架构其实给多模态留了不破坏现有结构的接入方式：**感知放在边缘，模型保持纯文本**。比如加一个“拍照识码”工具，由独立视觉服务把照片里的故障码 OCR 出来，返回给现有 `lookup_error_code` 管线——工具契约、状态机、评测口径都不用动，模型不用变成多模态。这比“给 LLM 挂视觉塔”更符合低资源约束。

一句话总结版：“多模态是真实运维的合理需求，但 4 GB 研究前提和纯文本数据边界决定了它不在本项目范围内；架构上预留了‘视觉作为独立工具服务’的接入路径，而不是让模型本身多模态化。”

需要的话我可以把这段加进 `edgeops_project_story.md` 的「常见追问」里。
