# 2027-01-01 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`scope_window.since=2026-12-27T22:00:22Z`，`scope_window.until=2027-01-01T23:00:22Z`，`cursor=2026-12-27T23:00:22Z`。上次消费水位停在 2026-12-27T23:00:22Z，本轮处理此后累计的 5 天增量（12,425 条，issue 4,094 / PR 8,331；state：open 6,374 / closed 4,812 / merged 1,239），属于断点续办。窗口内 2026-12-28 至 2026-12-31 无历史扫描日报。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20270101T230022918901-27dnv439`，`generated_at=2027-01-01T23:00:22Z`，`registry_hash=bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，`registry_sources=26`、`selected_sources=26`，`candidate_count=90,759`，`inference_delta.jsonl` 12,425 条（由 2026-12-28 00:30 至 2027-01-01 23:00 共 10 个缓存批次累积）。`progress.dir=/root/.hermes/profiles/third/cache/fault_scan_sources/progress/inference/c29836b5253aa05997e1dd00`，`pending=0, reviewed=12425, drafts=15`。
- **批次 `partial=true, complete=false`**：26 个来源中 25 个 `complete=true`；唯一失败为 `opencann/operator-artifacts` 的 issues 端点 page 1 返回 HTTP 403（`access_restricted=true`、`validated_pages=0`、`fetched=0`），未覆盖窗口 `2026-12-16T00:00:00Z`–`2027-01-01T23:00:22Z`。除此之外无其他失败、限流、认证失效或分页不全。受限仓材料未公开、未据此推断无问题。
- 本侧 `tools/scan/npu/sources.json`、Hermes 运行目录 `scripts/fault_scan_sources/sources.json` 与训练库 `tools/scan/npu_sources.json` 三者 sha256 均为 `bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，与批次 `registry_hash` 一致。
- Git 前置（互斥锁内）：`/workspace/inference_error_review`，分支 `main`、跟踪 `origin/main`、工作树干净；`git fetch origin main` 后 `HEAD = origin/main = 7dd861dd33ff4b9e4513897b7ea9f60369126ff8`（无需快进）。未使用 force/reset/clean/stash。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。

## 2. NPU 来源覆盖（26 个注册来源，逐仓账本）

| 来源 | fetched | 状态 |
|---|---:|---|
| gitcode Ascend/pytorch | 23 | complete |
| gitcode Ascend/op-plugin | 0 | complete |
| gitcode Ascend/torchair | 107 | complete |
| gitcode cann/ops-transformer | 70 | complete |
| gitcode cann/ops-nn | 85 | complete |
| gitcode cann/ops-math | 69 | complete |
| gitcode cann/ops-test-kit | 9 | complete |
| gitcode cann/ops-cv | 11 | complete |
| gitcode opencann/operator-artifacts | 0 | **incomplete: issues p1 HTTP 403（access_restricted）** |
| gitcode cann/ge | 10 | complete |
| gitcode cann/runtime | 16 | complete |
| gitcode cann/hccl | 27 | complete |
| gitcode cann/hcomm | 47 | complete |
| gitcode mindspore/mindspore | 23 | complete |
| gitcode mindspore/mindformers | 0 | complete |
| gitcode Ascend/msprobe | 3 | complete |
| gitcode Ascend/mssanitizer | 0 | complete |
| gitcode Ascend/MindSpeed | 1 | complete |
| gitcode Ascend/MindSpeed-LLM | 0 | complete |
| gitcode Ascend/MindSpeed-RL | 0 | complete |
| gitcode Ascend/MindIE-LLM | 0 | complete |
| gitcode Ascend/msmodelslim | 2 | complete |
| github vllm-project/vllm-ascend | 1344 | complete |
| github sgl-project/sgl-kernel-npu | 1 | complete |
| github flashserve/flash-linear-attention-npu | 3 | complete |
| github triton-lang/triton-ascend | 16 | complete |

注册表 26 仓（22 GitCode/AtomGit、4 GitHub），推理任务覆盖其中 23 个有效增量来源；3 个训练专属仓（MindSpeed/MindSpeed-LLM/MindSpeed-RL）不产生 inference delta。本批逐仓 `fetched` 合计 1867 条（各仓窗口以 `coverage[].since` 标注，多为 2026-12-31T23:30:22Z 起；累积 5 天增量以上述 12,425 条 delta 为准）。`opencann/operator-artifacts` 的 403 是本批唯一缺口。

## 3. 候选评估范围与 GitHub/arXiv 查询

- 评估范围：12,425 条 delta 全量按 key、content_digest、URL 与标题/关键词分流并逐条 `record`：new 15（新建草稿 15 条）、update 0、duplicate 196、reject 11,019、blindspot 399、watch 796（初筛 watch 810，其中 15 条深读后转 new、4 条并入新条目证据、若干沿用既有判定）。对拟新建/更新的 15 组候选读取了正文、完整评论、GitHub timeline/关联 PR 或 GitCode detail 评论，并核对修复 PR 状态；796 条高信号未深读候选（完整规范 URL）存于 `D/watch_candidates_2027-01-01.md`，11,019 条拒收候选完整 URL 存于 `D/rejected_candidates_2027-01-01.md`，其余按标题/关键词、批次索引与既有摘要判定，属未覆盖深读范围。进度 `pending=0, reviewed=12425, drafts=15`。
- GitHub 七仓 7 日窗口：`cutoff=2026-12-25`（UTC，2027-01-01 23:32 UTC 查询），7 仓 × 3 组（all、关键词 A：silent/wrong/incorrect/corruption/mismatch/NaN、关键词 B：KV/quantization/kernel/SDC/"bit flip"/precision），`per_page=100`、`--max-pages 2`。**21 次 Search API 请求全部 HTTP 200、已认证**（flashinfer all 首次响应 IncompleteRead，重试后成功）。去重共 2,353 条，其中 issue 451 条；按关键词筛出高信号 issue 136 条（完整 URL 存 `D/github7_high_signal_2027-01-01.md`），本轮仅完成标题筛查、**未深读正文/评论**，属未覆盖范围。分页账本：

| 仓库 | 组 | HTTP | total | fetched | pages | has_more |
|---|---|---:|---:|---:|---:|---|
| NVIDIA/TensorRT-LLM | all | 200 | 416 | 200 | 2 | 是 |
| NVIDIA/TensorRT-LLM | kwA | 200 | 243 | 200 | 2 | 是 |
| NVIDIA/TensorRT-LLM | kwB | 200 | 286 | 200 | 2 | 是 |
| flashinfer-ai/flashinfer | all | 200 | 456 | 200 | 2 | 是 |
| flashinfer-ai/flashinfer | kwA | 200 | 244 | 200 | 2 | 是 |
| flashinfer-ai/flashinfer | kwB | 200 | 369 | 200 | 2 | 是 |
| huggingface/transformers | all | 200 | 144 | 144 | 2 | 否 |
| huggingface/transformers | kwA | 200 | 38 | 38 | 1 | 否 |
| huggingface/transformers | kwB | 200 | 27 | 27 | 1 | 否 |
| sgl-project/sglang | all | 200 | 2641 | 200 | 2 | 是 |
| sgl-project/sglang | kwA | 200 | 713 | 200 | 2 | 是 |
| sgl-project/sglang | kwB | 200 | 1653 | 200 | 2 | 是 |
| tenstorrent/tt-metal | all | 200 | 619 | 200 | 2 | 是 |
| tenstorrent/tt-metal | kwA | 200 | 224 | 200 | 2 | 是 |
| tenstorrent/tt-metal | kwB | 200 | 331 | 200 | 2 | 是 |
| triton-lang/triton | all | 200 | 28 | 28 | 1 | 否 |
| triton-lang/triton | kwA | 200 | 7 | 7 | 1 | 否 |
| triton-lang/triton | kwB | 200 | 18 | 18 | 1 | 否 |
| vllm-project/vllm | all | 200 | 1951 | 200 | 2 | 是 |
| vllm-project/vllm | kwA | 200 | 589 | 200 | 2 | 是 |
| vllm-project/vllm | kwB | 200 | 1252 | 200 | 2 | 是 |

- arXiv：3 组查询（silent data corruption + LLM inference；silent wrong output + inference；KV cache + bit flip）于 2027-01-01 23:36 UTC 执行，`curl -fsSL` 均返回有效 Atom：分别 1、0、3 条（发表时间 2026-10-13；无；2026-11-17、2026-04-19、2025-11-27），未发现需要新建条目的新机制；无请求失败。

## 4. 本日新写入条目（15 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3215` | [vllm-ascend #29615](https://github.com/vllm-project/vllm-ascend/issues/29615) / [PR #29625](https://github.com/vllm-project/vllm-ascend/pull/29625) | A3 融合 categorical 采样在小词表 2/4 填充粗块时丢细块质量，选错 token | — |
| `INF-3216` | [vllm-ascend #29553](https://github.com/vllm-project/vllm-ascend/issues/29553) / [PR #29549](https://github.com/vllm-project/vllm-ascend/pull/29549) | Ascend MLA 包装器签名变化丢掉 llama_4_scaling，长上下文缩放缺失 | — |
| `INF-3217` | [vllm-ascend #29552](https://github.com/vllm-project/vllm-ascend/issues/29552) / [PR #29548](https://github.com/vllm-project/vllm-ascend/pull/29548) | DeepseekV2 MLA 补丁忽略 attention_factor=1.0，mscale² 过缩放 | var→INF-3216 |
| `INF-3218` | [vllm-ascend #29221](https://github.com/vllm-project/vllm-ascend/issues/29221) / [PR #29222](https://github.com/vllm-project/vllm-ascend/pull/29222) | Mooncake 层间 PUSH 多 prompt 共用顶层元数据，KV 串到首个 D 请求 | — |
| `INF-3219` | [vllm-ascend #29197](https://github.com/vllm-project/vllm-ascend/issues/29197) / [PR #29131](https://github.com/vllm-project/vllm-ascend/pull/29131) | ModelScope 下图像归一化参数为空，uint8 像素直进视觉编码器 | — |
| `INF-3220` | [vllm-ascend #29411](https://github.com/vllm-project/vllm-ascend/issues/29411) / [PR #29412](https://github.com/vllm-project/vllm-ascend/pull/29412) | W4A4 MXFP4 奇数 scale 组重绑 F.pad，二次 sparse_disk 重载读旧 scale | — |
| `INF-3221` | [ops-nn #13983](https://gitcode.com/cann/ops-nn/issues/13983) / [#13949](https://gitcode.com/cann/ops-nn/issues/13949) / [#14159](https://gitcode.com/cann/ops-nn/issues/14159) / [#14102](https://gitcode.com/cann/ops-nn/issues/14102) | arch35 共享 rstd 牛顿迭代在方差次正规/超大边界全 NaN 或全零 | — |
| `INF-3222` | [ops-nn #14180](https://gitcode.com/cann/ops-nn/issues/14180) / [#14181](https://gitcode.com/cann/ops-nn/issues/14181) | 量化矩阵乘 32 位偏移回绕，末行覆写首行 / 高位行错值 | — |
| `INF-3223` | [ops-nn #14226](https://gitcode.com/cann/ops-nn/issues/14226) | GemmV2 kernel 忽略 alpha/beta/c 只算 A@B | — |
| `INF-3224` | [ops-transformer #10628](https://gitcode.com/cann/ops-transformer/issues/10628) | KeyPool SoftmaxDndBase16 奇数 cmpRatio 尾块误减局部 max00 | — |
| `INF-3225` | [ops-transformer #10601](https://gitcode.com/cann/ops-transformer/issues/10601) | MhcPreSinkhorn 次正规 normEps 被 FTZ 冲零致 invRms +Inf / 全 NaN | — |
| `INF-3226` | [cann/ge #1209](https://gitcode.com/cann/ge/issues/1209) / [PR !7267](https://gitcode.com/cann/ge/pull/7267) | GE StridedSlice 常量折叠负 stride 算成恒等 | var→INF-1656 |
| `INF-3227` | [ops-nn #14164](https://gitcode.com/cann/ops-nn/issues/14164) | aclnnMedian 空输入归约早退不写 values/indices，读回未初始化值 | var→INF-3204 |
| `INF-3228` | [ops-transformer #10638](https://gitcode.com/cann/ops-transformer/issues/10638) | MoeGatingTopK arch35 深负输入 exp FTZ 致权重全零/路由错选 | var→INF-1567 |
| `INF-3229` | [mindspore #30102](https://gitcode.com/mindspore/mindspore/issues/30102) | ms.jit bytecode 捕获静默跳过连续 CPU Tensor.copy_ | — |

关键修复状态（分开记录提出/合入/发布/实机回归）：vllm-ascend 相关修复 PR #29625/#29549/#29548/#29222/#29131/#29412 与 ge !7267 均 open、未合入、未发布；`ops-nn` #13949/#13983/#14102 维护者确认现象但评估触发域极端、现阶段暂不修复（#14159 待回复）；#14180/#14181/#14164 已 assign 未见 PR；#14226 已 assign 未见 PR；#10628/#10601/#10638 维护者确认机制（assign / 待策略），未见 PR；mindspore #30102 未见 PR。均未见发布或实机回归证据。

## 5. 既有条目补证据、返工单与拒收/盲区

- RAG 返工单：开始时 5 条 open，均已核对原文并完成（5/5 `done-todo`）：
  - `todo-107b6a507e`：INF-3183 ↔ INF-1439 同为 GELU approximate 属性被静默忽略（torchair GE converter 忽略 tanh vs torch_npu ATen 分发忽略 none），补 `var→INF-1439` 并把 coverage 标 `var`。
  - `todo-69c5302e91`：INF-3183 的 `effect.detail` 补用户侧表象词（图模式/近似激活没生效/eager 普通模式结果对不上）。
  - `todo-32f19851e8`：INF-3203 已有 var 出边（→INF-1098），改为在 INF-2367 上补 `var→INF-3203` 并标 coverage `var`（同为 hybrid GDN+MTP 暂停恢复丢 accepted 计数读错状态槽）。
  - `todo-29f7f555bb`：INF-3205 已有 var 出边（→INF-3143），改为在 INF-3149 上补 `var→INF-3205` 并标 coverage `var`（同为 KDA 门控指数拆绝对因子后溢出/截断）。
  - `todo-b70ca5e09e`：INF-3205 补 `cross→TRN-1138`（核对训练库同机制条目）。
- 同机制并入新条目（不另占新号）：[ops-nn #13949](https://gitcode.com/cann/ops-nn/issues/13949)、[#14159](https://gitcode.com/cann/ops-nn/issues/14159)、[#14102](https://gitcode.com/cann/ops-nn/issues/14102) 并入 `INF-3221`；[#14181](https://gitcode.com/cann/ops-nn/issues/14181) 并入 `INF-3222`。
- 拒收/留观与工具盲区：已追加 `catalog/rejected.md` 的 R.27 节与 `catalog/blindspots.md` 的 2027-01-01 节（含完整规范 URL）。要点：训练域归口代表项（ops-nn #14175/#14177/#14099/#14136/#14173、ops-transformer #10634/#10644、flash-linear #1792/#1798/#1817/#1818 等）；范围外传统 CV（ops-cv #3068/#3043/#3044/#3057/#3063）；留观 796 条（代表：vllm-ascend #29708 根因未定、#29126、#29096、#29480、#29360，ops-nn #13941，ops-transformer #10492/#10630 等）；测试/监测盲区新增 ops-test-kit #739/#741、msprobe #778/#779/#780、mssanitizer #322/#317/#320。
- 旧来源回访：待评 12,425 条中 192 条 URL 在编目中（沿用既有判定）、235 条在 rejected.md、43 条在 blindspots.md、部分在近 14 天日报（沿用原判定）；本轮未发现需要改写已有摘要的勘误。RAG 返工修改的 4 条条目（INF-3183/INF-2367/INF-3149/INF-3205）随本轮提交。

## 6. 未覆盖范围 / 缺口

- `opencann/operator-artifacts` 自 2026-12-16 起 HTTP 403 未采集（issues page 1），未公开材料不得写入；不推断其无问题。
- GitHub 七仓中 vllm、sglang、TensorRT-LLM、tt-metal、flashinfer 的多数查询 `has_more=true`，本轮仅评估前 2 页（每查询最多 200 条），其余未覆盖；2,353 条去重候选中 136 条高信号 issue 仅标题筛查、未深读正文。
- NPU 12,425 条中 15 组候选深读正文/评论/修复证据后新建 15 条；796 条高信号留观未深读正文；11,019 条按标题/关键词/索引筛除，未逐条深读。受限仓和未取全页范围不作“无新发现”结论。

## 7. 机器核验

- `tools/catalog_tool.py build` 生成 views 成功；`tools/catalog_tool.py validate` 返回 `ok=True, entries=3229, patterns=282, n_errors=0, n_warnings=129, pending_audit=51`；`tools/catalog_tool.py stats`：entries=3229, active=3103, pending_audit=51, merged=15, retired=60。
- 写入后 Git：提交 `daily scan 2027-01-01: inference`，推送 `origin HEAD:main` 并以 `git ls-remote origin refs/heads/main` 核对（结果见最终摘要）。
