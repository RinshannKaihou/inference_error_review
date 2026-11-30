# 推理故障每日扫描 — 2026-11-30（UTC）

## 1. 窗口与批次

- 扫描窗口：`2026-11-28T22:00:12Z` → `2026-11-30T23:00:12Z`（cursor `2026-11-28T23:00:12Z`，共享批次 `batch-20261130T230012799717-j6patqzw`）。窗口跨两日：11-29 无日报、消费水位停在 11-28T23:00:12Z，本轮一并覆盖。
- 批次完整性：`complete: true`，22/22 源 `complete: true`，`failures: []`，`candidate_count 52,571`，`delta_count 6,195`（2,097 issue + 4,098 PR）。
- Git 前置检查：`main`、`git status --porcelain -uall` 为空、`git fetch origin main` 成功、`HEAD = origin/main = c53f410e51939d8739679a51048636b3eac2e315`。

## 2. NPU 新增来源（19 个 inference 路由源）

逐仓 delta（issue + PR）：

| 仓库 | 合计 | 仓库 | 合计 |
|---|---:|---|---:|
| cann/ops-nn | 2,165 | cann/ops-transformer | 1,012 |
| vllm-project/vllm-ascend | 744 | cann/ops-math | 529 |
| Ascend/pytorch | 470 | cann/hcomm | 266 |
| Ascend/msmodelslim | 171 | cann/runtime / cann/hccl | 149 / 149 |
| cann/ge | 136 | Ascend/torchair | 102 |
| triton-lang/triton-ascend | 86 | Ascend/op-plugin | 59 |
| sgl-project/sgl-kernel-npu | 42 | Ascend/msprobe | 42 |
| Ascend/mssanitizer | 36 | mindspore/mindspore | 23 |
| mindspore/mindformers | 13 | Ascend/MindIE-LLM | 1 |

- 分页账本：22 源 `incomplete: null`，issues/pulls 的 `validated_pages = total_page`（如 ops-nn issues 8/8、pulls 12/12；ops-transformer 5/5、6/6；vllm-ascend issues 7/7）。无 API 失败、无分页缺口。
- 评估路径：6,195 条 delta → 关键词筛出 1,711 条（issue+PR）→ 2,097 条 issue 中强信号 456 条逐条读标题 → 深读正文约 25 条 → 采纳 9 条。4,098 条 PR 只做标题级分类（大量 CleanCode、CI、性能优化、错误码整改）。

## 3. GitHub 常规 7 仓

- 认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`，`/rate_limit` 返回 `authenticated: true`（core 5,000、search 30/30）。
- `cutoff=2026-11-23`（`date -u -d '7 days ago'`）。21/21 组查询 HTTP 200、`per_page=100`、`--max-pages 2`，全部 `pages_fetched=1`、`complete=true`、`has_more=false`。

| 仓库 | correctness | silent/corrupt/wrong | NaN/precision/accuracy | 合计（含重复） |
|---|---:|---:|---:|---:|
| vllm-project/vllm | 19 | 77 | 37 | 133 |
| sgl-project/sglang | 10 | 37 | 27 | 74 |
| huggingface/transformers | 3 | 14 | 10 | 27 |
| NVIDIA/TensorRT-LLM | 1 | 6 | 4 | 11 |
| triton-lang/triton | 1 | 13 | 4 | 18 |
| tenstorrent/tt-metal | 2 | 37 | 24 | 63 |
| flashinfer-ai/flashinfer | 4 | 20 | 11 | 35 |

去重后 **292 个 issue**。按标题/正文摘要筛出高信号候选，读正文 10 条，采纳 6 条；其余 286 条只做标题级分类，未逐条读正文。

## 4. arXiv

| 查询 | HTTP | 有效 entry | 结论 |
|---|---:|---:|---|
| `"silent data corruption" AND "large language model"` | 200 | 6 | 均为既往论文（2610.18557 SDC 检测界、2610.33475 架构综述等），无新增自然故障 |
| `"bit flip" AND inference` | 200 | 10 | 2611.34684 BridgeHammer（CPU-iGPU Rowhammer 后门，攻击类）、2611.34630（bit-slice 加速器），非自然缺陷 |
| `"KV cache" AND corruption` | 200 | 10 | 2611.25945 BlockJack（跨租户页表重定向攻击，11-28 已记录）、2611.06138 KVGuard（KV 安全检测器，方法类），未占 `INF-*` |

## 5. 写入条目（15 条，pending_audit）

| 编号 | 来源 | 判定 | 机制要点 |
|---|---|---|---|
| INF-2647 | [ops-nn#10930](https://gitcode.com/cann/ops-nn/issues/10930) | 新 | UniqueDim NaN 行被当成有限行去重，valueOut 重复、inverseOut 整元素未写 |
| INF-2648 | [pytorch#6392](https://gitcode.com/Ascend/pytorch/issues/6392) | 新（cross TRN-0394） | opapi 标量转 int8 无 checked_convert，clamp(min=-200) 按 56 截断 |
| INF-2649 | [ops-nn#10759](https://gitcode.com/cann/ops-nn/issues/10759) | 新 | 发布件缺 ND_NZ 二进制，NZ 权重回落 ND_ND，n≠32 静默错读 |
| INF-2650 | [ops-transformer#8674](https://gitcode.com/cann/ops-transformer/issues/8674) / [#8687](https://gitcode.com/cann/ops-transformer/issues/8687) | 新 | SwigluQuant A8W4 假定 K 为 64 倍数，K 尾块丢弃/截断，1811/2048 元素错 |
| INF-2651 | [ops-nn#10783](https://gitcode.com/cann/ops-nn/issues/10783) | 新 | Gemm 用 \|beta\|≤FLT_EPSILON 判零，beta=1e-8 时 beta*C 整项消失 |
| INF-2652 | [ops-nn#9885](https://gitcode.com/cann/ops-nn/issues/9885) | 新（cross TRN-0421） | AddLayerNorm 短 bias 未校验，kernel 按 numCol 越界读污染整行 |
| INF-2653 | [ops-nn#10770](https://gitcode.com/cann/ops-nn/issues/10770) | 新（cross TRN-0830） | Addbmm batch 广播时 β·selfRef 被复制 B 份累加（[12,16] vs [9,10]） |
| INF-2654 | [msmodelslim#720](https://gitcode.com/Ascend/msmodelslim/issues/720) | 新 | GLM MTP 校准漏加 residual、按值移位 token、QuaRot 坐标混用 |
| INF-2655 | [ops-nn#10019](https://gitcode.com/cann/ops-nn/issues/10019) | 新 | EmbeddingRenorm 把 normType=-inf 当 +inf，按 max 而非 min 缩放 |
| INF-2656 | [vllm#70675](https://github.com/vllm-project/vllm/issues/70675) | 新 | NIXL 兼容哈希漏主模型 revision，P/D 跨 checkpoint 复用 KV |
| INF-2657 | [vllm#70418](https://github.com/vllm-project/vllm/issues/70418) | 新 | Mistral Large 4 `_round_bf16` 把 NaN 位型搬进符号位，整行 6144 个 -0.0 |
| INF-2658 | [sglang#54016](https://github.com/sgl-project/sglang/issues/54016) | 新 | Triton GQA FP8 KV decode 把未缩放 Q 与 softmax P 直接降 fp8，logprob 差 3.38–4.13 nats |
| INF-2659 | [TensorRT-LLM#23031](https://github.com/NVIDIA/TensorRT-LLM/issues/23031) | 新 | TorchDist.recv 用 empty_like 临时张量接收，调用方 NumPy buf 不被写 |
| INF-2660 | [triton#12972](https://github.com/triton-lang/triton/issues/12972) | 新 | Gluon 翻译器 `allow_tf32 = allow_tf32 or True`，FP32 dot 强制 TF32 |
| INF-2661 | [vllm#70625](https://github.com/vllm-project/vllm/issues/70625) | 新 | StatelessProcessGroup.all_reduce 无 else，AVG 等 ReduceOp 原样返回 rank0 |

关系回显核对：INF-2648→TRN-0394（aclnnClampMax 标量越界环绕）、INF-2652→TRN-0421（可选输入 shape/值域缺校验越界族）、INF-2653→TRN-0830（Addbmm β·self 按 batch 重复累加），标题均一致。

## 6. 补充证据、来源更正与回访

### 6.1 来源更正（重要）

- **INF-2645 退役**：[ops-transformer#8994](https://gitcode.com/cann/ops-transformer/issues/8994) 已撤单（closed 2026-11-28）。报告者复测确认初版差异来自其 L1 参考实现——把 `assistInfoForCombine` 的零填充解析成 `(dst=0, token=0, topk=0)` 记录、覆盖 token0 真实记录；kernel 只读 `epSendCounts` 末元素条记录，设备输出正确（修正后 matched=1.0000）。原条目「K=1 首 token 丢回寄」不成立，已 `status=retired`，remarks 记录勘误。**K=1 路径无缺陷，后续轮次不要再怀疑该路径。**

### 6.2 同机制补证据

- INF-2160（Addcmul value=NaN）：追加 [ops-math#5329](https://gitcode.com/cann/ops-math/issues/5329)（aclnnAdd 非 RegBase 分支缺 isnan）与 [ops-math#5520](https://gitcode.com/cann/ops-math/issues/5520)（aclnnInplaceAdd，A3 9.3.0.P009）；同属 IsEqualToOne 把 NaN 判为 1，`#3460` 只修了 RegBase(950) 分支。
- INF-2152（Einsum 整型 Cast FP16）：追加 [ops-nn#10778](https://gitcode.com/cann/ops-nn/issues/10778)（int32 3001×3001→INT32_MAX，2049×1→2048）；`fix` 更新为 issue #7234 closed（2026-11-23），修复 MR/发布未核实。
- INF-2450（triton_experimental rsplit 尾块 mask）：追加 [pytorch#6570](https://gitcode.com/Ascend/pytorch/issues/6570)（65536 sum 得 -743.46/-462.88，应 -151.8914；补 mask 后暴露 R0_BLOCK 候选 16777216 超 1,048,576 上限）。
- INF-1459（KV offload 跨 TP 加载坏 KV）：追加 [vllm#70636](https://github.com/vllm-project/vllm/issues/70636)（FSOffloadingSpec + canonical_layout + TP≥2，各 rank 写同一文件、`is_parallelism_agnostic`/FileMapper 使读回半份 KV）。
- INF-2521（自动生成 aclnn 出参 stride 静默半写）：追加 [ops-transformer#8706](https://gitcode.com/cann/ops-transformer/issues/8706)（MoeTokenPermuteV2 非连续出参按连续回写，4032/4096 元素错）。
- INF-2592（SparseFlashAttentionV2 950PR 忽略 value）：回访记录 issue 已于 2026-11-30T02:23Z closed，但关闭说明、修复 MR 与发布版本未核实，**不据此判定已修复**，原证据仍成立。

### 6.3 旧来源回访（3 个）

- [ops-nn#7234](https://gitcode.com/cann/ops-nn/issues/7234)：closed（2026-11-23），标题与正文仍支持 INF-2152 的机制；修复发布未核实。
- [ops-transformer#7825](https://gitcode.com/cann/ops-transformer/issues/7825)：closed（2026-11-30 10:23 +08），无关闭说明；不能推断已修复/已发布，INF-2592 维持 documented。
- [ops-nn#8663](https://gitcode.com/cann/ops-nn/issues/8663)：closed（2026-11-21），正文 11-12 更新把范围拆成 RmsNorm/GemmaRmsNorm/RmsNormGrad/AddLayerNormGrad 四接口，与 INF-2521 记录一致。

### 6.4 返工单

`rag_auto_sync.py list-todos --scope inference` 原有 9 条，全部核对原 issue 后处理并核销：

- 因果逆序重排 4 条：INF-1445（→隐状态/数值结果/输出内容）、INF-2631（→输出分布/输出内容）、INF-1398（→数值结果/输出内容）、INF-2638（→KV状态/性能/资源）。
- 口语症状词补充 5 条：INF-2637（长提示词分块并发/概率值/logprob 偏差/无报错）、INF-2641（低精度 NvFP4/块缩放/混合专家/维度非对齐）、INF-2639（混合专家解码/开 CUDA graph/输出静默偏移）、INF-2644（半精度 top-p 概率采样/多次结果不一致/无报错）、INF-2635（RTX 40 系 SM89/开 fp8 量化 KV/少量数值偏差）。

## 7. 拒绝 / 留观候选（完整 URL）

- [ops-nn#10927](https://gitcode.com/cann/ops-nn/issues/10927)：Hardswish fp32 x>5.67e37 时 x≥3 段输出 inf。输入域极端、无任务影响证据，**留观**。
- [ops-transformer#8838](https://gitcode.com/cann/ops-transformer/issues/8838)：标题称 causal attention 缓存复用输出异常，正文实为 Profiler 教程需求，**非缺陷，拒收**（标题/正文不一致，未按缺陷采信）。
- [ops-nn#10455](https://gitcode.com/cann/ops-nn/issues/10455)：EluGradV2 超 2^32 元素被当空张量。纯训练反向算子（`*Grad`）归训练库，本库不新建。
- [ops-math#4446](https://gitcode.com/cann/ops-math/issues/4446)：BallQuery 距离平方 fp32 溢出漏邻居。传统 3D 检测算子，脱离大模型任务，本库不收录。
- [ops-math#5295](https://gitcode.com/cann/ops-math/issues/5295)：LogicalOr 对纯虚复数返回 False。复数逻辑算子、非 LLM 任务路径，**留观**。
- [hccl#1084](https://gitcode.com/cann/hccl/issues/1084)：reduce_scatter_birs_executor 的 `dynamic_cast` 失败无 else、静默返回 HCCL_SUCCESS。属提问单、无运行复现，**留观待维护者确认**。
- [vllm-ascend#22213](https://github.com/vllm-project/vllm-ascend/issues/22213)：PD 分离 GLM-MoE-DSA 引擎启动后首个 prefill 产坏 KV。隔离实验强（绕过 proxy 即消失），但未定位根因、0.30.0 单测未复现，**留观**。
- [vllm-ascend#23965](https://github.com/vllm-project/vllm-ascend/issues/23965) / [#23970](https://github.com/vllm-project/vllm-ascend/issues/23970)：batch-invariant `reduce_sum` Meta 返回输入形状，Dynamo 编译期广播失败；fail-loud，已由 PR #23981 修，不占静默故障编号。
- [sglang#53918](https://github.com/sgl-project/sglang/issues/53918)：多模态 batch 偶发返回另一张图的描述（8×16 批中 1 次）。跨请求污染性质严重，但无根因、不可稳定复现，**留观**。

## 8. 未覆盖范围与口径

- 4,098 条 NPU PR 仅做标题级分类，未逐条读正文；456 条强信号 issue 未全部读正文（约 25 条深读）。不能据此宣称「NPU 已全量评估」。
- GitHub 292 个去重 issue 中仅 10 条读正文、6 条入库；其余 286 条按标题/摘要分类，未逐条核验。多条 strided view/out-of-slice 缺陷（vllm#70375–70383、#69663、sglang#53582–53584 等）看似同一批测试campaign，未逐条与 INF-2521 等既有出参 stride 条目比对，留待下轮。
- 高价值待评估（fix PR 已给出根因与复现，本轮未入库）：[pytorch!50127](https://gitcode.com/Ascend/pytorch/merge_requests/50127)（TE `libdevice.ldexp` 在 950DT 16,384/16,384 元素错、max_abs 483.7，两段 exp2 修复）、[pytorch!50215](https://gitcode.com/Ascend/pytorch/merge_requests/50215)（argmax/argmin 跨 R0 块返回块内偏移，1M 元素返回 904 应为 5000）。两者均为 open PR，下轮按 issue #6328/#6298 正文复核。
- arXiv 只执行 3 个查询、每个取 8–10 条，未做全库检索；BlockJack/KVGuard 未入库（攻击类/方法类）。
- 11-29 无扫描日报，11-30 窗口跨两日；本轮已按共享批次 `since/until` 覆盖，但未补写 11-29 单独日报。

## 9. 校验与统计

- `tools/catalog_tool.py build`：ok，生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `tools/catalog_tool.py validate`：`ok: true`，entries 2,661，patterns 215，errors 0，warnings 59（既有），pending_audit 15。
- 编目总数：2,661（active 2,571、merged 15、retired 60、pending_audit 15）。
