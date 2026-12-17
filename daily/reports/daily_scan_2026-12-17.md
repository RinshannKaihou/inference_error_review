# 2026-12-17 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-16T22:00:22Z` – `2026-12-17T23:00:22Z`（cursor `2026-12-16T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261217T230022975556-rrqsqucm`，`generated_at=2026-12-17T23:00:22Z`，`registry_hash=2f6422d0…`。22 个来源中 **21 个 `complete=true`**；**Ascend/torchair pulls 第 2 页不完整**（`pagination totals changed during traversal`，validated_pages=1，total_count=108，total_page=2），该仓 PR 列表只完成第 1 页，缺页如实记为缺口。候选总数 75,681，`inference_delta.jsonl` 4,351 条（1,097 issue + 3,254 PR/MR），其中窗口内新建 1,402 条（513 issue + 889 PR），新建且关键词命中 976 条（其中 324 条 issue、652 条 PR）。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = f3d8c540481d525910647a3b14385ce60caf9781`。通过，未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；全部编目写入经 `tools/catalog_tool.py`。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 返回 0 个 open todo。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta issue | delta PR/MR | 窗口内新建 issue | 新建 PR | 关键词新建 | 状态/窗口 |
|---|---:|---:|---:|---:|---:|---|
| gitcode Ascend/pytorch | 113 | 291 | 70 | 115 | 118 | complete，since 12-16T22:00 |
| gitcode Ascend/op-plugin | 13 | 54 | 10 | 15 | 16 | complete |
| gitcode Ascend/torchair | 7 | 111 | 5 | 5 | 2 | **pulls 第 2 页 incomplete**（validated page 1/2，total 108），since 12-16T22:00 |
| gitcode cann/ops-transformer | 131 | 356 | 77 | 114 | 123 | complete |
| gitcode cann/ops-nn | 289 | 454 | 161 | 182 | 235 | complete |
| gitcode cann/ops-math | 98 | 424 | 52 | 73 | 95 | complete |
| gitcode cann/ge | 43 | 89 | 16 | 41 | 42 | complete |
| gitcode cann/runtime | 12 | 80 | 4 | 37 | 36 | complete |
| gitcode cann/hccl | 55 | 79 | 6 | 25 | 7 | complete |
| gitcode cann/hcomm | 120 | 127 | 16 | 41 | 48 | complete |
| gitcode mindspore/mindspore | 12 | 65 | 9 | 16 | 6 | complete |
| gitcode mindspore/mindformers | 35 | 6 | 0 | 1 | 0 | complete |
| gitcode Ascend/msprobe | 6 | 13 | 4 | 9 | 3 | complete |
| gitcode Ascend/mssanitizer | 5 | 8 | 2 | 1 | 2 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | 0 | 0 | complete（训练域，不参与推理判定） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 1 | 0 | 0 | 0 | complete（窗口无新建） |
| gitcode Ascend/msmodelslim | 8 | 25 | 5 | 8 | 9 | complete |
| github vllm-project/vllm-ascend | 122 | 1,021 | 75 | 197 | 227 | complete |
| github sgl-project/sgl-kernel-npu | 1 | 20 | 1 | 4 | 4 | complete |
| github triton-lang/triton-ascend | 27 | 30 | 0 | 5 | 3 | complete |

1,402 条窗口内新建候选按标题/关键词与高信号正文抽查，未逐条读完 1,402 条正文；Torchair 缺 pulls 第 2 页候选。候选评估范围见第 7 节。

## 3. 本日新写入条目（38 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2904` | [transformers #52219](https://github.com/huggingface/transformers/issues/52219) | T5Tokenizer v5 忽略 vocab_file，词表退回默认 104 项，输入全变 ▁/<unk> |
| `INF-2905` | [TensorRT-LLM #24196](https://github.com/NVIDIA/TensorRT-LLM/issues/24196) | 取消未启动前缀后重调有状态 build_connector_meta，peer 请求 KV 状态被重复推进/覆盖 |
| `INF-2906` | [TensorRT-LLM #24200](https://github.com/NVIDIA/TensorRT-LLM/issues/24200)（[PR #24227](https://github.com/NVIDIA/TensorRT-LLM/pull/24227)） | V1 KVCacheManager 抢占/重算未 reset_request_state，重放用旧 block 增量或跳过加载 |
| `INF-2907` | [flashinfer #11003](https://github.com/flashinfer-ai/flashinfer/issues/11003) | SM90 CuTe-DSL per_token_group_quant 丢 NaN、翻 +inf 符号、零组 eps=0 输出 -448 |
| `INF-2908` | [flashinfer #11015](https://github.com/flashinfer-ai/flashinfer/issues/11015) | 注意力归约三处倒数未按下界守卫，次正规分母溢出 +inf 乘 0 得 NaN |
| `INF-2909` | [transformers #52187](https://github.com/huggingface/transformers/issues/52187) | BertTokenizer v5 剥除 vocab.txt 行首尾空白，词片合并、id 错位 |
| `INF-2910` | [transformers #52195](https://github.com/huggingface/transformers/issues/52195) | CohereAsrV2 离线加载回退根词表，对齐词时间戳大面积错位 |
| `INF-2911` | [sglang #59079](https://github.com/sgl-project/sglang/issues/59079)（[PR #59080](https://github.com/sgl-project/sglang/pull/59080)） | GigaChat3 流式解析丢整条工具调用、空 arguments、标记/JSON 泄进 content |
| `INF-2912` | [sglang #59090](https://github.com/sgl-project/sglang/issues/59090) | Qwen3Coder 流式解析重复大括号/参数跨调用拼接，零参/非严格工具卡死或强制 strict |
| `INF-2913` | [vllm #75092](https://github.com/vllm-project/vllm/issues/75092) | MooncakeConnector 元数据无模型身份，P/D 不同 checkpoint/dtype 静默复用 KV |
| `INF-2914` | [vllm #75110](https://github.com/vllm-project/vllm/issues/75110)（[PR #75113](https://github.com/vllm-project/vllm/pull/75113)） | FLASHINFER_TS 非 FP8 KV/非量化 query 仍把 q_scale 乘入 softmax_scale |
| `INF-2915` | [vllm #75260](https://github.com/vllm-project/vllm/issues/75260) | 重复相同图片且图像 span 需重算时读错 encoder cache 偏移，返回错误内容 |
| `INF-2916` | [vllm #75365](https://github.com/vllm-project/vllm/issues/75365)（[PR #75368](https://github.com/vllm-project/vllm/pull/75368)） | fp8_reciprocal_scale 次正规 scale 溢出，0 量化成 FP8 NaN 或 +448 |
| `INF-2917` | [tt-metal #70135](https://github.com/tenstorrent/tt-metal/issues/70135)、[#70138](https://github.com/tenstorrent/tt-metal/issues/70138) | permute/transpose 对 sub-aligned shard row 的 ROW_MAJOR 分片张量静默错值（fix #63976 merged） |
| `INF-2918` | [Ascend/pytorch #6949](https://gitcode.com/Ascend/pytorch/issues/6949)（[!51920](https://gitcode.com/Ascend/pytorch/pull/51920)） | HCCL PREMUL_SUM 单元素 Tensor 系数只读 double_factor，all_reduce/reduce_scatter 静默全零 |
| `INF-2919` | [Ascend/pytorch #6955](https://gitcode.com/Ascend/pytorch/issues/6955)（[!51972](https://gitcode.com/Ascend/pytorch/pull/51972)） | Inductor triton_experimental int32 max(dim=1) 2048/2048 索引全错 |
| `INF-2920` | [Ascend/pytorch #6956](https://gitcode.com/Ascend/pytorch/issues/6956)（[!51921](https://gitcode.com/Ascend/pytorch/pull/51921)） | FXRT default 丢失 Inductor 视图相对偏移语义，SASRec 动态 batch 输出异常 |
| `INF-2921` | [cann/ops-nn #13045](https://gitcode.com/cann/ops-nn/issues/13045)、[#13046](https://gitcode.com/cann/ops-nn/issues/13046) | ForeachLog/Inplace 在 950 arch35 对 FP32/BF16 正次正规数输出 -inf；var→INF-2786 |
| `INF-2922` | [cann/ops-nn #13052](https://gitcode.com/cann/ops-nn/issues/13052) | QuantMatmulV5 A8W4-INT MSD 大 K 中间 half 缓存上溢，全 Inf/82% 非有限 |
| `INF-2923` | [cann/ops-nn #13059](https://gitcode.com/cann/ops-nn/issues/13059) | Threshold A2 INT32 >2^24 经 float32 比较，16777217 被改成 -3；var→INF-2310 |
| `INF-2924` | [cann/ops-nn #13089](https://gitcode.com/cann/ops-nn/issues/13089) | InplaceMaskedScatter 超 2^32 元素 uint32 偏移回绕，末行漏写、无关行被覆写 |
| `INF-2925` | [cann/ops-nn #13093](https://gitcode.com/cann/ops-nn/issues/13093) | QuantMatmulV4 3D batch K×M=2^32 时 offsetA_ 回绕为 0，Batch1 错读 Batch0 |
| `INF-2926` | [cann/ops-nn #13106](https://gitcode.com/cann/ops-nn/issues/13106) | tensor_scatter_update ParallelFor 重复索引并发写竞态 + 空更新早退保留旧值 |
| `INF-2927` | [cann/ops-nn #13141](https://gitcode.com/cann/ops-nn/issues/13141)（[!20738](https://gitcode.com/cann/ops-nn/merge_requests/20738)） | Ascend 950 BatchNorm/GroupNormV2/AddLayerNorm Welford 尾块多计 32 元素 |
| `INF-2928` | [cann/ops-transformer #10007](https://gitcode.com/cann/ops-transformer/issues/10007) | MoeFinalizeRoutingV2 BF16 CutH K=4 省略 x1/x2 静默丢专家 k=1（8.0 vs 10.0） |
| `INF-2929` | [cann/ops-transformer #10008](https://gitcode.com/cann/ops-transformer/issues/10008) | SparseFlashAttention 非升序 sparseIndices 静默丢弃有效 KV 块（-61%~-100%）；var→INF-2820 |
| `INF-2930` | [cann/ops-transformer #10014](https://gitcode.com/cann/ops-transformer/issues/10014) | GroupedMatmulSwigluQuantV2 A8W4-MSD K=2048 half 缓存钳位，scale/重建值偏低 54.32%；var→INF-1595 |
| `INF-2931` | [cann/ops-transformer #10071](https://gitcode.com/cann/ops-transformer/issues/10071) | DequantRopeQuantKvcache 3D contiguous 跨 batch 越界读 indiceQueue 邻接 tmpBuf0，KV 槽错写或 507035 |
| `INF-2932` | [cann/ops-transformer #10073](https://gitcode.com/cann/ops-transformer/issues/10073) | QkvRmsNormRopeCache coreNumK_=0 除零，aarch64 返回成功但 kCache 目标槽未写入 |
| `INF-2933` | [cann/ops-transformer #10074](https://gitcode.com/cann/ops-transformer/issues/10074) | MoeFusedTopk 910B 用 -FLT_MAX 作哨兵，错选组且 -inf 时返回 >=expertNum 越界索引 |
| `INF-2934` | [cann/ops-transformer #10075](https://gitcode.com/cann/ops-transformer/issues/10075) | MoeTokenPermuteWithRoutingMap 非连续 sortedIndicesOut 被原样传 GatherV2，permuteTokensOut 错位 |
| `INF-2935` | [cann/ops-nn #13099](https://gitcode.com/cann/ops-nn/issues/13099) | aclnnIndexFill 多维 index 只处理 index.shape[0] 个下标，其余静默丢弃 |
| `INF-2936` | [cann/hcomm #1729](https://gitcode.com/cann/hcomm/issues/1729) | HcclReduce 组调用 hcclOpInfo 漏写 recvCount/op/root，根节点输出未更新且全返回 0 |
| `INF-2937` | [cann/hcomm #1734](https://gitcode.com/cann/hcomm/issues/1734) | HcclGroupEnd 多流 P2P 仅保留 sendRecvMainStream，缺流间同步读到写前旧值 |
| `INF-2938` | [vllm-ascend #26675](https://github.com/vllm-project/vllm-ascend/issues/26675)（[PR #26676](https://github.com/vllm-project/vllm-ascend/pull/26676)） | AscendStore Memcache 同步 bulk get 无 read lease，驱逐重分配后静默读入外来 KV |
| `INF-2939` | [vllm-ascend #26816](https://github.com/vllm-project/vllm-ascend/issues/26816) | ECMemcacheConnector 按固定宽度重塑/丢弃 encoder cache，Qwen3-Omni 颜色回答错误（fix #20243） |
| `INF-2940` | [vllm-ascend #26819](https://github.com/vllm-project/vllm-ascend/issues/26819) | Qwen4Exp HC/Qwen3.5/GDN prefill 多内核 32 位偏移在 20 万+ token 回绕，输出静默损坏（fix #25749） |
| `INF-2941` | [sgl-kernel-npu #1225](https://github.com/sgl-project/sgl-kernel-npu/issues/1225) | update_oe_token_table UB 对齐不一致越界 + 双缓冲跨槽竞态，多 tile prefill 静默污染词表 |

关系回显核对：`INF-2921` → `INF-2786`（arch35 向量数学算子次正规输入被冲零）、`INF-2923` → `INF-2310`（aclnnIsClose 大整数被转 fp32 后判等失效）、`INF-2929` → `INF-2820`（KvQuantSparseFA 部分有效块逆序索引截断尾 token）、`INF-2930` → `INF-1595`（GroupedMatmulSwigluQuant A8W4 单 token 错值），标题均与预期一致。

## 4. 并入既有条目、证据补充、回访与勘误

- **并入/补证据：** [sglang #59142](https://github.com/sgl-project/sglang/issues/59142) → `INF-0810`（确定性推理 TP=4 GB200 在 8 通道下仍非 batch-invariant，prefix 50 次出现 4–34 种输出/logprob 不同；`SGLANG_DETERMINISTIC_NCCL_NCHANNELS=1` 时逐位一致，TP=2 无法显现）。
- **旧来源轮巡（2026-12-17 复核）：**
  - [tt-metal #51220](https://github.com/tenstorrent/tt-metal/issues/51220)、[#51540](https://github.com/tenstorrent/tt-metal/issues/51540)（`INF-0008`）：均 closed/completed（updated 2026-09-14 / 2026-07-30）；无新根因或发布证据，维持。
  - [TensorRT-LLM #16899](https://github.com/NVIDIA/TensorRT-LLM/issues/16899)（`INF-0684`）：仍 open（3 评论，latest 2026-07-31）。**勘误：** 根因确认为 PCIe-only GPU 上自定义 allreduce IPC 初始化失败（`cudaIpcOpenMemHandle` 返回 `cudaErrorInvalidDevice 101`），非 FP16/BF16 kernel 数值缺陷；报告者在 8×RTX 5090 + v1.3.0rc22 上验证 PR #17034 可在 IPC 不可用时回退 NCCL、engine 正常初始化并跑完 benchmark。已更新 `mitigation.fix` 与 note，是否退役交 02:00 审计。
  - [transformers #47405](https://github.com/huggingface/transformers/issues/47405)（`INF-1124`）：closed/completed（updated 2026-08-26，2 评论，仅 stale bot 与模型类支持讨论），无修复 PR/发布证据，维持。
- **近 7 日条目源更新：** 用本批全量增量对照 12-10~12-16 条目的 211 个来源 URL，26 个 URL 今日有更新；状态变化 4 条目已补回访 note：`INF-2760`（[cann/ge #1051](https://gitcode.com/cann/ge/issues/1051) closed 2026-12-17T10:00Z）、`INF-2844`（[cann/ops-nn #12894](https://gitcode.com/cann/ops-nn/issues/12894) closed 2026-12-17T02:52Z）、`INF-2851`（[vllm-ascend #26207](https://github.com/vllm-project/vllm-ascend/issues/26207)/[PR #26212](https://github.com/vllm-project/vllm-ascend/pull/26212) closed 2026-12-17T13:32Z，PR 未合并）、`INF-2854`（[sgl-kernel-npu PR #1208](https://github.com/sgl-project/sgl-kernel-npu/pull/1208) closed 2026-12-17T12:24Z，非 merged）。其余如 `INF-2872`、`INF-2874`、`INF-2876`、`INF-2879`、`INF-2880`、`INF-2882`、`INF-2883`、`INF-2886`、`INF-2898`、`INF-2901` 来源仍 open，无新根因/发布证据。

## 5. 拒收 / 留观

完整逐条记录见 `catalog/rejected.md` R.19（以下为摘要，均含完整规范 URL）；监控/诊断工具盲区记入 `catalog/blindspots.md` IB.15。

- **训练域归口（不新建 INF-*）：** [cann/ops-nn #13035](https://gitcode.com/cann/ops-nn/issues/13035)（ThresholdBackward）、[#13044](https://gitcode.com/cann/ops-nn/issues/13044)、[#13073](https://gitcode.com/cann/ops-nn/issues/13073)、[#13177](https://gitcode.com/cann/ops-nn/issues/13177)、[#13179](https://gitcode.com/cann/ops-nn/issues/13179)；[Ascend/op-plugin !6632](https://gitcode.com/Ascend/op-plugin/merge_requests/6632)。
- **纯性能/配置语义（输出无损）：** [vllm-ascend #26735](https://github.com/vllm-project/vllm-ascend/issues/26735)、[#26751](https://github.com/vllm-project/vllm-ascend/issues/26751)；[vllm #75224](https://github.com/vllm-project/vllm/issues/75224)；[sglang #59144](https://github.com/sgl-project/sglang/issues/59144)。
- **留观：** [vllm-ascend #26810](https://github.com/vllm-project/vllm-ascend/issues/26810)、[vllm #75335](https://github.com/vllm-project/vllm/issues/75335)、[cann/hcomm #1719](https://gitcode.com/cann/hcomm/issues/1719)、[#1736](https://gitcode.com/cann/hcomm/issues/1736)、[cann/ops-nn #13034](https://gitcode.com/cann/ops-nn/issues/13034)、[#13066](https://gitcode.com/cann/ops-nn/issues/13066)、[#13137](https://gitcode.com/cann/ops-nn/issues/13137)、[cann/ops-math #6275](https://gitcode.com/cann/ops-math/issues/6275)、[#6281](https://gitcode.com/cann/ops-math/issues/6281)、[#6279](https://gitcode.com/cann/ops-math/issues/6279)；[transformers #52171](https://github.com/huggingface/transformers/issues/52171) 沿用 2026-12-16 留观；[#52175](https://github.com/huggingface/transformers/issues/52175) 与 R.18.4 #52150 同属配置/资源语义 + fail-loud。
- **盲区 IB.15：** [Ascend/msprobe #766](https://gitcode.com/Ascend/msprobe/issues/766)（vllm_ascend::/vllm:: 自定义算子漏采）、[#768](https://gitcode.com/Ascend/msprobe/issues/768)（eager statistics uint16/64 torch.max 触发 EZ1001 使 worker 退出）、[cann/ge #1124](https://gitcode.com/cann/ge/issues/1124)、[#1125](https://gitcode.com/cann/ge/issues/1125)（多流/重复验证诊断误判）。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.2 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-10`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`：

| 仓库 | 全量窗口 total / 实取（页） | 关键词 A total / 实取 | 关键词 B total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 2159 / 200（2 页，未完） | 615 / 200（2 页，未完） | 1216 / 200（2 页，未完） |
| sgl-project/sglang | 2343 / 200（2 页，未完） | 656 / 200（2 页，未完） | 1433 / 200（2 页，未完） |
| huggingface/transformers | 273 / 200（2 页，未完） | 74 / 74（完整） | 69 / 69（完整） |
| NVIDIA/TensorRT-LLM | 567 / 200（2 页，未完） | 381 / 200（2 页，未完） | 389 / 200（2 页，未完） |
| triton-lang/triton | 114 / 114（完整） | 31 / 31（完整） | 63 / 63（完整） |
| tenstorrent/tt-metal | 1069 / 200（2 页，未完） | 377 / 200（2 页，未完） | 640 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 366 / 200（2 页，未完） | 167 / 167（完整） | 282 / 200（2 页，未完） |

关键词 A=`(silent OR wrong OR incorrect OR corruption OR NaN OR mismatch)`；B=`("KV cache" OR quantization OR kernel OR SDC OR "bit flip" OR precision)`。七仓取回结果去重 2,591 条，其中 cursor 后新建 816 条（vllm 222、sglang 210、tt-metal 210、TensorRT-LLM 81、transformers 50、flashinfer 25、triton 18）；已对标题/关键词高信号候选读正文并写入 `INF-2904`–`INF-2917` 及留观项。关键评论核验：`#24196/#24200` 报告者补充评论用真实未修改 scheduler/free_resources 确认可达；`#75260` 维护者评论确认复用路径并准备修复；`#26675` 对应 PR #26676 描述确认无 read lease 的机制。未覆盖：除 transformers 关键词 A/B、triton 全部、flashinfer 关键词 A、flashinfer #11003/#11015 等外，其余全量/关键词结果均只取前 200 条（2 页），未取分页未逐条判定。
- arXiv：3 组查询均有效返回。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 10 篇但主题偏离（含多篇非推理数值/评测主题）。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 38 条（`INF-2904`–`INF-2941`，pending_audit）；修改既有 8 条（`INF-0008/0684/0810/1124/2760/2844/2851/2854`）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.19）、`catalog/blindspots.md`（IB.15）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：结果见本轮最终摘要；未覆盖/局限：NPU 22 源中 Ascend/torchair pulls 第 2 页采集失败（pagination totals changed）；1,402 条窗口内新建候选仅做标题/关键词筛选和重点正文审阅，未逐条评估；GitHub 七仓多数查询只取前 200 条；arXiv 仅摘要级；部分留观项缺任务级影响实测；未见任务的监测签名/可注入性均未实测。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。
