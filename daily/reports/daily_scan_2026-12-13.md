# 2026-12-13 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-12T22:00:22Z` – `2026-12-13T23:00:22Z`（cursor `2026-12-12T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261213T230022873238-muum7sua`，`generated_at=2026-12-13T22:00:22Z` 采集、23:00:22Z 汇总；`complete=true`、`failures=[]`、22 个来源全部 `complete=true`。候选索引 70,686 条，本窗口增量 `inference_delta.jsonl` 1,561 条。
- Git 前置：仓库 `/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = d778f36315cbda36ea68b2b3b2a2c49383d55c4a`。通过，未做 pull/reset/force。
- 工作目录与规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；本轮所有编目写入均经 `tools/catalog_tool.py`。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | issue | PR/MR | 抓取 | 状态 |
|---|---|---|---|---|
| gitcode Ascend/pytorch | 53 | 70 | 123 | complete |
| gitcode Ascend/op-plugin | 2 | 24 | 26 | complete |
| gitcode Ascend/torchair | 0 | 92 | 92 | complete |
| gitcode cann/ops-transformer | 101（2 页） | 199（2 页） | 300 | complete |
| gitcode cann/ops-nn | 70 | 283（3 页） | 353 | complete |
| gitcode cann/ops-math | 21 | 159（2 页） | 180 | complete |
| gitcode cann/ge | 30 | 32 | 62 | complete |
| gitcode cann/runtime | 2 | 9 | 11 | complete |
| gitcode cann/hccl | 4 | 32 | 36 | complete |
| gitcode cann/hcomm | 12 | 37 | 49 | complete |
| gitcode mindspore/mindspore | 0 | 12 | 12 | complete |
| gitcode mindspore/mindformers | 7 | 9 | 16 | complete |
| gitcode Ascend/msprobe | 0 | 0 | 0 | complete |
| gitcode Ascend/mssanitizer | 2 | 0 | 2 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-LLM | 0 | 1 | 1 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | complete（推理域，本窗口无更新） |
| gitcode Ascend/msmodelslim | 0 | 4 | 4 | complete |
| github vllm-project/vllm-ascend | 15 | 255（3 页） | 270 | complete |
| github sgl-project/sgl-kernel-npu | 0 | 9 | 9 | complete |
| github triton-lang/triton-ascend | 3 | 12 | 15 | complete |

22 源均按窗口过滤成功，未见分页缺失或 API 失败；`delta_candidates` 与 `scope_window` 直接取自前置脚本摘要。1,561 条为窗口内新建或更新的 issue/PR；按标题关键词命中 387 条并逐条过目，其中 20 余条进一步读正文（心跳/版本同步/文档类不占编号）。

## 3. 本日新写入条目（11 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2800` | [cann/ops-transformer #8970](https://gitcode.com/cann/ops-transformer/issues/8970) | MoeTokenPermute 的 C++ eager 在 arch22 把 quant_mode 静默回退为 -1，Python Meta 仍按 2/9 推导量化 dtype；torch.compile 追踪期选错分支，compiled 与 eager 最大差 63.5，无报错 |
| `INF-2801` | [cann/ops-math #5873](https://gitcode.com/cann/ops-math/issues/5873) | aclnnBernoulliTensor 未实现 prob 广播：只算前 prob.numel() 个元素，其余恒 0/未写；放大到 [4,600] 返回 507018 |
| `INF-2802` | [cann/ops-math !9159](https://gitcode.com/cann/ops-math/merge_requests/9159) | is_inf 的 fp32 分支沿用 16 位 SIGN_MASK，清掉尾数 bit15，把 0x7f808000 一类 NaN 判成 inf |
| `INF-2803` | [cann/ops-transformer #9567](https://gitcode.com/cann/ops-transformer/issues/9567) | KvCompressEpilog arch22 INT8 动态量化对半整数商未做 RNE 平局取偶，写进 KV 的码字系统性偏 1；修复 PR !19592 |
| `INF-2804` | [cann/ops-nn !15904](https://gitcode.com/cann/ops-nn/merge_requests/15904) | AscendQuantV2 310P 列切分尾块 <32 列时负偏移读 UB、向 32B 队列越界写，输出损坏 566B 并覆盖相邻核列区；已合并 |
| `INF-2805` | [cann/ops-nn #12598](https://gitcode.com/cann/ops-nn/issues/12598) | aclnnEmbedding 在 weight 为空、indices 非空时早退返回成功但不写 out，调用方拿到未初始化显存；`var` → `INF-1794` |
| `INF-2806` | [cann/ops-nn #12654](https://gitcode.com/cann/ops-nn/issues/12654) | single_layer_lstm 的填充隐藏通道把 Inf 算成 NaN，公共输出裁掉但 h_t 未裁，t≥1 全部 gate 变 NaN；修复 PR #20083 |
| `INF-2807` | [tt-metal #68867](https://github.com/tenstorrent/tt-metal/issues/68867) | Quasar SFPU sigmoid 对符号位为 0 的 NaN 返回约 1.0（Float16_b 0.99609375），+inf 同样不到 1.0；silu 对同一 NaN 返回 NaN |
| `INF-2808` | [cann/ops-nn !20059](https://gitcode.com/cann/ops-nn/merge_requests/20059) | BMM 的 CollapseExpandBroadcastBatch 折叠 batch 维前未校验内 2 轴 ND 连续，转置/slice 视图下读写错位、精度错误 |
| `INF-2809` | [sglang #57694](https://github.com/sgl-project/sglang/issues/57694) | HiCache D2H 备份的写栅栏不覆盖 eviction 后的行复用，备份内容被新请求 forward 撕裂，load-back 供给其他请求 |
| `INF-2810` | [sglang #57738](https://github.com/sgl-project/sglang/issues/57738) | CUDA IPC 多模态特征池以 CPU 标志确认消费，早于设备拷贝完成；≤v0.5.17 跨请求读混合视觉特征，v0.5.18 由 #33949 修复 |

关键链接：`INF-2800` 的复现是 arch22 上 `quant_mode=2/9` + `torch.compile`；`INF-2803` 的最小输入 `[254,3,-3,7,-7]`、scale=2 即可看到 `[127,1,-1,3,-3]`（应 `[127,2,-2,4,-4]`）；`INF-2804` 的缺陷实证在 910B 嫁接 `__DAV_M200__` 后复现 566 字节损坏。

## 4. 并入既有条目 / 沿用判定

- [cann/ops-transformer #9812](https://gitcode.com/cann/ops-transformer/issues/9812)（FIA 分页 KV 在 blockTableId>65536 时 32 位乘法溢出，读错 KV）与 `INF-1247`（vLLM FlexAttention 分页 KV 偏移 int32 溢出）为同一机制，已 `--add-evidence` 并入 `INF-1247`，不新建编号；同时补记 CANN 侧 master !6363 / 9.1.0 !8017 已提升 `uint64_t`。
- 已有条目覆盖、仅状态更新：[#9738](https://gitcode.com/cann/ops-transformer/issues/9738) → `INF-2779`；[#9565](https://gitcode.com/cann/ops-transformer/issues/9565) → `INF-2757`；[#9566](https://gitcode.com/cann/ops-transformer/issues/9566) → `INF-2758`；[#9787](https://gitcode.com/cann/ops-transformer/issues/9787) → `INF-2791`；[#9788](https://gitcode.com/cann/ops-transformer/issues/9788) → `INF-2792`；[#9822](https://gitcode.com/cann/ops-transformer/issues/9822) → `INF-2789`；[ops-nn #12595](https://gitcode.com/cann/ops-nn/issues/12595)、[#12601](https://gitcode.com/cann/ops-nn/issues/12601)、[#12578](https://gitcode.com/cann/ops-nn/issues/12578) → `INF-2261`；[Ascend/pytorch #6634](https://gitcode.com/Ascend/pytorch/issues/6634) → `INF-2701`；[vllm #72945](https://github.com/vllm-project/vllm/issues/72945) → `INF-2753`。
- [Ascend/torchair !3823](https://gitcode.com/Ascend/torchair/merge_requests/3823) 的 eager-override 喂零问题属对拍工具盲区，已在 `catalog/blindspots.md` IB.10，不占故障编号。
- 2026-12-10 判“影响面较窄、留观”的 [#9567](https://gitcode.com/cann/ops-transformer/issues/9567)，本轮出现针对性修复 PR !19592，机制被维护侧确认，改判收录为 `INF-2803`（在 `rejected.md` R.15 记录改判依据）。
- 沿用 2026-12-12 留观、本轮无新证据：[vllm #73074](https://github.com/vllm-project/vllm/issues/73074)、[flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622)、[#10486](https://github.com/flashinfer-ai/flashinfer/issues/10486)、[sglang #56682](https://github.com/sgl-project/sglang/issues/56682)、[#56469](https://github.com/sgl-project/sglang/issues/56469)。

## 5. 拒收 / 留观（详见 `catalog/rejected.md` R.15）

- 训练域归口（不在本库新建 `INF-*`）：SwiGluGrad 三例（[#12585](https://gitcode.com/cann/ops-nn/issues/12585)、[#12587](https://gitcode.com/cann/ops-nn/issues/12587)、[#12588](https://gitcode.com/cann/ops-nn/issues/12588)）、[LeakyReluBackward #12603](https://gitcode.com/cann/ops-nn/issues/12603)、[HardswishBackward #12398](https://gitcode.com/cann/ops-nn/issues/12398)、[EmbeddingDenseBackward #12610](https://gitcode.com/cann/ops-nn/issues/12610)、[SituGluGroupGrad #12620](https://gitcode.com/cann/ops-nn/issues/12620)、[LogSigmoidBackward #12646](https://gitcode.com/cann/ops-nn/issues/12646)、[chunk_loss_grad !19263](https://gitcode.com/cann/ops-nn/pull/19263)、[atan_grad !9334](https://gitcode.com/cann/ops-math/pull/9334)、[LightningIndexerKLLoss #9710](https://gitcode.com/cann/ops-transformer/issues/9710)、[TP cross entropy #6308](https://gitcode.com/Ascend/pytorch/issues/6308)。
- 新增留观：norm_eps/clamp_limit/lambd 等 NaN 标量未拦截（[#9768](https://gitcode.com/cann/ops-transformer/issues/9768)、[!19559](https://gitcode.com/cann/ops-transformer/pull/19559)、[#12647](https://gitcode.com/cann/ops-nn/issues/12647)、[#6115](https://gitcode.com/cann/ops-math/issues/6115)/[!9335](https://gitcode.com/cann/ops-math/pull/9335)）属契约外 GIGO；[#9814](https://gitcode.com/cann/ops-transformer/issues/9814)、[#9839](https://gitcode.com/cann/ops-transformer/issues/9839)、[#9756](https://gitcode.com/cann/ops-transformer/issues/9756)/[#9757](https://gitcode.com/cann/ops-transformer/issues/9757)、[#6116](https://gitcode.com/cann/ops-math/issues/6116)、[#12359](https://gitcode.com/cann/ops-nn/issues/12359) 为 fail-loud 或误拒；[#6125](https://gitcode.com/cann/ops-math/issues/6125) Randperm seed 语义只影响可复现性；[vllm-ascend #25902](https://github.com/vllm-project/vllm-ascend/issues/25902) 为 TP warmup 挂起；[#25866](https://github.com/vllm-project/vllm-ascend/pull/25866) 未读正文。
- 拒收：本轮 10 个文档/示例/错误码口径 issue（[#9847](https://gitcode.com/cann/ops-transformer/issues/9847)、[#9631](https://gitcode.com/cann/ops-transformer/issues/9631)、[#9649](https://gitcode.com/cann/ops-transformer/issues/9649)、[#9650](https://gitcode.com/cann/ops-transformer/issues/9650)、[#9755](https://gitcode.com/cann/ops-transformer/issues/9755)、[ops-nn #12505](https://gitcode.com/cann/ops-nn/issues/12505)、[#10929](https://gitcode.com/cann/ops-nn/issues/10929)、[#10520](https://gitcode.com/cann/ops-nn/issues/10520)、[#12014](https://gitcode.com/cann/ops-nn/issues/12014)、[#12554](https://gitcode.com/cann/ops-nn/issues/12554)）无计算错误证据；depth_to_space 有符号溢出（[!9171](https://gitcode.com/cann/ops-math/pull/9171)/[#5843](https://gitcode.com/cann/ops-math/issues/5843)）直接 SIGABRT，不占静默编号。
- 测试/构建假绿写入 `catalog/blindspots.md` IB.11：[#9760](https://gitcode.com/cann/ops-transformer/issues/9760)（pytest 脚本吞退出码）、[#9781](https://gitcode.com/cann/ops-transformer/issues/9781)/[#9784](https://gitcode.com/cann/ops-transformer/issues/9784)（static 编译失败仍返回 0）。[#8969](https://gitcode.com/cann/ops-transformer/issues/8969)（全 NaN 判精度通过）已于 2026-11-28 记入盲区，本轮沿用。

## 6. GitHub 七仓与 arXiv（原范围，不取消）

已认证（`GITHUB_TOKEN` 来自 profile `.env`，未回显），全部 Search 请求带 `created:>=2026-12-06`（`cutoff=date -u -d '7 days ago' +%F`），间隔 ≥3 秒。

| 仓库 | 全量窗口检索 total / 实取 | 关键词 A（silent/corruption/wrong result/precision/NaN） | 关键词 B（KV/quant/logprob/kernel/mismatch） |
|---|---|---|---|
| vllm-project/vllm | 1955 / 200（2 页，未完） | 411 / 50（1 页） | 1285 / 50（1 页） |
| sgl-project/sglang | 2104 / 200（2 页，未完） | 402 / 50（1 页） | 1526 / 50（1 页） |
| huggingface/transformers | 279 / 200（2 页，未完） | 48 / 48（完整） | 79 / 50（1 页） |
| NVIDIA/TensorRT-LLM | 456 / 200（2 页，未完） | 190 / 50（1 页） | 296 / 50（1 页） |
| triton-lang/triton | 115 / 115（完整） | 17 / 17（完整） | 59 / 50（1 页） |
| tenstorrent/tt-metal | 941 / 200（2 页，未完） | 184 / 50（1 页） | 584 / 50（1 页） |
| flashinfer-ai/flashinfer | 367 / 200（2 页，未完） | 104 / 50（1 页） | 292 / 50（1 页） |

- 未覆盖范围：受搜索配额与单轮时间限制，六个大仓的窗口全量结果只取前 200 条、关键词结果只取前 50 条；未取到的分页未逐条判定，不能宣称七仓完整枚举。triton 与 transformers 的关键词 A 为完整结果。
- 从关键词结果中读正文并判定的新候选：[sglang #57694](https://github.com/sgl-project/sglang/issues/57694)（收录 `INF-2809`）、[#57738](https://github.com/sgl-project/sglang/issues/57738)（收录 `INF-2810`）、[tt-metal #68867](https://github.com/tenstorrent/tt-metal/issues/68867)（收录 `INF-2807`）、[sglang #57739](https://github.com/sgl-project/sglang/issues/57739)（AWQ 权重破坏，与既有量化非连续家族重叠，留观）、[triton #13256](https://github.com/triton-lang/triton/issues/13256)（upcast_from_mxfp 越界读 + FP8 NaN 被 clamp，留观待正文核验）、[vllm #73936](https://github.com/vllm-project/vllm/pull/73936)（_swiglustep 保留 NaN，修复 PR，留观）。
- arXiv：3 组查询均返回有效论文，未出现限流/空响应。相关新论文：`Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference`（2026-10-13）、`Syndrome Decoding for Silent Data Corruption in Quantized Integer GPU Arithmetic`（2026-09-17）、`BlockJack: Cross-Tenant Redirection Fault Attacks on Paged KV Cache Address Translation in LLM Serving`（2026-11-19）、`KVGuard: A KV Cache Safety Checker for LLM Serving Systems`（2026-11-04）、`FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs`（2026-12-09）。本轮未新增论文类条目；BlockJack 与 `INF-1247` 的 paged KV 地址翻译主题相邻，仅作背景记录，未写入条目或当作新故障。

## 7. 旧来源回访

- [vllm #50427](https://github.com/vllm-project/vllm/issues/50427)（`INF-1247` 原来源）：2026-12-04 被 stale bot 以 `not planned` 关闭（非修复关闭）。issue 正文确认上游 PyTorch PR #185264 已为 FlexAttention 增加 `INDEX_DTYPE` 并在乘 stride 前转 64 位；vLLM 侧仍无 `num_gpu_blocks` 启动校验。已在 `INF-1247` 追加 notes，状态不改为已修复。
- [cann/ops-transformer #9738](https://gitcode.com/cann/ops-transformer/issues/9738)（`INF-2779`）：仍 open，2026-12-13 有更新，未见修复 PR；维持。
- [cann/ops-transformer #9565](https://gitcode.com/cann/ops-transformer/issues/9565)（`INF-2757`）：仍 open，2026-12-13 有更新；维持。
- [Ascend/pytorch #6634](https://gitcode.com/Ascend/pytorch/issues/6634)（`INF-2701`）：仍 open，2026-12-13 有更新；维持。
- [vllm-ascend #25907](https://github.com/vllm-project/vllm-ascend/pull/25907)（未收录）：open，QSFA 物理 KV 页移动后保持 Top-K 顺序，属 KV 页迁移一致性修复；本轮未读完整正文，留观。

## 8. 视图、校验与 Git

- `catalog_tool.py build` 生成 `views/`；`catalog_tool.py validate` 结果见最终摘要。
- 本轮变更文件：`catalog/entries/INF-2800.yaml`–`INF-2810.yaml`、`catalog/entries/INF-1247.yaml`、`catalog/id_registry.tsv`、`catalog/rejected.md`、`catalog/blindspots.md`、`views/*`、本日报。
- 未覆盖/局限：NPU 各仓 issue/PR 列表完整，但 1,561 条增量只对 387 条关键词命中做了标题判定，其余为版本同步、文档、心跳类；GitHub 六个大仓的分页未取完，未逐条判定；arXiv 仅做主题检索，未做全文核验。以上缺口不表述为“无新发现”。
