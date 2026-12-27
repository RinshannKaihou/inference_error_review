# 2026-12-27 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`scope_window.since=2026-12-24T06:29:58Z`，`scope_window.until=2026-12-27T23:00:22Z`，`cursor=2026-12-24T07:29:58Z`。上次消费水位停在 2026-12-24T07:29:58Z，本轮处理此后累计的 3 天增量（9,413 条），属于断点续办。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261227T230022946122-q2gmkw7p`，`generated_at=2026-12-27T23:00:22Z`，`registry_hash=bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，`registry_sources=26`、`selected_sources=26`，`candidate_count=86,072`，`inference_delta.jsonl` 9,413 条（issue 2,980 / PR 6,433；state：open 5,833 / closed 2,664 / merged 916）。`progress.dir=/root/.hermes/profiles/third/cache/fault_scan_sources/progress/inference/33ca8b93168319d9611637a1`。
- **批次 `partial=true, complete=false`**：26 个来源中 25 个 `complete=true`；唯一失败为 `opencann/operator-artifacts` 的 issues 端点 page 1 返回 HTTP 403（`access_restricted=true`、`validated_pages=0`、`fetched=0`），未覆盖窗口 `2026-12-16T00:00:00Z`–`2026-12-27T23:00:22Z`。除此之外无其他失败、限流、认证失效或分页不全。受限仓材料未公开、未据此推断无问题。
- 本侧 `tools/scan/npu/sources.json`、Hermes 运行目录 `scripts/fault_scan_sources/sources.json` 与训练库 `tools/scan/npu_sources.json` 三者 sha256 均为 `bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，与批次 `registry_hash` 一致。
- Git 前置（互斥锁内）：`/workspace/inference_error_review`，分支 `main`、跟踪 `origin/main`、工作树干净；`git fetch origin main` 后 `HEAD = origin/main = 37b18040e0755b214848219b1b3f225fe7212f37`（无需快进）。未使用 force/reset/clean/stash。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。

## 2. NPU 来源覆盖（26 个注册来源，逐仓账本）

| 来源 | fetched | 状态 |
|---|---:|---|
| gitcode Ascend/pytorch | 38 | complete |
| gitcode Ascend/op-plugin | 9 | complete |
| gitcode Ascend/torchair | 105 | complete |
| gitcode cann/ops-transformer | 113 | complete |
| gitcode cann/ops-nn | 121 | complete |
| gitcode cann/ops-math | 72 | complete |
| gitcode cann/ops-test-kit | 5 | complete |
| gitcode cann/ops-cv | 14 | complete |
| gitcode opencann/operator-artifacts | 0 | **incomplete：issues p1 HTTP 403（access_restricted）** |
| gitcode cann/ge | 8 | complete |
| gitcode cann/runtime | 12 | complete |
| gitcode cann/hccl | 26 | complete |
| gitcode cann/hcomm | 41 | complete |
| gitcode mindspore/mindspore | 13 | complete |
| gitcode mindspore/mindformers | 0 | complete |
| gitcode Ascend/msprobe | 2 | complete |
| gitcode Ascend/mssanitizer | 0 | complete |
| gitcode Ascend/MindSpeed | 0 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindSpeed-LLM | 2 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindSpeed-RL | 0 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindIE-LLM | 0 | complete |
| gitcode Ascend/msmodelslim | 4 | complete |
| github vllm-project/vllm-ascend | 347 | complete（issues 4 页） |
| github sgl-project/sgl-kernel-npu | 8 | complete |
| github flashserve/flash-linear-attention-npu | 3 | complete |
| github triton-lang/triton-ascend | 19 | complete |

注册表 26 仓（22 GitCode/AtomGit、4 GitHub），推理任务覆盖其中 23 个有效增量来源；3 个训练专属仓不产生 inference delta。`opencann/operator-artifacts` 的 403 是本批唯一缺口。

## 3. 候选评估范围与 GitHub/arXiv 查询

- 评估范围：对 9,413 条 delta 全量按 key、content_digest、URL 与标题/关键词分流并逐条 `record`：new 11、update 1、duplicate 141、reject 8,710、blindspot 181、watch 369。对拟新建/更新的 12 条以及若干工具类候选读取了正文、评论与修复 PR/MR；369 条高信号未深读候选（完整规范 URL）存于 `D/watch_candidates_2026-12-27.md`，其余按标题/关键词、批次索引与已有摘要判定，属未覆盖深读范围。无只读索引即宣称完成的批次。进度 `pending=0, reviewed=9413, drafts=14`。
- GitHub 七仓 7 日窗口：`cutoff=2026-12-20`（UTC），7 仓 × 3 组（all、关键词 A：silent/wrong/incorrect/corruption/mismatch/NaN、关键词 B：KV/quantization/kernel/SDC/"bit flip"/precision），`per_page=100`、`--max-pages 2`。**21 次 Search API 请求全部 HTTP 200、已认证**（2026-12-27 23:10–23:11 UTC）。去重共 4,001 条，其中 `created>=2026-12-24` 有 1,367 条。分页账本（total/fetched/pages）：vllm 2422/200/2、814/200/2、1627/200/2（3 组 has_more）；sglang 2460/200/2、762/200/2、1675/200/2（has_more）；transformers 175/175/2、44/44/1、34/34/1（complete）；TensorRT-LLM 406/200/2、239/200/2、268/200/2（has_more）；triton 99/99/1、27/27/1、61/61/1（complete）；tt-metal 958/200/2、295/200/2、529/200/2（has_more）；flashinfer 308/200/2、166/166/2、258/200/2（kwA complete，all/kwB has_more）。高信号 issue 标题筛查 108 条，深读并新建 3 条（#77677、#11278、#61742），其余未深读，属未覆盖范围。
- arXiv：3 组查询（silent data corruption + LLM inference；silent wrong output + inference；KV cache + bit flip）于 2026-12-27 23:12 UTC 执行，`curl -fsSL` 均返回有效 Atom：分别 1、0、3 条（发表时间 2025-11 至 2026-10），未发现需要新建条目的新机制；无请求失败。

## 4. 本日新写入条目（14 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3204` | [Ascend/op-plugin#946](https://gitcode.com/Ascend/op-plugin/issues/946) | amax/amin 空张量全归约返回未初始化值 | var→INF-2415 |
| `INF-3201` | [cann/ops-math#6610](https://gitcode.com/cann/ops-math/issues/6610) | PowTensorTensor 负二次幂平方下溢误出 +Inf | — |
| `INF-3209` | [cann/ops-math#6615](https://gitcode.com/cann/ops-math/issues/6615) | GtScalar 无符号整型遇负标量静默错判 | var→INF-2843 |
| `INF-3205` | [cann/ops-transformer#10468](https://gitcode.com/cann/ops-transformer/issues/10468) | chunk_kda_fwd BF16 分带 gate 截断对角缩 1/64 | var→INF-3143 |
| `INF-3212` | [vllm-ascend#28241](https://github.com/vllm-project/vllm-ascend/issues/28241) / [PR #28246](https://github.com/vllm-project/vllm-ascend/pull/28246) | 310P 异步调度分块 prefill 首 token 错 | var→INF-0635 |
| `INF-3213` | [vllm-ascend#28666](https://github.com/vllm-project/vllm-ascend/issues/28666) / [PR #28671](https://github.com/vllm-project/vllm-ascend/pull/28671) | grouped top-k 回退按组最大值选错组与专家 | — |
| `INF-3203` | [vllm-ascend#28863](https://github.com/vllm-project/vllm-ascend/issues/28863) / [PR #28864](https://github.com/vllm-project/vllm-ascend/pull/28864) | DyntraLB 暂停恢复丢混合模型循环状态 | var→INF-1098 |
| `INF-3210` | [sgl-kernel-npu#1299](https://github.com/sgl-project/sgl-kernel-npu/issues/1299) | argmax_softmax_prob 首块全 -inf 概率变 NaN | — |
| `INF-3206` | [triton-ascend#4038](https://github.com/triton-lang/triton-ascend/issues/4038) | triton-ascend libdevice 非单位步长错位 | cross→TRN-1178 |
| `INF-3208` | [mindspore#30021](https://gitcode.com/mindspore/mindspore/issues/30021) | MindSpore CumulativeLogsumexp 前导 -inf 污染 | cross→TRN-1175 |
| `INF-3207` | [cann/ops-nn#13837](https://gitcode.com/cann/ops-nn/issues/13837) / [PR !21712](https://gitcode.com/cann/ops-nn/pull/21712) | aclnnIndex SIMD 等值上界漏判越界读 | — |
| `INF-3211` | [vllm#77677](https://github.com/vllm-project/vllm/issues/77677) | concat_and_cache_mla fp16 对 fp8_ds_mla 存错 scale | var→INF-2832 |
| `INF-3202` | [flashinfer#11278](https://github.com/flashinfer-ai/flashinfer/issues/11278) | flashinfer top_k 竞态致 TopK 集合漂移 | var→INF-2501 |
| `INF-3214` | [sglang#61742](https://github.com/sgl-project/sglang/issues/61742) | SGLang torch_native 忽略 FP8 KV scale | var→INF-1334 |

关键修复状态（分开记录提出/合入/发布/实机回归）：ops-nn !21712 已 merged（2026-12-25）且报告者隔离构建回归通过，但未见发布/实机回归；vllm-ascend #28246、#28671、#28864 均 open 且 CI 门禁仍有失败；其余多数 issue open 未见修复 PR；triton-ascend #4038 仅评论定位到 BiShengIR EnableStrideAlign/CustomOp 内存副作用，未修复；op-plugin #946 closed 仅见机器人标注已关联 PR，不能当修复。

## 5. 既有条目补证据、返工单与拒收/盲区

- 同机制补证据（不占新号）：[vllm-ascend#28458](https://github.com/vllm-project/vllm-ascend/issues/28458) → `INF-2542`（A5 FP8 Quant Lightning Indexer 分数/TopK 随 Q 长度 16→17 改变；已加证据 URL 与 note）。
- RAG 返工单：开始时 5 条 open。核对原文后经 `catalog_tool.py update` 为 3 条补 var（`INF-3132`→`INF-3146`：GDN FP32 状态经 BF16 中转；`INF-3195`→`INF-2630`：归一化平方溢出归零；`INF-3192`→`INF-2454`：Inductor 除法守卫链 NaN），`INF-3190` 补 effect.detail 用户侧表象词（“昇腾投机解码连续生成时状态恢复错乱”），`INF-3182` 一条经核实与 `INF-2540` 仅属宽泛“32 位偏移溢出”同类、具体算子和字段不同，按 dismiss 核销；5/5 已 `done-todo`。
- 拒收/留观与工具盲区：已追加 `catalog/rejected.md` 的 R.26 节与 `catalog/blindspots.md` 的 2026-12-27 节（含完整规范 URL）。关键项：`cann/ops-math #6575` 沿用 2026-12-26 训练库/RAG 拒收（NEG-REJECTED-117，TTS BigVGAN 音频模型，未证实 LLM 训推路径）；训练域归口包括 `cann/ops-nn #13853`（CTCLossV3 同步错误）、`#13792`（RmsNormGrad）、`cann/ops-transformer #10401`（FlashAttentionGrad）、`#13760`（ChunkLossBackward）、`cann/ops-nn #13890`（ApplyAdamWV2）等；留观包括 `Ascend/op-plugin #949`（npu_mla_prolog_v3 可变全局 is_hifloat8_dtype）、`vllm-ascend #28805`（MiniMax-M3 W8A8 输出损坏）、`#28865/#28867`（hybrid+spec 状态槽）、`cann/ops-nn #13913`（fused_add_rms_norm uint32 下溢）等 369 条（完整 URL 见 `D/watch_candidates_2026-12-27.md`）。测试/监测盲区新增 msprobe compare 静默跳过（#792/#793/#797）、ops-test-kit 采集/比对盲区（#716/#717/#720）、ops-cv ST 空结果判通过（#2961）。
- 旧来源回访：本轮待评 9,413 条中 141 条 URL 已在编目（保留原判定）、285 条在 rejected.md、57 条在 blindspots.md（均沿用既有判定，完整 URL 已在文件）；重点回访并更新了 #28458→INF-2542；未发现需要改写原有摘要的勘误。

## 6. 未覆盖范围 / 缺口

- `opencann/operator-artifacts` 自 2026-12-16 起 HTTP 403 未采集（issues page 1），未公开材料不得写入；不推断其无问题。
- GitHub 七仓中 vllm、sglang、TensorRT-LLM、tt-metal、flashinfer 的部分查询有 `has_more=true`，本轮仅评估前 2 页（每查询最多 200 条），其余未覆盖；1,367 条新候选中仅 108 条高信号 issue 做过标题筛查、3 条深读，其他未深读。
- NPU 9,413 条中 11 new + 1 update 深读正文/评论/修复证据；369 条高信号留观未深读正文；8,710 条按标题/关键词/索引筛除，未逐条深读。受限仓和未取全页范围不作“无新发现”结论。

## 7. 机器核验

- `tools/catalog_tool.py build` 生成 views 成功；`tools/catalog_tool.py validate` 返回 `ok=True, entries=3214, patterns=273, n_errors=0, n_warnings=120, pending_audit=42`；`tools/catalog_tool.py stats`：entries=3214, active=3097, pending_audit=42, merged=15, retired=60。
- 写入后 Git：提交 `daily scan 2026-12-27: inference`，推送 `origin HEAD:main` 并以 `git ls-remote origin refs/heads/main` 核对（结果见最终摘要）。
