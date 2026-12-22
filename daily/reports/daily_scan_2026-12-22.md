# 2026-12-22 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`scope_window.since=2026-12-21T22:00:22Z`，`until=2026-12-22T23:00:22Z`，`cursor=2026-12-21T23:00:22Z`；逐仓采集窗口 `2026-12-21T23:30:22Z`–`2026-12-22T23:00:22Z`。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261222T230022969762-g0kokxwd`，`generated_at=2026-12-22T23:00:22Z`，`registry_hash=2f6422d00a3d93e14cefe3f2ae3eb409684dc34184969178ccdff1f581d8d94d`，`registry_sources=22`、`selected_sources=22`，`candidate_count=80083`，`inference_delta.jsonl` 3,576 条（issue 954 / PR 2,622；窗口内新建 922 条：issue 286 / PR 636）。**批次 `complete=false`**：`Ascend/pytorch` pulls 第 2 页（page 2，validated_pages=1，total_count=282，total_page=3）与 `Ascend/torchair` pulls 第 2 页（total_count=119，total_page=2）因 `pagination totals changed during traversal` 失败；采集器退出 2，入口 `fault_scan_npu_entry.py` 因 `CalledProcessError` 报错。其余 20 源 `complete=true`。本轮不宣称完整扫描；两仓未取全页的 50/14 条新候选仅按索引/标题判定。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = db711e0f1de1b32f71bafad5f75f07df41361e70`。未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 开始时 2 个 open（`INF-3056` 输出内容→模型权重、`INF-3018` 输出分布→隐状态因果逆序）；核对原 issue/PR 后经 `catalog_tool.py update --set effect.objects` 重排为 `["模型权重","输出内容"]` 与 `["数值结果","隐状态","输出分布"]`，并 `done-todo` 核销，结束复核 0 open。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | fetched | delta 条数 | 窗口内新建 | 状态 |
|---|---:|---:|---:|---|
| gitcode Ascend/pytorch | 172 | 188 | 50 | **incomplete（pulls p2/3 分页总数变化）** |
| gitcode Ascend/op-plugin | 63 | 63 | 24 | complete |
| gitcode Ascend/torchair | 111 | 129 | 14 | **incomplete（pulls p2/2 分页总数变化）** |
| gitcode cann/ops-transformer | 539 | 539 | 153 | complete |
| gitcode cann/ops-nn | 838 | 848 | 187 | complete |
| gitcode cann/ops-math | 287 | 287 | 53 | complete |
| gitcode cann/ge | 114 | 114 | 55 | complete |
| gitcode cann/runtime | 107 | 107 | 30 | complete |
| gitcode cann/hccl | 107 | 108 | 30 | complete |
| gitcode cann/hcomm | 143 | 144 | 26 | complete |
| gitcode mindspore/mindspore | 51 | 51 | 16 | complete |
| gitcode mindspore/mindformers | 2 | 2 | 0 | complete |
| gitcode Ascend/msprobe | 26 | 27 | 7 | complete |
| gitcode Ascend/mssanitizer | 14 | 14 | 3 | complete |
| gitcode Ascend/MindSpeed | 15 | 0 | 0 | complete（训练域，不路由 inference delta） |
| gitcode Ascend/MindSpeed-LLM | 20 | 0 | 0 | complete（训练域，不路由 inference delta） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | complete（训练域，不路由 inference delta） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | complete |
| gitcode Ascend/msmodelslim | 40 | 40 | 4 | complete |
| github vllm-project/vllm-ascend | 848 | 848 | 245 | complete |
| github sgl-project/sgl-kernel-npu | 26 | 26 | 8 | complete |
| github triton-lang/triton-ascend | 41 | 41 | 17 | complete |

候选评估范围：窗口内新建 922 条中，对高信号约 70 条深读正文（含 issue/PR 描述、关键评论与关联修复说明）；其余仅按标题/关键词、批次索引与已有摘要判定，属未覆盖范围。`Ascend/pytorch`、`Ascend/torchair` 两仓 pulls 未取全页，未重新核验缺页条目。

## 3. 本日新写入条目（38 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3091` | [vllm-ascend #27633](https://github.com/vllm-project/vllm-ascend/pull/27633) | QSA indexer packed 块 stride 按页推进，KV offload 恢复重叠 96KiB 错 KV |  |
| `INF-3092` | [vllm-ascend #27777](https://github.com/vllm-project/vllm-ascend/pull/27777) | 窄词表 draft 拒绝采样未掩码 draft_logits，越界读相邻内存污染验证 |  |
| `INF-3093` | [vllm-ascend #27648](https://github.com/vllm-project/vllm-ascend/issues/27648)（[#27655](https://github.com/vllm-project/vllm-ascend/pull/27655)） | Sparse FlashDecode 零有效 KV query 行 split-merge 0/0 NaN |  |
| `INF-3094` | [vllm-ascend #27645](https://github.com/vllm-project/vllm-ascend/pull/27645) | batch-invariant linear 先存 FP16 中间积再加 bias，大积溢出 inf |  |
| `INF-3095` | [vllm-ascend #27759](https://github.com/vllm-project/vllm-ascend/issues/27759)（[#27760](https://github.com/vllm-project/vllm-ascend/pull/27760)） | LoRA expand wrapper 忽略 add_inputs=False，始终累加 output_tensor |  |
| `INF-3096` | [vllm-ascend #27810](https://github.com/vllm-project/vllm-ascend/pull/27810) | layerwise KV load 失败写 failed_recving 无同步完成，调度漏报 | var→`INF-1393` |
| `INF-3097` | [ops-transformer #10191](https://gitcode.com/cann/ops-transformer/issues/10191) / [#10192](https://gitcode.com/cann/ops-transformer/issues/10192) | RecurrentGatedDeltaRule 先归约/先相减再乘 β，有限输入变 -Inf/NaN |  |
| `INF-3098` | [ops-transformer #10198](https://gitcode.com/cann/ops-transformer/issues/10198) | FIA TND 混批连续零长度 KV 使前一非空请求输出错（39 vs 2） | var→`INF-2193` |
| `INF-3099` | [ops-transformer #10188](https://gitcode.com/cann/ops-transformer/issues/10188) | RingAttentionUpdate exp 差值 90 提前下溢，丢历史权重 |  |
| `INF-3100` | [ops-transformer #10189](https://gitcode.com/cann/ops-transformer/issues/10189) | BlockAttnResPrepare 平方和 FP32 溢出，logitMax 1→0 |  |
| `INF-3101` | [ops-transformer #10193](https://gitcode.com/cann/ops-transformer/issues/10193) | HiF4 QuantFlashAttn softmax_scale 写死，配置不生效 |  |
| `INF-3102` | [ops-transformer #10208](https://gitcode.com/cann/ops-transformer/issues/10208) | ffn_worker_batching 越界/负专家号计为有效 token，out_num 越界写 |  |
| `INF-3103` | [ops-transformer !20329](https://gitcode.com/cann/ops-transformer/merge_requests/20329) | SMLA 960 末尾空 query 不在任务范围，AttentionOut/LSE 留脏值 |  |
| `INF-3104` | [ops-transformer !20359](https://gitcode.com/cann/ops-transformer/merge_requests/20359)（[!20375](https://gitcode.com/cann/ops-transformer/merge_requests/20375)） | MegaMoe Combine 去重与下轮 Dispatch 复用 UB，偶发单 token 极大值 |  |
| `INF-3105` | [ops-nn #13563](https://gitcode.com/cann/ops-nn/issues/13563) | GroupNormSiluQuant 1150 折叠 beta 吸收 + UnAlign 缺 QuantDivSafe |  |
| `INF-3106` | [ops-nn #13576](https://gitcode.com/cann/ops-nn/issues/13576) | FusedLinearOnlineMaxSum K=0 只清首行、V>7168 sumExpLogits 错 |  |
| `INF-3107` | [ops-nn #13578](https://gitcode.com/cann/ops-nn/issues/13578)（[#21363](https://gitcode.com/cann/ops-nn/pull/21363)） | DynamicMxQuant 双轴 FP16 块最大值 BF16 截断跨指数档位 |  |
| `INF-3108` | [triton-ascend #4000](https://github.com/triton-lang/triton-ascend/issues/4000) | hivm 转置融合把目标 subview 有效长 10 扩成 64，掩码值参与 dot |  |
| `INF-3109` | [triton-ascend #4004](https://github.com/triton-lang/triton-ascend/issues/4004) | 多 dot kernel 开 DynamicCV 数值错，加 +0.0/关闭即恢复 |  |
| `INF-3110` | [triton-ascend #4005](https://github.com/triton-lang/triton-ascend/issues/4005)（[#4007](https://github.com/triton-lang/triton-ascend/pull/4007)） | al.index_select_simd 不截断 read_shape 到 src_shape 边界越界读 |  |
| `INF-3111` | [mindspore #30006](https://gitcode.com/mindspore/mindspore/issues/30006) | RandomCategorical FP16 CDF 在 2048 饱和丢高类号，可越界返回 | var→`INF-1732` |
| `INF-3112` | [sgl-kernel-npu #1275](https://github.com/sgl-project/sgl-kernel-npu/issues/1275)（[#1280](https://github.com/sgl-project/sgl-kernel-npu/pull/1280)） | decode_attention 用 next_pow2(Lkv) 定位 Q_rope 错位；空 KV 0/0 NaN |  |
| `INF-3113` | [vllm #76889](https://github.com/vllm-project/vllm/issues/76889) | HYV3 流式解析第二个 tool_calls 函数名损坏、参数清空 |  |
| `INF-3114` | [sglang #60334](https://github.com/sgl-project/sglang/pull/60334) | triton_hash_topk sqrtsoftplus 下溢，routed_sum=0 得 0/0 NaN |  |
| `INF-3115` | [sglang #60362](https://github.com/sgl-project/sglang/issues/60362) | fused_engram_gate 非连续 input_ids 选错 embedding 行 |  |
| `INF-3116` | [vllm #76798](https://github.com/vllm-project/vllm/issues/76798) | LoRA target_modules 过滤漏到 fused_qkv_a_proj 未选 slice | var→`INF-1146` |
| `INF-3117` | [sglang #60460](https://github.com/sgl-project/sglang/pull/60460) | Triton split-K decode 忽略 LSE head stride，漏写并覆盖邻列 | var→`INF-2733` |
| `INF-3118` | [sglang #60466](https://github.com/sgl-project/sglang/issues/60466)（[#60478](https://github.com/sgl-project/sglang/pull/60478)） | draft-extend pad/unpad 不校验 buffer，越界写坏相邻切片 |  |
| `INF-3119` | [vllm #76869](https://github.com/vllm-project/vllm/issues/76869) | SM120 bf16 linear 大 bias 静默丢精度，logprob 偏 12 nats |  |
| `INF-3120` | [vllm #76922](https://github.com/vllm-project/vllm/issues/76922) | reload_weights 不重跑 quant 后处理，NVFP4 activation scale 陈旧 |  |
| `INF-3121` | [sglang #60520](https://github.com/sgl-project/sglang/pull/60520) | c128 decode seq_len=0 uint32 下溢成 127，覆盖压缩 KV |  |
| `INF-3122` | [sglang #60569](https://github.com/sgl-project/sglang/issues/60569) | BaseFormatDetector 流式解析截断 bot 前文本/卡死 tool 后文本 | var→`INF-1035` |
| `INF-3123` | [sglang #60620](https://github.com/sgl-project/sglang/pull/60620) | silu_and_mul_block_quant 中间值窄化溢出，scale=inf 整行损坏 | var→`INF-2974` |
| `INF-3124` | [sglang #60519](https://github.com/sgl-project/sglang/pull/60519) | dsv4 paged_decode slot stride int32 溢出，负偏移读错 KV 行 | var→`INF-0450` |
| `INF-3125` | [TRT-LLM #24498](https://github.com/NVIDIA/TensorRT-LLM/issues/24498)（[#24513](https://github.com/NVIDIA/TensorRT-LLM/pull/24513)） | helixKernels 空 CP rank 守卫仅在 IsLse=true，默认路径 NaN |  |
| `INF-3126` | [flashinfer #11201](https://github.com/flashinfer-ai/flashinfer/issues/11201) / [#11208](https://github.com/flashinfer-ai/flashinfer/issues/11208) | MNNVL one-shot allreduce 不同行宽共享 workspace 读到旧 share |  |
| `INF-3127` | [flashinfer #11188](https://github.com/flashinfer-ai/flashinfer/issues/11188)（[#11203](https://github.com/flashinfer-ai/flashinfer/pull/11203)） | fmhaReduction 空/全掩码 split 除零 NaN，sink 溢成 +inf |  |
| `INF-3128` | [triton #13383](https://github.com/triton-lang/triton/issues/13383) / [#13385](https://github.com/triton-lang/triton/issues/13385) | num_ctas=2 dot operand CGA 布局错配（两 pass） |  |

关系回显核对：`INF-3096` → `INF-1393`（AscendStore 多 KV 组加载失败不上报，触发差为 layerwise 同步路径）；`INF-3098` → `INF-2193`（FIA V5 TND 零长度 batch 越界写，触发差为相邻非空请求数值错）；`INF-3111` → `INF-1732`（cumsum FP16 累加在 2048 饱和，触发差为 RandomCategorical CDF）；`INF-3116` → `INF-1146`（LoRA 过滤器不一致，触发差为 fused QKV 打包过应用）；`INF-3117` → `INF-2733`（DCP LSE combine out_lse stride 越界，触发差为 split-K stage2）；`INF-3122` → `INF-1035`（MiMo 流式丢文本，触发差为 BaseFormatDetector 基类）；`INF-3123` → `INF-2974`（vLLM silu_mul_token_quant FP16 溢出，触发差为 SGLang block_quant）；`INF-3124` → `INF-0450`（SGLang page-split int32 偏移溢出，触发差为 dsv4 paged_decode slot stride）。目标标题均与预期一致。

## 4. 并入既有、补证据、返工与回访

- **返工单核销（2 → 0）：** `INF-3056` 按物理因果重排为 `模型权重 → 输出内容`（冗余槽未加载在先、乱码在后）；`INF-3018` 重排为 `数值结果 → 隐状态 → 输出分布`；经 `catalog_tool.py update` 写入并 `rag_auto_sync.py done-todo` 核销，工具回显 `ok: true`。
- **补证据/并入既有（不占新号，8 条机制）：**
  - [ops-transformer #10182](https://gitcode.com/cann/ops-transformer/issues/10182) / [!20334](https://gitcode.com/cann/ops-transformer/merge_requests/20334) → `INF-2901`（GMM 转置 MX scale 末轴非连续 128→96/192）。
  - [ops-transformer !20346](https://gitcode.com/cann/ops-transformer/merge_requests/20346) → `INF-2931`（DequantRopeQuantKvcache 3D 越界读修复；报告 ATK 20/20、13/13 回归）。
  - [ops-transformer !20388](https://gitcode.com/cann/ops-transformer/merge_requests/20388) → `INF-2757`（RecurrentKda 稳定 softplus；910B3 114 项通过，arch35 未上板）。
  - [vllm-ascend #27760](https://github.com/vllm-project/vllm-ascend/pull/27760) → `INF-1931`（LoRA bf16/fp16 dtype 契约，兼修 #27759）。
  - [vllm #76804](https://github.com/vllm-project/vllm/pull/76804) → `INF-3054`（FlashInferB12xExperts 重复乘路由权重，Llama 4 top-1 输出偏小 w 倍）。
  - [sglang #60567](https://github.com/sgl-project/sglang/issues/60567) → `INF-0980`（SGLang 同 pin xgrammar 0.2.9，多分支 allOf 编译 basic_any）。
  - [sglang #60579](https://github.com/sgl-project/sglang/issues/60579) → `INF-1004`（structural_tag 内嵌 schema 跳过 uniqueItems/not/contains 校验）。
  - [sglang #60364](https://github.com/sgl-project/sglang/issues/60364) / [#60541](https://github.com/sgl-project/sglang/pull/60541) → `INF-2674`（FusedRMSNormGated 非连续 strided 输入覆写相邻列）。
- **旧来源回访（3 条 + 1 条并入回访，2026-12-22 复核）：** `INF-0273` [TRT-LLM #19943](https://github.com/NVIDIA/TensorRT-LLM/issues/19943) 已 closed（2026-10-31T17:28:27Z，2 评论；未核实修复提交/发布，维持）；`INF-0274` [triton #12099](https://github.com/triton-lang/triton/issues/12099) 已 closed（2026-10-05T18:30:24Z，0 评论；未核实修复，维持）；`INF-0278` [tt-metal #58669](https://github.com/tenstorrent/tt-metal/issues/58669) 仍 open（updated 2026-11-17T12:43:45Z，0 评论；无新证据，维持）；`INF-1931` 原 [vllm-ascend #11221](https://github.com/vllm-project/vllm-ascend/issues/11221) 仍 open（updated 2026-07-01），本轮新增修复尝试 PR #27760。
- **来源勘误：** 未发现报告者撤回根因或维护者更正结论；`INF-1016` 等将按后续回访处理，无本轮新增勘误。

## 5. 拒收 / 留观 / 盲区

完整逐条记录见 `catalog/rejected.md` R.24（含全部规范 URL）与 `catalog/blindspots.md` IB.20。要点：

- **训练域归口（不在本库新建）：** [ops-nn #13537](https://gitcode.com/cann/ops-nn/issues/13537)、[#13538](https://gitcode.com/cann/ops-nn/issues/13538)、[#13559](https://gitcode.com/cann/ops-nn/issues/13559)、[#13560](https://gitcode.com/cann/ops-nn/issues/13560)、[#13572](https://gitcode.com/cann/ops-nn/issues/13572)、[#13602](https://gitcode.com/cann/ops-nn/issues/13602)、[#13526](https://gitcode.com/cann/ops-nn/issues/13526)、[ops-transformer #10214](https://gitcode.com/cann/ops-transformer/issues/10214)、[#10230](https://gitcode.com/cann/ops-transformer/issues/10230)、[ops-math #6503](https://gitcode.com/cann/ops-math/issues/6503) 等纯反向/优化器/训练 loss 路径归 training。
- **留观点（根因/影响未闭合、仅静态或本轮未深读）：** [vllm-ascend #27676](https://github.com/vllm-project/vllm-ascend/pull/27676)（vocab padding 抬高 selected rank）、[#27682](https://github.com/vllm-project/vllm-ascend/issues/27682)（MRV2 draft capture）、[#27718](https://github.com/vllm-project/vllm-ascend/issues/27718)（AscendStore TP 键 rank 失配）、[#27783](https://github.com/vllm-project/vllm-ascend/issues/27783)（layerwise pre-PUT fail-open）；[ops-transformer #10217](https://gitcode.com/cann/ops-transformer/issues/10217)（HiF4 Decode NaN 细节不足）、[#10207](https://gitcode.com/cann/ops-transformer/issues/10207)、[#10179](https://gitcode.com/cann/ops-transformer/issues/10179)、[#10181](https://gitcode.com/cann/ops-transformer/issues/10181)；[ops-nn #13544](https://gitcode.com/cann/ops-nn/issues/13544)、[#13574](https://gitcode.com/cann/ops-nn/issues/13574)、[#13584](https://gitcode.com/cann/ops-nn/issues/13584)、[#13589](https://gitcode.com/cann/ops-nn/issues/13589)、[#13590](https://gitcode.com/cann/ops-nn/issues/13590)、[#13606](https://gitcode.com/cann/ops-nn/issues/13606)；[vllm #76692](https://github.com/vllm-project/vllm/pull/76692)、[#76830](https://github.com/vllm-project/vllm/pull/76830)、[#76893](https://github.com/vllm-project/vllm/pull/76893)、[#76940](https://github.com/vllm-project/vllm/pull/76940)、[#76808](https://github.com/vllm-project/vllm/pull/76808)；[sglang #60335](https://github.com/sgl-project/sglang/pull/60335)；[flashinfer #11184](https://github.com/flashinfer-ai/flashinfer/issues/11184) 等，详见 R.24.3。
- **测试/构建盲区 IB.20：** [ops-transformer #10179](https://gitcode.com/cann/ops-transformer/issues/10179)（merge_proto fail-open）、[#10181](https://gitcode.com/cann/ops-transformer/issues/10181)（StemIndexer ERROR+PASS）、[ops-nn #13587](https://gitcode.com/cann/ops-nn/issues/13587)/[#13588](https://gitcode.com/cann/ops-nn/issues/13588)（ATK golden 溢出）、[ops-math #6504](https://gitcode.com/cann/ops-math/issues/6504)/[!9829](https://gitcode.com/cann/ops-math/pull/9829)（ReduceStdWithMean golden）、[cann/ge #1166](https://gitcode.com/cann/ge/issues/1166)（元数据解析尾字符静默截断）、[tt-metal #71182](https://github.com/tenstorrent/tt-metal/pull/71182)（comp_pcc 极小值假绿）等。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥）；`/rate_limit` core 余量 5000；21 次 Search 请求间隔 2.2 秒，全部 `HTTP 200`。全部查询带 `created:>=2026-12-15`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`；kwA=`(silent OR wrong OR incorrect OR corruption OR mismatch OR NaN)`，kwB=`("KV cache" OR quantization OR kernel OR SDC OR "bit flip" OR precision)`。逐组实际查询/分页状态：

| 仓库 | all total/实取（页） | kwA total/实取（页） | kwB total/实取（页） |
|---|---|---|---|
| vllm-project/vllm | 2546 / 200（2，未完） | 789 / 200（2，未完） | 1598 / 200（2，未完） |
| sgl-project/sglang | 2461 / 200（2，未完） | 765 / 200（2，未完） | 1547 / 200（2，未完） |
| huggingface/transformers | 231 / 200（2，未完） | 61 / 61（1，完整） | 55 / 55（1，完整） |
| NVIDIA/TensorRT-LLM | 569 / 200（2，未完） | 383 / 200（2，未完） | 386 / 200（2，未完） |
| triton-lang/triton | 123 / 123（2，完整） | 29 / 29（1，完整） | 64 / 64（1，完整） |
| tenstorrent/tt-metal | 1498 / 200（2，未完） | 481 / 200（2，未完） | 777 / 200（2，未完） |
| flashinfer-ai/flashinfer | 344 / 200（2，未完） | 164 / 164（2，完整） | 273 / 200（2，未完） |

三组查询去重后窗口内新建（created≥2026-12-21T23:00:22Z）821 条：vllm 232、sglang 215、tt-metal 209、TRT-LLM 97、flashinfer 34、triton 18、transformers 16。对高信号约 45 条深读正文，写入 16 条 GitHub 来源新条目（`INF-3113`–`INF-3128` 中的 16 条）并更新 `INF-3054`、`INF-0980`、`INF-1004`、`INF-2674`、`INF-1146` 关系。未覆盖：vllm/sglang/TRT-LLM/tt-metal/flashinfer 多数查询只取前 200 条（2 页）且 `has_more=true`，未逐条判定；大量 docs/perf/CI/refactor/CV/diffusion 仅标题筛除；部分候选只按索引/摘要判定。

- arXiv：3 组查询均有效返回（`curl -fsSL` 重定向正常）。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*，2026-10-13）；`"KV cache" AND "bit flip"` 返回 3 篇（*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 8 篇但主题为评测/其他领域。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 38 条（`INF-3091`–`INF-3128`，均 `pending_audit`）；修改既有 13 条（返工 `INF-3018/3056`，补证据/回访 `INF-0273/0274/0278/0980/1004/1931/2674/2757/2901/2931/3054`）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.24）、`catalog/blindspots.md`（IB.20）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok: true`，entries 3128，patterns 261，errors 0，warnings 105（既有模式层/字段提示）；`stats`：3128 条目，pending_audit 43（5 旧 + 38 新）。
- 未覆盖/局限：NPU 批次 `Ascend/pytorch`、`Ascend/torchair` pulls 分页未取全（`complete=false`，两仓 50/14 条新候选仅标题判定）；窗口内新建 922 条仅深读约 70 条；GitHub 七仓 821 条新建中多数查询受前 200 条分页限制，仅深读约 45 条；arXiv 仅摘要级；部分留观项缺任务级影响/根因闭合；监测签名/可注入性均未实测；修复 PR 多 open，未核实发布。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。
