# 2026-12-15 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-14T22:00:22Z` – `2026-12-15T23:00:22Z`（cursor `2026-12-14T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261215T230022872933-okgj08eo`，`generated_at=2026-12-15T23:00:22Z`。**前置脚本 `fault_scan_npu_inference.sh` 实际退出码 2**：`collect.py` 因 `Ascend/torchair` pulls 分页总页数在遍历中变化（`FetchError: pagination totals changed during traversal`, endpoint=pulls, page=2, validated_pages=1, total_count=105, total_page=2）返回非零；批次已生成但 `complete=false`、`failures` 1 条。除该仓 pulls 第 2 页外，其余 21 个来源与 torchair issues 均 `complete=true`。候选索引 73,165 条；本窗口 `inference_delta.jsonl` 4,210 条（306 issue + 3,182 PR），其中窗口内新建 1,056 条（650 条带关键词命中）。**Ascend/torchair pulls 第 2 页（约 1 页增量）未取到，不能宣称该仓 PR 完整覆盖。**
- Git 前置：仓库 `/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = 46ab481e8935c4af07fb8718ede8133c3245b9ac`。通过，未做 pull/reset/force。
- 工作目录与规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；本轮所有编目写入均经 `tools/catalog_tool.py`。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 有 1 个 open todo（`INF-2818` 弱可检索，盲测查询「半精度核函数先减再求指数结果异常」）；已核对 #3864 原文并在 `effect.detail` 补充半精度 fp16 kernel、先减再求指数、异常错值等可观测表象词（未超出原文证据），已 `done-todo` 核销（1/1）。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | issue（delta） | PR/MR（delta） | 窗口内新建 | 状态 |
|---|---:|---:|---:|---|
| gitcode Ascend/pytorch | 153 | 261 | 79 | complete |
| gitcode Ascend/op-plugin | 48 | 82 | 15 | complete |
| gitcode Ascend/torchair | 5 | 101 | 7 | **不完整：pulls 第 2 页失败（total_page=2）** |
| gitcode cann/ops-transformer | 157 | 371 | 150 | complete |
| gitcode cann/ops-nn | 244 | 514 | 229 | complete |
| gitcode cann/ops-math | 141 | 292 | 138 | complete |
| gitcode cann/ge | 25 | 91 | 25 | complete |
| gitcode cann/runtime | 29 | 107 | 36 | complete |
| gitcode cann/hccl | 23 | 115 | 41 | complete |
| gitcode cann/hcomm | 35 | 148 | 46 | complete |
| gitcode mindspore/mindspore | 8 | 64 | 14 | complete |
| gitcode mindspore/mindformers | 1 | 10 | 2 | complete |
| gitcode Ascend/msprobe | 9 | 8 | 5 | complete |
| gitcode Ascend/mssanitizer | 3 | 2 | 2 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | complete（训练域，元数据抓取 29） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | complete（训练域，元数据抓取 47） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | complete（推理域，本窗口无更新） |
| gitcode Ascend/msmodelslim | 10 | 23 | 9 | complete |
| github vllm-project/vllm-ascend | 72 | 891 | 224 | complete |
| github sgl-project/sgl-kernel-npu | 0 | 24 | 4 | complete |
| github triton-lang/triton-ascend | 65 | 78 | 30 | complete |

4,210 条增量中，窗口内新建 1,056 条；对新建项按标题/关键词与高信号正文抽查，未逐条读完 4,210 条正文（GitCode 增量含更新时间刷新项，未当作窗口内新问题）。Ascend/torchair pulls 缺页见上；该仓 issue delta 5 条完整。

## 3. 本日新写入条目（30 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2840` | [cann/hcomm #1701](https://gitcode.com/cann/hcomm/issues/1701)（[#1699](https://gitcode.com/cann/hcomm/issues/1699)） | RoCE 单边写 HcclBatchPut 源在 device 时返回 success 但目标全零；H2D host 源正常，D2D/D2H 中招 |
| `INF-2841` | [cann/ops-math #6176](https://gitcode.com/cann/ops-math/issues/6176) | aclnnSum float32 N≥17 经 SplitToSumN 尾 16 路折叠：有限和溢成 ±Inf、Inf→NaN、1e8 相消归零；N≤16 正确 |
| `INF-2842` | [cann/ops-math #6205](https://gitcode.com/cann/ops-math/issues/6205) | ChunkCat 910B ≥33 张量非全对齐多块路径 UB 尾部未清零，补零位泄漏前序张量值（0→227.0 联动） |
| `INF-2843` | [cann/ops-math #6225](https://gitcode.com/cann/ops-math/issues/6225) / [#6233](https://gitcode.com/cann/ops-math/issues/6233) | aclnnSubs 非 RegBase PromoteTypeScalar 钉在 self dtype：int8-1000 按模回绕、fp16 alpha=2 溢出成 -inf |
| `INF-2844` | [cann/ops-nn PR #20446](https://gitcode.com/cann/ops-nn/pull/20446)（[#12894](https://gitcode.com/cann/ops-nn/issues/12894)） | RmsNorm arch35 非 2 次幂 D rstd 超差；全零输入+eps=2^-149 时 1/var 溢出出 NaN；修复后 215/215 |
| `INF-2845` | [cann/ops-nn PR #20449](https://gitcode.com/cann/ops-nn/pull/20449) | RmsNormHiF4Quant SplitD 主块漏平方累加 Σx 而非 Σx²，numCol>16384 rstd 错/NaN，y/scale 全失败（A6 arch92） |
| `INF-2846` | [cann/ops-transformer #9920](https://gitcode.com/cann/ops-transformer/issues/9920) | moe_token_permute_with_ep 未声明动态 UB，TPipe 运行期堆与 SIMT Data Cache 重叠 48KB；探针 10.5%~12.5% 静默错数 |
| `INF-2847` | [triton-ascend PR #3905](https://github.com/triton-lang/triton-ascend/pull/3905) | A5 丢弃 tl.div_rn/sqrt_rn 精确舍入：随机 65k lane 5942/9740 错，修复后 0；`cross` → TRN-0662 |
| `INF-2848` | [triton-ascend #3919](https://github.com/triton-lang/triton-ascend/issues/3919) | libdevice.remainder FP32 大输入余数越界/NaN（1e9,3=-29），小输入为 modulo 与文档 IEEE 不符；`cross` → TRN-0926 |
| `INF-2849` | [vllm-ascend #26365](https://github.com/vllm-project/vllm-ascend/issues/26365) | 310P encoder-only attention 全零压缩 mask 被 _npu_flash_attention_v3 按 64-token 因果处理，首块误差 1.0152 |
| `INF-2850` | [vllm-ascend #26366](https://github.com/vllm-project/vllm-ascend/issues/26366) | 310P chunk_gated_delta_rule_310 对最后若干行算错且多次运行不同，单序列≤2 chunk 精确 |
| `INF-2851` | [vllm-ascend #26207](https://github.com/vllm-project/vllm-ascend/issues/26207) | Mooncake 整块 KV 读把 7/0 字节当成功命中，不校验对象大小与目标 span；修复 PR #26212 |
| `INF-2852` | [vllm-ascend PR #26241](https://github.com/vllm-project/vllm-ascend/pull/26241) / [#26313](https://github.com/vllm-project/vllm-ascend/pull/26313) | MRV2 六个采样/logprob kernel 与 grammar bitmask 的 logits 行偏移 int32 溢出（vocab 151936 时约 14k token 触发） |
| `INF-2853` | [vllm-ascend PR #26216](https://github.com/vllm-project/vllm-ascend/pull/26216) | 310P 分块 prefill 丢弃行仍抽样，推进 seeded RNG 致首 token 随 chunk 改变；批内 MTP draft 同触发 |
| `INF-2854` | [sgl-kernel-npu PR #1208](https://github.com/sgl-project/sgl-kernel-npu/pull/1208) | MiniMax prefill indexer 用 packed Q 行号比 request-local key 位置：有缓存前缀丢可见 key、打包批暴露未来 key |
| `INF-2855` | [sgl-kernel-npu PR #1209](https://github.com/sgl-project/sgl-kernel-npu/pull/1209) | MiniMax 融合 decode TopK 耗尽后重复选 block 0，softmax 权重偏（A3 0.9375 vs 0.5）；GSM8K 89.31%→95.75% |
| `INF-2856` | [sglang PR #58362](https://github.com/sgl-project/sglang/pull/58362) | SGLang NPU MoE softmax 快路径忽略 routed_scaling_factor（2.5 倍偏小），下游因 fused 标记跳过缩放 |
| `INF-2857` | [sglang PR #58454](https://github.com/sgl-project/sglang/pull/58454) | SGLang torch_native 忽略 Gemma2 attn_logit_softcapping，贪心 56/70→70/70；`var` → INF-2157 |
| `INF-2858` | [sglang PR #58435](https://github.com/sgl-project/sglang/pull/58435) | SGLang torch_native 对 DECODER_BIDIRECTIONAL 仍因果掩码，EmbeddingGemma 余弦最低 0.409→0.99999994；`var` → INF-0869 |
| `INF-2859` | [transformers #52103](https://github.com/huggingface/transformers/issues/52103) | Qwen2-VL/Qwen2.5-VL eager 注意力在 bf16/fp16 下算分数：bf16 权重误差 0.5、fp16 全 NaN；sdpa 正常 |
| `INF-2860` | [transformers PR #52100](https://github.com/huggingface/transformers/pull/52100) | MiniCPM-V 4.7 视觉帧分组把 newline 当结构标记，换行被吞进帧致 T/H 位置前移 1~2 |
| `INF-2861` | [TensorRT-LLM #24075](https://github.com/NVIDIA/TensorRT-LLM/issues/24075) | LoraManager 忽略 adapter_config.json 的 alpha_pattern，按全局 lora_alpha 缩放（q_proj 差 2 倍）；`var` → INF-1163 |
| `INF-2862` | [vllm PR #74588](https://github.com/vllm-project/vllm/pull/74588) | 概率投机拒绝采样遇 NaN 草稿 logits：min(NaN,0)=0 接受、tail 吞 NaN、重采样 ratio=NaN 塌 token 0 |
| `INF-2863` | [vllm PR #74571](https://github.com/vllm-project/vllm/pull/74571) | beam search 未传递 stop_token_ids，请求越过停止 token 继续生成到 length |
| `INF-2864` | [tt-metal PR #69745](https://github.com/tenstorrent/tt-metal/pull/69745) | 1D 多播 matmul interleaved 权重+L1 WIDTH_SHARDED bias 多块/worker 时 BIAS_DFB 回卷错块，PCC 0.9983 max_diff 3.0 |
| `INF-2865` | [tt-metal PR #69727](https://github.com/tenstorrent/tt-metal/pull/69727) | WH/BH A2D datacopy bf16→32 位 Dst 用 ELWADD：-0→+0、NaN→inf、次正规冲零，3325/65536 位型不保真 |
| `INF-2866` | [tt-metal #69720](https://github.com/tenstorrent/tt-metal/issues/69720) | 行主序 eltwise 写 shard 宽度大于逻辑行的 HEIGHT_SHARDED 输出，BH 64B 对齐下第 2 行起错值 |
| `INF-2867` | [tt-metal PR #69819](https://github.com/tenstorrent/tt-metal/pull/69819) | BH silu/swish/swiglu 对 x∈[-91.9,-87.34] 因 sigmoid 次正规被冲零而输出 0（应非零正常值） |
| `INF-2868` | [tt-metal #69854](https://github.com/tenstorrent/tt-metal/issues/69854) | nlp_create_qkv_heads float32 + transpose_k_heads=True 的 K 经 SrcA 按 TF32 读取，低 13 位尾数清零 |
| `INF-2869` | [tt-metal #69855](https://github.com/tenstorrent/tt-metal/issues/69855) | rotate_half float32 取反半用 bf16 标量矩阵乘实现，后半 1024/1024 值降为 bf16 精度（最大相对 0.77%） |

## 4. 并入既有条目、证据补充与来源回访

- **同机制并入/补证（不占新号）：**
  - [cann/ops-nn #12866](https://gitcode.com/cann/ops-nn/issues/12866) + [PR #20400](https://gitcode.com/cann/ops-nn/pull/20400) → `INF-2806`（single_layer_lstm：Inf 补齐通道 NaN 与既有机制同，另补 fp16/bf16 溢出与 fp32 双偏置顺序；PR 20400 修复）。
  - [Ascend/pytorch PR #51776](https://gitcode.com/Ascend/pytorch/pull/51776) → `INF-2766`（A5 POINTWISE 静态启动器滚动重放使原地算子重复写，PR 让 POINTWISE 改走动态 launcher；更新 fix）。
  - [cann/ops-transformer PR !19854](https://gitcode.com/cann/ops-transformer/merge_requests/19854) → `INF-2755`（ScatterPaKvCache 非连续视图 ACLNN 分流错误，910B3 ND 11/36→36/36）。
  - [triton-ascend #3913](https://github.com/triton-lang/triton-ascend/issues/3913) → `INF-2611`（fp16/bf16 libdevice asinh/acosh/hypot 溢出与 acos dtype 同族）。
  - [tt-metal #69761](https://github.com/tenstorrent/tt-metal/issues/69761) → `INF-0101`（log_sigmoid 三段近似仍为当前 main，fp32 可达 4e5 ULP / 3.6% 偏差）。
  - [flashinfer PR #10900](https://github.com/flashinfer-ai/flashinfer/pull/10900) → `INF-2531`（SM90 GDN prefill tail/prefix_lens NaN 污染，同机制扩展到 SM90/CP）。
  - `INF-2818` 按返工单补 `effect.detail` 检索词（半精度 fp16 kernel、先减再求指数、异常错值）。
- **旧来源回访（4 个）：**
  - [vllm #53850](https://github.com/vllm-project/vllm/issues/53850)（`INF-0955`）：当前 closed/completed（updated 2026-08-26，0 评论）；已补 note 与 mitigation.fix（修复是否发布未核实）。
  - [vllm #52627](https://github.com/vllm-project/vllm/issues/52627)（`INF-0500`）：仍 open（updated 2026-09-07，8 评论），未见新根因确认/修复。
  - [sgl-kernel-npu #709](https://github.com/sgl-project/sgl-kernel-npu/issues/709)（`INF-1613`）：仍 open（updated 2026-08-16，0 评论），无新证据。
  - [tt-metal #54006](https://github.com/tenstorrent/tt-metal/issues/54006)（`INF-0100`）：仍 open（updated 2026-09-15，1 评论），无新证据。

## 5. 拒收 / 留观（详见 `catalog/rejected.md` R.17 与 `blindspots.md` IB.13）

- **训练域归口（不新建 `INF-*`）：** [cann/ops-transformer #9945](https://gitcode.com/cann/ops-transformer/issues/9945)（KL loss 1e-8 截断）、[cann/ops-nn #12894](https://gitcode.com/cann/ops-nn/issues/12894) 的 RmsNormGrad 部分（[PR #20447](https://gitcode.com/cann/ops-nn/pull/20447)）、[cann/ops-nn #12828](https://gitcode.com/cann/ops-nn/issues/12828)（ApplyAdamV2）、[#12829](https://gitcode.com/cann/ops-nn/issues/12829)（ChamferDistanceBackward）、[#12830](https://gitcode.com/cann/ops-nn/issues/12830)（FakeQuant 次正规 scale）、[#12849](https://gitcode.com/cann/ops-nn/issues/12849)（ForeachAddcdivList）、[#12850](https://gitcode.com/cann/ops-nn/issues/12850)（ApplyAdamWQuant）、[#12886](https://gitcode.com/cann/ops-nn/issues/12886)（EmbeddingHashTableApplyAdamW）、[cann/ops-transformer #9926](https://gitcode.com/cann/ops-transformer/issues/9926)（SparseFlashAttentionGrad）、[mindspore #29901](https://gitcode.com/mindspore/mindspore/issues/29901) / [#29902](https://gitcode.com/mindspore/mindspore/issues/29902)（MSAdapter 反向）等。
- **留观：** [cann/ops-math #6206](https://gitcode.com/cann/ops-math/issues/6206)（Dropout keep_prob：910B +1 ULP，arch35 仅源码仿真）、[#6229](https://gitcode.com/cann/ops-math/issues/6229)（TopKV2 sorted=False 超大 N/K）、[#6227](https://gitcode.com/cann/ops-math/issues/6227)（Rsubs 复数）、[#6207](https://gitcode.com/cann/ops-math/issues/6207) / [#6208](https://gitcode.com/cann/ops-math/issues/6208)（Asin/Atan 2^-126）；[cann/ops-nn #12833](https://gitcode.com/cann/ops-nn/issues/12833)（Celu 次正规 alpha）、[#12895](https://gitcode.com/cann/ops-nn/issues/12895)（clipped_swiglu 静态）、[#12871](https://gitcode.com/cann/ops-nn/issues/12871)（fused_add_rms_norm epsilon）；[cann/ops-transformer #9941](https://gitcode.com/cann/ops-transformer/issues/9941)（ffn_worker_batching 静态）、[#9953](https://gitcode.com/cann/ops-transformer/issues/9953)（NormRopeConcat 静态）；[triton-ascend #3898](https://github.com/triton-lang/triton-ascend/issues/3898)（编译挂起）、[#3914](https://github.com/triton-lang/triton-ascend/issues/3914) / [#3916](https://github.com/triton-lang/triton-ascend/issues/3916) / [#3917](https://github.com/triton-lang/triton-ascend/issues/3917)；[vllm-ascend #26189](https://github.com/vllm-project/vllm-ascend/issues/26189)（lookup/save 竞态）、[#26200](https://github.com/vllm-project/vllm-ascend/issues/26200)（num_spec>7 接受率 0）、[#26245](https://github.com/vllm-project/vllm-ascend/pull/26245) 等；[sglang #58255](https://github.com/sgl-project/sglang/issues/58255) / [#58451](https://github.com/sgl-project/sglang/issues/58451) / [#58450](https://github.com/sgl-project/sglang/issues/58450) / [#58443](https://github.com/sgl-project/sglang/issues/58443) / [#58452](https://github.com/sgl-project/sglang/pull/58452) / [#58463](https://github.com/sgl-project/sglang/issues/58463)；[flashinfer #10876](https://github.com/flashinfer-ai/flashinfer/issues/10876)（源码阅读未上板）、[#10907](https://github.com/flashinfer-ai/flashinfer/issues/10907)；[vllm #74612](https://github.com/vllm-project/vllm/issues/74612) / [#74605](https://github.com/vllm-project/vllm/issues/74605) / [#74595](https://github.com/vllm-project/vllm/pull/74595)；TensorRT-LLM/vllm 的 int32 偏移溢出批（#23959/#23965/#23976/#23978/#23979/#23983/#23985/#23986 与 #74394/#74395/#74401/#74402）沿用 2026-12-14 留观并记录本轮修复 PR；[tt-metal #69716](https://github.com/tenstorrent/tt-metal/issues/69716) / [#69790](https://github.com/tenstorrent/tt-metal/issues/69790) / [#69792](https://github.com/tenstorrent/tt-metal/issues/69792) / [#69842](https://github.com/tenstorrent/tt-metal/issues/69842) / [#69844](https://github.com/tenstorrent/tt-metal/issues/69844) / [#69851](https://github.com/tenstorrent/tt-metal/issues/69851) / [#69852](https://github.com/tenstorrent/tt-metal/issues/69852) 等。
- **拒收/fail-loud/GIGO：** [cann/ops-transformer #9940](https://gitcode.com/cann/ops-transformer/issues/9940)（QuantFlashAttn 未绑定 UB 地址 507015/341）、[cann/ops-nn #12906](https://gitcode.com/cann/ops-nn/issues/12906) 等 OPTIONAL 空指针、[#12826](https://gitcode.com/cann/ops-nn/issues/12826)（Sort 崩溃）、[#12868](https://gitcode.com/cann/ops-nn/issues/12868)（index==shape 契约外越界写）、[cann/ops-math #6197](https://gitcode.com/cann/ops-math/issues/6197) 等 CoalesceSparse 契约外、[Ascend/pytorch #6885](https://gitcode.com/Ascend/pytorch/issues/6885)（flex_attention lowering 编译失败）、[Ascend/torchair #1138](https://gitcode.com/Ascend/torchair/issues/1138)（多流编译异常）、[vllm-ascend #26175](https://github.com/vllm-project/vllm-ascend/issues/26175) / [#26330](https://github.com/vllm-project/vllm-ascend/issues/26330) / [#26226](https://github.com/vllm-project/vllm-ascend/issues/26226) 等。
- 盲区 `IB.13`：`Ascend/msprobe #763`（nan_check 只认 out 参数名，DeepGEMM d 输出漏检）、`cann/ops-transformer #9905` / `#9936`（CPU 参考整行补算/空行统计 false red + TTK 种子未传 RNG）、`tenstorrent/tt-metal #69761`（测试按宽松容差把 log_sigmoid 大误差写成预期）。

## 6. GitHub 七仓与 arXiv（原范围，不取消）

已认证（`GITHUB_TOKEN` 来自 profile `.env`，未回显），全部 Search 请求带 `created:>=2026-12-08`（`date -u -d '7 days ago' +%F`），请求间隔 ≥2.3 秒。实际结果：

| 仓库 | 全量窗口检索 total / 实取（页） | 关键词 A（silent/corruption/precision/NaN/incorrect/accuracy） | 关键词 B（KV/quant/logprob/kernel/mismatch） |
|---|---|---|---|
| vllm-project/vllm | 2161 / 200（2 页，未完） | 675 / 200（2 页，未完） | 1456 / 200（2 页，未完） |
| sgl-project/sglang | 2427 / 200（2 页，未完） | 1759 / 200（2 页，未完） | 1769 / 200（2 页，未完） |
| huggingface/transformers | 269 / 200（2 页，未完） | 48 / 48（完整） | 83 / 83（完整） |
| NVIDIA/TensorRT-LLM | 568 / 200（2 页，未完） | 352 / 200（2 页，未完） | 389 / 200（2 页，未完） |
| triton-lang/triton | 106 / 106（完整） | 19 / 19（完整） | 58 / 58（完整） |
| tenstorrent/tt-metal | 999 / 200（2 页，未完） | 277 / 200（2 页，未完） | 663 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 413 / 200（2 页，未完） | 123 / 123（完整） | 327 / 200（2 页，未完） |

- 未覆盖范围：六个大仓的全量窗口结果与大多数关键词结果只取前 200 条（transformers 关键词 A/B、triton 全部、flashinfer 关键词 A 完整）；未取到的分页未逐条判定，不能宣称七仓完整枚举。已从取回结果中筛出窗口内（≥2026-12-14T22:00:22Z）852 条去重 issue/PR，对其中高信号条目读取正文/评论并判定，新增 `INF-2856`–`INF-2869` 及并入/留观项（详见上表与 R.17）。
- arXiv：3 组查询中首组 `silent data corruption + inference` 返回 429，改用 `SDC AND "LLM inference"` 重试成功（1 篇 *Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 5 篇但主题偏离。仅作背景记录，未因此新增论文类条目。

## 7. 视图、校验与 Git

- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok=true`、`entries=2869`、`patterns=240`、`n_errors=0`、`n_warnings=84`、`pending_audit=32`。
- 本轮变更文件：新增 `catalog/entries/INF-2840.yaml`–`INF-2869.yaml`，修改 `catalog/entries/INF-0100/0101/0500/0955/1613/2531/2611/2755/2766/2806/2818.yaml`、`catalog/id_registry.tsv`、`catalog/rejected.md`、`catalog/blindspots.md`、`views/*`、本日报。
- 未覆盖/局限：NPU 22 源中 Ascend/torchair pulls 第 2 页缺失；4,210 条增量只做标题/关键词筛选与重点正文审阅，未逐条评估全部；GitHub 七仓分页未取全；arXiv 首组查询 429 后改写重试，仅题目摘要检索未做全文核验。以上缺口不表述为“无新发现”。
