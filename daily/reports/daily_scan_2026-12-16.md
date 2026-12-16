# 2026-12-16 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-15T22:00:22Z` – `2026-12-16T23:00:22Z`（cursor `2026-12-15T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261216T230022934222-gguhe1no`，`generated_at=2026-12-16T23:00:22Z`，`registry_hash=2f6422d0…`。22 个来源全部 `complete=true`、`failures=[]`；各仓窗口见第 2 节（多数 since `2026-12-15T23:30:22Z`，Ascend/torchair since `2026-12-14T22:00:22Z`）。候选总数 74,222，`inference_delta.jsonl` 3,396 条（726 issue + 2,670 PR），其中窗口内新建 1,039 条（311 issue + 728 PR），新建且关键词命中 674 条（167 issue + 507 PR）。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = 3ecb21dce236d6716c222f73103dd385ee70c726`。通过，未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；全部编目写入经 `tools/catalog_tool.py`。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 有 10 个 open todo（INF-2824、2847、2859、2850、2840、2852、2846 弱可检索；INF-2849、2862、2858 因果逆序）。已逐一核对原条目后修正 `effect.objects` 顺序或补充用户侧可观测表象词（未超出原文证据），10/10 已 `done-todo` 核销。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta issue | delta PR/MR | 窗口内新建 issue | 新建 PR | 关键词新建 | 状态/窗口 |
|---|---:|---:|---:|---:|---:|---|
| gitcode Ascend/pytorch | 60 | 337 | 42 | 120 | 111 | complete，since 12-15T23:30 |
| gitcode Ascend/op-plugin | 9 | 77 | 5 | 22 | 25 | complete |
| gitcode Ascend/torchair | 8 | 109 | 1 | 4 | 2 | complete，since 12-14T22:00 |
| gitcode cann/ops-transformer | 99 | 331 | 43 | 85 | 55 | complete |
| gitcode cann/ops-nn | 194 | 443 | 111 | 121 | 124 | complete |
| gitcode cann/ops-math | 109 | 200 | 23 | 43 | 41 | complete |
| gitcode cann/ge | 21 | 70 | 9 | 28 | 17 | complete |
| gitcode cann/runtime | 31 | 82 | 10 | 26 | 26 | complete |
| gitcode cann/hccl | 12 | 96 | 3 | 26 | 10 | complete |
| gitcode cann/hcomm | 27 | 105 | 13 | 21 | 21 | complete |
| gitcode mindspore/mindspore | 10 | 59 | 6 | 9 | 4 | complete |
| gitcode mindspore/mindformers | 2 | 10 | 0 | 1 | 0 | complete |
| gitcode Ascend/msprobe | 2 | 7 | 0 | 0 | 0 | complete |
| gitcode Ascend/mssanitizer | 3 | 7 | 1 | 3 | 4 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | 0 | 0 | complete（窗口无更新） |
| gitcode Ascend/msmodelslim | 14 | 19 | 3 | 2 | 2 | complete |
| github vllm-project/vllm-ascend | 88 | 625 | 29 | 191 | 204 | complete |
| github sgl-project/sgl-kernel-npu | 2 | 52 | 1 | 10 | 7 | complete |
| github triton-lang/triton-ascend | 35 | 41 | 11 | 16 | 21 | complete |

3,396 条增量中窗口内新建 1,039 条；对新建项按标题/关键词与高信号正文抽查，未逐条读完 1,039 条正文（GitCode/GitHub 增量含更新时间刷新项）。22 源本身无采集缺页；候选评估范围见第 7 节。

## 3. 本日新写入条目（34 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2870` | [cann/ops-math #6262](https://gitcode.com/cann/ops-math/issues/6262)（[PR !9514](https://gitcode.com/cann/ops-math/merge_requests/9514)） | aclnnAddLora 连续空适配器漏算（前 2 行 10 应 14）与 weightA/B 偏移 uint32 回绕到适配器 0（应 -92 得 164） |
| `INF-2871` | [cann/ops-nn #12956](https://gitcode.com/cann/ops-nn/issues/12956) | InplaceCelu 大 alpha 负区相消：alpha=1e10,x=-1 输出 0（应 -1），alpha=1e3,x=-1e-4 相对误差 19.2% |
| `INF-2872` | [cann/ops-nn #13008](https://gitcode.com/cann/ops-nn/issues/13008) | QuantMatmulV5 A8W4-INT MSD 把只读 x1 原地改写 4079/4096B，同地址二次调用 max diff 63.375 |
| `INF-2873` | [Ascend/pytorch #6911](https://gitcode.com/Ascend/pytorch/issues/6911) | 910B3 双卡 batch_isend_irecv 等完偶发收到全零或上一轮旧值，524288 元素全错；直接 HCCL/独立接口正常 |
| `INF-2874` | [Ascend/pytorch #6912](https://gitcode.com/Ascend/pytorch/issues/6912) | DVM 选列赋值丢失/归约提前读旧值：result[:,2]=-1 等返回全零，96 中 64 错 |
| `INF-2875` | [cann/ops-nn #12928](https://gitcode.com/cann/ops-nn/issues/12928) | sparse_segment_mean SIMT idx*innerSize 在 >2^32 元素时 uint32 回绕，读错行均值 |
| `INF-2876` | [cann/ops-nn #13018](https://gitcode.com/cann/ops-nn/issues/13018) | ForeachDivList 950PR RegBase 亚正常除数 FTZ，numel>=33 时 353 元素毁为 qNaN/+Inf；cross → TRN-0746 |
| `INF-2877` | [Ascend/pytorch #6926](https://gitcode.com/Ascend/pytorch/issues/6926) | NPU Inductor 动态归约用 size hint、persistent block size 无 guard_int，sum 静默错值 |
| `INF-2878` | [sgl-kernel-npu #1220](https://github.com/sgl-project/sgl-kernel-npu/issues/1220) | causal_conv1d_fn 混合 has_initial_state 批给 fresh 行多前置缓存后仍减 width-1，最终状态存成 [0,0,1] 而非 [2,3,4] |
| `INF-2879` | [triton-ascend #3931](https://github.com/triton-lang/triton-ascend/issues/3931) | tl.gather rank3-5 axis>=2 在显式 SIMD 选项下返回首行副本，24/32 错；simt_only 正常 |
| `INF-2880` | [triton-ascend #3944](https://github.com/triton-lang/triton-ascend/issues/3944) | SIMD 模式 tl.fma/libdevice.fma 两次舍入（应 -1.42e-14 得 0.0），FP32/FP16 受影响；var → INF-0173 |
| `INF-2881` | [triton-ascend #3951](https://github.com/triton-lang/triton-ascend/issues/3951) | triton-to-linalg 丢弃 load/store 转置索引置换，转置写回变成恒等（got==x） |
| `INF-2882` | [triton-ascend #3953](https://github.com/triton-lang/triton-ascend/issues/3953) | SIMT nextafter(1.0,0) 返回 0x3f7ffffe 而非相邻 0x3f7fffff，多组位型偏移 |
| `INF-2883` | [vllm-ascend PR #26535](https://github.com/vllm-project/vllm-ascend/pull/26535) | 4 处 MX scale loader 绕过 copy_weight_，uint8 参数拷入 E8M0/F4 时 255/256 编码被静默改坏 |
| `INF-2884` | [vllm-ascend PR #26448](https://github.com/vllm-project/vllm-ascend/pull/26448) | GDN 投机通用 mask 异步 H2D 复用 host 缓冲，连续批次 mask 与 CPU 参考不一致 |
| `INF-2885` | [vllm-ascend #26575](https://github.com/vllm-project/vllm-ascend/issues/26575)（[PR #26579](https://github.com/vllm-project/vllm-ascend/pull/26579)） | PCP≠DCP 时 block_idx 反推用错 pcp_size 得 [0,-1,1,0]，Python 负索引静默交换远端 KV 块 |
| `INF-2886` | [vllm-ascend PR #26410](https://github.com/vllm-project/vllm-ascend/pull/26410) | DeepSeek-V4 wo_a direct reload 搬移参数存储，已捕获 ACL decode graph 仍读旧权重 |
| `INF-2887` | [vllm-ascend PR #26536](https://github.com/vllm-project/vllm-ascend/pull/26536) | 非末级 PP rank 跳过 pool 后处理，chunked prefill pooling 的 num_computed_tokens 旧值污染 embedding |
| `INF-2888` | [transformers #52145](https://github.com/huggingface/transformers/issues/52145) | Bamba 缓存续写默认 position_ids 未加 past_seen_tokens，RoPE 相位重置，logits 差 1.96e-3 |
| `INF-2889` | [sglang #58652](https://github.com/sgl-project/sglang/issues/58652) | Qwen25/Trinity detector 闭合前缺换行时非流式返回 ('', [])，整条工具调用静默丢失 |
| `INF-2890` | [sglang #58646](https://github.com/sgl-project/sglang/issues/58646) | FalconH1 Mamba2 被默认 BREAKABLE prefill graph 捕获，step0 输出 0/12 匹配并出 NaN logprobs |
| `INF-2891` | [triton #13278](https://github.com/triton-lang/triton/issues/13278) | triton_kernels swiglu 硬编码 shape[-1] 为 stride_am，非连续视图读邻近内存 max_abs_diff 7.6 |
| `INF-2892` | [transformers #52146](https://github.com/huggingface/transformers/issues/52146) | MiniMaxCache 真实层型下 get_seq_length 恒 0，SDPA logits 差 1.38e-2，eager 形状 RuntimeError |
| `INF-2893` | [sglang #58650](https://github.com/sgl-project/sglang/issues/58650) | Llama32Detector 流式对 Python dict 工具调用丢 100% arguments（parameters=""），非流式正常 |
| `INF-2894` | [sglang #58726](https://github.com/sgl-project/sglang/issues/58726) | GDN packed_decode 把 sigmoid(b) 经 BF16 往返而 target_verify 保 FP32，输出仅 69.19% 一致，状态 99.9955% 不同 |
| `INF-2895` | [sglang #58762](https://github.com/sgl-project/sglang/issues/58762) | MLATokenToKVPoolFP4 注册 2 倍 stride、漏 kv_scale_buffer 并绕过校验，PD 解码输出 32 个换行 |
| `INF-2896` | [vllm #74846](https://github.com/vllm-project/vllm/issues/74846) | row_parallel_weight_loader 对超宽 checkpoint narrow 丢行无告警，模型继续 health=200 服务 |
| `INF-2897` | [vllm #74958](https://github.com/vllm-project/vllm/issues/74958) | GigaChat3ToolParser 分隔符跨 chunk 分片时原始标签/JSON 泄进 content 且 tool_calls 丢失 |
| `INF-2898` | [cann/ops-transformer #9962](https://gitcode.com/cann/ops-transformer/issues/9962) | FFNV2 GLU M*N2>2^32 时 outOffset uint32 截断，M=36M 末行漏写且 645568 低行被覆盖 |
| `INF-2899` | [cann/ops-transformer #9967](https://gitcode.com/cann/ops-transformer/issues/9967) | FFNV2 W8A16 MoE MSD 专家权重偏移 uint32 回绕，Expert128 读 Expert0 权重（应 6/10 得 2） |
| `INF-2900` | [cann/ops-transformer #9994](https://gitcode.com/cann/ops-transformer/issues/9994) | MlaPrologV3WeightNz 全量化零 tokenX 行 DynamicQuant 得 0 尺度，queryRopeOut 整行 NaN |
| `INF-2901` | [cann/ops-transformer #9983](https://gitcode.com/cann/ops-transformer/issues/9983) | GMM 系接口丢失视图步长/偏移，改变视图外填充值即让 GroupedMatmul 等输出由 4/128/32 变错 |
| `INF-2902` | [cann/ops-transformer #9965](https://gitcode.com/cann/ops-transformer/issues/9965) | RingAttentionUpdate 两侧 sum=3e38 相加溢成 Inf，out_attn 变 0（应 3）；零和/负 inf 全 NaN；混合 dtype 校验绕过 |
| `INF-2903` | [cann/ops-transformer #9969](https://gitcode.com/cann/ops-transformer/issues/9969) | AlltoAllvGroupedMatMul 33 专家+permuteOutFlag 时每卡 gmmY 尾 4 行（专家 32）未写，permuteOut 正确 |

## 4. 并入既有条目、证据补充、回访与勘误

- **并入既有条目/补充证据（不占新号）：**
  - [Ascend/pytorch #6900](https://gitcode.com/Ascend/pytorch/issues/6900)、[#6928](https://gitcode.com/Ascend/pytorch/issues/6928)、[!51840](https://gitcode.com/Ascend/pytorch/merge_requests/51840)、[!51887](https://gitcode.com/Ascend/pytorch/merge_requests/51887) → `INF-2553`（linearize 误改比较常量的 index_select/row0 新实例与修复）。
  - [triton-ascend #3940](https://github.com/triton-lang/triton-ascend/issues/3940)、[PR #3946](https://github.com/triton-lang/triton-ascend/pull/3946) → `INF-2668`（libdevice.ldexp 上游根因与 A5 SIMD 重写）。
  - [cann/ops-transformer #9961](https://gitcode.com/cann/ops-transformer/issues/9961) → `INF-2388`（ScatterPaKvCache Copy2Cache 偏移回绕）；[cann/ops-nn #13005](https://gitcode.com/cann/ops-nn/issues/13005) → `INF-2804`（ascend_quant_v2 310P 行切分对偶族）。
  - [vllm-ascend #26431](https://github.com/vllm-project/vllm-ascend/issues/26431)、[PR #26432](https://github.com/vllm-project/vllm-ascend/pull/26432) → `INF-0520`（Mooncake 空 Mamba 状态块发布键）；[vllm-ascend #26576](https://github.com/vllm-project/vllm-ascend/issues/26576) → `INF-2200`（PP/DP rank 布局错排）。
  - [tt-metal #69927](https://github.com/tenstorrent/tt-metal/issues/69927) → `INF-0244`（SDPA 显式 mask 时 K tile padding 泄漏）；[tt-metal #69930](https://github.com/tenstorrent/tt-metal/issues/69930) → `INF-2238`（SDPA decode cur_pos 后 inf/NaN 残块扩大至普通/分块/paged）。
  - [vllm #74844](https://github.com/vllm-project/vllm/issues/74844)、[PR #74855](https://github.com/vllm-project/vllm/pull/74855) → `INF-1006`（ParserEngine 非流式 deferred 正文丢失）；[op-plugin !6609](https://gitcode.com/Ascend/op-plugin/merge_requests/6609) → `INF-1473`；[op-plugin !6615](https://gitcode.com/Ascend/op-plugin/merge_requests/6615) → `INF-2190`。
- **旧来源轮巡（3 个 7 月条目，2026-12-16 复核）：**
  - [triton #11047](https://github.com/triton-lang/triton/issues/11047)（`INF-0009`）：当前 closed/completed（updated 2026-07-28，4 评论）；评论指向的 PR [#9497](https://github.com/triton-lang/triton/pull/9497) 实为 Revert（merged 2026-02-18，称集成后性能回归），修复未证实落地/发布。已补 note/证据/fix。
  - [TensorRT-LLM #16826](https://github.com/NVIDIA/TensorRT-LLM/issues/16826)（`INF-1287`）：closed/completed（updated 2026-07-28，2 评论）；维护者指向 PR [#16897](https://github.com/NVIDIA/TensorRT-LLM/pull/16897)（net_max_seq_len 用于准入），该 PR 已 merged 2026-07-28，发布未核实。
  - [sglang #32182](https://github.com/sgl-project/sglang/issues/32182)（`INF-0405`）：closed/completed（updated 2026-07-29，13 评论）；报告者确认 PR [#32396](https://github.com/sgl-project/sglang/pull/32396)（EAGLE fused top-k=1 处理 NaN）有效，该 PR 已 merged 2026-07-29，发布未核实。
- **近 7 日条目源更新：** 用本批全量数据对照近 7 日（12-09~12-15）条目 evidence，26 个来源 URL 今日有更新、涉及 22 个条目；重要状态变化 [cann/ops-transformer #9538](https://gitcode.com/cann/ops-transformer/issues/9538) / [PR !19854](https://gitcode.com/cann/ops-transformer/merge_requests/19854) → `INF-2755`：issue 已 closed、PR 已 merged（2026-12-16T07:33Z），已补 note 并更新 fix（发布未核实）。另 [cann/ops-nn #12866](https://gitcode.com/cann/ops-nn/issues/12866)（`INF-2806`）、[#12662](https://gitcode.com/cann/ops-nn/issues/12662)（`INF-2808`）、[#12796](https://gitcode.com/cann/ops-nn/issues/12796)（`INF-2813`）、[#12750](https://gitcode.com/cann/ops-nn/issues/12750)（`INF-2814`）、[cann/ops-math #6205](https://gitcode.com/cann/ops-math/issues/6205)（`INF-2842`）今日转为 closed，已补回访 note（修复/发布未核实）。其余如 `INF-2847` PR #3905、`INF-2827` PR #1203、`INF-2843` issue #6225/PR !9482 等仍 open，无新根因/发布证据。`INF-2840`/`2850`/`2859` 等昨日条目对应来源仍 open，无新状态。
- **返工单处理：** 10 个 todo 已按原文修正/补词并核销（见第 1 节）。

## 5. 拒收 / 留观

完整逐条记录见 `catalog/rejected.md` R.18（以下为全部判定摘要，均含完整规范 URL）；测试/校验假绿记入 `catalog/blindspots.md` IB.14。

- **训练域归口（不新建 INF-*）：** [Ascend/op-plugin #888](https://gitcode.com/Ascend/op-plugin/issues/888)（FP16 全局平均池化反向梯度全 0，训练库 TRN-0962 已收）、[!6603](https://gitcode.com/Ascend/op-plugin/merge_requests/6603)；[cann/ops-nn #12980](https://gitcode.com/cann/ops-nn/issues/12980)（CtcLossBackward）、[#12988](https://gitcode.com/cann/ops-nn/issues/12988)（MultilabelMarginLoss 重复标签掩码）；[mindspore #29903](https://gitcode.com/mindspore/mindspore/issues/29903)、[#29907](https://gitcode.com/mindspore/mindspore/issues/29907)、[#29908](https://gitcode.com/mindspore/mindspore/issues/29908)（MSAdapter 训练优化器/动量）。
- **留观（根因/影响未闭合或本轮未写入）：** [vllm-ascend #26547](https://github.com/vllm-project/vllm-ascend/issues/26547)（Qwen4 eager 乱码，根因未定位）、[op-plugin !6619](https://gitcode.com/Ascend/op-plugin/merge_requests/6619)（ChunkGatedDeltaRule 参数顺序，修前未实测）；[cann/ops-nn #13002](https://gitcode.com/cann/ops-nn/issues/13002)（IndexCopy 空 index 不写 out）、[#12997](https://gitcode.com/cann/ops-nn/issues/12997)（LayerNorm 950 精度失败缺细节）、[#12994](https://gitcode.com/cann/ops-nn/issues/12994) / [#13011](https://gitcode.com/cann/ops-nn/issues/13011)（仅 sanitizer，输出未证错）；[cann/ops-transformer #9955](https://gitcode.com/cann/ops-transformer/issues/9955)（1 ULP 不逐 bit）、[#9973](https://gitcode.com/cann/ops-transformer/issues/9973)（MegaMhc 13/96 精度失败细节不足）；[sglang #58649](https://github.com/sgl-project/sglang/issues/58649)、[#58766](https://github.com/sgl-project/sglang/issues/58766)、[#58767](https://github.com/sgl-project/sglang/issues/58767)、[#58769](https://github.com/sgl-project/sglang/issues/58769)（输出解析/停止串高信号但本轮未写）；[transformers #52171](https://github.com/huggingface/transformers/issues/52171)；[vllm #74837](https://github.com/vllm-project/vllm/issues/74837)、[#74858](https://github.com/vllm-project/vllm/issues/74858)、[#74906](https://github.com/vllm-project/vllm/issues/74906)；[triton #13287](https://github.com/triton-lang/triton/issues/13287)；[tt-metal #69933](https://github.com/tenstorrent/tt-metal/issues/69933)、[#69988](https://github.com/tenstorrent/tt-metal/issues/69988)、[#69926](https://github.com/tenstorrent/tt-metal/issues/69926)（证据已读，留待后续复核/专项）。
- **拒收/契约外或 fail-loud：** [cann/ops-nn #12953](https://gitcode.com/cann/ops-nn/issues/12953)（空 noise 应 161002，契约外）、[#12987](https://gitcode.com/cann/ops-nn/issues/12987)（GatherV2 标量+多 index 违约入参）、[#13015](https://gitcode.com/cann/ops-nn/issues/13015)（TopKTopPSampleV2 属性宽度/非法参数校验）、[#12933](https://gitcode.com/cann/ops-nn/issues/12933)（ConvDepthwise2d 非法 stride/padding）、[#12934](https://gitcode.com/cann/ops-nn/issues/12934) / [#13013](https://gitcode.com/cann/ops-nn/issues/13013)（>2^32 平面数返回 561103 fail-loud）；[cann/ops-transformer #9977](https://gitcode.com/cann/ops-transformer/issues/9977)（QLI padding 致 QSLI 校验 507011）、[#9975](https://gitcode.com/cann/ops-transformer/issues/9975)（A6 Combine 507011 fail-loud）；[transformers #52150](https://github.com/huggingface/transformers/issues/52150)（Quanto 跳过 3D MoE 权重，输出正确性未证，属配置/资源语义）。
- **盲区 IB.14：** [cann/ops-nn #12963](https://gitcode.com/cann/ops-nn/issues/12963)、[#12970](https://gitcode.com/cann/ops-nn/issues/12970)、[#12919](https://gitcode.com/cann/ops-nn/issues/12919)、[#12975](https://gitcode.com/cann/ops-nn/issues/12975)、[cann/ops-math #6260](https://gitcode.com/cann/ops-math/issues/6260)。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.2 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-09`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`：

| 仓库 | 全量窗口 total / 实取（页） | 关键词 A total / 实取 | 关键词 B total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 2131 / 200（2 页，未完） | 663 / 200（2 页，未完） | 1438 / 200（2 页，未完） |
| sgl-project/sglang | 2389 / 200（2 页，未完） | 1733 / 200（2 页，未完） | 1713 / 200（2 页，未完） |
| huggingface/transformers | 273 / 200（2 页，未完） | 52 / 52（完整） | 82 / 82（完整） |
| NVIDIA/TensorRT-LLM | 565 / 200（2 页，未完） | 342 / 200（2 页，未完） | 401 / 200（2 页，未完） |
| triton-lang/triton | 113 / 113（完整） | 21 / 21（完整） | 62 / 62（完整） |
| tenstorrent/tt-metal | 988 / 200（2 页，未完） | 280 / 200（2 页，未完） | 634 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 407 / 200（2 页，未完） | 127 / 127（完整） | 324 / 200（2 页，未完） |

- 七个仓库取回结果去重后 2,011 条，其中 cursor 后新出现 994 条（200 issue + 794 PR）；已对标题/关键词高信号候选读正文并写入 `INF-2888`–`INF-2897` 等及并入项，详见 R.18。未覆盖范围：除 transformers 关键词 A/B、triton 全部、flashinfer 关键词 A 外，其余全量/关键词结果均只取前 200 条（2 页），未取到的分页未逐条判定，不能宣称七仓完整枚举。
- arXiv：3 组查询均有效返回。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 5 篇但主题偏离（含华为 Ascend 大模型推理实测等）。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 34 条（`INF-2870`–`INF-2903`，pending_audit）；修改既有 30 条（`INF-0009/0244/0405/0520/1006/1287/1473/2190/2200/2238/2388/2553/2668/2755/2804/2806/2808/2813/2814/2824/2840/2842/2846/2847/2849/2850/2852/2858/2859/2862` 中实际涉及的条目及返工单条目）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.18）、`catalog/blindspots.md`（IB.14）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok=true`，`entries=2903`，`patterns=241`，`n_errors=0`，`n_warnings=85`，`pending_audit=34`。
- 未覆盖/局限：NPU 22 源采集完整（无失败页）；1,039 条窗口内新建候选仅做标题/关键词筛选和重点正文审阅，未逐条评估全部；GitHub 七仓多数查询只取前 200 条；arXiv 仅摘要级；部分留观项缺任务级影响实测。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。
