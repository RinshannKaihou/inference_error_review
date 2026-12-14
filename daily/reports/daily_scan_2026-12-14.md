# 2026-12-14 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-13T22:00:22Z` – `2026-12-14T23:00:22Z`（cursor `2026-12-13T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261214T230022874682-sog75czq`，`generated_at=2026-12-14T23:00:22Z`；`complete=true`、`failures=[]`、22 个来源全部 `complete=true`。候选索引 72,101 条，本窗口 `inference_delta.jsonl` 4,005 条（窗口内新建 1,400 条；2,561 条带关键词命中）。
- Git 前置：仓库 `/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = 6d4759a091564696f83b5b7e5749af6cc62e8319`。通过，未做 pull/reset/force。
- 工作目录与规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；本轮所有编目写入均经 `tools/catalog_tool.py`。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 有 7 个 open todo（`INF-2810` 因果逆序；`INF-2798/2803/2806/2800/2809/2802` 弱可检索）；已核对原文并经 `catalog_tool.py update` 修正/补充 `effect.objects`/`effect.detail`，逐条 `done-todo` 核销（7/7）。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | issue（delta） | PR/MR（delta） | 抓取 | 状态 |
|---|---:|---:|---:|---|
| gitcode Ascend/pytorch | 87 | 278 | 365 | complete |
| gitcode Ascend/op-plugin | 23 | 85 | 108 | complete |
| gitcode Ascend/torchair | 9 | 106 | 114 | complete |
| gitcode cann/ops-transformer | 170 | 427 | 597 | complete |
| gitcode cann/ops-nn | 284 | 702 | 986 | complete |
| gitcode cann/ops-math | 107 | 199 | 306 | complete |
| gitcode cann/ge | 48 | 107 | 155 | complete |
| gitcode cann/runtime | 27 | 99 | 126 | complete |
| gitcode cann/hccl | 24 | 110 | 134 | complete |
| gitcode cann/hcomm | 33 | 130 | 163 | complete |
| gitcode mindspore/mindspore | 11 | 58 | 69 | complete |
| gitcode mindspore/mindformers | 3 | 5 | 8 | complete |
| gitcode Ascend/msprobe | 5 | 4 | 9 | complete |
| gitcode Ascend/mssanitizer | 7 | 4 | 11 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 14 | complete（训练域，元数据抓取） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 26 | complete（训练域，元数据抓取） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | complete（推理域，本窗口无更新） |
| gitcode Ascend/msmodelslim | 10 | 20 | 30 | complete |
| github vllm-project/vllm-ascend | 77 | 625 | 702 | complete |
| github sgl-project/sgl-kernel-npu | 0 | 31 | 31 | complete |
| github triton-lang/triton-ascend | 35 | 55 | 90 | complete |

22 源的 issue/PR 列表接口、时间过滤、分页与总数校验均通过，未见分页缺失或 API 失败。`delta_candidates` 与 `scope_window` 直接取自前置摘要。4,005 条增量中，窗口内新建 1,400 条；对新建项按标题/关键词与正文抽查，未逐条读完 4,005 条正文（GitCode 增量含同步时间刷新项，未当作窗口内新问题）。

## 3. 本日新写入条目（29 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2811` | [cann/ops-nn #12808](https://gitcode.com/cann/ops-nn/issues/12808) | A2 AddRmsNorm 返回 BF16 残差但归一化仍用舍入前 FP32 和，半间隔输入主输出/rstd 与按返回残差重算不一致；`var` → `INF-1485` |
| `INF-2812` | [cann/ops-nn #12812](https://gitcode.com/cann/ops-nn/issues/12812) | Softmax 指定 FP32 输出仍先在 FP16 算概率，尾部小概率下溢为 0；48 组中 46 组不同 |
| `INF-2813` | [cann/ops-nn #12796](https://gitcode.com/cann/ops-nn/issues/12796) | 950PR fp16 FusedMatmul relu 仅 1/64 输出块执行，其余直接写出负值（8,257,536/8,388,608） |
| `INF-2814` | [cann/ops-nn #12750](https://gitcode.com/cann/ops-nn/issues/12750) | 3510 aclnnMatmul 非连续 slice 同时切 M/K 未拒绝，跳过 M 对齐约束致精度错误；修复 PR !20252 |
| `INF-2815` | [cann/ops-nn #12771](https://gitcode.com/cann/ops-nn/issues/12771) | scatter_nd arch35 indices UB 队列只多留 +=2，错位 tile 越界写相邻 inQueX 污染 x，常规 shape 94%–99% 失败 |
| `INF-2816` | [Ascend/pytorch #6877](https://gitcode.com/Ascend/pytorch/issues/6877) | NPUGraph 捕获 FIA 省略 actual_seq_lengths_kv，回放更新被忽略，始终按容量全长计算 |
| `INF-2817` | [Ascend/op-plugin #898](https://gitcode.com/Ascend/op-plugin/issues/898) | npu_anti_quant 把 INT4 打包视图的 INT32 单位 storage_offset 当 INT4 元素用，连续切片读错行；`var` → `INF-2695` |
| `INF-2818` | [triton-ascend #3864](https://github.com/triton-lang/triton-ascend/issues/3864) | fp16 sub+exp 融成 vexpdif，exp/sinh/cosh/expm1(x-y) 全元素垃圾值（含负 cosh/NaN） |
| `INF-2819` | [cann/ops-nn #12814](https://gitcode.com/cann/ops-nn/issues/12814) | WQBMMV2 转置 INT4 权重 K 补齐覆盖完整量化组时错值：3,140 组中 544 组错、536,663 元素 |
| `INF-2820` | [cann/ops-transformer #9896](https://gitcode.com/cann/ops-transformer/issues/9896) | KvQuantSparseFA arch22 部分有效块/逆序索引截断尾部有效 token，误差比 FP64 基准大 364×；修复 PR !19792 |
| `INF-2821` | [cann/ops-transformer #9872](https://gitcode.com/cann/ops-transformer/issues/9872) | NormRopeConcat seq×headDim≥2^32 时 uint32 行号回绕，tail 读到首段 rope_cos，max|diff|=1.0 |
| `INF-2822` | [Ascend/pytorch #51649](https://gitcode.com/Ascend/pytorch/issues/51649)（[#6811](https://gitcode.com/Ascend/pytorch/issues/6811)） | Inductor 标量累加器 layout 态发射对宽秩/转置 load 错值、1-row/退化 split 崩溃；`cross` → `TRN-0917` |
| `INF-2823` | [triton-ascend #3873](https://github.com/triton-lang/triton-ascend/issues/3873) | compile_mode=simt_only 下 rank≥3 批量 tl.dot 错值/全零，带 acc 时 dot 贡献 0；修复 PR #3878 |
| `INF-2824` | [triton-ascend #3870](https://github.com/triton-lang/triton-ascend/issues/3870) | 两条 stride-2 masked store 合并宽度 2×BLOCK，BLOCK>cols/2 时偶数半边漏写 |
| `INF-2825` | [triton-ascend #3881](https://github.com/triton-lang/triton-ascend/issues/3881) | libdevice.ll2float_* 向量化把 int64 当两个 32 位 lane，N≥2 后半车道损坏 |
| `INF-2826` | [sgl-kernel-npu PR #1204](https://github.com/sgl-project/sgl-kernel-npu/pull/1204) | sinks_attention page_num 越读 block_tables、K/V 未掩码 NaN 污染输出、页偏移 int32 溢出 |
| `INF-2827` | [sgl-kernel-npu PR #1203](https://github.com/sgl-project/sgl-kernel-npu/pull/1203) | chunk_local_cumsum head_first 二次转置 (2,0,1) 非对合，head/chunk 全错排 |
| `INF-2828` | [sgl-kernel-npu PR #1205](https://github.com/sgl-project/sgl-kernel-npu/pull/1205) | sgemmv_shrink 多切片 blockDim 少算，ragged tail 输出切片永久未写；修复后 97→99 |
| `INF-2829` | [sgl-kernel-npu PR #1200](https://github.com/sgl-project/sgl-kernel-npu/pull/1200) | chunk_delta_h 等长批 gate 指针漏乘 H，B>1 读错 batch/head；`var` → `INF-1613` |
| `INF-2830` | [vllm-ascend #26094](https://github.com/vllm-project/vllm-ascend/issues/26094) | NoPE SFA 短 prefill 裁剪后与 token-sharded O-proj 行数错配：形状报错或静默广播留未初始化槽；修复 PR #26114 |
| `INF-2831` | [vllm-ascend PR #25970](https://github.com/vllm-project/vllm-ascend/pull/25970)（[#25971](https://github.com/vllm-project/vllm-ascend/pull/25971)） | KDA Verify 记录以 BF16 舍入致长投机准确率下降（AIME25 77/90→87/90） |
| `INF-2832` | [vllm PR #74098](https://github.com/vllm-project/vllm/pull/74098) | indexer_k_quant_and_cache fp16 按位模式算 scale（randn 得 128），小 K 全量化为 0 |
| `INF-2833` | [vllm #74155](https://github.com/vllm-project/vllm/issues/74155) | ShardedStateLoader 加载 TP8→TP1 分片只写 1/8 行，其余 7/8 静默保持初始化值 |
| `INF-2834` | [vllm #74385](https://github.com/vllm-project/vllm/issues/74385) | 值依赖排序 chat template 二次渲染顺序不同，prompt_embeds 位置互换且不报错 |
| `INF-2835` | [vllm #74388](https://github.com/vllm-project/vllm/issues/74388) | 投机 padding 把新 1-token prompt 补 -1 占位并送入 prefill，污染 GDN 循环状态 |
| `INF-2836` | [sglang PR #58141](https://github.com/sgl-project/sglang/pull/58141) | extend_attention unified 零分母写 NaN；xai_temperature_len 公式错（H100 误差 2.096→0.0049） |
| `INF-2837` | [TensorRT-LLM #23907](https://github.com/NVIDIA/TensorRT-LLM/issues/23907) | Qwen3 tool parser 把带 name 字段的普通裸 JSON 当未声明工具调用，content 丢失；修复 PR #23908 |
| `INF-2838` | [triton #13269](https://github.com/triton-lang/triton/issues/13269) | gfx950 tl.dot_scaled e2m1 BK=1024 静默错值（rel=inf/0.999），BK≤512 bit-exact |
| `INF-2839` | [sglang #58113](https://github.com/sgl-project/sglang/issues/58113) | per-tensor FP8 融合 q/k/v、gate/up 按组内最大 scale 二次量化丢精度；`var` → `INF-0699` |

关键链接与验证引用：`INF-2811` 的 A2 复现形状 `[49,4096]`；`INF-2813` 为 4096³ fp16 relu；`INF-2820` 最小 FP16 探针误差 0.04039；`INF-2832` scale 错值 128；`INF-2836` H100 最大绝对误差 2.096623→0.004937；`INF-2838` gfx950 MI350X。

## 4. 并入既有条目、证据补充与回访勘误

- **并入同机制（不占新号）：** [cann/ops-transformer #9892](https://gitcode.com/cann/ops-transformer/issues/9892) + [PR !19768](https://gitcode.com/cann/ops-transformer/merge_requests/19768) → `INF-1401`（PoolKeyIndexer PA_BBND 4GiB 分页地址 uint32 回绕；PR 明确复用 !13938 方案）；[Ascend/op-plugin #896](https://gitcode.com/Ascend/op-plugin/issues/896) → `INF-2190`（SDPA 单查询 S=1 全遮行仍输出 1.0）；[Ascend/op-plugin #892](https://gitcode.com/Ascend/op-plugin/issues/892) → `INF-1473`（cumsum fp16 累加）；[cann/ops-nn #12813](https://gitcode.com/cann/ops-nn/issues/12813) → `INF-2106`（ScaledMaskedSoftmax fp16 scale）；[cann/ops-nn #12810](https://gitcode.com/cann/ops-nn/issues/12810) → `INF-2203`（GroupNorm 大均值小方差）；[cann/ops-nn #12662](https://gitcode.com/cann/ops-nn/issues/12662)、[#12661](https://gitcode.com/cann/ops-nn/issues/12661) → `INF-2808`（BMM 广播折叠）；[cann/ops-nn #12743](https://gitcode.com/cann/ops-nn/issues/12743) → `INF-2806`（LSTM Inf/溢出 NaN）；[vllm-ascend PR #26003](https://github.com/vllm-project/vllm-ascend/pull/26003) → `INF-2250`（310P MRV2 logprobs_mode）；[vllm-ascend PR #25996](https://github.com/vllm-project/vllm-ascend/pull/25996) → `INF-1931`（LoRA BGMV/SGMV slice/stride/尾部丢更新）。
- **旧来源回访勘误：**
  - [NVIDIA/TensorRT-LLM PR #17476](https://github.com/NVIDIA/TensorRT-LLM/pull/17476)（`INF-0699`）：已 **closed**（2026-10-03 更新），标题改为 “Load static FP8 Cosmos3 Nano/Super checkpoints without re-quantizing them”；发布版本未核实，已补 `mitigation.fix` 与 notes。
  - [cann/ops-transformer #6221](https://gitcode.com/cann/ops-transformer/issues/6221)（`INF-1401`）：已 **closed**（2026-11-11 更新），维护评论确认 PR #13938、#15304 修复 LI/LI v2/QLI v2；本轮补入 #9892/!19768 证据并更新 fix 字段（发布版本未核实）。
  - [Ascend/op-plugin #642](https://gitcode.com/Ascend/op-plugin/issues/642)（`INF-2190`）：已 **closed**（2026-11-18 更新，16 条评论）；评论记录经典 910 系也复现 bool 全遮行 maxabs 0.303、bool 与加性掩码差 1.0；本轮补入 #896 变体证据。
  - [vllm-ascend #11221](https://github.com/vllm-project/vllm-ascend/issues/11221)（`INF-1931`）：仍 **open**（updated 2026-07-01），本轮追加 PR #25996 根因修复证据。
- 其他更新：`INF-2808`、`INF-2806`、`INF-2106`、`INF-2203`、`INF-2250`、`INF-1473`、`INF-2190` 均以 `--add-evidence`/`--note` 更新，未新建重复变体；7 个 rag todo 均已完成。

## 5. 拒收 / 留观（详见 `catalog/rejected.md` R.16 与 `blindspots.md` IB.12）

- **训练域归口（不新建 `INF-*`）：** [cann/ops-nn #12784](https://gitcode.com/cann/ops-nn/issues/12784)（GRUBackward arch35 两处精度）、[#12774](https://gitcode.com/cann/ops-nn/issues/12774)（LstmBackward 舍入）、[#12729](https://gitcode.com/cann/ops-nn/issues/12729)（BatchNormExt2 training 统计 R≥2^24 失真）、[cann/ops-transformer #9853](https://gitcode.com/cann/ops-transformer/issues/9853)（mhc_post_backward Inf−Inf）、[#9886](https://gitcode.com/cann/ops-transformer/issues/9886)（GBSA grad 非确定）、[#9894](https://gitcode.com/cann/ops-transformer/issues/9894)（compressor_grad Inf/NaN）、[Ascend/op-plugin #894](https://gitcode.com/Ascend/op-plugin/issues/894) / [#888](https://gitcode.com/Ascend/op-plugin/issues/888) / [#886](https://gitcode.com/Ascend/op-plugin/issues/886) / [#893](https://gitcode.com/Ascend/op-plugin/issues/893)、[Ascend/pytorch #6873](https://gitcode.com/Ascend/pytorch/issues/6873) / [#6874](https://gitcode.com/Ascend/pytorch/issues/6874) / [#6871](https://gitcode.com/Ascend/pytorch/issues/6871) / [#6878](https://gitcode.com/Ascend/pytorch/issues/6878)、[Ascend/torchair #1133](https://gitcode.com/Ascend/torchair/issues/1133)、[cann/ops-math #6149](https://gitcode.com/cann/ops-math/issues/6149) / [#6145](https://gitcode.com/cann/ops-math/issues/6145) / [#6146](https://gitcode.com/cann/ops-math/issues/6146)、[mindspore #29891](https://gitcode.com/mindspore/mindspore/issues/29891) / [#29892](https://gitcode.com/mindspore/mindspore/issues/29892) / [#29898](https://gitcode.com/mindspore/mindspore/issues/29898) / [#29899](https://gitcode.com/mindspore/mindspore/issues/29899) 等纯反向/优化器/loss/梯度路径。
- **留观（根因/影响未闭合或超大 shape 族）：** [cann/ops-nn #12758](https://gitcode.com/cann/ops-nn/issues/12758)（LayerNormWithImplMode rstd 99.89%，根因已撤回待核实）、[#12809](https://gitcode.com/cann/ops-nn/issues/12809)（LayerNorm 统计提前舍入/常量行）、[#12806](https://gitcode.com/cann/ops-nn/issues/12806)（SwiGluQuant host int32 shape 溢出，仅 host UT）、[#12804](https://gitcode.com/cann/ops-nn/issues/12804)（QbmmV4 tiling 失败被当成功，仅 host UT）、[#12722](https://gitcode.com/cann/ops-nn/issues/12722) / [#12723](https://gitcode.com/cann/ops-nn/issues/12723) / [#12724](https://gitcode.com/cann/ops-nn/issues/12724) / [#12762](https://gitcode.com/cann/ops-nn/issues/12762) / [#12773](https://gitcode.com/cann/ops-nn/issues/12773)（2^31/2^32 超大 shape 未写/回绕族，代表条目已收 `INF-2821`）、[#12793](https://gitcode.com/cann/ops-nn/issues/12793)（Shrink FP16 lambd 阈值边界，待与同类阈值语义合并评估）、[#12763](https://gitcode.com/cann/ops-nn/issues/12763)（InplaceAddmm 窄 selfRef，契约外 dtype）、[#12802](https://gitcode.com/cann/ops-nn/issues/12802) / [#12797](https://gitcode.com/cann/ops-nn/issues/12797) / [#12799](https://gitcode.com/cann/ops-nn/issues/12799)（FusedMatmul 错误码/可重复性）；[cann/ops-math #6152](https://gitcode.com/cann/ops-math/issues/6152)（PadV2 负 padding 编译失败/裁剪错位）、[#6150](https://gitcode.com/cann/ops-math/issues/6150)（FeedsRepeat >2^24 丢行）、[#6156](https://gitcode.com/cann/ops-math/issues/6156)（circular_pad 轴序反转，图模式退化才静默）、[#6147](https://gitcode.com/cann/ops-math/issues/6147)（TransformBiasRescaleQkv 2^32 字节整头未写）、[#6144](https://gitcode.com/cann/ops-math/issues/6144) / [#6143](https://gitcode.com/cann/ops-math/issues/6143) / [#6142](https://gitcode.com/cann/ops-math/issues/6142)（MaskedSelect/ArgMax/MinDim 超大 shape）；[cann/ops-transformer #9873](https://gitcode.com/cann/ops-transformer/issues/9873)（MoeFusedTopk batch 2^32+16）、[#9882](https://gitcode.com/cann/ops-transformer/issues/9882)（SparseFlashMlaSoftmaxL1Norm Meta shape）、[#9887](https://gitcode.com/cann/ops-transformer/issues/9887)（QSAG 同步仅描述）；[cann/ge #1098](https://gitcode.com/cann/ge/issues/1098)（Autofuse AIV_ONLY tiling 单位，UT 级未证实际输出）、[cann/ge #6905](https://gitcode.com/cann/ge/issues/6905) / [#6912](https://gitcode.com/cann/ge/issues/6912)（混合精度融合 FP16 舍入边界，无任务误差实测）；[Ascend/torchair #1132](https://gitcode.com/Ascend/torchair/issues/1132)（图模式 FP32 norm 溢出/前缀和方差）、[Ascend/pytorch #6844](https://gitcode.com/Ascend/pytorch/issues/6844) / [#6843](https://gitcode.com/Ascend/pytorch/issues/6843)（Inductor elide_reduction_where/reduction-dim fixup 误编译）、[#6872](https://gitcode.com/Ascend/pytorch/issues/6872)（缓存式 Dropout eval 仍用掩码）、[Ascend/op-plugin #890](https://gitcode.com/Ascend/op-plugin/issues/890) / [#891](https://gitcode.com/Ascend/op-plugin/issues/891)；[vllm-ascend #25919](https://github.com/vllm-project/vllm-ascend/issues/25919)（KV wrapper 漏 drafter 完成等待，未复现数据损坏）、[#26080](https://github.com/vllm-project/vllm-ascend/pull/26080)（fp16 temperature UB 编译失败，latent）、[#25990](https://github.com/vllm-project/vllm-ascend/pull/25990)（draft KV layout/MXFP8 计划，端到端未证）、[#26056](https://github.com/vllm-project/vllm-ascend/pull/26056) / [#26110](https://github.com/vllm-project/vllm-ascend/pull/26110) / [#26116](https://github.com/vllm-project/vllm-ascend/pull/26116)（PD 传输可靠性/重试）；[vllm #74130](https://github.com/vllm-project/vllm/issues/74130)、[#74346](https://github.com/vllm-project/vllm/issues/74346)、[#74394](https://github.com/vllm-project/vllm/issues/74394)、[#74395](https://github.com/vllm-project/vllm/issues/74395)、[#74401](https://github.com/vllm-project/vllm/issues/74401)、[#74402](https://github.com/vllm-project/vllm/issues/74402)、[sglang #58163](https://github.com/sgl-project/sglang/issues/58163)、[#58139](https://github.com/sgl-project/sglang/issues/58139)、[#58140](https://github.com/sgl-project/sglang/issues/58140)、[#58142](https://github.com/sgl-project/sglang/issues/58142)、[#58157](https://github.com/sgl-project/sglang/issues/58157)、[TRT-LLM #23959](https://github.com/NVIDIA/TensorRT-LLM/issues/23959) / [#23965](https://github.com/NVIDIA/TensorRT-LLM/issues/23965) / [#23976](https://github.com/NVIDIA/TensorRT-LLM/issues/23976) / [#23978](https://github.com/NVIDIA/TensorRT-LLM/issues/23978) / [#23979](https://github.com/NVIDIA/TensorRT-LLM/issues/23979) / [#23983](https://github.com/NVIDIA/TensorRT-LLM/issues/23983)、[triton #13266](https://github.com/triton-lang/triton/issues/13266)、[flashinfer #10811](https://github.com/flashinfer-ai/flashinfer/issues/10811)（signed int32 偏移溢出成批报告，多数复现为 CUDA illegal address 或潜在静默，静默任务影响未测）；[vllm #74400](https://github.com/vllm-project/vllm/issues/74400)（NIXL transfer_id 缺失→KV 被丢弃重算，属可观测性/性能）；[sglang #58141](https://github.com/sgl-project/sglang/pull/58141)；[sglang #58149](https://github.com/sgl-project/sglang/issues/58149) / [#58116](https://github.com/sgl-project/sglang/issues/58116) / [#58124](https://github.com/sgl-project/sglang/issues/58124) 等未读全文；[flashinfer #10859](https://github.com/flashinfer-ai/flashinfer/issues/10859)（topk reset 缺 acquire，数据竞争未证输出错）、[TRT-LLM #23925](https://github.com/NVIDIA/TensorRT-LLM/pull/23925)（NVFP4 scale 融合仅 PR/UT）、[transformers #52065](https://github.com/huggingface/transformers/pull/52065)（CLIP fp64 softmax，非 LLM）。
- **拒收/契约与 fail-loud（不占静默编号）：** [cann/ops-math #6166](https://gitcode.com/cann/ops-math/issues/6166)（FloorDivide FP64 6D 507018）、[cann/ops-nn #12695](https://gitcode.com/cann/ops-nn/issues/12695) / [#12708](https://gitcode.com/cann/ops-nn/issues/12708) / [#12717](https://gitcode.com/cann/ops-nn/issues/12717) / [#12712](https://gitcode.com/cann/ops-nn/issues/12712) / [#12710](https://gitcode.com/cann/ops-nn/issues/12710) / [#12711](https://gitcode.com/cann/ops-nn/issues/12711) / [#12705](https://gitcode.com/cann/ops-nn/issues/12705) / [#12698](https://gitcode.com/cann/ops-nn/issues/12698) / [#12686](https://gitcode.com/cann/ops-nn/issues/12686)（Index/IndexAdd/Gather 越界或非法索引契约，部分 fail-loud；#12712 空 self 返回成功未写 out 与 `INF-2805` 早退族待比对）、[cann/ops-nn #12800](https://gitcode.com/cann/ops-nn/issues/12800) / [#12798](https://gitcode.com/cann/ops-nn/issues/12798) / [#12792](https://gitcode.com/cann/ops-nn/issues/12792) / [#12719](https://gitcode.com/cann/ops-nn/issues/12719) / [#12715](https://gitcode.com/cann/ops-nn/issues/12715) / [#12714](https://gitcode.com/cann/ops-nn/issues/12714) / [#12674](https://gitcode.com/cann/ops-nn/issues/12674)（返回码/fail-loud/错误校验）、[cann/ops-nn #12701](https://gitcode.com/cann/ops-nn/issues/12701) / [#12732](https://gitcode.com/cann/ops-nn/issues/12732) / （错误码整改）；[cann/ops-transformer #9868](https://gitcode.com/cann/ops-transformer/issues/9868) / [#9899](https://gitcode.com/cann/ops-transformer/issues/9899) / [#9855](https://gitcode.com/cann/ops-transformer/issues/9855) / [#9867](https://gitcode.com/cann/ops-transformer/issues/9867) / [#9858](https://gitcode.com/cann/ops-transformer/issues/9858) / [#9861](https://gitcode.com/cann/ops-transformer/issues/9861) / [#9864](https://gitcode.com/cann/ops-transformer/issues/9864) / [#9878](https://gitcode.com/cann/ops-transformer/issues/9878) / [#9879](https://gitcode.com/cann/ops-transformer/issues/9879) / [#9863](https://gitcode.com/cann/ops-transformer/issues/9863)（构建/示例/Golden/性能/静态检查）；[cann/hcomm #1688](https://gitcode.com/cann/hcomm/issues/1688) / [#1689](https://gitcode.com/cann/hcomm/issues/1689)、[cann/hccl #1168](https://gitcode.com/cann/hccl/issues/1168)、[vllm-ascend #25928](https://github.com/vllm-project/vllm-ascend/issues/25928) / [#25958](https://github.com/vllm-project/vllm-ascend/issues/25958) / [#26009](https://github.com/vllm-project/vllm-ascend/issues/26009) / [#26159](https://github.com/vllm-project/vllm-ascend/issues/26159) / [#26158](https://github.com/vllm-project/vllm-ascend/issues/26158)、[vllm #74153](https://github.com/vllm-project/vllm/issues/74153) / [#74352](https://github.com/vllm-project/vllm/issues/74352) / [#74373](https://github.com/vllm-project/vllm/issues/74373)（崩溃/挂起/fail-loud）、[sglang #57859](https://github.com/sgl-project/sglang/issues/57859) / [#58152](https://github.com/sgl-project/sglang/issues/58152)（参数校验/CI）。
- 以上候选中逐条判定与规范 URL 见 `catalog/rejected.md` R.16；测试/参考/构建假绿见 `catalog/blindspots.md` IB.12（本批新增 #12663、#12667、#12734、#6137、#6131、#9863、#12689）。

## 6. GitHub 七仓与 arXiv（原范围，不取消）

已认证（`GITHUB_TOKEN` 来自 profile `.env`，未回显），全部 Search 请求带 `created:>=2026-12-07`（`date -u -d '7 days ago' +%F`），请求间隔 ≥2.2 秒。初始 kwA 查询中带引号短语返回 422，已去掉引号后对七仓重跑。实际结果：

| 仓库 | 全量窗口检索 total / 实取（页） | 关键词 A（silent/corruption/precision/NaN/incorrect/accuracy） | 关键词 B（KV/quant/logprob/kernel/mismatch） |
|---|---|---|---|
| vllm-project/vllm | 2107 / 200（2 页，未完） | 667 / 200（2 页，未完） | 1405 / 200（2 页，未完） |
| sgl-project/sglang | 2296 / 200（2 页，未完） | 1662 / 200（2 页，未完） | 1655 / 200（2 页，未完） |
| huggingface/transformers | 285 / 200（2 页，未完） | 57 / 57（完整） | 81 / 81（完整） |
| NVIDIA/TensorRT-LLM | 529 / 200（2 页，未完） | 298 / 200（2 页，未完） | 350 / 200（2 页，未完） |
| triton-lang/triton | 119 / 119（完整） | 21 / 21（完整） | 62 / 62（完整） |
| tenstorrent/tt-metal | 1032 / 200（2 页，未完） | 277 / 200（2 页，未完） | 651 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 398 / 200（2 页，未完） | 129 / 129（完整） | 315 / 200（2 页，未完） |

- 未覆盖范围：六个大仓的全量窗口结果只取前 200 条、关键词结果只取前 200 条（triton、transformers/ flashinfer 关键词 A 完整）；未取到的分页未逐条判定，不能宣称七仓完整枚举。已从取回结果中筛出窗口内（≥2026-12-13T22:00:22Z）762 条去重 issue/PR，对其中高信号条目读取正文/评论并判定，新增 `INF-2832`–`INF-2838`、`INF-2839` 及并入/留观项（详见上表与 R.16）。
- arXiv：3 组查询（SDC+LLM inference、KV cache+bit flip、numerical correctness+LLM）均返回有效论文，无空响应/限流；新见相关：`From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block`（2026-11-17，与既有 KV 位翻转背景相邻）、`Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference`、`KVGuard: A KV Cache Safety Checker for LLM Serving Systems` 等，仅作背景记录，未因此新增论文类条目。

## 7. 视图、校验与 Git

- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok=true`、`entries=2839`、`patterns=237`、`n_errors=0`、`n_warnings=81`、`pending_audit=29`。
- 本轮变更文件：新增 `catalog/entries/INF-2811.yaml`–`INF-2839.yaml`，修改 `catalog/entries/INF-0699/1401/1473/1931/2106/2190/2203/2250/2798/2800/2802/2803/2806/2808/2809/2810.yaml`、`catalog/id_registry.tsv`、`catalog/rejected.md`、`catalog/blindspots.md`、`views/*`、本日报。
- 未覆盖/局限：NPU 22 源列表完整，但 4,005 条增量只做标题/关键词筛选与重点正文审阅，未逐条评估全部；GitHub 七仓分页未取完；arXiv 仅题目摘要检索，未做全文核验。以上缺口不表述为“无新发现”。
