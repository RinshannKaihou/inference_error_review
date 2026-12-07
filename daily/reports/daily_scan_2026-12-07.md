# 推理故障每日扫描 2026-12-07

## 1. 窗口与结论

- 扫描窗口：`2026-12-06T22:00:12Z` – `2026-12-07T23:00:12Z`（NPU 增量 cursor `2026-12-06T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261207T230012959738-lp00p4d7`，`generated_at=2026-12-07T23:00:12Z`，22 个来源全部 `complete=true`、`failures=[]`，逐仓 fetched 合计 **4451** 条（同一 key 跨分组去重后的候选见下）。
- 候选：`inference.jsonl` 63,042 条；`inference_delta.jsonl` **4373** 条，其中窗口内新建 **1325** 条（issue 260、PR 1065），窗口内被更新的旧条目 **3048** 条。
- 本轮新建 **11 条** `pending_audit`：`INF-2732`–`INF-2742`；补充 1 条既有条目证据（`INF-2721`）、回访修正 1 条（`INF-2700`）、核销 4 个返工单。
- 有效覆盖与未覆盖范围见第 3–6、9 节；本轮不能表述为“22 仓逐条评估”。

## 2. Git 前置

- 分支 `main`，上游 `origin/main`；`git status --porcelain -v1 -b` 只有分支行，工作区干净；`HEAD` 与 `origin/main` 均为 `7ca469cd139fb468801848c8c3b57af6820a2cc8`；`git ls-remote origin refs/heads/main` 与本地一致。
- 前置脚本未报 BLOCKED；未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

22 个来源全部完成，逐仓 fetched：`cann/ops-nn` 700、`cann/ops-transformer` 687、`vllm-project/vllm-ascend` 678、`Ascend/pytorch` 485、`cann/hcomm` 441、`cann/ops-math` 408、`cann/hccl` 275、`cann/runtime` 128、`Ascend/torchair` 110、`cann/ge` 98、`Ascend/op-plugin` 90、`mindspore/mindspore` 77、`triton-lang/triton-ascend` 68、`Ascend/msmodelslim` 51、`Ascend/MindSpeed-LLM` 45、`Ascend/MindSpeed` 34、`sgl-project/sgl-kernel-npu` 27、`Ascend/mssanitizer` 20、`Ascend/msprobe` 15、`mindspore/mindformers` 13、`Ascend/MindIE-LLM` 1、`Ascend/MindSpeed-RL` 0。每个来源的 issues/pulls 分页均在账本中 `complete=true`，无 `incomplete`。

- 1325 条窗口内新建中，标题/摘要命中精度、错值、静默、NaN、溢出、越界、量化、KV、竞争等关键词的 **186 条**（issue 53、PR 133）进入二级筛选。
- 对其中的 14 条做正文/源码/PR 状态深读：`cann/ops-nn#12091`、`#12100`、`#12097`、`#12101`、`#12089`；`cann/ops-transformer#9447`、`#9478`、`#9435`、`#9479`；`cann/ops-math#5815`；`Ascend/pytorch#6681`、`#6684`；`vllm-ascend#24874`；`Ascend/msprobe#752`。
- 3048 条旧条目更新只做标题级变化核对；1325 条新建中其余 1139 条（多为文档、错误码文案、CI、构建、UT 资产）未逐条读正文，不能据此宣称全部候选已评估。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

cutoff `2026-11-30`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均为 `repo:<repo> is:issue created:>=2026-11-30`，per_page=100。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN OR silent OR corrupt` | B 组 `mismatch OR "KV cache" OR quantization OR accuracy OR overflow` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 91 | 167 | A 1 页、B 2 页，均 `complete=true` |
| sgl-project/sglang | 53 | 85 | 各 1 页完整 |
| huggingface/transformers | 25 | 19 | 各 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 8 | 各 1 页完整 |
| triton-lang/triton | 4 | 2 | 各 1 页完整 |
| tenstorrent/tt-metal | 36 | 28 | 各 1 页完整 |
| flashinfer-ai/flashinfer | 24 | 23 | 各 1 页完整 |

- A 组 241、B 组 332，跨组去重 **458** 个唯一 issue（open 404、closed 54）；全部 `has_more=false`。
- 按标题打分后对 12 条读正文：`flashinfer#10476`、`#10436`、`#10486`；`sglang#56044`、`#54367`；`triton#13150`；`tt-metal#68652`；`vllm#70761`、`#72306`、`#71690`、`#71440`、`#71392`。
- **缺口**：本轮 GitHub 仍只检索 issue，没有单独跑 PR 查询；PR 侧覆盖以 NPU 批次与既有条目回访为准。

## 5. arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（各 5–6 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内没有新的 SDC/KV 损坏/数值正确性论文：最新相关仍是 [BridgeHammer 2611.41343](https://arxiv.org/abs/2611.41343)（2026-11-25）、[BlockJack 2611.31892](https://arxiv.org/abs/2611.31892)（2026-11-19）、[KVGuard 2611.06138](https://arxiv.org/abs/2611.06138)（2026-11-04），均已被现有方法/结论条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（11 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2732` | [cann/ops-math #5815](https://gitcode.com/cann/ops-math/issues/5815) | `aclnnBatchNormStats` 在 Ascend950PR 走 `ReduceVar` 两遍归约，高偏置（4096/8192/16384）小残差 FP32 输入未做中心化双缩放，`mean` RMSE 达 GPU FP32 的 1.504x–2.511x，高偏置族失败 13/46，`invstd` 正常。 |
| `INF-2733` | [sglang #56044](https://github.com/sgl-project/sglang/issues/56044) | `dcp_lse_combine_triton` 不接收 `out_lse` stride，按 `recv_lse` 的 B/H stride 写出；`recv_lse` 为转置/间隔视图时 `out_lse` 错位并向末尾之外越界写，无报错。 |
| `INF-2734` | [triton #13150](https://github.com/triton-lang/triton/issues/13150) | `triton_kernels.reduce` 只按 `stride==0` 判广播，contiguous 单例维 `(B,M,1)`/`(1,M,N)` 被当实维，forward/backward 越界索引并静默算错；低秩输入 assert、双维广播 CompilationError。 |
| `INF-2735` | [vllm #72306](https://github.com/vllm-project/vllm/issues/72306) | `PoolsideV1ToolParser` 非流式用非贪婪正则，字符串参数含字面 `</tool_call>` 时提前截断，HTTP 200 返回 `arguments="{}"`，必填参数全丢；`stream=true` 正常。 |
| `INF-2736` | [cann/ops-nn #12091](https://gitcode.com/cann/ops-nn/issues/12091) | gather_nd arch35 MixKernel 只按 `indicesNum/outputSize` 选 T3，x 的 2^31 维经 `(int32)` 回绕为负，越界比较恒真、偏移置 -1，多维 gather 输出全 0；rank=1 扁平路径正确，4 次复跑稳定。 |
| `INF-2737` | [cann/ops-transformer #9447](https://gitcode.com/cann/ops-transformer/issues/9447) | GMM A16W4 MSD 展开缓冲第二块 a2 源偏移用 `mL1Size` 而非该组 `mSize`，`mSize>32` 的偏斜组 C1/C2 行错配，首组 64 行全部偏离，balanced 全对，`rc=0` 无 NaN。 |
| `INF-2738` | [cann/ops-transformer #9478](https://gitcode.com/cann/ops-transformer/issues/9478) | MQSMLA A2/A3 INT8 纯 SWA + padded 页表：fast-drain 跳过窄窗查询后 fallback 回拉条件带 `!fallback`，被跳过行未重放，窄窗行输出全零 5376/23040。 |
| `INF-2739` | [Ascend/pytorch #6681](https://gitcode.com/Ascend/pytorch/issues/6681) | `triton_experimental` 把 `aten._safe_softmax` 覆写为 `_softmax`，丢失全 `-inf` 行返回 0 的守卫；同一输入 eager 得 0、编译后得 NaN，默认 `safe_softmax_aclnn_fallback=True` 开启。 |
| `INF-2740` | [cann/ops-nn #12097](https://gitcode.com/cann/ops-nn/issues/12097) | mat_mul_v3 FMA 模板 bias 行只有一份 UB 缓冲且缺 `V→MTE2` 反依赖，下一 tile 的 `CopyInBias` 覆盖当前 tile 未读完的 bias；同核首 tile 正确、后续 tile 误差约 25.5%。 |
| `INF-2741` | [flashinfer #10476](https://github.com/flashinfer-ai/flashinfer/issues/10476) | `flashinfer.triton.norm` 的 RMSNorm kernel 沿 hidden 维硬编码单位 stride，wrapper 不校验 `stride(-1)==1`；隔列/转置视图下结果错且写穿视图外元素。`var` → `INF-2550`（回显标题“vLLM 自定义算子未校验最内维 stride”）。 |
| `INF-2742` | [vllm #70761](https://github.com/vllm-project/vllm/issues/70761) | vLLM KV 写入/搬运算子族只跳过负 slot，`slot_mapping`/`block_table`/`block_mapping` 无上界校验；A100 哨兵实验读回越界页 16 行、`swap_blocks` 越界写 4096 个元素，无 CUDA 错误。`var` → `INF-1985`（回显标题“ScatterPaKvCache normal 路径缺 slot 上界校验”）。 |

`effect.objects` 均按物理因果直接度排序：数值结果/KV状态/跨请求数据在前，输出分布/输出内容在后。返回的 `relations` 回显目标标题已核对。

## 7. 拒绝 / 留观（完整 URL）

- [cann/ops-transformer #9479](https://gitcode.com/cann/ops-transformer/issues/9479) — FIA PA+3D cache `num_key_value_heads=0` 除零：x86 SIGFPE 属 fail-loud，aarch64 部分 head/batch 输出错误但未给量化证据 → **留观**。
- [cann/ops-nn #12101](https://gitcode.com/cann/ops-nn/issues/12101) — GRU fp16 递推反馈量化精度超差（相对 cuDNN 的精度游走）；aclnn 校验缺口为 fail-loud → **留观**，未给任务指标影响。
- [cann/ops-transformer #9435](https://gitcode.com/cann/ops-transformer/issues/9435) — A6 MQSMLA `cmpResidualKvGm` 调用前未初始化：正文只有标题级描述，机制未展开 → **留观**。
- [cann/ops-transformer #9429](https://gitcode.com/cann/ops-transformer/issues/9429) — GBSA GM 偏移 32 位溢出风险：仅风险，无观察到的错值 → **留观**。
- [cann/ops-nn #5817](https://gitcode.com/cann/ops-nn/issues/5817) — DropoutDoMask 非对齐 mask 搬运越界触发 OOM：fail-loud OOM → **拒收**（不占静默编号）。
- [cann/ops-nn #12117](https://gitcode.com/cann/ops-nn/issues/12117) — add_layer_norm_quant golden 未声明 int8 容差致 ST 大面积失败：测试资产问题（false red），非计算故障 → **不入编号**。
- [cann/ops-nn #12129](https://gitcode.com/cann/ops-nn/issues/12129) — Median 系列 OOM 插桩读取 Tiling 尾部偏移错误：观测插桩读数错误，未给误报实测影响 → **留观**。
- [cann/ops-nn #12109](https://gitcode.com/cann/ops-nn/issues/12109) — 索引越界错误上报行为需明确：fail-loud 契约 → **拒收**。
- [Ascend/pytorch #6691](https://gitcode.com/Ascend/pytorch/issues/6691) — watchdog 测试未触发预期算子错误：测试设施 → **拒收**。
- [cann/ops-nn #12104](https://gitcode.com/cann/ops-nn/issues/12104) — RmsNormHiF4Quant tiling 日志语法/取值错误：日志文本 → **拒收**。
- [vllm #71440](https://github.com/vllm-project/vllm/issues/71440) — sm_120 GPU 空闲后返回垃圾输出：根因未定位（疑似驱动/低功耗状态），仅进程重启恢复 → **留观**。
- [vllm #71690](https://github.com/vllm-project/vllm/issues/71690) — FlashInfer all-reduce `backend=trtllm` 回退在 B200 TP=8 产生 NaN/损坏生成：控制矩阵清楚但根因未定位 → **留观**。
- [flashinfer #10436](https://github.com/flashinfer-ai/flashinfer/issues/10436) — CAKE mHC 共享 `split_barriers` 静默错误：机制清楚，本轮未写（与已收条目的模式归属待核对）→ **留观**。
- [tt-metal #68652](https://github.com/tenstorrent/tt-metal/issues/68652) — `untilize_with_unpadding` HEIGHT_SHARDED 裁剪前导维静默错数据并越界写：证据充分，本轮未写 → **留观（下轮候选）**。
- [sglang #54367](https://github.com/sgl-project/sglang/issues/54367) — CompressorPrefillPlan pinned host buffer use-after-free 致 plan 损坏：需 PP/overlap 调度复现确认 → **留观**。
- [vllm #71392](https://github.com/vllm-project/vllm/issues/71392) — Gemma4 tool parser 对畸形 key 静默丢/改参数：与 `INF-1038` 同 parser 家族，避免拆重复变体 → **留观**。
- [vllm #72375](https://github.com/vllm-project/vllm/issues/72375) — MoE 专家权重静默未加载：标题命中，正文未读 → **未评估**。

**归训练域（不在本库新建 `INF-*`）**：[Ascend/op-plugin #827](https://gitcode.com/Ascend/op-plugin/issues/827)（`upsample_nearest2d_backward` dtype 未降回）、[Ascend/pytorch #6684](https://gitcode.com/Ascend/pytorch/issues/6684)（`repeat_interleave_backward_int` Meta stride 不一致）、[cann/ops-nn #12131](https://gitcode.com/cann/ops-nn/issues/12131)（ThnnFusedLstmCellGrad 饱和带精度）、[mindspore #29848](https://gitcode.com/mindspore/mindspore/issues/29848)（MSAdapter fused AdamW 漏更新）、[mindspore #29850](https://gitcode.com/mindspore/mindspore/issues/29850)、[mindspore #29852](https://gitcode.com/mindspore/mindspore/issues/29852)（MSAdapter meta 初始化/设备状态）。

## 8. 回访与勘误

- `INF-2700`（Ascend/pytorch #6621，triton_experimental Conv3d 原地 bias 重复执行）：源 issue 由 open 变 **closed**（2026-12-04T10:22+08:00）；报告者评论称在 torch_npu `2.15.0+git10c2e21`（2026-12-03 构建）上最小复现已不复现（compiled vs eager maxdiff 1.4e-6），旧构建稳定复现 0/9/19 倍；未定位具体修复 PR。已更新 `mitigation.fix` 并记 note，未把 closed 当作独立修复证据。
- `INF-2721`（AscendQuant `offset=+inf` 判零）：补充本轮新建 issue [cann/ops-nn #12100](https://gitcode.com/cann/ops-nn/issues/12100) 作为证据（原条目来源为修复 PR !18693）。
- `INF-1909`（synccheck 漏报 V/MTE2 缺同步）：补 note 关联本轮新实例 `INF-2740`（mat_mul_v3 FMA bias 行），说明该漏报不是单例。
- 抽查 3 个更早来源仍为 open、无状态变化：[triton #13059](https://github.com/triton-lang/triton/issues/13059)（`INF-2707`）、[flashinfer #10324](https://github.com/flashinfer-ai/flashinfer/issues/10324)（`INF-2705`）、[triton-ascend #3692](https://github.com/triton-lang/triton-ascend/issues/3692)（`INF-2712`）。
- 返工单：`list-todos --scope inference` 原有 4 项，全部核对原 issue 后处理完毕——`INF-2728` 补“重复请求概率值漂移”表象词（`effect.detail`）并重排 `effect.objects` 为 `数值结果→输出分布→输出内容`；`INF-2729` 重排为 `跨请求/跨样本数据→数值结果→输出分布`；`INF-2730` 重排为 `KV状态→性能/资源`；4 个 todo 均已 `done-todo` 核销。

## 9. 未覆盖范围

- NPU：1325 条新建中仅 186 条做关键词二级筛选、14 条深读；其余 1139 条未逐条评估（多为 docs/错误码/CI/构建/UT）。3048 条窗口内更新的旧来源只做标题级核对，不能宣称“旧来源已全部复核”。
- GitHub：只检索 issue，未单独跑 PR 查询；458 个唯一 issue 中仅 12 条读正文，其余按标题分类。
- arXiv：4 组关键词查询，未覆盖其它检索词。
- 所有 NPU 来源 API 完整（`complete=true`、`failures=[]`），无采集缺口。

## 10. 写入与校验

- 写入方式：全部经 `tools/catalog_tool.py new/update`，未手改 YAML/`views/`。
- `build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`；`validate` 结果与最终编目总数见最终摘要。
