# 推理故障每日扫描 2026-12-05

## 1. 窗口与结论

- 扫描窗口：`2026-12-04T22:00:12Z` – `2026-12-05T23:00:12Z`（NPU 增量 cursor `2026-12-04T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261205T230012860591-kqsfuivx`，`generated_at=2026-12-05T23:00:12Z`，22 个来源全部 `complete=true`，`failures=[]`，逐仓合计 fetched **2133** 条。
- 候选：`inference.jsonl` 61,470 条；`inference_delta.jsonl` **2108** 条（窗口内新建 **545** 条：issue 120、PR 425；旧条目更新 1563 条）。
- 新建 **9 条** `pending_audit`：`INF-2716`–`INF-2724`；补充 2 条既有条目证据、修正 1 条 RAG 返工单、回访 3 个旧来源。
- 有效覆盖与未覆盖范围见第 3–5、9 节；本轮不能表述为“22 仓逐条评估”或“GitHub 全量扫描”。

## 2. Git 前置

- 分支 `main`，`git status --porcelain -uall` 为空；`HEAD=346aa25a1410d64884fadde8041c8dc1b04b38fb`，`git fetch origin main` 正常，`origin/main` 与 `git ls-remote origin refs/heads/main` 均为同一 SHA。无存量脏文件、无暂存变更、无本地待推提交。
- 未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

22 个来源全部完成（`complete=true`），无失败来源。逐仓 fetched：

`cann/ops-nn` 489、`cann/ops-transformer` 458、`vllm-project/vllm-ascend` 262、`cann/ops-math` 206、`Ascend/pytorch` 153、`Ascend/torchair` 90、`cann/hcomm` 82、`cann/hccl` 69、`cann/runtime` 64、`cann/ge` 54、`triton-lang/triton-ascend` 46、`Ascend/op-plugin` 37、`mindspore/mindspore` 32、`Ascend/msprobe` 20、`Ascend/msmodelslim` 19、`Ascend/mssanitizer` 16、`sgl-project/sgl-kernel-npu` 10、`Ascend/MindSpeed` 3、`mindspore/mindformers` 0、`Ascend/MindSpeed-LLM` 23、`Ascend/MindSpeed-RL` 0、`Ascend/MindIE-LLM` 0。训练 scope 来源只做路由核对，不重复评估。

- 2108 条增量中窗口内新建 545 条；标题/摘要含精度、错值、静默、NaN、溢出、越界、量化、KV、竞争等关键词的 **278 条**（新建且高信号）进入二级筛选，剔除 docs/错误码/UT/构建/纯性能后，对约 24 条做正文/源码/PR 状态深读（`vllm-ascend#24779`、`#24735`、`#24719`、`#24758`、`#24771`、`#24712`、`#24775`；`cann/ops-nn#12024`、`#12044`、`#18693`、`#18885`、`#18880`；`cann/ops-transformer#9399`、`#9395`、`#18707`；`Ascend/pytorch#6659`；`Ascend/torchair#1095`；`cann/ge#1041` 及其修复 PR `!6691`；`cann/ops-math#8745`；`triton-ascend#3597`、`#3599`；`cann/ops-nn#18469` 修复 PR）。
- 其余高信号候选只做标题/摘要分类；1563 条旧条目更新只做标题级变化核对，未逐条读正文，不能据此宣称“旧来源已全部复核”。
- 2133 条 fetched 与 2108 条 delta 的差额来自同一 key 去重（同仓 issue/PR 在两分组重复出现），不是漏采。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

Cutoff `2026-11-28`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均带 `repo:<repo> is:issue created:>=2026-11-28`、per_page=100。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN OR silent OR corrupt` | B 组 `mismatch OR "KV cache" OR quantization OR accuracy OR overflow` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 78 | 139 | A 1 页、B 2 页，均完整 |
| sgl-project/sglang | 47 | 70 | 1 页完整 |
| huggingface/transformers | 26 | 22 | 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 9 | 1 页完整 |
| triton-lang/triton | 6 | 3 | 1 页完整 |
| tenstorrent/tt-metal | 32 | 24 | 1 页完整 |
| flashinfer-ai/flashinfer | 23 | 17 | 1 页完整 |

- A 组合计 220、B 组合计 284，跨组去重 **401** 个唯一 issue；窗口内新建 37 条。逐条标题分类后对 6 条做正文深读（`sglang#55479`、`#55639`、`#55635`；`TensorRT-LLM#23413`；`flashinfer#10429`；`tt-metal#68556`）。
- 本轮 GitHub 只检索 issue，未单独跑 PR 查询；PR 侧覆盖以 NPU 批次和既有条目回访为准，这是明确缺口。所有 Search 请求 `complete=true`、`has_more=false`。

## 5. arXiv

4 组查询（SDC+LLM、KV cache+corruption、bit flip+inference、numerical correctness+transformer）均 `curl -fsSL` 返回有效 Atom（各 8 条）。窗口内无新提交：最新相关为 [Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference 2610.33475](http://arxiv.org/abs/2610.33475)（2026-10-24）、[BlockJack 2611.31892](http://arxiv.org/abs/2611.31892)（2026-11-24）、[BridgeHammer 2611.41343](http://arxiv.org/abs/2611.41343)（2026-11-30），均早于本窗口。SDC 方向最新仍为 2610.33475/2610.18557，均已被现有结论/方法条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（9 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2716` | [vllm-ascend #24779](https://github.com/vllm-project/vllm-ascend/pull/24779) | 浮点滑窗 draft 的预留 KV 页零只在启动时清零，dummy/idle 执行将其写脏成 NaN；FIA 掩码边界 tile 仍读该页，draft attention 输出 NaN、7 个预测全 token 0、接受率 0。A3/0.34.0/Qwen3.6-35B-A3B W4A8+C8：CPU 回归 20 failed/3 passed→23 passed，NPU 4 failed→4 passed。 |
| `INF-2717` | [vllm-ascend #24735](https://github.com/vllm-project/vllm-ascend/pull/24735) | 开启 `mlp_tensor_parallel_size` 后共享专家落入通用 dense-MLP 选择器，融合 W8A8 runner 绕过 collective 只算一个分片；DeepSeek V4.1 Flash W8A8 + DSpark 各 rank 相对 L2 0.968~1.074，生成间歇性乱码。修复后 8 rank 与 TP1 对照一致。 |
| `INF-2718` | [vllm-ascend #24719](https://github.com/vllm-project/vllm-ascend/pull/24719) | FP32 舍入使 threshold 越过块质量和，或尖锐 post-top_p 分布的残差质量全词表下溢为 0，采样回退零质量尾块/token 0（`<bos>`）；TP>1 各 rank 归约顺序不同还会采出不同 draft token。4×950PR DSV4.1-Flash FP8+DSpark MTP-5 实测。 |
| `INF-2719` | [sglang #55639](https://github.com/sgl-project/sglang/issues/55639) | HiCache 页键为各 rank 相同 token hash，HF3FS/EIC 只用 `tp_rank` 作后缀；PP>1 时各 stage 写同一 `hicache.0.bin`/同一元数据表，本地元数据互相覆盖、全局元数据第二 stage 跳过写入，前缀命中后无报错输出错误。 |
| `INF-2720` | [cann/ops-transformer #9399](https://gitcode.com/cann/ops-transformer/issues/9399) | GenericBlockSparseAttention 的 UNION TND、KV head=1 连续输出路径把 epilogue `srcGap` 按字节算，而 `DataCopyPad.srcStride` 单位是 32B 块；A2 上 headDim=80/96/112 时除每块首行外 O 全部错位。修复 !18657（merged）/!18671。 |
| `INF-2721` | [cann/ops-nn !18693](https://gitcode.com/cann/ops-nn/merge_requests/18693) | AscendQuant arch35 用 `IsFloatEqual(offset_,0)` 判零，+inf 与 +0 同号被判相等，选 `TPL_OFFSET_ZERO` 后 kernel 裁掉 Adds；int8 应全饱和 127 实测只有 -1/0/1，fp8_e5m2 同错。修复改为仅 `isfinite && ==0` 才裁剪。 |
| `INF-2722` | [cann/ops-nn !18885](https://gitcode.com/cann/ops-nn/merge_requests/18885) | AddRmsNormCast regbase（950/960pr/960dt/350）binary json 输出 index 编成 y1:0、y2:0、rstd:1、x:2，图模式把 y2 绑定到 y1 槽位；只要使用 y2 即输出错误数据，与 shape 无关。修复为 0/1/2/3。 |
| `INF-2723` | [sglang #55479](https://github.com/sgl-project/sglang/issues/55479) | transformers 5 `save_original_format=False` 的 `experts.gate_up_proj/down_proj` 融合布局被 `mlp.experts` 守卫 continue 跳过，`expert_params_mapping` 不匹配且名称不在 `params_dict`，专家权重静默保持未初始化；服务正常启动、生成乱码，同目录 vLLM 正常。 |
| `INF-2724` | [Ascend/pytorch #6659](https://gitcode.com/Ascend/pytorch/issues/6659) | triton_experimental 把 `x[:, ::k]` 改写为连续 load + `extract_slice(strides=[1,k])`；triton-ascend 3.2.x 把 strides>2 当作 1，k=4/8 切片静默错（row0 期望 [1,5,9,13] 实际 [1,2,3,4]），3.6.0 正常。 |

`effect.objects` 均按物理因果直接度排序：KV状态/模型权重/隐状态/数值结果在前，输出分布/输出内容在后。`INF-2718`、`INF-2719`、`INF-2723` 分别以 `var` 关联 `INF-1045`、`INF-0517`、`INF-1125`（同机制、不同触发面/后端），工具回显目标标题均正确。

## 7. 补充、更正与旧来源回访

- `INF-2694`（WQBMM 用 float epsilon 判等省略反量化）：新增证据 [cann/ops-nn !18469](https://gitcode.com/cann/ops-nn/merge_requests/18469)（open，2026-12-05）。该 PR 把 M>64 的恒等快速路径改为仅精确 `antiquantOffset==0 && antiquantScale==1` 才省略，910C 上 11 组数值回归通过；合入/发布未核实。
- `INF-0885`（服务侧丢弃 rope_scaling）：新增同类机制证据 [TensorRT-LLM #23413](https://github.com/NVIDIA/TensorRT-LLM/issues/23413)（open）。`Qwen35ConfigCompat._flatten_rope` 在存在 mRoPE 键时 `pop("rope_type")`，`compute_yarn_parameters` 返回单位参数，Qwen3.5/3.8-27B 的 YaRN 静默关闭，262,144 以上请求仍被接受；已在 notes 写明变体。
- `INF-2708`：按 RAG 返工单 `todo-d192b5d6d2` 核对原 issue 后，`effect.objects` 由 `["输出内容","隐状态"]` 改为 `["隐状态","输出内容"]`（hidden 先于输出文本），`done-todo` 返回 `status=done`。
- 旧来源回访 3 条：
  - `INF-1573` 来源 [cann/ops-transformer #3750](https://gitcode.com/cann/ops-transformer/issues/3750) 为 **closed**（updated 2026-07-23）；修复 PR [!8690](https://gitcode.com/cann/ops-transformer/merge_requests/8690) 为 **merged**，修 Norm 模式 cache 容量校验与 recompute 模板 batch stride；910B/910_93 DS 模板同类问题不在该 PR 范围。
  - `INF-2007` 来源 [cann/ops-nn #4530](https://gitcode.com/cann/ops-nn/issues/4530) 为 **closed**（updated 2026-08-08）；仅见受理/跟踪评论，未见公开修复 PR，closed 不代表已修复。
  - `INF-2036` 来源 [cann/ops-nn #4768](https://gitcode.com/cann/ops-nn/issues/4768) 为 **closed**（updated 2026-09-28）；维护者 2026-09-08 确认“该问题确实存在，我们正在修复验证中”，未见公开修复 PR，closed 不代表已修复。

## 8. 拒收 / 留观

完整 URL 清单见 `catalog/rejected.md` R.9；本节只列主项：

- **留观：** [vllm-ascend #24758](https://github.com/vllm-project/vllm-ascend/pull/24758)（Kimi DecodeBench 合成历史恢复覆盖其他活跃请求、按 token 边界复用缓存；基准工具/规划路径为主，真实服务影响未证）、[Ascend/torchair #1095](https://gitcode.com/Ascend/torchair/issues/1095)（CV 融合 epilogue 复用 MatMul 输入未校验 stride，FP32 最大误差 0.25；仅 CV 复现）、[flashinfer #10429](https://github.com/flashinfer-ai/flashinfer/issues/10429)（e8m0 fallback 在 CUDA<12.8 与 12.8+ 不一致，旧构建才受影响）、[cann/ops-nn !18880](https://gitcode.com/cann/ops-nn/merge_requests/18880)（AddLayerNorm 广播 bias 的 DeQue 计数不匹配，仅“数据错误风险”，无错值实测）。
- **拒收（fail-loud）：** [vllm-ascend #24771](https://github.com/vllm-project/vllm-ascend/pull/24771)（PD decode `truncate_computed_blocks()` 断言）、[#24712](https://github.com/vllm-project/vllm-ascend/issues/24712)（int8 KV 被 aclnnSparseFlashMla 以 EZ0020 拒绝）、[#24775](https://github.com/vllm-project/vllm-ascend/issues/24775)（int8 KV + prefix caching 抛 NotImplementedError）、[vllm #72074](https://github.com/vllm-project/vllm/issues/72074)（NVFP4 sm_120 illegal memory access）。
- **契约外非法输入（GIGO）：** [cann/ge #1041](https://gitcode.com/cann/ge/issues/1041)（graph_id -1/2**32 被 ctypes.c_uint32 截断为 4294967295/0）、[cann/ops-nn #12044](https://gitcode.com/cann/ops-nn/issues/12044)（batch_norm_v3 推理 tiling 校验被 `is_training` 提前返回短路，非法 dtype/weight 长度越界读 HBM 相邻内存）、[cann/ops-nn #12024](https://gitcode.com/cann/ops-nn/issues/12024)（维护者关闭为“非问题”：公开 aclnn 入口以 161002 拒绝，仅 TTK 内核直调可复现）。
- **训练域归口：** [sglang #55635](https://github.com/sgl-project/sglang/issues/55635)（multimodal_gen `WeightsUpdater` 未处理转置 FP8 权重，属后训练/权重更新路径），本库不新建 `INF-*`。
- **测试/仿真盲区：** [cann/ops-transformer #9395](https://gitcode.com/cann/ops-transformer/issues/9395)（FlashAttention 样例比较器把意外 NaN 判为通过）、[tt-metal #68556](https://github.com/tenstorrent/tt-metal/issues/68556)（Quasar 仿真器 Int32→Int8 负数错，ttsim 跳过该用例），已记入 `catalog/blindspots.md` IB.6。
- **沿用既有条目：** [cann/ops-nn !18469](https://gitcode.com/cann/ops-nn/merge_requests/18469) 并入 `INF-2694`；[TensorRT-LLM #23413](https://github.com/NVIDIA/TensorRT-LLM/issues/23413) 并入 `INF-0885`；[triton-ascend #3597](https://github.com/triton-lang/triton-ascend/pull/3597) 沿用 `INF-2685`；[triton-ascend #3599](https://github.com/triton-lang/triton-ascend/pull/3599)（sinh/cosh 特殊值，非 LLM 主路径）与 [cann/ops-math !8745](https://gitcode.com/cann/ops-math/merge_requests/8745)（lerp ±0/±inf 边界语义）留观。

## 9. 未覆盖范围与缺口

- NPU 22 仓 API 采集完整，但 545 条窗口内新建中仅 278 条高信号进入二级筛选、约 24 条深读；其余高信号候选只按标题/摘要判定，未读正文。
- 545 条新建中 425 条是 PR；PR 侧大多只做标题分类，未逐条查 CI/合并状态，也未对每个 merged PR 反查其修复的 issue。
- 1563 条旧条目更新只做标题级变化核对，未逐条回访；`cann/ops-nn`、`cann/ops-math` 的批量文档/错误码/UT 提交按规则跳过。
- GitHub 仅检索 issue（`is:issue`），未单独跑 PR 搜索；401 条唯一 issue 中 37 条窗口内新建，深读 6 条，其余按标题/摘要分类。
- 本轮未对训练库做独立扫描；跨库仅在拟新建条目前用 `training_error_review/tools/catalog_tool.py find '<URL>'` 查重（9 条均 0 命中），未发现需标 `cross` 的同源同机制条目。
- 所有 GitHub Search 请求均带 7 日 cutoff，分页完整（vllm B 组 2 页，其余 1 页）；未出现 Search 额度耗尽，未使用长 sleep。

## 10. 编目与校验

- 新写入 9 条后：`entries=2724`，`pending_audit=10`（含 2026-12-03 的 1 条待审计）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate` 返回 `"ok": true`，`n_errors=0`，`n_warnings=68`（既有模式/留观告警，未新增错误），`patterns=224`。
