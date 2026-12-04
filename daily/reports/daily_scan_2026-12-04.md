# 推理故障每日扫描 2026-12-04

## 1. 窗口与结论

- 扫描窗口：`2026-12-03T22:00:12Z` – `2026-12-04T23:00:12Z`（NPU 增量 cursor `2026-12-03T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261204T230012644809-b0k71y3f`，`generated_at=2026-12-04T23:00:12Z`，22 个来源全部 `complete=true`，`failures=[]`，逐仓合计 fetched **4657** 条。
- 候选：`inference.jsonl` 60,921 条；`inference_delta.jsonl` **4607** 条，其中窗口内新建 **1255** 条（issue 331、PR 924），旧条目更新 3352 条。
- 新建 **8 条** `pending_audit`：`INF-2708`–`INF-2715`；补充 2 条既有条目证据、回访 3 个旧来源、核销 2 条 RAG 返工单。
- 有效覆盖与未覆盖范围见第 3–5、9 节；本轮不能表述为“22 仓逐条评估”或“GitHub 全量扫描”。

## 2. Git 前置

- 分支 `main`，`git status --porcelain -uall` 为空；`HEAD=06046227ca5efd38aba06239348bbc9673da07d5`，`git fetch origin main` 正常，`origin/main` 同 SHA。无存量脏文件、无暂存变更、无本地待推提交。未执行 pull/reset/push --force。
- 本轮提交与 `git ls-remote` 核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

22 个来源全部完成（`complete=true`），无失败来源。逐仓 fetched：

`cann/ops-nn` 1372、`cann/ops-transformer` 679、`vllm-project/vllm-ascend` 523、`Ascend/pytorch` 449、`cann/ops-math` 422、`cann/hcomm` 179、`cann/runtime` 173、`cann/ge` 163、`cann/hccl` 146、`Ascend/torchair` 109、`triton-lang/triton-ascend` 94、`Ascend/op-plugin` 74、`Ascend/msmodelslim` 69、`mindspore/mindspore` 47、`Ascend/MindSpeed-LLM` 34、`sgl-project/sgl-kernel-npu` 34、`Ascend/msprobe` 32、`Ascend/mssanitizer` 29、`Ascend/MindSpeed` 18、`mindspore/mindformers` 10、`Ascend/MindSpeed-RL` 1、`Ascend/MindIE-LLM` 0（训练 scope 来源本轮只做路由核对，不重复评估）。

- 增量 4607 条中窗口内新建 1255 条；标题/摘要含精度、错值、静默、NaN、溢出、越界、量化、KV、竞争等关键词的 **324 条**（issue 111、PR 213）进入二级筛选，剔除 docs/错误码/UT/构建/纯性能后，对约 20 条做了正文/源码/探针深读（`vllm-ascend#24703`、`#24664`、`#24607`、`#24659`、`#24699`；`cann/ops-transformer#9338`、`#9358`、`#9100`；`cann/ops-nn#10235`、`#11782`；`Ascend/pytorch#6571`；`cann/hccl#1109`；`triton-ascend#3692`；GitHub `vllm#71782`/`#71781`/`#71964`、`transformers#51709`、`sglang#55387`、`flashinfer#10355`/`#10356`）。
- 其余约 304 条高信号候选只做标题/摘要分类；3352 条旧条目更新只做标题级变化核对，未逐条读正文，不能据此宣称“旧来源已全部复核”。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

Cutoff `2026-11-27`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均带 `created:>=2026-11-27`、`is:issue`、per_page=100。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN` | B 组 `silent OR corrupt OR mismatch OR "KV cache"` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 68 | 153 | A 1 页、B 2 页，均完整 |
| sgl-project/sglang | 38 | 68 | 1 页完整 |
| huggingface/transformers | 16 | 25 | 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 10 | 1 页完整 |
| triton-lang/triton | 11 | 8 | 1 页完整 |
| tenstorrent/tt-metal | 28 | 19 | 1 页完整 |
| flashinfer-ai/flashinfer | 17 | 14 | 1 页完整 |

- A 组合计 186、B 组合计 297，跨组去重 **381** 个唯一 issue；窗口内新建 381 条，其中 2026-12-04 新建 48 条。逐条标题分类后对 7 条做正文深读（`vllm#71782`、`#71781`、`#71964`、`transformers#51709`、`sglang#55387`、`flashinfer#10355`、`#10356`）。
- 本轮 GitHub 只检索 issue，未单独跑 PR 查询；PR 侧覆盖以 NPU 批次和既有条目回访为准，这是明确缺口。

## 5. arXiv

4 组查询（SDC+LLM、KV cache+corruption、bit flip+inference、numerical correctness+transformer）均 `curl -fsSL` 返回有效 Atom（各 8 条）。窗口内无新提交：最新相关为 [BridgeHammer 2611.34684](http://arxiv.org/abs/2611.34684)（2026-11-25，CPU-iGPU rowhammer 后门）、[KV 流式视频 2611.31892](http://arxiv.org/abs/2611.31892)（2026-11-24）、[BlockJack 2611.25945](http://arxiv.org/abs/2611.25945)（2026-11-19）、[KVGuard 2611.06138](http://arxiv.org/abs/2611.06138)（2026-11-04）。SDC 方向最新仍为 2610.18557/2609.19743，均早于窗口且已被现有结论/方法条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（8 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2708` | [vllm-ascend #24703](https://github.com/vllm-project/vllm-ascend/issues/24703) | `DeepseekV2DecoderLayer` 用 `hidden_states.shape[0] != positions.shape[0]` 判 SP；T=1 时 `cdiv(1,TP)=1` 与 positions 相等，rank1..TP-1 跳过 AllGather、在零填充行算 attention/norm/logits；GLM-5.3 输出重复「eeee…」，T=1 各 rank hidden 差 0.92~2.54、logit 差 3.83，T≥2 正常 |
| `INF-2709` | [vllm-ascend #24664](https://github.com/vllm-project/vllm-ascend/issues/24664) | Mooncake V1 hybrid 三处页映射错：cache spec repr 序列化丢嵌套字段（KeyError block_size）、裁剪 SWA 表把绝对页号当列表下标、CircularBuffer state ID 按注意力页展开；3 个定向单测在社区基线 failed，修复 PR #24578 open 未合入 |
| `INF-2710` | [cann/ops-transformer #9338](https://gitcode.com/cann/ops-transformer/issues/9338) | `ffn_wb_gather_out_all.h` 的 `globalXOffset` 把 `hStart`（元素）直接加到 int8 字节地址，未乘 `tokenDtypeSize_`；A3 fp16/bf16 H>45488 时 y 第二块起错位，H=50000 错 3,509,024/3,600,000 元素，首错 45488 |
| `INF-2711` | [cann/ops-transformer #9358](https://gitcode.com/cann/ops-transformer/issues/9358) | `!17842` 删 768 B 缓冲后 `sizeof(UbLayout)=261120` 恰等于 FD 工作区终点，vselr 索引表动态分配落在该处被 FD 覆盖；950 长 KV（102408）attention out PctRlt 90.05%、MaxRelErr 1.975，LSE 全过；修复 PR !18545/!18548 加绝对偏移与 static_assert |
| `INF-2712` | [triton-ascend #3692](https://github.com/triton-lang/triton-ascend/issues/3692) | Triton-Ascend 3.2.2 在 950PR 上对 FLA scalar-gated common-dv kernel 默认自动子块绑定调度错误，K=64 输出非有限、K=32/48/96 相对 RMS 0.223/0.133/0.089；关闭 binding 后 3.76e-6，3.2.2.post2 通过 |
| `INF-2713` | [transformers #51709](https://github.com/huggingface/transformers/issues/51709) | v5 的 `DbrxRotaryEmbedding` 从 `config.rope_parameters['rope_theta']` 取 base，DBRX 把 500000 存在 `attn_config`、未填充该字段，回退 10000；2 层随机权重 64 token logits 相对差 8.4e-2、top-1 一致率 82.8%，v4.57.6 正常 |
| `INF-2714` | [sglang #55387](https://github.com/sgl-project/sglang/issues/55387) | `QSAIndexer.__init__` 与主注意力共用同一 RoPE 对象，`apply_rope` 对 compressed key 取组位置时原地改写 `position_cos/sin`，后续层用错位置旋转 q/k；Ascend NPU 上 decode graph 与 eager 分歧、生成 token 变化甚至 tool call 翻转 |
| `INF-2715` | [vllm #71782](https://github.com/vllm-project/vllm/issues/71782) | FLEX_ATTENTION mask 把 `seq_len` 之后 score 置 -inf，但 `p@v` 仍遍历整个 V block，`0×NaN=NaN`；B200 block 128/16 只向尾部写 NaN 时 3/3 输出非有限，TRITON_ATTN/FLASH_ATTN 0/6 |

`effect.objects` 均按物理因果直接度排序：隐状态/KV状态/数值结果在前，输出内容/输出分布在后。8 条关系均为空（RAG 与训练库查询未命中同机制条目）。

## 7. 补充、更正与旧来源回访

- `INF-2489`（triton-ascend 编译路径 4 dtype 静默错值）：新增证据 [Ascend/pytorch #6571](https://gitcode.com/Ascend/pytorch/issues/6571)。该单定位 `torch_npu/_inductor/triton_experimental/codegen/triton.py:5245-5259` 无条件把 `fp64/*fp64` 签名改写为 `fp32/*fp32`、由 launcher 影子缓冲回写；输出 dtype 仍是 float64，池化/上采样反向等 allowlist 外节点只剩 f32 精度，与本条 pow/f64 同源，触发面从 4 个 dtype 组合扩大到所有 fp64 图输入。
- `INF-2681`（DynamicMxQuant 最小 E8M0 scale 丢 Y）：新增证据 [cann/ops-nn #11782](https://gitcode.com/cann/ops-nn/issues/11782)。同一 `ComputeScaleOCP`/`MxQuantComputeScaleOCP` 机制存在于 RmsNormDynamicMxQuant / AddRmsNormDynamicMxQuant V1/V2（950、CANN 9.3.0，gamma=2^-119 时 32 个 Y 全 0x00，2^-118 正常）；触发面从 dynamic_mx_quant 扩展到 RmsNorm 量化族。
- 旧来源回访 3 条：
  - `INF-1247` 来源 [vllm #50427](https://github.com/vllm-project/vllm/issues/50427) 已于 2026-12-04T02:00:15Z **closed / not_planned**，未附修复 PR；closed 不代表已修复，原缺陷描述仍成立。
  - `INF-0016` 来源 [triton #10821](https://github.com/triton-lang/triton/issues/10821) 为 **closed / completed**（updated 2026-07-17，早于本条入库），未见关联修复 PR 编号，发布版本是否含修复未核实。
  - `INF-1181` 来源 [sglang #32807](https://github.com/sgl-project/sglang/issues/32807) 为 **closed / completed**（updated 2026-09-28），未见关联修复 PR 编号，发布版本是否含修复未核实。
- RAG 返工单 2 条已核销：`INF-2679`（weak_retrievability，补充「token 数非 128 整数倍、尾部行、结果乱漂」等可观测表象词）与 `INF-2706`（topology_inversion，`effect.objects` 改为 `["数值结果","输出分布"]`），`done-todo` 均返回 `status=done`。修改限于 `effect.detail`/`effect.objects` 与 notes，未改原始证据。

## 8. 拒收 / 留观

完整 URL 清单见 `catalog/rejected.md` R.8；本节只列主项：

- **留观：** [vllm-ascend #24607](https://github.com/vllm-project/vllm-ascend/issues/24607)（turboquant_4bit_nc 多分配的 bf16 attn KV 组从未写入、dump 全零，当前推理输出正确，归属未定）、[vllm #71781](https://github.com/vllm-project/vllm/issues/71781)（TRITON_ATTN 量化 KV + 滑动窗口把 null block V scale 乘进输出，与 `INF-2715` 同属 masked KV 0×NaN，待审计合并）。
- **拒收：** [vllm-ascend #24659](https://github.com/vllm-project/vllm-ascend/issues/24659)（block size 变化影响前缀命中/TTFT，纯性能与测试覆盖缺口）、[cann/hccl #1109](https://gitcode.com/cann/hccl/issues/1109)（旧 HCCL_ALGO 语法仅 WARNING 回退，配置/性能，无数值错误）、[vllm-ascend #24699](https://github.com/vllm-project/vllm-ascend/issues/24699)（DFlash2 接受率 0%，根因未定位，暂按投机/性能路径）。
- **契约外非法输入（GIGO）：** [cann/ops-transformer #9100](https://gitcode.com/cann/ops-transformer/issues/9100)（需传短出参，kernel 按 num_experts 越界写）。
- **训练域归口：** [cann/ops-nn #10235](https://gitcode.com/cann/ops-nn/issues/10235)（ChunkLoss V 非 8 倍数 sumOut 多算一列/507015，纯训练 loss），本库不新建 `INF-*`。

## 9. 未覆盖范围与缺口

- NPU 22 仓 API 采集完整，但 4607 条增量中仅 324 条高信号进入二级筛选、约 20 条深读；其余高信号候选只按标题/摘要判定，未读正文。
- 1255 条窗口内新建中，924 条是 PR；PR 侧大多只做标题分类，未逐条查 CI/合并状态。
- 3352 条旧条目更新只做标题级变化核对，未逐条回访；`cann/ops-nn`、`cann/ops-math` 的批量文档/UT 提交按规则跳过。
- GitHub 仅检索 issue（`is:issue`），未单独跑 PR 搜索；A/B 两组合并 381 条中 7 条深读，其余按标题/摘要分类。
- 深读候选未出现 Search API 额度耗尽；所有请求均带 7 日 cutoff，分页完整（vllm B 组 2 页，其余 1 页）。
- 本轮未对训练库做独立扫描；跨库仅在拟新建条目前用 `training_error_review/tools/catalog_tool.py find '<URL>'` 查重（8 条均 0 命中），未发现需标 `cross` 的同源同机制条目。

## 10. 编目与校验

- 新写入 8 条后：`entries=2715`，`pending_audit=9`（含 2026-12-03 的 1 条待审计）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate` 返回 `"ok": true`，`n_errors=0`，`n_warnings=68`（既有模式/留观告警，未新增错误）。
