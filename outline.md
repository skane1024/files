# MoE FFN 算子串讲大纲

> 目标：让听众在开场 3 页内建立全局框架，之后每一页都回答「为什么这样设计」。
> 主线：`计算定义 → 硬约束 → 全景方案 → 约束驱动的设计决策 → 关键实现 → 资源账 → 收益与风险`。

---

## 0. 串讲说明

- **听众与侧重**
  - 领导：§1、§2、§3、§4、§9、§10 —— 讲问题、方案、资源代价、风险与后续
  - 同事：重点 §5、§6、§7，配合代码走读
- **两套讲法**
  - 完整版：按 §1 → §11 顺序
  - 精简版（时间紧）：§1 → §2 → §3 → §4 → §9 → §10，其余作为备用页
- **贯穿全场的叙事**：拿一个 token 走一遍完整路径，每章都回到这条路径上加细节

---

## 1. 开场：一个 token 的一生（1 页）

**一句话结论**：这是一个「VDSP 调度 + NPU 算专家 + VDSP 算加权求和」的 MoE FFN 算子，专家串行、
流水并行，输入输出都是 NP128 组优先布局。

**路径六步**（配一张流程图，后续章节反复引用）：

1. 读 router 行，扫描出「本专家选中的 token 列表」
2. 按 token id 把特征 gather 成 NPU 输入布局（DDR→DDR）
3. 启动 NPU 算这个专家
4. NPU 输出搬回 LM，展开成 token 连续
5. 读回输出 buffer 中该 token 的旧累加值，反量化 + 加权累加 + 重新量化
6. scatter 写回输出 DDR 的原位置

**要让听众记住的两个词**：`组优先布局`、`三层流水`。

---

## 2. 问题与硬约束（1–2 页）

**计算定义**

```
out[t] = Σ_{e ∈ S(t)} W[t][e] · Expert_e(x[t])
```

不显式存 topk 索引，由权重是否为 0 隐式表示。

**三个硬约束**

| 约束 | 数值 | 后果 |
| --- | --- | --- |
| 数据按 NP128 组优先排布 | 3072 = 24 × 128，每组 128B | 取一个 token 要 24 段不连续数据，必须 gather/scatter |
| NPU 单次 token 上限 | 72 | 一个专家的 100 个 token 要拆成 2 个 NPU batch |
| LM 容量 | 128KB / bank | 加权求和一次只能 12 个 token，要再拆 sub-batch |

**规模数字**：1024 token、3072 维、116 专家、router 为 `(1,1,116,1024)` 的 f16。

---

## 3. 方案全景（1 页，全场最重要）

**一张图讲完**：专家级串行 → NPU batch 级 ping-pong → LM sub-batch 级 ping-pong。

**分工表**

| 角色 | 职责 |
| --- | --- |
| DDR | 输入、router、输出、NPU 输入/输出、temp |
| VDSP | 调度、router 扫描、DMA、加权求和、量化、多核同步 |
| DMA | DDR↔LM、DDR→DDR gather、LM→DDR scatter |
| NPU | 单个专家计算，输入输出都在 DDR |

**一句话点题**：算子是 NPU 的调度者，不生成 NPU 命令。

---

## 4. 约束驱动的设计决策（1–2 页，核心说服力）

| 约束 | 设计决策 | 关键参数 |
| --- | --- | --- |
| 组优先布局 | 2D 描述符 gather/scatter，按 token id 索引 | `ROW_BYTES=128`，pitch 按用途取 `token_nums*128` 或 `npu_max_tokens*128` |
| 逐 token 搬太慢 | 批量提交描述符 + 双 channel 交替 | `DMA_QUEUE_DEPTH=28` |
| NPU 单次 72 | 专家内分 NPU batch，pitch 固定为 `npu_max_tokens` | 尾批也按满批摆放，NPU 子图布局与 token 数无关 |
| LM 只有 128KB | 由容量公式反推 batch 大小 | case 得 `MAX_BATCH_TOKENS=12`，`LM_BANK_SIZE≈116KB` |
| 专家串行 | 预取：下一专家 router 行、token 列表、下一个 NPU batch | 双缓冲 + `npu_kick_pending` |
| NPU 与 VDSP 可并行 | 先启动后等待 | 等当前 NPU → 立刻 kick 下一个 → 再算当前 |

**讲法提示**：这一页不要念表，挑「LM 只有 128KB → 12 个 token」和「专家串行 → 三级预取」两个例子讲推导过程。

---

## 5. NPU 调用方式（2 页，技术重点）

- **命令预生成**：编译器为每个专家切好一份 cmd + coef，运行时只做 `base + offset`
- **一次 kick 的 7 个寄存器**：CMD_BASE、ALT_ADDRESS1~4（input/output/coef/temp）、
  ALT_ADDRESS_USED、CONTROL
- **CONTROL 编码**：`(((min(2048, cmd_size)/32)-1)<<1) | 0x1 | (mmu_hwid<<12)`，
  即「命令长度 + 启动位 + MMU hwid」
- **对齐要求**：cmd 地址 256B 对齐、大小按 32B 计、上限 2048B、不含 256B padding
- **地址换算**：S6 用 `addr_delta[buffer_id]` 一次加法；N03 同物理地址，另加每 cluster 的 NPU 基址
- **双 NPU**：两套 cmd 按高低位打包，先配置再一起 kick；对上层就是「一次专家计算」
- **等待**：`wait_NPU_done_dual()`，只在使用结果前等

**要强调的一点**：NPU 的启动只由 core0 做，两核用 `cluster_barrier()` 对齐。

---

## 6. 数据搬运（1–2 页）

- **布局对比图**：组优先 vs token 连续，标出一个 token 的 24 段
- **2D 描述符四元组**：`ROW_BYTES / SRC_PITCH / DST_PITCH / NUM_ROWS`，一次搬一个 token 的 24 组
- **五处关键搬运**
  1. router 行加载（1D，DMA ch1，双缓冲）
  2. token 特征 → NPU 输入（DDR→DDR，组优先，pitch=`npu_max_tokens*128`）
  3. NPU 输出 → LM（展开成 token 连续）
  4. 输出 buffer 旧累加值 → LM（按 token id 索引取）
  5. LM → 输出 DDR（按 token id 散写回）
- **优化点**：批量描述符、双 channel 交替提交、`dma_barrier` 只在使用前等
- **单 token 路径**：不做 gather，NPU 直接读写；`NPU_PAD=2` —— NPU 要求把 1 个 token padding 到 2，
  所以组间距是 256B

---

## 7. 加权求和与量化策略（1–2 页，亮点）

**递推公式**

```
acc = (q - z_npu) * s_npu * w + (a - z_out) * s_out
out = clamp(round(acc / s_out) + z_out, -128, 127)
```

**两条路径，两种策略**

| 项 | encoder（多 token） | decoder / Prefill（单 token） |
| --- | --- | --- |
| 累加器位置 | 输出 DDR | LM |
| 累加精度 | int8 域，每个专家后重新量化 | f16 域，所有专家后只量化一次 |
| 原因 | 跨专家、跨 NPU batch 必须落盘 | 整块 6KB，可以一直留在 LM |
| 精度代价 | 每次量化有累积误差 | 只量化一次，误差最小 |

**kernel 实现**：int8 每 token 96 次向量乘加（24 组 × 4），f16 路径每次 64B、同样 96 次。

**符号约定**（容易看错，主动说明）：kernel 内统一用「加取负 zp」的形式，所以调用方传 `-zp`；
decoder 路径直接传 `z`。所有 zero point 按 int8 解释。

**精度 TODO**：`1/out_scale` 用 f16 表达，scale 很小时可能被截断。

---

## 8. 资源预算与调参（1 页，体现工程完成度）

**LM 预算（encoder）**

```
max_tokens_by_bank = (120KB - 4×router行) / (3 × n_dims)
                   = (122880 - 8192) / 9216 = 12
LM_BANK_SIZE       = 12×3072×3 + 2048×4 = 118784 B ≈ 116KB
```

- 为什么每 token 3 份：`in_cur`（NPU 输出）、`in_acc_sum`（旧累加）、`acc_sum_new`（新结果），各 ping-pong
- 双 bank 分配：bank0 放 pa 组、bank1 放 pb 组，各 112KB

**temp 预算**：`io_size = align4K(n_dims × npu_max_tokens) = 216KB`，
temp = 输入 ping/pong + 输出 ping/pong + NPU 中间结果 ≥ 4×216KB = 864KB；
N03 放本核 OCM，其余放 DDR。

**单 token 路径**：`io_size = align4K(3072×2) = 8KB`，temp 共 24KB。

**参数联动**

| 调大 | 收益 | 代价 |
| --- | --- | --- |
| `npu_max_tokens` | NPU 调用次数减少 | temp 线性增大 |
| `MAX_BATCH_TOKENS` | DMA 次数减少 | LM 按 3×n_dims 线性增大，且受 `DMA_QUEUE_DEPTH=28` 限制 |
| 专家数 / token 数 | — | router 行与 fixed overhead 增大，batch 变小 |

---

## 9. 两条路径与多核（1 页）

**路径判据**：`out_fm_shape_valid.fm_c == 1` → decoder / Prefill，否则 encoder。

**多核切分**：每个 NPU batch 的 token 按「商 + 余数」分给 core0/core1，
各自维护自己的 sub-batch 与 ping-pong；NPU 输出两核共享只读；decoder 只有 core0 干活。

| 阶段 | core0 | core1 |
| --- | --- | --- |
| router 预取 / token 扫描 | 做 | 做 |
| NPU gather + kick | 做 | 不做 |
| 加权求和 + scatter | 自己区间 | 自己区间 |
| cluster_barrier | 参与 | 参与 |

---

## 10. 正确性保障与限制（1 页）

**隐含约定**

1. 输出 buffer 必须预置为 `out_zeropoint`（等价数值 0），否则首次反量化旧值带偏置
2. router 未选中位置必须精确为 0（encoder 判非 0，decoder 判 ≥ 1e-5）
3. 每个专家一份 cmd/coef，cmd 256B 对齐、≤2048B
4. 单 token 路径要求 NPU 子图按 2 token 编译
5. 只有 global core 0/1 进入算子
6. 专家数上限 116

**风险与待办**（主动讲，显得有掌控）

- 两个 token 扫描阈值写法不统一，建议收敛
- int8 域累加精度与 f16 路径的差异可量化对比
- `1/out_scale` 的 f16 精度 TODO
- LM batch 与 `npu_max_tokens` 的调优空间（用实测数据说话）

---

## 11. 效果与后续（1 页，领导关注）

**收益点**

- NPU 与 VDSP 加权求和重叠（先 kick 后 wait）
- 专家级预取：router 行、token 列表、下一个 NPU batch 全部提前
- 批量 DMA + 双 channel，替代逐 token 提交
- 同一套 NPU 命令同时服务 encoder 与单 token 路径

**建议补充的实测数据**（有就放，没有就说明在测）

- gather/scatter、加权求和、NPU 三段的耗时占比
- NPU 利用率 / 与串行基线的加速比
- LM batch 从 12 调到 N 的收益曲线

---

## 12. Q&A 预案

| 问题 | 回答要点 |
| --- | --- |
| 为什么专家必须串行？ | 每个专家只有部分 token（约 100 个），且 NPU 子图与 coef 都按专家切分；串行 + 预取已能把 NPU 填满 |
| LM 为什么只有 12 个 token？能调大吗？ | 由 3 份缓冲 × n_dims 反推；调大受 128KB bank 与 `DMA_QUEUE_DEPTH=28` 限制 |
| int8 反复量化精度够吗？ | 每专家一次 requant，误差有界；decoder 单 token 改 f16 累加只量化一次，可对比验证 |
| 为什么单 token 路径要 padding 到 2？ | NPU 硬件要求 token 数从 1 补到 2，所以组间距是 256B |
| 多核会不会写冲突？ | 按 token 区间切分，输出区域不重叠；NPU 输出只读共享；用 `cluster_barrier` 对齐 |
| 瓶颈在 DMA 还是 NPU？ | 取决于专家 token 数与 LM batch，需实测；批量 DMA 与预取就是为削 DMA 开销 |
| NPU 命令怎么来的？ | 编译器按专家预生成 cmd/coef，运行时只填地址与长度寄存器 |
| 输出为什么必须先置 `out_zeropoint`？ | 非对称量化下 `(zp - zp) * scale = 0`，否则首次累加带固定偏置 |

---

## 附录

### A. 必做三张图

1. **数据布局图**：组优先 `(1,24,1024,128)` vs token 连续，标出一个 token 的 24 段
2. **时间线图**：专家级 / NPU batch 级 / LM sub-batch 级三层，标出 ping-pong 与 barrier
3. **预算图**：LM 双 bank 116KB 分配 + temp 4×216KB 布局

### B. 代码走读顺序（同事版）

`MOE_FFN` → `moe_ffn_encoder_int8` / `moe_ffn_decoder_int8` → `expert_NPU_kick(_multi_core)`
→ `gather_ddr2ddr_np128_*` / `gather_ddr2lm_np128_np1_*` / `scatter_lm2ddr_np1_np128_*`
→ `expert_token_search(_opt)` → `MOE_FFN_WSUM_INT8_F32`

### C. 术语表

| 术语 | 含义 |
| --- | --- |
| NP128 | 特征维按 128 一组切分、按组优先存储的布局 |
| NPU batch | 一个专家内按 `npu_max_tokens` 切出的一次 NPU 计算 |
| LM sub-batch | 一次能搬进 Local Memory 做加权求和的 token 组（12 个） |
| ping-pong | 双缓冲：算当前、预取/启动下一个 |
| requant | 反量化累加后重新量化回 int8 |
| OCM | N03 上每个 core 独立的一段片上内存（3MB），用作 temp |
