# MoE FFN 算子（VDSP + NPU）实现说明

本文档说明 `moe_ffn_int8.c` / `vdsp_moe_ffn.h` 中 MoE FFN 算子的实现方式，包括数据布局、DMA 搬运、
NPU 调用、专家路由、加权求和、流水线、Local Memory 预算与多核切分。

---

## 1. 概述

### 1.1 计算定义

MoE FFN 的每个输出 token 是若干被选中专家输出的加权和：

```
out[t] = Σ_{e ∈ S(t)}  W[t][e] · Expert_e(x[t])
```

- `x[t]`：第 t 个 token 的输入特征（int8，非对称量化）
- `W[t][e]`：router 给出的「token t 对专家 e」的权重（f16）
- `S(t)`：被选中的专家集合。实现上不显式存 topk 索引，而是由权重是否非零隐式表示
- `Expert_e(·)`：单个专家的子图，由编译器编译成固定 shape 的 NPU 命令（cmd stream）与系数（coef）

### 1.2 硬件分工

| 角色 | 职责 |
| --- | --- |
| DDR | 输入特征、router 权重、输出、NPU 输入/输出、temp 均驻留于此 |
| VDSP | 整体调度：router 扫描、DMA 搬运、加权求和(量化/反量化)、多核同步 |
| DMA | DDR↔VDSP Local Memory；DDR→DDR（把稀疏 token 按 NP128 布局 gather 成 NPU 输入） |
| NPU（VHA） | 执行单个专家的矩阵计算，输入输出都在 DDR |

一个典型 case（后文所有数值都以此为例）：

| 项 | 值 |
| --- | --- |
| token 数 | 1024 |
| 每个 token 特征维度 `n_dims` | 3072 |
| NP128 分组数 `groups` | 3072 / 128 = 24 |
| 单组字节数 `data_bytes` | 128 B |
| 专家数 `expert_count` | 116 |
| NPU 单次 token 上限 `npu_max_tokens` | 72 |
| LM 单次加权求和的 token 上限 `MAX_BATCH_TOKENS` | 12（由 LM 容量推导，见 §8） |

### 1.3 数据排布

输入/输出的逻辑维度是 `(1, 3072, 1024, 1)`，但实际 DDR 排布是 NP128 拆分后的
`(1, 24, 1024, 128)`：把每个 token 的 3072 维按 128 一组切成 24 组，**按组优先**存储，
即先把所有 1024 个 token 的第 0 组连续排完，再排第 1 组，以此类推。

```
group 0 : [t0 128B][t1 128B] ... [t1023 128B]
group 1 : [t0 128B][t1 128B] ... [t1023 128B]
...
group 23: [t0 128B][t1 128B] ... [t1023 128B]

token t 的第 g 组地址 = base + g * token_nums * 128 + t * 128
```

因此取一个完整 token 的 3072 维需要 24 段不连续的 128B，这也是算子必须做 gather/scatter 的原因。
router 权重是 `(1, 1, 116, 1024)` 的 f16，`fm_w = 116` 为专家数，`fm_c = 1024` 为 token 数，
一个专家的 router 行连续 1024 个 f16（2048 B）。

### 1.4 两条执行路径

| 路径 | 判据 | 实现函数 | token 数 |
| --- | --- | --- | --- |
| encoder（多 token） | `out_fm_shape_valid.fm_c > 1` | `moe_ffn_encoder_int8` | 1024 |
| decoder / Prefill 阶段（单 token） | `out_fm_shape_valid.fm_c == 1` | `moe_ffn_decoder_int8` | 1 |

判据在 `MOE_FFN` 入口计算：`bool is_decoder = (out_fm_shape_valid.fm_c == 1);`（编译器改了 shape）。
单 token 路径在本文中同时称为 decoder 与 Prefill 阶段。

两条路径的核心差异：

| 项 | encoder | decoder / Prefill |
| --- | --- | --- |
| 专家内 token 数 | 最多 1024，需要 gather/scatter | 1，NPU 直接读原 DDR |
| 累加精度 | int8 域累加（每个专家后重新量化） | f16 域累加（所有专家后只量化一次） |
| 累加器位置 | 输出 DDR（跨专家、跨 NPU batch 都要落盘） | LM |
| 多 VDSP 核 | core0 + core1 按 token 切分 | 仅 core0 |
| NPU 输入/输出组间距 | `npu_max_tokens * 128` | `2 * 128`（`NPU_PAD = 2`） |

---

## 2. 接口与参数

### 2.1 入口

```c
XAI_ERR_TYPE MOE_FFN(void *param, const void *in_data);
```

`param` 指向 `S_MOE_FFN_OP_PARAM`，`in_data` 在 S6 上携带 NPU 上下文（N03 上不用）。

入口做的事情按顺序：

1. **核过滤**：`XMP_GET_CORE_ID_GLOBAL()` 不是 0/1 的核直接返回 `XAI_ERR_OK`。
2. **NPU 基址初始化**：`vha_base_addr_init()`（N03 上每个 cluster 的 NPU 基址不同，S6 固定）。
3. **DDR 地址解析**：`get_buffer_addr(id) + offset`，分别得到
   `in1_ddr_load_addr`（token 特征）、`in2_ddr_load_addr`（router）、`fm_ddr_store_addr`（输出）。
4. **temp buffer 定位**：
   - N03 且使能 `USE_OCM`：`temp_addr = OCM 起始地址`（每个 core 一段 3 MB 的 OCM，
     由 `ocm_range_of(XMP_GET_CORE_ID())` 取，各核互不干扰）；
   - 否则：`temp_addr = get_buffer_addr(temp_ddr_id) + temp_ddr_offset`，即外部 DDR。
5. **NPU 上下文**（仅 S6）：
   - `npu_ctx.vha = ((uint64_t *)in_data)[16]`
   - `npu_ctx.cmd = ((uint64_t *)in_data)[17]`
   - `npu_ctx.task = ((struct aisys_task *)npu_ctx.cmd)->user_cmd`
6. **参数搬运**：把每专家的 cmd/coef 偏移与大小、每专家的 NPU 输出 scale/zero point、
   `expert_count` 拷进 `S_MOE_FFN`。
7. **分发**：`is_decoder ? moe_ffn_decoder_int8(...) : moe_ffn_encoder_int8(...)`。

### 2.2 `S_MOE_FFN_PARAM_ADDRLESS`（与地址无关的参数）

| 字段 | 含义 |
| --- | --- |
| `in1/in2/out_fm_shape`、`out_fm_shape_valid` | 形状。`out_fm_shape_valid.fm_h = n_dims`，`fm_c = token_nums`；`in2_fm_shape.fm_w = 专家数` |
| `in1/in2/out_fm_format_type` | 输入/输出 DDR 的格式类型（NP128 等） |
| `input1/2_dtype`、`output_dtype` | 量化位宽（本实现为 int8） |
| `in1_scale` / `in1_zeropoint` | 输入量化参数（未启用 NPU 时作为 NPU 输出的量化参数使用） |
| `in2_scale` / `in2_zeropoint` | router 输入量化参数（实现中未参与计算） |
| `out_scale` / `out_zeropoint` | 算子输出量化参数 |
| `npu_max_tokens` | NPU 一次最多处理的 token 数（case 中为 72） |

### 2.3 `S_MOE_FFN_OP_PARAM`（与地址相关的参数）

| 字段 | 含义 |
| --- | --- |
| `in1_ddr_load_id` / `in2_ddr_load_id` / `fm_ddr_store_id` | 三个主 buffer 的 buffer id |
| `in1_ddr_load_offset` / `in2_ddr_load_offset` / `fm_ddr_store_offset` | 对应 buffer 内偏移 |
| `temp_ddr_id` / `temp_ddr_offset` | NPU 中间结果 temp buffer（OCM 关闭时使用） |
| `expert_npu_cmd_ddr_id` / `expert_npu_coef_ddr_id` | 所有专家的 NPU cmd / coef 所在 buffer |
| `npu_cmd_offset[116]` / `npu_cmd_size[116]` | 每个专家 cmd 在 cmd stream 中的偏移与大小 |
| `npu_coef_offset[116]` / `npu_coef_size[116]` | 每个专家 coef 的偏移与大小 |
| `npu_out_out_scale[116]` / `npu_out_zero_point[116]` | 每个专家 NPU 输出的量化参数（逐专家） |
| `expert_count` | 专家总数（encoder 循环以它为准） |

cmd/coef 由编译器按专家预先切分好，运行时只做 `base + offset`，不再生成命令。

### 2.4 `S_NPU_KICK_CTX`（NPU kick 预计算上下文）

每次 kick NPU 都要配置寄存器，其中大量量在一次推理内固定。`npu_kick_ctx_init()` 在入口预计算：

| 字段 | 含义 |
| --- | --- |
| `vha` / `cmd` / `task` | NPU 执行环境句柄 |
| `cmd_stream_addr_npu` | S6 上 NPU 视角的 cmd stream 基址 |
| `mmu_hwid` | S6 上配置 `CONTROL` 寄存器用的 MMU hwid |
| `npu_base[id]` / `addr_delta[id]` | 每个 alt-address buffer 的 NPU 基址，以及 `npu_base - vdsp_base` 的差值 |
| `input1_id` / `output_id` / `coef_buffer_id` / `temp_buffer_id` | 各用途对应的 buffer id |
| `npu_cmd_offset/size[]`、`npu_coef_offset/size[]` | 每专家 cmd/coef 的偏移与大小 |
| `cmd_base_addr` / `coef_base_addr` | N03：两者与 VDSP 同物理地址空间，直接使用 VDSP 地址 |

`addr_delta` 的作用：同一块 DDR 在 VDSP 与 NPU 上的虚拟地址不同，而差值是固定的，于是

```
npu_addr = npu_base[id] + (vdsp_addr - vdsp_base[id])
         = vdsp_addr + delta[id]
```

把两次查表加一次减法简化成一次加法（S6 路径）。

---

## 3. DMA 搬运

### 3.1 描述符与批量提交

所有搬运都是 2D 描述符（`ROW_BYTES` / `SRC_PITCH` / `DST_PITCH` / `NUM_ROWS`），
即「按行搬 `NUM_ROWS` 次，每行 `ROW_BYTES` 字节，行间按 pitch 跨步」。

使能 `USE_DMA_OPT` 时，逐 token 的描述符会被打包成一次批量提交：

```c
#define DMA_QUEUE_DEPTH 28   // 一次批量提交最多 28 个描述符
#define gather_ddr2ddr_np128        gather_ddr2ddr_np128_2D_batched
#define gather_ddr2lm_np128_np1     gather_ddr2lm_np128_np1_2D_batch
#define scatter_lm2ddr_np1_np128    scatter_lm2ddr_np1_np128_2D_batched
```

- DDR→DDR 的 gather 用 2 个 channel 交替提交（`submit_ch ^= 1`），每批先 `dma_barrier_ch(ch)` 再提交，
  让上一批与本批重叠。
- 批量版本每批最多 28 个 token，剩余不足一批的单独提交。

### 3.2 搬运原语清单

| 函数 | 方向 | 源布局 | 目的布局 | 用途 |
| --- | --- | --- | --- | --- |
| `gather_ddr2ddr_np128_1D` | DDR→DDR | NP128，组优先 | NP128，组优先 | 单描述符版本（`t × g` 循环） |
| `gather_ddr2ddr_np128_2D` | DDR→DDR | 同上 | 同上 | 每 token 1 个 2D 描述符 |
| `gather_ddr2ddr_np128_2D_batched` | DDR→DDR | 同上 | 同上 | 批量描述符，encoder 主路径 |
| `gather_ddr2lm_np128_np1_2D` | DDR→LM | NP128，组优先 | token 连续（NP1） | NPU 输出 → LM |
| `gather_ddr2lm_np128_np1_2D_batch` | DDR→LM | 同上 | 同上 | 批量版本 |
| `scatter_lm2ddr_np1_np128_2D` | LM→DDR | token 连续 | NP128，组优先 | 加权结果写回原 token 位置 |
| `scatter_lm2ddr_np1_np128_2D_batched` | LM→DDR | 同上 | 同上 | 批量版本 |
| `dma_1d_sys2loc_ch_coeff` | DDR→LM | 连续 | 连续 | router 行加载 |

### 3.3 关键搬运

**(1) router 行加载**：一个专家的 router 行大小 `expert_token_size = token_nums * sizeof(f16)`
（case 中 2048 B），用 `dma_1d_sys2loc_ch_coeff` 直接搬到 LM，双缓冲预取下一个专家。

**(2) token 特征 → NPU 输入（gather，DDR→DDR）**

```c
gather_ddr2ddr_np128(local_memory, token_embedding_addr, npu_temp_addr_in[cur],
                     curr_token_id, first_cnt, token_nums, npu_max_tokens,
                     groups, data_bytes);
```

每个描述符搬「一个 token 的 24 组」：`ROW_BYTES = 128`，`SRC_PITCH = token_nums*128`，
`DST_PITCH = npu_max_tokens*128`，`NUM_ROWS = 24`。结果在 NPU 输入 buffer 中按组优先排布：

```
group g : [slot0][slot1] ... [slot(npu_max_tokens-1)]     // 每 slot 128B
slot i 的第 g 组地址 = npu_in + g * npu_max_tokens * 128 + i * 128
```

（第一个参数 `local_memory` 在 DDR→DDR 版本中不参与寻址。）

注意 pitch 固定用 `npu_max_tokens`，所以**最后一个不满的 NPU batch 也按满 batch 的步长摆放**，
NPU 子图的输入布局因此与 token 数无关。

**(3) NPU 输出 → LM（gather，DDR→LM）**

```c
gather_ddr2lm_np128_np1(in_cur[cur], npu_temp_addr_out[cur_npu], out_addr, gidx,
                        NULL /* 顺序取 */, npu_max_tokens, curr_batch_token_count,
                        groups, data_bytes, 0);
```

NPU 输出布局和输入一致（组优先，组间距 `npu_max_tokens*128`），展开到 LM 后变成
token 连续布局，一个 token 的 3072 字节全相邻：

```
[t0: g0|g1|...|g23][t1: g0|g1|...|g23]...
```

**(4) 已有累加值 → LM（gather，DDR→LM，按路由表）**

```c
gather_ddr2lm_np128_np1(in_acc_sum[cur], out_addr, out_addr, gidx, curr_token_id,
                        token_nums, curr_batch_token_count, groups, data_bytes, 0);
```

源是算子输出 DDR（布局同输入，组间距 `token_nums*128`），用 `curr_token_id` 把该批 token
对应的旧累加值取出。`token_ids == NULL` 表示顺序取，否则按索引表取。

**(5) 加权结果写回（scatter，LM→DDR）**

```c
scatter_lm2ddr_np1_np128(acc_sum_new[cur], out_addr, curr_token_id, gidx_local,
                         curr_batch_token_count, token_nums, groups, data_bytes);
```

`ROW_BYTES = 128`、`SRC_PITCH = 128`（LM 内连续）、`DST_PITCH = token_nums*128`、
`NUM_ROWS = 24`，按 token id 散写回输出 DDR 的原位置。

### 3.4 单 token 路径的搬运

单 token 路径不做 gather：NPU 直接读 `token_embedding_addr`，直接写 `npu_temp_addr_out`。

- NPU 输出 → LM：`ROW_BYTES = 128`，`SRC_PITCH = 128 * NPU_PAD = 256`，`DST_PITCH = 128`，`NUM_ROWS = 24`；
- LM → 输出 DDR：`ROW_BYTES = 128`，`SRC_PITCH = 128`，`DST_PITCH = 256`，`NUM_ROWS = 24`。

`NPU_PAD = 2` 的原因：单 token（decoder / Prefill）时 NPU 硬件要求把 token 数从 1 padding 到 2，
所以该路径上每个 NP128 组的步长是 `2 × 128 = 256 B`（128 B 有效 + 128 B padding），
temp 的 `io_size` 也按 `n_dims * NPU_PAD` 计算。

---

## 4. NPU 调用

### 4.1 寄存器配置

一次专家计算就是向 VHA 的 NPU 寄存器写入下列内容（`expert_NPU_kick`）：

| 寄存器 | 值 | 含义 |
| --- | --- | --- |
| `VHA_CR_OS0_CNN_CMD_BASE_ADDRESS` | `cmd_stream_base + cmd_offset` | 本专家的命令流起始地址 |
| `VHA_CR_OS0_CNN_ALT_ADDRESS1` | `input1_addr_npu` | alt 地址 1：专家输入 |
| `VHA_CR_OS0_CNN_ALT_ADDRESS2` | `output_addr_npu` | alt 地址 2：专家输出 |
| `VHA_CR_OS0_CNN_ALT_ADDRESS3` | `coef_base + coef_offset` | alt 地址 3：专家系数 |
| `VHA_CR_OS0_CNN_ALT_ADDRESS4` | `temp_addr_npu` | alt 地址 4：NPU 中间结果 |
| `VHA_CR_OS0_CNN_ALT_ADDRESS_USED` | `0x16001e` | 告知命令解码器本次用到哪几路 alt 地址，便于预取 |
| `VHA_CR_OS0_CNN_CONTROL` | 见下 | 命令长度 + 启动位 + MMU hwid |

`CONTROL` 的编码：

```c
uint32_t val32 = (((min(2048U, cmd_size) / 32U) - 1U) << 1) | 0x1 | (mmu_hwid << 12);
```

- 命令长度以 32 B 为单位、上限 2048 B，`-1` 后左移 1 位；
- `0x1` 为启动位；
- `mmu_hwid << 12` 仅 S6 有效，N03 上为 0。

寄存器只写不读，写完 `CONTROL` 即启动 NPU，VDSP 继续做自己的事，稍后 `wait_NPU_done_dual()` 等待完成。

### 4.2 地址换算（S6 vs N03）

| 项 | S6 | N03 |
| --- | --- | --- |
| 地址空间 | NPU 与 VDSP 各自的虚拟地址空间 | 同一物理地址空间 |
| input/output/temp | `addr + addr_delta[buffer_id]` | 直接使用 VDSP 地址 |
| cmd | `cmd_stream_addr_npu + cmd_offset` | `cmd_base_addr + cmd_offset` |
| coef | `npu_base[coef_buffer_id] + coef_offset` | `coef_base_addr + coef_offset` |
| mmu_hwid | 来自 task | 0 |

### 4.3 双 NPU

`expert_NPU_kick_multi_core` 支持一次给两个 NPU（`g_vha_base_addr` / `g_vha_base_addr_1`）下发命令：

- 参数里每个专家的 cmd 偏移按 `bits[31:0] = core0`、`bits[63:32] = core1` 打包，
  cmd 大小按 `bits[15:0] = core0`、`bits[31:16] = core1` 打包；单核时只用低半部分；
- N03 上先配置两个 NPU 的所有 alt 地址寄存器，最后一起写两个 `CONTROL` 启动；
- S6 上只走单 NPU 分支。

对上层来说，**一次 `expert_NPU_kick_multi_core` 就是「算一个专家」这一次计算**，
内部怎么切分由编译产物决定，算子逻辑不关心。

### 4.4 NPU 完成等待

`wait_NPU_done_dual()` 等待本次 NPU 计算结束（双 NPU 一起等）。encoder 与 decoder 都是
「先启动、后等待」，以便把 NPU 计算与 VDSP 的加权求和重叠起来（见 §7）。

---

## 5. 专家路由（token 扫描）

router 权重是 f16，未被选中的专家位置为 0。算子把「当前专家在所有 token 上的权重」
扫描成长度为 `expert_tokens` 的 token id 列表，后续 gather/scatter 与权重索引都用它。

### 5.1 encoder：SIMD 版本 `expert_token_search_opt`

```c
for (int d = 0; d < token_nums / XCHAL_IVPN_SIMD_WIDTH; d++) {
    IVP_LANX16_XP(vIn1, vaIn1, pIn1, 64);          // 64B = 32 个 f16
    mask = IVP_NEQNX16(vIn1, f16_zero);            // 非 0 即选中
    IVP_SQZN(token_idx_vec, curr_count, mask);     // 压缩出选中 lane 的下标
    vW = XCHAL_IVPN_SIMD_WIDTH * d;
    token_idx_vec = IVP_ADDNX16(token_idx_vec, vW);// 加上本块的基址
    IVP_SAVNX16_XP(token_idx_vec, vaOut, pOut, curr_count);
    token_count += curr_count / 2;                 // curr_count 是字节数，16-bit lane 要除 2
}
```

- 每个向量处理 `XCHAL_IVPN_SIMD_WIDTH` 个 f16，用掩码压缩（`SQZN`）把命中位置写成紧凑下标；
- `SQZN` 的写入长度以字节计，所以统计个数时 `/2`；
- 输出是 `uint16_t` 的 token id 列表，长度即该专家的 token 数。

### 5.2 decoder / Prefill：标量版本 `expert_token_search`

router 行长度为 `expert_count`（116），逐元素判断 `weight >= 0.00001` 收集专家 id，
得到本次 token 选中的专家（当前模型为 8 个）。

> 两个版本的阈值写法不同：encoder 用「非 0」，decoder 用「≥ 1e-5」。由于未选中位置是精确的 0，
> 两者等价；写文档/改代码时注意保持一致。

---

## 6. 加权求和与量化

### 6.1 数学定义

记 NPU 输出为 int8 的 `q`（逐专家参数 `s_npu`、`z_npu`），输出 buffer 中已有的历史累加为
int8 的 `a`（算子输出参数 `s_out`、`z_out`），该 token 的权重为 `w`（f16）：

```
acc   = (q - z_npu) * s_npu * w  +  (a - z_out) * s_out
out   = clamp(round(acc / s_out) + z_out, -128, 127)
```

`out` 本身又是下一次累加的 `a`，所以这是一个「反量化 → 加权累加 → 重新量化」的递推。

### 6.2 encoder：int8 域累加（每个专家后重新量化）

因为累加器放在输出 DDR 上（跨专家、跨 NPU batch 都要落盘），每个专家算完必须落回 int8，
所以每次都是「读旧值 → 反量化 → 加 `w·in` → 重新量化 → 写回」。

kernel 由宏 `MOE_FFN_WSUM_INT8_F32` 完成，每次处理 32 个元素（32 B int8 → 32 B int8）：

```c
IVP_LANX8S_XP(vIn8,  vaIn,  pIn,  VLEN);                 // 32B NPU 输出 int8
IVP_LANX8S_XP(vAcc8, vaAcc, pAcc, VLEN);                 // 32B 历史累加 int8
vF16In  = IVP_MULNXF16(IVP_FLOAT16NX16(IVP_ADDNX16(vIn8, in_zp), 0), in_scale);
vF16Acc = IVP_MULNXF16(IVP_FLOAT16NX16(IVP_ADDNX16(vAcc8, out_zp), 0), out_scale);
vInEven/Odd  = IVP_CVTF32NXF16_0/1(vF16In);              // f16 拆成偶/奇两组 f32
vAccEven/Odd = IVP_CVTF32NXF16_0/1(vF16Acc);
IVP_MULAN_2XF32(vAccEven, vWeight, vInEven);             // acc += w * in（f32）
IVP_MULAN_2XF32(vAccOdd,  vWeight, vInOdd);
vF16Acc = IVP_SELNXF16I(...IVP_SELI_INTERLEAVE_1_EVEN);  // 偶/奇交织回原顺序
vF16Acc = IVP_MULNXF16(vF16Acc, out_scale_p);            // out_scale_p = 1/s_out
vResult = IVP_MINNX16(IVP_MAXNX16(
              IVP_SUBNX16(IVP_FIROUNDNXF16(vF16Acc), out_zp), -128), 127);
IVP_SAVNX8S_XP(vResult, vaOut, pOut, VLEN);
```

其中 `in_zp = -z_npu`、`out_zp = -z_out`（见 §6.4），所以 `ADD(-zp)` / `SUB(-zp)` 等价于
`q - z_npu` 与 `round(·) + z_out`。

每 token 的调用次数：`groups × 4 = 24 × 4 = 96` 次，正好覆盖 `n_dims = 3072` 个元素。

权重索引与广播：

```c
xb_vecNxf16 vWeight = expert_token_weight[cur_e][curr_token_id[gidx_local + t]];
xb_vecN_2xf32 vWeight_32 = IVP_CVTF32NXF16_0(vWeight);   // 标量 f16 → f32，广播到所有 lane
```

f16 转 f32 是因为加权乘加在 f32 上做，最后再回 f16 做量化，兼顾精度与向量吞吐。

### 6.3 decoder / Prefill：f16 域累加（最后统一量化）

单 token 时整个累加器只有 `n_dims × 2 = 6 KB`（f16），可以一直留在 LM 里，所以：

1. 每个专家的 NPU 输出先整体反量化一次，写到 f16 workspace：

```c
vInF16 = IVP_MULNXF16(IVP_FLOAT16NX16(IVP_SUBNX16(vIn8, npu_out_zero_point_v), 0), npu_out_scale_v);
```

2. 所有选中专家在 f16 累加器上做 `acc += w * dequant(in)`（`MOE_FFN_WSUM_F16F32`，
   每次 64 B f16，`groups × 4 = 96` 次），中间不量化；
3. 循环结束后统一量化一次：

```c
vResult = clamp(round(acc * (1 / s_out)) + z_out, -128, 127);
```

这样 8 个专家的误差不会在 int8 上逐次累积。`MOE_FFN_WSUM_F16F32` 的定义不在本文件中
（当前版本已移除），按其命名与调用方式，语义为「f16 输入、f32 中间计算、f16 写回」。
注意调用处 `pAccLdF` 与 `pAccStF` 必须是两个指针：宏内 `_XP` 加载会先推进读指针，
再通过写指针落结果。

### 6.4 符号约定（容易看错的地方）

- kernel 里统一写成「加法的补码形式」，因此调用方传的是 **取负的 zero point**：
  `in_zp = 0 - z_npu`、`out_zp = 0 - z_out`，宏内用 `IVP_ADDNX16`；
- decoder 路径不做这种包装，直接传 `z`，宏外用 `IVP_SUBNX16`（反量化）和 `IVP_ADDNX16`（量化）；
- 所有 zero point 按 `int8` 解释（`(int8_t)` 截断），scale 按 f16 广播。

### 6.5 精度注意

- 输出反量化系数用 `1 / out_scale` 预先算好（`out_scale_recip_v`），代码里有 TODO：
  scale 很小时倒数可能被 f16 截断，需要提高精度时可改成 f32 或直接做除法；
- 未定义 `USE_NPU` 时（纯 VDSP 调试路径），NPU 输出的量化参数直接沿用输入量化参数
  （`npu_out_scale_v = in_scale_v`），此时 `npu_out_*` 数组不生效。

---

## 7. 流水线

### 7.1 encoder 的三层结构

| 层级 | 循环 | 并行手段 |
| --- | --- | --- |
| 专家级 | `expert_id = 0 .. expert_count-1` | 串行；预取下一个专家的 router 行与 token 列表 |
| NPU batch 级 | 每个专家 `ceil(expert_tokens / npu_max_tokens)` 个 batch | NPU ping-pong：等当前、立刻启动下一个 |
| LM sub-batch 级 | 每核 `ceil(per_core_tokens / MAX_BATCH_TOKENS)` 个 sub-batch | DMA ping-pong：算当前、预取下一个 |

核心时间线（单个 NPU batch）：

```
core0:  wait NPU 完成  →  gather 下一个 batch 的 token 到 npu_in[other]
                        →  kick NPU（下一个 batch / 下一个专家）
        barrier（两核对齐）
两核:   各自的 token 区间：
          gather NPU 输出 → in_cur         ┐
          gather 旧累加值 → in_acc_sum      ├ 当前 sub-batch
          预取下一个 sub-batch 的两路数据    ┘
          加权求和 → acc_sum_new
          scatter → 输出 DDR
        barrier，切换 ping-pong
```

要点：

- NPU 的启动只由 core0 做，两核通过 `cluster_barrier()` 对齐；
- **先启动下一个 NPU，再算当前的结果**，NPU 与 VDSP 的加权求和天然重叠；
- 每个专家的第 0 个 NPU batch 通常在上一个专家的最后一个 NPU batch 期间就被预取并启动，
  所以进入新专家时 `npu_kick_pending` 为 1，不需要重新 gather+kick；
- 下一个专家的 token 列表在**当前专家最后一个 NPU batch** 时扫描出来（`next_tokens_prefetched`），
  并通过交换 `token_id` / `next_token_id` 指针切换双缓冲；
- router 行的预取用 DMA ch1，与计算重叠；`dma_barrier()` 只在使用前才等。

### 7.2 encoder 伪代码

```c
load router row 0 -> w[0]
for (e = 0; e < expert_count; e++) {
    if (e + 1 < expert_count) load router row e+1 -> w[1]   // 预取
    token_ids = prefetched ? next_token_ids : scan(w[cur])
    npu_batches = ceil(n_tokens / npu_max_tokens)

    for (b = 0; b < npu_batches; b++) {
        n_b = min(npu_max_tokens, n_tokens - b * npu_max_tokens)
        next = (b+1 < npu_batches) ? (batch b+1, 同专家)
                                   : (专家 e+1 的第 0 个 batch，顺带扫描其 token 列表)

        if (core0) {
            wait_NPU_done_dual();
            if (next 有效) {
                gather(next.token_ids) -> npu_in[1-cur_npu]   // DDR→DDR
                expert_NPU_kick_multi_core(..., next.expert_id)
            }
        }
        barrier();

        // 两核按 token 切分 [c_start, c_start+c_count)
        for (sub = 0; sub < ceil(c_count / MAX_BATCH_TOKENS); sub++) {
            gather NPU 输出 -> in_cur[cur]          // NPU 输出布局 → token 连续
            gather 输出 DDR 旧值 -> in_acc_sum[cur]  // 按路由表
            if (还有下一个 sub-batch) 预取到 [nxt]
            加权求和 -> acc_sum_new[cur]            // 每 token × 96 次向量乘加
            scatter -> 输出 DDR
            barrier(); cur ^= 1; nxt ^= 1;
        }
        token_ptr += n_b;
        cur_npu ^= 1;
    }
    cur_e ^= 1;
}
```

### 7.3 decoder / Prefill 的流水

```c
load router 行（expert_count 个 f16）-> LM
expert_id[] = 扫描出的选中专家（8 个）
acc = 0（f16，n_dims）

kick NPU(expert_id[0]) -> out[0]
for (i = 0; i < selected; i++) {
    wait_NPU_done_dual();
    if (i + 1 < selected) kick NPU(expert_id[i+1]) -> out[1]   // ping-pong
    gather out[cur] -> LM int8
    反量化（一次）-> f16 workspace
    acc += w * dequant                      // f16 累加，不量化
}
acc -> int8（一次量化）-> 输出 DDR
```

只有 core0 执行，core1 只参与 barrier 后返回。

### 7.4 同步点

| 位置 | 同步 |
| --- | --- |
| 每一段 DMA 使用前 | `dma_barrier()` / `dma_barrier_ch(ch)` |
| 批量提交之间 | `dma_barrier_ch(submit_ch)` 后切换 channel |
| NPU 前后 | 启动后不等待，使用结果前 `wait_NPU_done_dual()` |
| 两核之间 | `MOE_FFN_MC_BARRIER()`（N03 多核为 `cluster_barrier()`，否则空操作） |
| 函数出口 | `MOE_FFN_MC_BARRIER()` + `arena_reset()` |

---

## 8. Local Memory 预算

LM 是两块独立的 bank（每块最大 128 KB），由 `arena_init_two_banks_split` 切分，
`arena_alloc` 按 bank 分配，函数结束 `arena_reset()` 归还。

### 8.1 encoder

```
expert_token_size  = token_nums * 2                    // 一个专家的 router 行
fixed_overhead     = expert_token_size * 4             // 权重 ×2 + token id ×2
LM_BANK_CAP        = 120 KB                            // 预留余量
max_tokens_by_bank = (LM_BANK_CAP - fixed_overhead) / (3 * n_dims)   // 每 token 要 3 份 int8
if (USE_DMA_OPT) max_tokens_by_bank = min(max_tokens_by_bank, DMA_QUEUE_DEPTH)
MAX_BATCH_TOKENS   = max_tokens_by_bank
acc_lm_size        = MAX_BATCH_TOKENS * n_dims
LM_BANK_SIZE       = acc_lm_size * 3 + expert_token_size * 4
```

代入 case 数值：

```
expert_token_size  = 1024 * 2 = 2048 B
fixed_overhead     = 8192 B
max_tokens_by_bank = (122880 - 8192) / (3 * 3072) = 12
acc_lm_size        = 12 * 3072 = 36864 B
LM_BANK_SIZE       = 36864*3 + 8192 = 118784 B ≈ 116 KB   （< 128 KB，可行）
```

为什么每 token 要 3 份：`in_cur`（NPU 输出）、`in_acc_sum`（旧累加值）、`acc_sum_new`（本批结果），
各自 ping-pong，所以每个 bank 里放 3 个 `acc_lm_size`：

| bank | 内容 | 大小 |
| --- | --- | --- |
| 0 | `expert_token_weight_pa`(2 KB) + `next_token_id`(2 KB) + `in_cur_pa` + `acc_sum_new_pa` + `in_acc_sum_pa`(各 36 KB) | 112 KB |
| 1 | `expert_token_weight_pb`(2 KB) + `token_id`(2 KB) + `in_cur_pb` + `acc_sum_new_pb` + `in_acc_sum_pb`(各 36 KB) | 112 KB |

### 8.2 decoder / Prefill

```
acc_lm_size        = n_dims                        // int8 源
acc_lm_size_f16    = n_dims * 2                    // 反量化 workspace
expert_token_size  = expert_count * 2              // router 行（decoder 只有 116 个值）

bank0 = acc_lm_size + acc_lm_size_f16 + expert_token_size   = 3072 + 6144 + 232
bank1 = acc_lm_size_f16 + expert_token_size                 = 6144 + 232
```

- bank0 的 `in_cur` 同时承担 int8 源和 f16 反量化 workspace，最后又被复用为量化输出 scratch；
- bank1 的 `in_acc_sum` 是整个 token 的 f16 累加器（`n_dims` 个 f16）。

### 8.3 temp buffer（NPU 中间结果）

encoder（单位 `io_size = align4K(n_dims * npu_max_tokens)`，case 中 216 KB）：

| 偏移 | 用途 |
| --- | --- |
| `temp + 0` | NPU 输入 ping |
| `temp + io_size` | NPU 输入 pong |
| `temp + 2*io_size` | NPU 输出 ping |
| `temp + 3*io_size` | NPU 输出 pong |
| `temp + 4*io_size` | NPU 推理中间结果（大小由编译产物决定） |

所以 temp 至少需要 `4 * io_size` 再加 NPU 中间缓冲（case 中 4×216 KB = 864 KB）。
N03 上 temp 放本核 OCM（每核 3 MB，两核互不干扰）；否则放外部 DDR。

decoder / Prefill（`io_size = align4K(n_dims * NPU_PAD)`，case 中 8 KB）：
`out_ping = temp`、`out_pong = temp + io_size`、`inter = temp + 2*io_size`，共 24 KB。

### 8.4 参数联动

| 参数 | 影响 |
| --- | --- |
| `npu_max_tokens` ↑ | NPU 调用次数 ↓，但 `io_size` 与 temp 需求线性 ↑ |
| `MAX_BATCH_TOKENS` ↑ | DMA 次数 ↓，但 LM 需求按 `3 × n_dims` 线性 ↑ |
| `DMA_QUEUE_DEPTH` = 28 | 批量描述符上限，同时限制 `MAX_BATCH_TOKENS` |
| `n_dims` ↑ | LM 每 token 占用 ↑，batch 自动变小 |
| `token_nums` ↑ | `expert_token_size` 与 fixed overhead ↑ |

---

## 9. 多核切分

encoder 中每个 NPU batch 的 token 在 core0/core1 之间按「商 + 余数」切分：

```c
int per_core = curr_expert_tokens / core_num;
int rem      = curr_expert_tokens % core_num;
int c_count  = per_core + (core_id < rem ? 1 : 0);
int c_start  = core_id * per_core + (core_id < rem ? core_id : rem);
```

| 阶段 | core0 | core1 |
| --- | --- | --- |
| router 行预取 / token 扫描 | 各自做一份（各自 LM 中的副本） | 同左 |
| NPU 的 gather + kick | 做 | 不做 |
| 加权求和 + scatter | 自己的 token 区间 | 自己的 token 区间 |
| `cluster_barrier()` | 参与 | 参与 |

每核独立维护自己的 ping-pong 索引与本核的 sub-batch 预算，NPU 输出 buffer 由两核共享只读。
decoder / Prefill 只有 core0 干活，core1 在入口 barrier 后直接返回。

---

## 10. 隐含约定与限制

1. **输出 buffer 需要预置为 `out_zeropoint`**（等价于数值 0）。encoder 里对应的填充代码已被注释掉，
   由外部/编译产物保证；否则第一次读旧值反量化会得到非零偏置。
2. **router 权重未选中位置必须精确为 0**（encoder 判非 0，decoder 判 ≥ 1e-5）。
3. **每个专家一份 cmd/coef**，cmd 地址必须 256 B 对齐，大小按 32 B 计、上限 2048 B，
   且不含 256 B padding；cmd/coef 偏移由编译器给出。
4. **NPU 子图输入布局固定**：组优先，组间距 `npu_max_tokens × 128`（单 token 路径为 `2 × 128`），
   实现依赖这个布局做 gather/scatter。
5. **单 token 路径要求 NPU 子图按 2 token 编译**（1 → padding 2），因此该路径有 `NPU_PAD = 2`。
6. **对齐**：`io_size` 4 KB 对齐；LM arena 64 B 对齐；DMA 以 128 B（NP128）为行粒度。
7. **量化**：输入/输出为 int8 非对称，scale 为 f16 广播；NPU 输出量化参数逐专家给出。
8. **执行核**：只有 global core 0/1 进入算子，其余核直接返回成功。
9. **专家数上限** `MOE_FFN_MAX_EXPERTS = 116`（cmd/coef/scale 数组按此定长）。

### 常量汇总

| 常量 | 值 | 位置/含义 |
| --- | --- | --- |
| `MOE_FFN_MAX_EXPERTS` | 116 | `vdsp_moe_ffn.h`，逐专家数组长度 |
| `NP` | 128 | NP128 分组宽度 |
| `data_bytes` | 128 | 单组字节数（int8） |
| `NPU_PAD` | 2 | 单 token 路径 NPU 的 token padding |
| `DMA_QUEUE_DEPTH` | 28 | 单次批量提交的描述符上限 |
| `LM_BANK_CAP` | 120 KB | LM 预算预留值 |
| `alt_addrs_used` | `0x16001e` | 本次用到的 alt 地址路数（input/output/coef/temp） |
| cmd 大小上限 | 2048 B | `CONTROL` 寄存器编码 |
| cmd 地址对齐 | 256 B | NPU 命令流要求 |

---

## 11. 代码索引

| 内容 | 符号 | 文件 |
| --- | --- | --- |
| 算子入口、参数解析、路径分发 | `MOE_FFN` | `moe_ffn_int8.c` |
| 多 token 主流程 | `moe_ffn_encoder_int8` | `moe_ffn_int8.c` |
| 单 token（decoder/Prefill）主流程 | `moe_ffn_decoder_int8` | `moe_ffn_int8.c` |
| 单 NPU kick | `expert_NPU_kick` | `moe_ffn_int8.c` |
| 双 NPU kick | `expert_NPU_kick_multi_core` | `moe_ffn_int8.c` |
| DDR→DDR gather（NP128） | `gather_ddr2ddr_np128_*` | `moe_ffn_int8.c` |
| DDR→LM gather（NP128→NP1） | `gather_ddr2lm_np128_np1_*` | `moe_ffn_int8.c` |
| LM→DDR scatter（NP1→NP128） | `scatter_lm2ddr_np1_np128_*` | `moe_ffn_int8.c` |
| router 扫描（SIMD / 标量） | `expert_token_search_opt` / `expert_token_search` | `moe_ffn_int8.c` |
| int8 加权求和 kernel | `MOE_FFN_WSUM_INT8_F32`（宏） | `moe_ffn_int8.c` |
| f16 加权累加 kernel | `MOE_FFN_WSUM_F16F32`（宏，本文件未包含定义） | — |
| LM 填充 | `moe_ffn_fill_bytes` | `moe_ffn_int8.c` |
| 参数结构体、NPU 上下文 | `S_MOE_FFN_PARAM_ADDRLESS` / `S_MOE_FFN_OP_PARAM` / `S_NPU_KICK_CTX` | `vdsp_moe_ffn.h` |
| NPU 上下文预计算 | `npu_kick_ctx_init` | `vdsp_moe_ffn.h` |

## 12. 外部依赖

以下符号由 oplib / 平台头文件提供，不在本目录内：

- **地址与寄存器**：`get_buffer_addr`、`vha_base_addr_init`、`g_vha_base_addr(_1)`、
  `VHA_CR_OS0_CNN_*`、`VHA_REG_WR64(_BY)`；
- **NPU 控制**：`expert_NPU_kick_prepare`（S6 准备执行环境）、`wait_NPU_done_dual`、
  `struct aisys_task` / `aisys_inference_task`；
- **DMA**：`dma_1d_sys2loc_ch_coeff`、`dma_2d_sys2loc_ch_coeff(_batched)`、
  `dma_2d_loc2sys_ch_coeff(_batched)`、`dma_barrier`、`dma_barrier_ch`；
- **LM 管理**：`arena_init_two_banks_split`、`arena_alloc`、`arena_reset`；
- **多核/日志**：`XMP_GET_CORE_ID`、`XMP_GET_CORE_ID_GLOBAL`、`CORE_NUM`、
  `cluster_barrier`、`LOG_DEBUG`；
- **向量指令**：Xtensa Vision 的 `IVP_*` intrinsic（`xb_vecNx*` / `valign`）。



第一是输出缓冲的初始值。encoder 路径把 out_addr 同时当作跨专家的累加器使用：第一个专家读取 out_addr 作为 acc，之后每个专家读改写一次。但文件开头清零 out_addr 的代码（moe_ffn_fill_bytes 相关段）已被注释掉。如果调用方不保证该缓冲已初始化为 zero point，首个专家的累加就会读到脏数据。另外，没有被任何专家选中的 token，其输出行从未被写入，同样依赖外部初始化。建议确认调用方的约定，或在算子内对未被选中的行显式写入 zero point。

第三是两套专家选择的判定条件不一致。标量版 expert_token_search 用的是 >= 0.00001，向量版 expert_token_search_opt 用的是 != 0。解码路径用标量版，编码路径用向量版。如果路由权重中存在极小正值（小于 1e-5），两条路径选出的 token 集合就会不同。建议统一判定条件。

第四是 out_scale_recip_v = 1 / out_scale 是在 f16 域中完成的，代码中的 TODO 也已指出，scale 很小时倒数会被截断。建议在 host 侧或 f32 域预先计算倒数，再以 f16 或 f32 形式传入。




二、数据搬运是最大的开销来源
对编码路径而言，每个专家、每个 token 都要从 out_addr 读出旧累加值、与 NPU 输出加权求和后再写回。设每个 token 平均被 K 个专家选中，DDR 上的累加器读写总量约为 2·T·K·n_dims 字节，还不包括 NPU 输入的 DDR→DDR 拷贝和 NPU 输出的读取。K 越大，这部分开销越明显。
更关键的是，每次读写都以 128 字节（NP）为粒度。gather_ddr2lm_np128_np1_2D 和 scatter_lm2ddr_np1_np128_2D 的每个描述符只搬运一个 group，n_dims 较大时每个 token 要拆成多个小块。小粒度 DMA 的启动开销占比高，可以考虑调整 NPU 输出或累加器在 DDR 中的布局，使单个 token 的数据连续，或改用 3D 描述符一次覆盖多个 group。

在累加精度方面，解码路径已经改为在 f16 域中跨专家累加，只在最后做一次requant。编码路径仍然每个专家都做一次 int8 的反量化、加权、再量化，量化误差随专家数累积，指令上也多出一组 int8↔f16↔f32 转换。改为 f16 累加后，DDR 上的累加器会从 int8 变为 f16，流量翻倍，因此需要权衡。也可以考虑改变循环结构：按 token tile 组织，让累加器常驻 LM，但这会导致专家权重被反复加载，两者哪一个更划算取决于 n_dims、K 和专家权重的大小。


三、批大小受限于 DMA 队列深度而非 LM 容量
MAX_BATCH_TOKENS 先由 LM bank 容量计算，再被 DMA_QUEUE_DEPTH（28）截断。以 n_dims=512 估算，每个 token 在 bank 内占用约 3×512 字节，120 KB 的 bank 大约能放下 80 个 token，但实际上限是 28。这意味着每个专家的 token 被切成更多的批次，每批都要经过一次 MOE_FFN_MC_BARRIER、一次 DMA 屏障和一次 NPU 启动。如果 28 只是受软件限制，可以考虑把 DMA 描述符分到多个通道，或者按多批次提交，从而放宽这个限制。
此外，每个专家最后一批的 token 数通常不足 npu_max_tokens，NPU 会对 padding 部分做无效计算。对于 token 数较少的专家，可以考虑为 NPU 编译多个不同 token 容量的命令变体，按实际数量选择，减少 padding 浪费。



四、流水线存在空闲窗口
当前的调度大致是：等待 NPU 完成第 b 批，然后在 core 0 上同步地对第 b+1 批做 DDR→DDR 的输入 gather 并屏障，再启动 NPU，之后才开始第 b 批的向量计算。这样 NPU 在第 b+1 批完成后，要一直等到输入 gather 结束才能接收下一批任务。实际上，第 b+2 批的输入缓冲与第 b 批是同一块（双缓冲），在第 b 批 NPU 完成后就可以开始搬运，因此可以把输入 gather 再提前一级，让它与向量计算并行。
多核方面，core 0 同时负责 NPU 控制、输入搬运和自己那一份计算，core 1 只做计算，两核在每个批次都通过屏障同步。负载并不均衡，而且屏障把两核绑在同一节奏上。可以考虑把输出侧的搬运分摊到 core 1，或者把屏障换成按依赖关系的细粒度同步。另外，两个核的 gather/scatter 都使用 DMA channel 0 或 1，需要确认通道是否按核隔离，否则会有竞争。

core1部分，是不是可以多计算一些呢？
三、核间屏障的位置让 core 1 空等
当前每个批次有两个 MOE_FFN_MC_BARRIER()：一个位于 core 0 的 gather 与发射之后，另一个位于计算之后。第一个屏障的位置意味着 core 1 必须等 core 0 完成第 b+1 批的 gather 才能开始第 b 批的计算，而 core 1 本身并不需要这次 gather 的结果。
如果把第一个屏障前移到 wait_NPU_done_dual() 之后，那么 core 1 只需等待"第 b 批输出就绪"这一个条件，就可以和 core 0 的 gather 与发射并行地开始计算。core 0 则在屏障之后做完发射和 gather 再参与计算，因此可以适当让 core 0 分到略少的 token，以补偿它额外的 DMA 与发射工作。这一点在 N03 双 NPU 下尤其值得做，因为两个 NPU 是一起发射、一起等待的。



五、专家 token 索引的生成方式
expert_token_search_opt 在每个专家上都要扫描整个 token_nums 长度的权重向量，专家数较多时这部分开销会累积。由于所有专家的权重本来就是同一个 T×E 矩阵，可以一次性扫描，生成每个专家的 token 列表和偏移（类似计数排序），之后各专家直接取用。也可以把这一步前移到路由算子中完成。


六、代码层面的小问题
LOG_DEBUG 出现在热路径上（每个专家、每个批次），虽然 release 构建中通常会被编译掉，但仍应确认。MOE_FFN 中嵌套的核编号判断可以合并。expert_token_search（标量版）和 moe_ffn_fill_bytes 在编码路径中已经没有用到。权重读取 (expert_token_weight[cur_e])[idx] 在每个 token 内做一次标量索引，可以在批次开始时把本批权重预先收集成连续数组，减少循环内的间接访存。


在专家 token 搜索时同步压缩权重
真正能消除间接访存的做法，是在 expert_token_search_opt 生成 token_ids 的同一个循环里，把对应的权重值也压缩写出。这样得到的 token_w[i] 与 token_ids[i] 严格对齐，计算阶段就不需要再通过 id 查表。
思路是：该函数已经用 mask = IVP_NEQNX16(vIn1, zero) 找出非零位置，并用 IVP_SQZN 压缩索引。对权重向量使用同一个 mask 做相同的压缩，再按 curr_count 写回即可。原始权重本身就是 16 位的 f16，与索引向量的位宽一致，因此可以直接存入 xb_vecNx16 的输出流。

int expert_token_search_opt_w(xb_f16 *expert_weights, uint16_t *token_ids,
                              xb_f16 *token_w, int token_nums)
{
    xb_vecNx16 *restrict pIn1  = (xb_vecNx16 *)expert_weights;
    xb_vecNx16 *restrict pOutI = (xb_vecNx16 *)token_ids;
    xb_vecNx16 *restrict pOutW = (xb_vecNx16 *)token_w;
    valign vaIn1 = IVP_LANX16_PP(pIn1);
    valign vaOutI = IVP_ZALIGN();
    valign vaOutW = IVP_ZALIGN();
    xb_vecNx16 zero = IVP_ZERONXF16();
    int token_count = 0;

    for (int d = 0; d < token_nums / XCHAL_IVPN_SIMD_WIDTH; d++) {
        xb_vecNx16 vW, vIdx;
        int curr_count;
        IVP_LANX16_XP(vW, vaIn1, pIn1, 64);
        vboolN mask = IVP_NEQNX16(vW, zero);

        IVP_SQZN(vIdx, curr_count, mask);
        vIdx = IVP_ADDNX16(vIdx, XCHAL_IVPN_SIMD_WIDTH * d);
        IVP_SAVNX16_XP(vIdx, vaOutI, pOutI, curr_count);

        // 用同一 mask 压缩权重，写入与 token_ids 对齐的数组
        // 具体压缩指令名称与参数请以 SDK 手册为准
        xb_vecNx16 vWc = /* compress(vW, mask) */ vW;
        IVP_SAVNX16_XP(vWc, vaOutW, pOutW, curr_count);

        token_count += curr_count / 2;
    }
    IVP_SAPOSNX16_FP(vaOutI, pOutI);
    IVP_SAPOSNX16_FP(vaOutW, pOutW);
    return token_count;
}
上面 vWc 处的压缩调用需要特别注意。原代码里的 IVP_SQZN 作用于索引向量，它的语义是把 mask 为真的 lane 位置压缩出来，而权重需要压缩的是 vW 自身的值。因此这里应该查阅 SDK 中与"按 mask 压缩数据向量"对应的指令（不同 Xtensa 版本的名称和签名不同），不能直接照抄。如果手头的 SDK 没有合适的指令，也可以退回到一个标量循环：遍历 token_ids[0..count)，逐个写 token_w[i] = expert_weights[token_ids[i]]。这个循环只在每个专家执行一次，而且是紧凑的，比在计算循环内部做间接访存要便宜得多。
调用端的改动是：为 cur 和 nxt 两套 buffer 各分配一个 token_w 数组，与 token_id 的双缓冲对应。搜索函数的调用处从原来的 expert_token_search_opt(...) 改为带权重输出的版本，计算循环中直接用 curr_w[gidx_local + t]，其中 curr_w 与 curr_token_id 同步移动。预取下一个专家的路径（next_tokens_prefetched）也要同时交换权重数组，否则会出现 id 与权重错位的问题。
这一版的收益比第一版大，因为它把两级间接访存都去掉了，计算循环里只剩连续的标量或向量读取。代价是每个专家多一次压缩写入，以及两份额外的 LM 缓冲，需要相应增加 LM_BANK_SIZE 的预算。在实际落地前，建议用 profiling 比较两个版本在典型的 token 数和专家数下的耗时，确认改动是否真正有效。






在这个 encoder 中，NPU 的输入来自 in1（token embedding），从不读取 out_addr。但 out_addr 是每个 token 行的累加器：每个选中该 token 的专家都会通过 gather_ddr2lm_np128_np1(in_acc_sum, out_addr, ...) 读出旧值，加权后通过 scatter_lm2ddr_np1_np128 写回。因此，同一个 token 在专家 e 和专家 e+1 中的读改写必须严格有序，专家 e+1 读取到的必须是专家 e 写回的结果。从效果上看，这正是"下一次的输入是上一次的输出"这一约束。如果整个算子被串接在多层网络中，输出又会成为下一个算子的输入，同样的约束会在算子级别出现。




当前代码中，gather_ddr2ddr_np128 只由 core 0 执行，core 1 在这段时间内几乎空闲。两个 VDSP 各自带独立的 DMA，因此把 token 列表对半切开、各自构建描述符，可以让描述符构建和数据搬运的耗时减半。在 token 数多、每个 token 数据量小的场景下，这一收益会比较明显，因为主要开销在构建请求，而不在带宽。
这个拆分不需要修改 gather_ddr2ddr_np128_2D_batched 本身。函数内部的目的地址是 dest_ddr + t * data_bytes，源地址是 source_ddr + token_ids[t] * data_bytes，因此只要把两个参数整体平移即可：


int per   = (n_tok + CORE_NUM - 1) / CORE_NUM;
int start = core_id * per;
int cnt   = min(per, n_tok - start);
if (cnt > 0) {
    gather_ddr2ddr_np128(local_ignored,
                         token_embedding_addr,
                         npu_in_base + (uint64_t)start * data_bytes,   // 目的基址后移
                         next_token_ptr + start,                       // token 列表后移
                         cnt, token_nums, npu_max_tokens, groups, data_bytes);
    dma_barrier();
}


同步：必须在 NPU 启动前等两半都搬完
拆分之后，core 0 的 expert_NPU_kick_multi_core 必须等 core 1 的那一半数据落到 LM 或 OCM 之后才能发射。同时，两个核都必须先确认上一个 NPU 批次已经结束，才能覆盖这块输入缓冲。因此顺序应当是：
if (core == 0) wait_NPU_done_dual();      // 输入缓冲可以复用
MOE_FFN_MC_BARRIER();                     // A：两核都知道缓冲已空闲
gather_my_half(core);                     // 两核并行搬运
dma_barrier();
MOE_FFN_MC_BARRIER();                     // B：两半都已落地
if (core == 0) expert_NPU_kick_multi_core(...);
compute_batch(...);                       // 两核按 token 切分计算
这里多出的一个屏障 A 是新增的代价。它可以用共享标志位代替：core 1 搬完后写一个完成计数，core 0 轮询它。轮询比整屏障更轻，但需要保证标志位本身的内存序。
另外，core 0 还要负责 NPU 控制，工作量本来就比 core 1 多。拆分时可以让 core 1 承担略多的搬运量，例如 core 0 只分到 40% 左右，以避免 core 0 成为新的瓶颈。

最后，这些改动都应该用 profiling 验证。建议分别记录 gather 的描述符构建时间、DMA 执行时间和 NPU 等待时间。如果构建时间占大头，拆分和合并都会有效；如果 DMA 执行时间占大头，就需要转向减少搬运量本身，例如前面讨论过的 token 布局调整。




标量开销主要集中在 DMA 描述符构建、NPU 启动寄存器写入和批内逐 token 的下标运算，其中前两者在每个批次都会执行
DMA 描述符构建中的标量地址运算
这是标量开销最集中的地方。gather_ddr2lm_np128_np1_2D_batch 和 gather_ddr2ddr_np128_2D_batched 都用循环逐个计算 srcs[t] 和 dsts[t]。每次迭代包含一次 64 位乘法和一次 64 位加法，循环体内还有对 token_ids == NULL 的判断。VDSP 是 32 位核心，64 位运算通常要拆成多条指令，因此每个 token 的标量成本远高于一次寄存器写入。
可以先把循环不变量提出来。NP = 128 使 data_bytes 是 2 的幂，乘法可以改为移位。偏移量在 32 位域内计算，最后只与 64 位基址相加一次。NULL 分支应当提到循环外，写成两个独立的循环：

// data_bytes == 128，用移位代替乘法
const uint32_t sh = 7;
if (token_ids == NULL) {
    uint64_t s = source_ddr + ((uint32_t)token_begin_index << sh);
    uint64_t d = (uint64_t)local_memory;
    for (int t = 0; t < dest_token_count; t++) {
        srcs[t] = s;  s += data_bytes;            // 连续 token：只做一次加法
        dsts[t] = (void *)d;  d += data_bytes * groups;
    }
} else {
    for (int t = 0; t < dest_token_count; t++)
        srcs[t] = source_ddr + ((uint32_t)token_ids[token_begin_index + t] << sh);
    // dst 同理：只保留一个递增指针
}

token_ids == NULL 这一分支对应的是 in_acc_sum 之外的连续 token 读取，源地址和目的地址都是等差数列。如果 DMA 批量接口支持 stride 形式的参数，就可以不再需要这两个数组，直接传入基址和步长。token_ids 是有索引的，无法完全避免逐元素的计算，但可以把乘法和 64 位加法的数量降到最低。
如果 SDK 提供 32 位向量的移位和加法指令，srcs 的计算还可以向量化：一次加载 16 或 32 个 token_ids，移位后与基址相加，再按 64 位格式写回。这个做法需要核对指令集，不过它把标量循环变成了向量循环，是最彻底的改法。
