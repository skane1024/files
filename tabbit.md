@moe_ffn_int8.c  MoE FFN 算子的实现方式moe_ffn_encoder_int8的代码结构中，还有什么值得优化的方向吗？

### **最值得优先处理的是数据搬运和逐专家反量化累加，其次是流水线空闲、累加精度，以及两个需要核对的正确性风险。**

#### **一、需要优先核对的正确性风险**

第一是输出缓冲的初始值。`encoder` 路径把 `out_addr` 同时当作跨专家的累加器使用：第一个专家读取 `out_addr` 作为 `acc`，之后每个专家读改写一次。但文件开头清零 `out_addr` 的代码（`moe_ffn_fill_bytes` 相关段）已被注释掉。如果调用方不保证该缓冲已初始化为 zero point，首个专家的累加就会读到脏数据。另外，没有被任何专家选中的 token，其输出行从未被写入，同样依赖外部初始化。建议确认调用方的约定，或在算子内对未被选中的行显式写入 zero point。

第二是 `MOE_FFN_WSUM_INT8_F32` 宏中奇数分支的转换。偶数分支用的是 `IVP_CVTF16N_2XF32_0(vAccEven)`，奇数分支却也写成 `IVP_CVTF16N_2XF32_0(vAccOdd)`，而输入侧的奇偶分别用的是 `_0` 和 `_1`。这两路转换是否应当使用不同的变体，需要对照 Xtensa 指令手册确认；如果写法无意，结果会在奇数 lane 上出错，而现有的测试可能不会暴露这个问题。

第三是两套专家选择的判定条件不一致。标量版 `expert_token_search` 用的是 `>= 0.00001`，向量版 `expert_token_search_opt` 用的是 `!= 0`。解码路径用标量版，编码路径用向量版。如果路由权重中存在极小正值（小于 1e-5），两条路径选出的 token 集合就会不同。建议统一判定条件。

第四是 `out_scale_recip_v = 1 / out_scale` 是在 f16 域中完成的，代码中的 TODO 也已指出，scale 很小时倒数会被截断。建议在 host 侧或 f32 域预先计算倒数，再以 f16 或 f32 形式传入。

#### **二、数据搬运是最大的开销来源**

对编码路径而言，每个专家、每个 token 都要从 `out_addr` 读出旧累加值、与 NPU 输出加权求和后再写回。设每个 token 平均被 K 个专家选中，DDR 上的累加器读写总量约为 2·T·K·n_dims 字节，还不包括 NPU 输入的 DDR→DDR 拷贝和 NPU 输出的读取。K 越大，这部分开销越明显。

更关键的是，每次读写都以 128 字节（`NP`）为粒度。`gather_ddr2lm_np128_np1_2D` 和 `scatter_lm2ddr_np1_np128_2D` 的每个描述符只搬运一个 group，n_dims 较大时每个 token 要拆成多个小块。小粒度 DMA 的启动开销占比高，可以考虑调整 NPU 输出或累加器在 DDR 中的布局，使单个 token 的数据连续，或改用 3D 描述符一次覆盖多个 group。

另外，S6 路径下 `gather_ddr2ddr_np128_1D` 对每个 token 的每个 group 各发起一次 DMA，DMA 次数是 T×groups 量级，代价很大。`IP_CORE_N03` 路径已经使用了 batched 2D 版本，S6 路径可以参考同样的做法改写。

在累加精度方面，解码路径已经改为在 f16 域中跨专家累加，只在最后做一次requant。编码路径仍然每个专家都做一次 int8 的反量化、加权、再量化，量化误差随专家数累积，指令上也多出一组 int8↔f16↔f32 转换。改为 f16 累加后，DDR 上的累加器会从 int8 变为 f16，流量翻倍，因此需要权衡。也可以考虑改变循环结构：按 token tile 组织，让累加器常驻 LM，但这会导致专家权重被反复加载，两者哪一个更划算取决于 n_dims、K 和专家权重的大小。

#### **三、批大小受限于 DMA 队列深度而非 LM 容量**

`MAX_BATCH_TOKENS` 先由 LM bank 容量计算，再被 `DMA_QUEUE_DEPTH`（28）截断。以 n_dims=512 估算，每个 token 在 bank 内占用约 3×512 字节，120 KB 的 bank 大约能放下 80 个 token，但实际上限是 28。这意味着每个专家的 token 被切成更多的批次，每批都要经过一次 `MOE_FFN_MC_BARRIER`、一次 DMA 屏障和一次 NPU 启动。如果 28 只是受软件限制，可以考虑把 DMA 描述符分到多个通道，或者按多批次提交，从而放宽这个限制。

此外，每个专家最后一批的 token 数通常不足 `npu_max_tokens`，NPU 会对 padding 部分做无效计算。对于 token 数较少的专家，可以考虑为 NPU 编译多个不同 token 容量的命令变体，按实际数量选择，减少 padding 浪费。

#### **四、流水线存在空闲窗口**

当前的调度大致是：等待 NPU 完成第 b 批，然后在 core 0 上同步地对第 b+1 批做 DDR→DDR 的输入 gather 并屏障，再启动 NPU，之后才开始第 b 批的向量计算。这样 NPU 在第 b+1 批完成后，要一直等到输入 gather 结束才能接收下一批任务。实际上，第 b+2 批的输入缓冲与第 b 批是同一块（双缓冲），在第 b 批 NPU 完成后就可以开始搬运，因此可以把输入 gather 再提前一级，让它与向量计算并行。

多核方面，core 0 同时负责 NPU 控制、输入搬运和自己那一份计算，core 1 只做计算，两核在每个批次都通过屏障同步。负载并不均衡，而且屏障把两核绑在同一节奏上。可以考虑把输出侧的搬运分摊到 core 1，或者把屏障换成按依赖关系的细粒度同步。另外，两个核的 gather/scatter 都使用 DMA channel 0 或 1，需要确认通道是否按核隔离，否则会有竞争。

#### **五、专家 token 索引的生成方式**

`expert_token_search_opt` 在每个专家上都要扫描整个 `token_nums` 长度的权重向量，专家数较多时这部分开销会累积。由于所有专家的权重本来就是同一个 T×E 矩阵，可以一次性扫描，生成每个专家的 token 列表和偏移（类似计数排序），之后各专家直接取用。也可以把这一步前移到路由算子中完成。

#### **六、代码层面的小问题**

`LOG_DEBUG` 出现在热路径上（每个专家、每个批次），虽然 release 构建中通常会被编译掉，但仍应确认。`MOE_FFN` 中嵌套的核编号判断可以合并。`expert_token_search`（标量版）和 `moe_ffn_fill_bytes` 在编码路径中已经没有用到。权重读取 `(expert_token_weight[cur_e])[idx]` 在每个 token 内做一次标量索引，可以在批次开始时把本批权重预先收集成连续数组，减少循环内的间接访存。

总体来看，最有收益的改动是先确认初始化和转换的正确性，再把输入 gather 提前、减少 DDR 上的小粒度读改写，最后视精度要求决定是否把累加改为 f16。

权重读取 (expert_token_weight[cur_e])[idx] 在每个 token 内做一次标量索引，可以在批次开始时把本批权重预先收集成连续数组，减少循环内的间接访存。  这个是怎么做

这一步的核心是把"按 token id 间接取权重"从计算循环里拿出来，在每个子批次开始前一次性收集到一个连续的小数组中。下面先给出最直接的写法，再说明它的实际收益和一个更彻底的版本。

### **一、在子批次开始前收集权重**

当前代码在 `for(int t = 0; t < curr_batch_token_count; t++)` 内部，每个 token 都要先读 `curr_token_id[gidx_local + t]`，再以它为下标读 `expert_token_weight[cur_e]`，这是一条两级的间接访存链。改动如下：

首先在 `arena` 分配阶段为权重缓冲区分配空间。该缓冲区的大小最多为 `MAX_BATCH_TOKENS` 个 `xb_f16`，远小于已有的 `expert_token_size`：

```c
xb_f16 *batch_w;
arena_alloc(&batch_w, /* bank */ 0, MAX_BATCH_TOKENS * sizeof(xb_f16), 64);
```

然后把它的字节数加入 `LM_BANK_SIZE` 的计算，否则 bank 容量会不够：

```c
const int LM_BANK_SIZE = acc_lm_size * 3 + expert_token_size * 4
                       + MAX_BATCH_TOKENS * sizeof(xb_f16);
```

接着在每个子批次（`batch` 循环）开始、进入 `d` 循环之前，把本批的权重收集好：

```c
int gidx_local = c_start + batch * MAX_BATCH_TOKENS;

// 本批权重预收集：只做一次间接访存，结果是连续数组
for (int t = 0; t < curr_batch_token_count; t++) {
    batch_w[t] = expert_token_weight[cur_e][curr_token_id[gidx_local + t]];
}
```

最后在计算循环中直接顺序读取：

```c
for (int t = 0; t < curr_batch_token_count; t++) {
    xb_vecNxf16 vWeight = batch_w[t];                   // 连续访存，不再有间接下标
    xb_vecN_2xf32 vWeight_32 = IVP_CVTF32NXF16_0(vWeight);
    pIn2 = (xb_vecNx8 *)((int8_t *)(in_acc_sum[cur]) + (size_t)t * acc_row_bytes);
    vaIn2 = IVP_LANX8S_PP(pIn2);
    for (int d = 0; d < batch_tile_size; d++) {
        MOE_FFN_WSUM_INT8_F32(/* 四次调用保持不变 */ ...);
    }
}
```

这样做的好处有三点。第一，循环体内不再出现依赖 `curr_token_id` 的标量下标运算，编译器更容易做调度和流水。第二，`batch_w` 是连续数组，之后可以用向量化加载一次读入多个权重，或者配合预取。第三，权重的收集与 token 的计算逻辑分离，便于以后把收集步骤与 DMA 或上一批的计算重叠。

需要说明的是，这一改动的直接收益其实有限。原代码中每个 token 本来就只读一次权重，并且已经在 `d` 循环外完成了 `CVTF32NXF16_0` 转换。每个 token 的计算要执行 `batch_tile_size × 4` 次 `MOE_FFN_WSUM_INT8_F32`，间接访存的开销相比之下很小。因此，单靠这个改动通常看不出明显的性能提升，它更多是为下面的版本做准备。

### **二、更彻底的做法：在专家 token 搜索时同步压缩权重**

真正能消除间接访存的做法，是在 `expert_token_search_opt` 生成 `token_ids` 的同一个循环里，把对应的权重值也压缩写出。这样得到的 `token_w[i]` 与 `token_ids[i]` 严格对齐，计算阶段就不需要再通过 id 查表。

思路是：该函数已经用 `mask = IVP_NEQNX16(vIn1, zero)` 找出非零位置，并用 `IVP_SQZN` 压缩索引。对权重向量使用同一个 mask 做相同的压缩，再按 `curr_count` 写回即可。原始权重本身就是 16 位的 f16，与索引向量的位宽一致，因此可以直接存入 `xb_vecNx16` 的输出流。

```c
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
```

上面 `vWc` 处的压缩调用需要特别注意。原代码里的 `IVP_SQZN` 作用于索引向量，它的语义是把 mask 为真的 lane 位置压缩出来，而权重需要压缩的是 `vW` 自身的值。因此这里应该查阅 SDK 中与"按 mask 压缩数据向量"对应的指令（不同 Xtensa 版本的名称和签名不同），不能直接照抄。如果手头的 SDK 没有合适的指令，也可以退回到一个标量循环：遍历 `token_ids[0..count)`，逐个写 `token_w[i] = expert_weights[token_ids[i]]`。这个循环只在每个专家执行一次，而且是紧凑的，比在计算循环内部做间接访存要便宜得多。

调用端的改动是：为 `cur` 和 `nxt` 两套 buffer 各分配一个 `token_w` 数组，与 `token_id` 的双缓冲对应。搜索函数的调用处从原来的 `expert_token_search_opt(...)` 改为带权重输出的版本，计算循环中直接用 `curr_w[gidx_local + t]`，其中 `curr_w` 与 `curr_token_id` 同步移动。预取下一个专家的路径（`next_tokens_prefetched`）也要同时交换权重数组，否则会出现 id 与权重错位的问题。

这一版的收益比第一版大，因为它把两级间接访存都去掉了，计算循环里只剩连续的标量或向量读取。代价是每个专家多一次压缩写入，以及两份额外的 LM 缓冲，需要相应增加 `LM_BANK_SIZE` 的预算。在实际落地前，建议用 profiling 比较两个版本在典型的 token 数和专家数下的耗时，确认改动是否真正有效。

从代码的流水的逻辑上来看，还有什么值得优化的地方？

这段代码的主干已经是 NPU 与向量计算的双缓冲流水，但在批次粒度和专家粒度上仍有几处让 NPU 或某一侧核心空等的地方。下面按影响大小排列。

### **一、NPU 在批次之间仍有空闲窗口**

在每个 `npu_batch_idx` 迭代中，core 0 的执行顺序是：`wait_NPU_done_dual()` 等待第 b 批完成，然后对第 b+1 批做 DDR→DDR 的输入 gather 并 `dma_barrier()`，最后才发射第 b+1 批的 NPU。从 NPU 完成到下一次发射之间的这段时间，NPU 是空闲的，而 gather 的长度与输入 token 数和 `groups` 成正比，并不小。

问题的根源是输入缓冲只被"提前一拍"准备。实际上代码已经有两块输入缓冲 `npu_temp_addr_in[2]`，第 b+1 批的输入可以在第 b-1 轮结束后就写入，因为那时它占用的缓冲已经被第 b-1 批的 NPU 读完。也就是说，输入可以比现在多提前一级。调整后的节奏是：第 b 批 NPU 完成后立即发射第 b+1 批（输入已经备好），然后把第 b+2 批的输入写入刚释放的第 b 号缓冲，这次 gather 与第 b+1 批的 NPU 运行重叠。大致的循环体如下，这只是结构示意，具体 DMA 与 NPU 调用需按原有签名调整：

```c
for (int b = 0; b < total_batches; b++) {
    if (XMP_GET_CORE_ID_GLOBAL() == 0)
        wait_NPU_done_dual();                       // 第 b 批 NPU 完成
    MOE_FFN_MC_BARRIER();                           // out[b&1] 对所有核就绪

    if (XMP_GET_CORE_ID_GLOBAL() == 0 && b + 1 < total_batches) {
        expert_NPU_kick_multi_core(ctx, in[(b+1)&1], out[(b+1)&1], ...);  // 立即发射
        if (b + 2 < total_batches) {
            gather_ddr2ddr_np128(in[b&1], ..., tokens_of(b+2), ...);     // 与 NPU 重叠
            dma_barrier();
        }
    }
    compute_batch(b);                               // 两核按 token 切分
    MOE_FFN_MC_BARRIER();
}
```

这一调整要求在第 b 轮开始时，第 b+2 批的 token 列表已经可用。因此需要把 token 搜索提前一批完成，这引出下一节的问题。

### **二、专家边界处流水线会断裂**

当前代码只在 `npu_batch_idx` 循环内部预取下一个专家的第一批：`if (npu_batch_idx + 1 < npu_batch_count) ... else if (expert_id + 1 < expert_count)`。这个分支只有在当前专家至少有一个批次时才会执行。如果某个专家没有分到任何 token（`npu_batch_count == 0`），循环体一次都不执行，下一个专家的第一批不会被预先发射。随后到下一个专家的顶部，`npu_kick_pending` 为 0，代码只能同步地做 token 搜索、gather、发射、等待，NPU 的完整延迟都暴露在关键路径上。专家数较多、路由稀疏时，这种气泡会很频繁。

更根本的做法是把所有 `(专家, 批次)` 展平成一个全局的任务序列，跳过空专家，然后让流水线只关心这个序列的相邻元素。这样 token 列表的搜索可以在序列前端统一完成（例如用前面提到的单次扫描生成各专家列表），专家边界不再是流水线的特殊情况。

### **三、核间屏障的位置让 core 1 空等**

当前每个批次有两个 `MOE_FFN_MC_BARRIER()`：一个位于 core 0 的 gather 与发射之后，另一个位于计算之后。第一个屏障的位置意味着 core 1 必须等 core 0 完成第 b+1 批的 gather 才能开始第 b 批的计算，而 core 1 本身并不需要这次 gather 的结果。

如果把第一个屏障前移到 `wait_NPU_done_dual()` 之后，那么 core 1 只需等待"第 b 批输出就绪"这一个条件，就可以和 core 0 的 gather 与发射并行地开始计算。core 0 则在屏障之后做完发射和 gather 再参与计算，因此可以适当让 core 0 分到略少的 token，以补偿它额外的 DMA 与发射工作。这一点在 N03 双 NPU 下尤其值得做，因为两个 NPU 是一起发射、一起等待的。

### **四、子批次内的整体 DMA 屏障限制了 scatter 与计算的重叠**

在 `for(batch...)` 循环末尾，`scatter_lm2ddr_np1_np128` 之后紧跟 `dma_barrier()`，这会等待本子批次的全部写回完成，才进入下一个子批次。但下一个子批次的计算写的是 `acc_sum_new[cur ^ 1]`，与本次 scatter 读取的 `acc_sum_new[cur]` 是不同的缓冲，因此二者在数据上没有冲突。

真正需要的等待只有两类。第一类是复用缓冲前的等待：`acc_sum_new[cur]` 在两个子批次之后才会被再次写入，所以只需要在那时等待前一次 scatter 完成。第二类是读取 `out_addr` 前的等待：同一个 token 在下一个专家中会被再次读取（读-改-写），所以只有跨专家（或跨批次但共享 token）时才需要确保 scatter 已经落盘。将 `dma_barrier` 改为"滞后两拍等待"，并在专家边界与核间屏障处统一做一次完整等待，可以让 scatter 与下一子批次的计算重叠。注意 core 1 的 DMA 也需要在 `MOE_FFN_MC_BARRIER()` 之前完成，否则 core 0 可能读到未写完的行。

### **五、跨专家的读-改-写依赖需要显式保护**

前面几节的流水重叠会引入一个新的风险：当第 b+2 批的 `gather_ddr2lm(in_acc_sum, out_addr, ...)` 读取某个 token 的累加值时，如果这个 token 同时出现在仍在途的第 b 批的 scatter 中，就会读到旧值。在同一专家内部 token 互不相同，这种冲突不会发生；但跨专家重叠时，同一 token 很可能同时出现在相邻的两个批次中。因此在展平的任务序列里，需要判断"第 b+2 批与在途批次是否共享 token"，共享时插入等待。一个简单的保守做法是只在专家边界处等待，批次内部保持无等待的重叠。

另外，初始的第一批 `in_acc_sum` gather 目前是同步的，它依赖的是上一专家的 scatter，所以无法提前到 NPU 等待之前；但它的 `in_cur` 部分不依赖 scatter，可以先发出，与累加部分分开等待。

### **收益判断**

从流水角度看，收益最大的是前两项：一是把输入 gather 提前一级，消除 NPU 的批间空闲；二是把专家序列展平，消除零 token 专家造成的断裂。第三、四项主要减少 core 1 的空等和 scatter 的串行等待，收益取决于 DMA 延迟与计算时间的比例。第五项是正确性约束，在做前面的重叠时必须同时满足。实际效果需要通过 profiling 逐段测量 wait、gather、compute、scatter 的耗时，才能确定哪一段是真正的瓶颈。

如果某个专家没有分到任何 token  这种情况几乎不会发生，  还有 在 for(batch...) 循环末尾，scatter_lm2ddr_np1_np128 之后紧跟 dma_barrier()，这会等待本子批次的全部写回完成，才进入下一个子批次。但下一个子批次的计算写的是 acc_sum_new[cur ^ 1]，与本次 scatter 读取的 acc_sum_new[cur] 是不同的缓冲，因此二者在数据上没有冲突。  这个是有可能有冲突的， 不同的专家，token可能会有重叠，有可能下一次的输入就是上一次的输出

### **你的判断是对的，我前面关于子批次的论证有误**

我之前只从缓冲区的角度看依赖，即 `acc_sum_new[cur]` 与 `acc_sum_new[cur^1]` 是不同的 LM 缓冲，因此认为没有冲突。但真正的依赖在 DDR 上的 `out_addr`，它才是跨专家的累加器。同时，空专家的情况几乎不会出现，所以第一节关于零 token 专家造成流水断裂的论述不成立，应当从优化清单中删除。

### **一、真正的依赖关系**

在这个 encoder 中，NPU 的输入来自 `in1`（token embedding），从不读取 `out_addr`。但 `out_addr` 是每个 token 行的累加器：每个选中该 token 的专家都会通过 `gather_ddr2lm_np128_np1(in_acc_sum, out_addr, ...)` 读出旧值，加权后通过 `scatter_lm2ddr_np1_np128` 写回。因此，同一个 token 在专家 e 和专家 e+1 中的读改写必须严格有序，专家 e+1 读取到的必须是专家 e 写回的结果。从效果上看，这正是"下一次的输入是上一次的输出"这一约束。如果整个算子被串接在多层网络中，输出又会成为下一个算子的输入，同样的约束会在算子级别出现。

在同一个专家内部，`token_ids` 互不重复，相邻子批次访问的 `out_addr` 行是不相交的，因此子批次之间不存在 RAW 冲突。这一点说明放松同一专家内部的等待是安全的，但跨专家的情况需要另行处理。

由于每个 token 会被 K 个专家选中，相邻两个专家共享 token 的概率相当高，所以专家边界必须保证前一专家的所有 scatter 已经落盘，并且两个核都完成了写回。当前代码已经满足这一点：每个子批次末尾的 `dma_barrier()` 加上批次结束的 `MOE_FFN_MC_BARRIER()` 保证了专家之间的顺序。

### **二、修正后的同步规则**

| 依赖类型 | 冲突范围 | 需要的同步 |
|---|---|---|
| 同一专家内相邻子批次 | token 互不相同，`out_addr` 行不相交 | 无需等待 scatter，只需保证 `acc_sum_new[cur]` 复用前完成写回 |
| 同一缓冲的复用 | `acc_sum_new[cur]` 在两拍后被重写 | 在 `batch >= 2` 时等待 scatter(batch-2) |
| 专家边界 | 同一 token 可能被相邻专家选中 | 本专家所有 scatter 完成，且两核屏障 |

按这个规则，子批次循环可以改写为：

```c
for (int batch = 0; batch < c_batch_count; batch++) {
    if (batch >= 2)
        dma_barrier();          // 等待 scatter(batch-2)，acc_sum_new[cur] 可以复用

    // 预取下一子批次的输入与累加值：其 token 与在途 scatter 的 token 不相交
    if (batch + 1 < c_batch_count) {
        gather_ddr2lm_np128_np1(in_cur[nxt], ...);
        gather_ddr2lm_np128_np1(in_acc_sum[nxt], out_addr, out_addr, ngidx, curr_token_id, ...);
    }

    // 计算与 scatter，不在这里做 barrier
    compute(...);
    scatter_lm2ddr_np1_np128(acc_sum_new[cur], out_addr, ...);

    cur ^= 1;
    nxt ^= 1;
}
dma_barrier();                  // 专家边界：本专家所有写回完成
MOE_FFN_MC_BARRIER();
```

这里要注意两点。第一，`dma_barrier()` 会等待所有通道上未完成的 DMA，包括 scatter(batch-1)，因此是偏保守的写法，但仍允许 scatter(batch-1) 与 compute(batch) 重叠。第二，预取 batch+1 的 acc gather 发生在 scatter(batch) 与 scatter(batch-1) 尚未完成时，这是安全的，因为同一专家内 token 不相交。

### **三、对前面流水建议的修正**

前面提出的"放松子批次之间的 barrier"只对同一专家内部成立，专家边界依然必须完整等待。因此它的收益取决于每个专家的子批次数。如果一个专家只有一两个子批次，放松带来的收益很有限。

如果想进一步在跨专家的展平序列中重叠，可以考虑 token 粒度的冲突检测：维护一个长度为 T 的标记数组，记录在途 scatter 所写的 token，在发起 acc gather 之前检查本批 token 是否与之相交，只有相交时才等待。这个检查是标量操作，代价与批大小成正比，远小于一次 DMA 等待的延迟，因此值得在 profiling 之后尝试。

他是有两个VDSP  每个VDSP有自己独立的DMA  在gather NPU输入的时候，是不是可以让两个DMA同时工作，这样每个VDSP上只需要gather一部分的数据， ，构建DMA的请求是比较耗时的一个操作， 尤其是token的个数比较多，  每个token的数据量很小， 实际硬件数据搬运很快， 构建DMA请求很慢

### **可以，把 NPU 输入的 gather 拆到两个 VDSP 上并行是合理的方向**

当前代码中，`gather_ddr2ddr_np128` 只由 core 0 执行，core 1 在这段时间内几乎空闲。两个 VDSP 各自带独立的 DMA，因此把 token 列表对半切开、各自构建描述符，可以让描述符构建和数据搬运的耗时减半。在 token 数多、每个 token 数据量小的场景下，这一收益会比较明显，因为主要开销在构建请求，而不在带宽。

这个拆分不需要修改 `gather_ddr2ddr_np128_2D_batched` 本身。函数内部的目的地址是 `dest_ddr + t * data_bytes`，源地址是 `source_ddr + token_ids[t] * data_bytes`，因此只要把两个参数整体平移即可：

```c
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
```

这里 `npu_in_base` 是 NPU 输入缓冲的基址。每个核只写自己负责的那段行，写入区域互不重叠，因此不需要额外的数据级同步。

### **需要先确认的一个关键点：NPU 输入缓冲的地址**

在 N03 路径下，`s_moe_ffn.temp_addr` 取的是 `ocm_range_of(XMP_GET_CORE_ID())->start_addr`，也就是每个核各自的 OCM 区间。`npu_temp_addr_in` 由 core 0 的 `temp_addr` 推导而来。如果 core 1 直接用自己的 `temp_addr` 计算缓冲地址，它会写到另一块内存，NPU 读不到。因此 core 1 必须使用 core 0 的 `npu_temp_addr_in` 绝对地址，可以通过共享的 DDR 小区域交换，或者在两核都能算出的固定偏移上约定。这一点需要先在硬件地址映射上核实，否则功能会直接出错。

### **同步：必须在 NPU 启动前等两半都搬完**

拆分之后，core 0 的 `expert_NPU_kick_multi_core` 必须等 core 1 的那一半数据落到 LM 或 OCM 之后才能发射。同时，两个核都必须先确认上一个 NPU 批次已经结束，才能覆盖这块输入缓冲。因此顺序应当是：

```c
if (core == 0) wait_NPU_done_dual();      // 输入缓冲可以复用
MOE_FFN_MC_BARRIER();                     // A：两核都知道缓冲已空闲
gather_my_half(core);                     // 两核并行搬运
dma_barrier();
MOE_FFN_MC_BARRIER();                     // B：两半都已落地
if (core == 0) expert_NPU_kick_multi_core(...);
compute_batch(...);                       // 两核按 token 切分计算
```

这里多出的一个屏障 A 是新增的代价。它可以用共享标志位代替：core 1 搬完后写一个完成计数，core 0 轮询它。轮询比整屏障更轻，但需要保证标志位本身的内存序。

另外，core 0 还要负责 NPU 控制，工作量本来就比 core 1 多。拆分时可以让 core 1 承担略多的搬运量，例如 core 0 只分到 40% 左右，以避免 core 0 成为新的瓶颈。

### **降低描述符构建成本的几种思路**

第一种思路是利用 token id 的有序性做合并。`expert_token_search_opt` 按下标升序扫描，所以同一专家的 `token_ids` 天然递增。源布局是 `[group][token][128]`，目的布局也是同样的形式。若连续 r 个 token 的 id 也连续，它们在每个 group 行内是相邻存放的，可以合并成一个 2D 描述符，`ROW_BYTES = r * data_bytes`，`NUM_ROWS = groups`。当路由比较集中时，这能把描述符数量压缩很多；如果专家选中的 token 很稀疏，连续段很短，收益就有限。

第二种思路是把不变的字段提到循环外。在同一个 submission 内，`ROW_BYTES`、两个 pitch 和 `groups` 都是常量，每个描述符真正变化的只有源地址和目的地址。可以在构建前把这些常量写好，循环里只更新两个地址。另外，`token_ids * data_bytes` 这个偏移完全可以在 `expert_token_search_opt` 里直接以字节偏移的形式输出，避免批次内重复做乘法和类型转换。

第三种思路是调整布局。当前布局是 group-major，使得每个 token 必须拆成 `groups` 行的 2D 描述符。如果生产者输出 token-major 的布局，每个 token 就是一段连续的 `n_dims` 字节，可以用 1D 描述符，甚至把整段连续 token 合并成一个大描述符。这需要同时修改 NPU 的输入布局约定，要看 NPU 命令是否接受这种排列，因此不能单方面改动。

### **需要注意的边界**

拆分后两个核的 DMA 完全独立，`dma_barrier()` 也是每核自己的，因此 DMA 通道之间不会互相干扰。但需要确认 `dma_*_ch_coeff` 的通道号在两核上是否按核隔离。如果两核都默认使用 channel 0，即使硬件上 DMA 是独立的，软件层面的通道状态或描述符环形队列也可能冲突。

最后，这些改动都应该用 profiling 验证。建议分别记录 gather 的描述符构建时间、DMA 执行时间和 NPU 等待时间。如果构建时间占大头，拆分和合并都会有效；如果 DMA 执行时间占大头，就需要转向减少搬运量本身，例如前面讨论过的 token 布局调整。

只考虑n03的情况，  VDSP其实不太适合做标量的计算， 有没有什么优化建议，可以减少代码中的标量

### **N03 上的标量开销主要集中在 DMA 描述符构建、NPU 启动寄存器写入和批内逐 token 的下标运算，其中前两者在每个批次都会执行，优先处理收益最大。**

#### **一、DMA 描述符构建中的标量地址运算**

这是标量开销最集中的地方。`gather_ddr2lm_np128_np1_2D_batch` 和 `gather_ddr2ddr_np128_2D_batched` 都用循环逐个计算 `srcs[t]` 和 `dsts[t]`。每次迭代包含一次 64 位乘法和一次 64 位加法，循环体内还有对 `token_ids == NULL` 的判断。VDSP 是 32 位核心，64 位运算通常要拆成多条指令，因此每个 token 的标量成本远高于一次寄存器写入。

可以先把循环不变量提出来。`NP = 128` 使 `data_bytes` 是 2 的幂，乘法可以改为移位。偏移量在 32 位域内计算，最后只与 64 位基址相加一次。`NULL` 分支应当提到循环外，写成两个独立的循环：

```c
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
```

`token_ids == NULL` 这一分支对应的是 `in_acc_sum` 之外的连续 token 读取，源地址和目的地址都是等差数列。如果 DMA 批量接口支持 stride 形式的参数，就可以不再需要这两个数组，直接传入基址和步长。`token_ids` 是有索引的，无法完全避免逐元素的计算，但可以把乘法和 64 位加法的数量降到最低。

如果 SDK 提供 32 位向量的移位和加法指令，`srcs` 的计算还可以向量化：一次加载 16 或 32 个 `token_ids`，移位后与基址相加，再按 64 位格式写回。这个做法需要核对指令集，不过它把标量循环变成了向量循环，是最彻底的改法。

#### **二、NPU 启动时的寄存器参数**

`expert_NPU_kick_multi_core` 每次调用都在做标量运算。它计算 `min(2048U, cmd_size0)`，做移位和按位或，并拼接 64 位地址。这些量中，专家相关的部分在整个算子执行期间都不变，却在每个批次重新计算。N03 路径下 `mmu_hwid` 恒为 0，控制字 `val32` 也只取决于专家编号。

更好的做法是在算子开始时预先生成一张表，每个专家保存一项：

```c
typedef struct {
    uint64_t cmd0, cmd1, coef;   // 与缓冲区无关的地址
    uint32_t ctl0, ctl1;         // 已编码的 CONTROL 值
} npu_expert_desc_t;
```

启动时只需要根据专家编号取出这一项，并写入随批次变化的寄存器。更进一步，`VHA_CR_OS0_CNN_ALT_ADDRESS4`（临时缓冲区）和 `VHA_CR_OS0_CNN_ALT_ADDRESS_USED` 在整个算子期间都不变，可以在算子开始时只写一次，之后每次启动跳过它们。这样每次启动从 12 次寄存器写入减少到 5 次左右。`VHA_REG_WR64_BY` 中的 `g_vha_base_addr` 加法也应当在初始化时就固化为绝对地址。

同时需要确认 `LOG_DEBUG` 在发布版本中确实被编译掉。这些宏带有多个参数，若在编译时未被删除，每次启动都会产生大量的格式化开销。

#### **三、批内逐 token 的下标与指针运算**

在 `for(int t...)` 循环中，每个 token 有三类标量操作。第一是 `curr_token_id[gidx_local + t]` 与 `expert_token_weight[cur_e][...]` 的两级间接访存。第二是 `pIn2 = in_acc_sum[cur] + t * acc_row_bytes` 的乘法，以及随后的 `IVP_LANX8S_PP` 对齐重新初始化。第三是 `IVP_CVTF32NXF16_0` 的权重转换。

其中第二项可以直接去掉。`in_acc_sum` 的每一行是连续的 `n_dims` 字节，而 `MOE_FFN_WSUM_INT8_F32` 每次都会沿指针前进，因此一个 token 处理完后，指针恰好指向下一行。所以整个子批次只需要在开始时设置一次 `pIn1`、`pIn2` 和对应的对齐状态，循环中不需要再次计算地址。`d` 循环对于连续数据本身也没有必要分层，可以展开为按 token 遍历、每 token 固定次数的循环。

第一项和第三项则应当在批次开始前完成。把本批次的权重预先转换为 `xb_vecN_2xf32` 数组，循环中直接取用：

```c
xb_vecN_2xf32 *w32 = (xb_vecN_2xf32 *)arena_w32;   // 批首预计算
for (int t = 0; t < curr_batch_token_count; t++) {
    xb_vecN_2xf32 vW = w32[t];
    for (int k = 0; k < tiles_per_token; k++) {    // tiles_per_token = n_dims / 128
        MOE_FFN_WSUM_INT8_F32(...); MOE_FFN_WSUM_INT8_F32(...);
        MOE_FFN_WSUM_INT8_F32(...); MOE_FFN_WSUM_INT8_F32(...);
    }
}
```

权重按 id 的标量收集仍然存在，但它只发生在批次开始时，并且前面提到的在 `expert_token_search_opt` 中同步压缩权重，可以把这一步整体移除。

#### **四、expert_token_search_opt 中的标量除法和计数**

这个函数每次循环都执行 `token_count = token_count + curr_count / 2`。`IVP_SAVNX16_XP` 的最后一个参数是字节数，因此所有 `curr_count` 的累加和就是写入的字节总数。这意味着 `token_count` 可以在循环结束后一次性计算为 `total_bytes >> 1`，循环体内不再需要标量除法和加法。

循环上界 `token_nums / XCHAL_IVPN_SIMD_WIDTH` 是常量除法，也应当在函数入口计算一次。`LOG_DEBUG` 同样需要确认已被移除。

#### **五、解码路径的标量扫描**

解码路径的 `expert_token_search` 是一个标量循环，要遍历全部 `expert_count` 个专家，逐个判断、逐个存储。它还有一个隐蔽的问题：比较的字面量 `0.00001` 是 double 类型，与 `xb_f16` 比较时会引入类型提升，在 VDSP 上代价较高。

直接改用已经存在的向量版本 `expert_token_search_opt` 即可。如果需要保留 `>=` 的语义，字面量应改为 `0.00001f`。前面已经指出，编码与解码两条路径的判定条件不一致，统一之后这两处也会一并解决。

解码路径的每个专家还有多条 `LOG_DEBUG`，其中包含浮点格式化参数。这些调用在发布版本中应当被完全删除，而不仅仅是被条件关闭。

#### **六、初始化与调用边界的标量开销**

`MOE_FFN` 开头有 `S_MOE_FFN_OP_PARAM p_s_moe_ffn = *(S_MOE_FFN_OP_PARAM *)param;`，这会把整个参数结构按值复制一遍。随后又用多个 `memcpy` 把专家偏移、大小和 scale 等数组复制进 `s_moe_ffn`，实际上做了两次复制。更简单的做法是保存指针 `const S_MOE_FFN_OP_PARAM *p = param;`，需要的数组直接引用，或者在模型加载时就生成好 `npu_expert_desc_t` 表，每次调用只传指针。

此外，核编号 `XMP_GET_CORE_ID_GLOBAL()` 在循环中被反复调用和比较，可以在函数入口读取一次，存为常量。`c_start` 与 `c_count` 的计算中包含 `/` 和 `%`，由于 `core_num` 是编译期常量，编译器可能会将其化为移位，但最好直接写成 `c_start = (core_id * curr_expert_tokens) / core_num` 这种形式，避免两次除法。`c_batch_count` 的向上取整除法同样是每批次一次，影响较小。

#### **七、需要注意的取舍**

减少标量运算不等于把它们全部搬到向量上。对于只有几个元素的数组，向量化的启动和通道掩码往往比标量循环更慢。因此在动手改之前，最好先看编译后的反汇编，统计每个内层循环中的标量指令与向量指令的比例，并用 profiling 确认 DMA 描述符构建和 NPU 启动确实是热点。若 profiling 显示瓶颈在 DMA 执行或 NPU 计算，那么上面的标量优化对整体耗时的影响会比较有限，此时应当转而关注前面讨论过的数据布局和流水调度问题。

还有别的思路吗?

### **最有潜力的方向是改变累加方式，把跨专家的读改写依赖拿掉，而不是继续优化单个环节。**

### **一、用分槽存储替代 DDR 上的读改写累加**

当前设计中，每个专家都要对 `out_addr` 做一次读、加权、再写回，专家之间因此形成一条串行的依赖链，这也是前面讨论的边界屏障、子批次同步和标量下标开销的共同来源。

另一种做法是为每个 (token, 专家) 对分配一个独立的输出槽。每个 token 最多被 K 个专家选中，因此可以开一块 `[T][K][n_dims]` 的 DDR 缓冲，每个专家只做纯写入，写到该 token 在第 k 个槽位的位置。所有专家跑完后，再用一个独立的合并阶段，按 token 连续读出 K 行，在 LM 中用 f16 或 f32 累加，加上 zero point 后一次性量化写回。

这样做有几个直接好处。第一，专家之间不再有 RAW 依赖，专家边界的全量屏障可以去掉，NPU 的完整流水可以跨专家连续运行。第二，写入从读改写变成纯写，同一个 token 的 K 个槽在内存中相邻，合并阶段是顺序读取，DMA 描述符可以做得很大。第三，累加只做一次，量化误差不再随专家数累积，精度问题也一并解决。

代价是中间缓冲的容量为 T×K×n_dims 字节，比现在大得多。合并阶段多出一次读取，但它是纯顺序的，而原来的读改写是离散的小块，两者的实际 DMA 代价需要实测。另外，每个专家需要知道自己的 token 在其 K 个选中专家中的排名 k。这个信息可以在路由阶段由上游生成，或者在一次扫描中为所有专家统一算出，因此不必在每个专家内部重复计算。

### **二、把专家权重的合并效应放到 NPU 内部**

当前每个专家的输出都要在 Vector 侧乘以路由权重再累加，这部分计算量正比于 T×K×n_dims，是纯向量工作。如果路由权重能在 NPU 中完成，Vector 侧就只剩合并的加法。

具体有两种形式。一种是把路由权重作为 NPU 的一个逐 token 输入，由 NPU 的输出后处理阶段完成乘法，这需要 NPU 命令支持逐 token 的 scale 向量。另一种是在专家的最后一层量化参数中折叠权重，但权重是逐 token 的，而标准的 requant scale 是逐通道或逐张量的，因此只有在 NPU 支持逐 token scale 时才可行。这两种方式都依赖 NPU 的指令能力，需要先确认 SDK 是否支持，不能仅凭软件层面推断。

### **三、专家级并行，而不是两个 NPU 共同服务一个专家**

当前 `expert_NPU_kick_multi_core` 把同一个专家的命令拆到两个 NPU 上，两者必须一起发射、一起等待，并且每个批次都要经过双 NPU 的完成同步。这使得两个 NPU 的节奏被绑定在一起。

另一种思路是让两个 NPU 各自独立执行不同的专家：NPU0 处理专家 e，NPU1 处理专家 e+1。两者各自拥有输入缓冲和输出缓冲，不再需要双 NPU 的联合等待，也不需要对每个专家的命令做 core0/core1 的切分。代价是每个 NPU 都要持有完整的专家命令和权重，对于单个专家的 token 数较少的场景，NPU 的利用率可能下降，需要为小批量准备单 NPU 的命令变体。

### **四、在路由阶段生成排序后的索引**

前面讨论过的 `expert_token_search_opt` 是在算子内部逐专家扫描权重向量。如果路由阶段输出的是按专家排序的 token 索引表、各专家的起止偏移，以及每个 (token, 专家) 对的槽位号，那么这些标量工作就完全移出了 VDSP。本算子只需要读取这些预先算好的索引，并直接按偏移组织 DMA。

这一改动需要修改上游算子的输出格式，属于跨算子的接口变化。收益在于把 T×E 量级的扫描，以及上一节中的槽位计算，都从 N03 的 VDSP 上移走，而路由阶段本身通常更适合做这类规约和排序。

### **五、按 token 分块的方案**

前面的思路都是以专家为外层循环，每个专家的权重只加载一次，但 token 的输入与输出频繁地在 DDR 和 LM 之间往返。反过来，可以以 token 块为外层循环：每次取一块 token，对其所有选中的专家依次计算，累加结果始终留在 LM 中，最后只写回一次。

这种方式彻底消除了输出的读改写，也不需要中间的 K 槽缓冲。但它要求每次切换专家时都重新加载权重，权重的总搬运量会随 token 块数增加。因此它只在专家权重相对于 token 激活很小、或者 token 块足够大以摊薄权重加载时才划算。具体选择需要用 n_dims、K、专家数和每专家权重大小来估算，两种外层循环顺序的临界点取决于这些参数。

### **六、不值得优先尝试的方向**

如果 DMA 硬件支持带累加的写入，理论上可以让 scatter 直接完成加法，从而省去读取旧值的步骤。但这需要确认 SDK 是否有对应的接口，而且它只能解决 DDR 侧的读取，并不能消除跨专家依赖。在没有确认支持之前，不建议把它作为主要方案。

总体来看，第一个方向（分槽存储加独立合并）是结构上收益最大、改动相对可控的一项，它同时缓解了依赖、精度和屏障三个问题。第三和第四个方向则分别属于硬件调度和跨算子接口的调整，需要更多的前提确认。

关于DMA方面有没有有没有什么别的建议？其实每个 Token 的维度很小，1024 啊，2048 或者 3072。这些数据非常小，硬件搬运数据的时间可能还远远小于 DMA 构建的时间。由于每个 Token 是按 NP28 的格式存储的数据，所以我用的是一个 2D 的 Descriptor 去搬运一个数据。但是 DMA 的 descriptor 它的个数是有限制的。比如说超过 32 以后，它就会等我。超过 32 以后，你再提交一个新的 DMA Descriptor，它就会等当前所有的执行完成后，才会提交到队列中。所以我写了一个 batch 的函数，就是一次，比如说提交 28 个 token 的 descriptor 上去。这样的话可以避免被阻塞的情况。然后还有什么可以优化的地方吗？

### **最直接的方向是利用 token id 的连续性合并描述符，同时考虑用计算量换掉逐 token 的搬运。**

先澄清一下布局，因为它决定了哪些合并可以成立。代码中 DDR 上的 `in1`、NPU 的输入输出和 `out_addr` 都是组优先（group-major）的 `[g][T][128]`，而 LM 中的向量计算数据是 token 优先的 `[t][g][128]`。NPU 输入路径（DDR 到 DDR）的源和目的布局一致，因此可以直接合并；而 LM 与 DDR 之间的搬运需要转置，每个 token 都必须单独一个描述符。

### **一、对连续的 token id 段做合并**

`expert_token_search_opt` 按升序输出 token id，因此同一专家的列表天然有序。如果相邻两项 `ids[i+1] == ids[i] + 1`，它们在源端和目的端都是连续的。对于 NPU 输入路径，每组 `g` 的数据在源端连续地占据 `len × 128` 字节，目的端也是如此，因此一段连续 token 只需要一个 2D 描述符：行长为 `len × 128`，行数为 `groups`，源 pitch 为 `T × 128`，目的 pitch 为 `npu_max_tokens × 128`。

```c
// ids 已升序，dst_pos 为该 token 在本专家列表中的位置
int nrun = 0;
for (int i = 0; i < n; ) {
    int j = i + 1;
    while (j < n && ids[j] == ids[j - 1] + 1) j++;
    run_src[nrun] = ids[i];
    run_dst[nrun] = i;
    run_len[nrun] = j - i;
    nrun++;
    i = j;
}
for (int r = 0; r < nrun; r++) {
    dma_2d_sys2loc_ch_coeff(ch,
        src_base + (uint64_t)run_src[r] * 128,
        dst_base + (uint64_t)run_dst[r] * 128,
        run_len[r] * 128,        // ROW_BYTES：一段连续 token
        T * 128,                 // SRC_PITCH
        npu_max * 128,           // DST_PITCH
        groups);                 // NUM_ROWS
}
```

这里要注意收益的上限。若路由近似独立随机，每个 token 被选中的概率为 p = K/E，那么段数约为原来的 (1−p) 倍。若 K/E 为 1/8，描述符数只减少约 12%，收益很有限；只有路由具有局部性、或者 K/E 较大时，合并才明显。段的扫描本身是标量操作，但只是 O(n) 的简单比较，远比构建描述符便宜，可以放在 `expert_token_search_opt` 的输出阶段，或者由路由算子直接给出段表。

### **二、用计算量换描述符：稠密执行**

上面的所有方法都在减少稀疏 gather 的次数，但每个 token 仍然被 K 个专家各搬一次，共 T×K 次逐行 DMA。换个角度看，NPU 的输入对所有专家都是同一份 `in1`，并不需要按专家重新组织。

如果 NPU 能接受 token 数为 T 的命令，那么每个专家可以直接对整个 `in1` 计算，完全不需要 gather，专家输出也是整块连续的，DDR 侧只剩少量大块搬运。向量侧再根据路由权重做加权累加，未选中的 token 权重为 0。代价是 NPU 计算量和向量计算量都变为原来的 E/K 倍。这个方案适合 E/K 较小（例如 2 到 4）、或者 NPU 算力相对富余的场景，需要先用实测的 NPU 计算耗时和描述符构建耗时做比较，才能决定哪一边更划算。

### **三、提高提交队列的利用率**

当前每批提交 28 个描述符，然后在 `dma_barrier_ch` 处等待同一通道的上一批完成。两个通道交替使用，能部分掩盖等待，但每批在等待时队列仍会被排空一部分。如果硬件能查询未完成的描述符数量，更好的做法是滑动窗口：只要队列中未完成的数量低于上限（例如 31 或 32），就立即补充提交，而不是等整批完成。这样队列始终保持接近满载，构建描述符的时间也可以与硬件执行重叠。需要确认的是上限是按通道计算还是全局计算，两者决定了两个通道能否各自填满。

### **四、减少每个描述符的构建成本**

如果构建仍然是主要瓶颈，可以从三个方面压缩标量工作。第一，在 `expert_token_search_opt` 中直接输出 `uint32` 的字节偏移（`id × 128`），去掉批内的 64 位乘法。第二，描述符的行长、pitch、行数对同一专家的所有 token 都相同，只有源地址和目的地址变化，可以预先填好模板，每次只更新两个地址字段。第三，构建与提交解耦：用两组 `srcs/dsts` 数组做乒乓，在第 k 批执行期间构建第 k+1 批，使构建完全落在硬件执行的阴影中。当前代码的构建发生在等待之前，这一点已经做得不错，但 `srcs/dsts` 是共享数组，仍然需要确认构建与提交之间没有隐式的串行依赖。

### **五、把同样的合并思路用到 scatter 和累加读取上**

合并思路同样适用于 `scatter_lm2ddr_np1_np128` 和累加读取，不过 LM 侧是 token 优先的，因此一段连续 token 在 LM 中对同一组 `g` 并不连续（跨 token 的步长为 `groups × 128`），需要 3D 描述符才能合并：内层 128 字节，中层为 groups，外层为段内的 token。如果 SDK 不支持 3D 描述符，就只能保持逐 token 的 2D 描述符。因此，是否支持 3D 是决定这部分能否合并的关键，建议先查 SDK 的描述符接口。

总体而言，若路由稀疏且无局部性，段合并收益有限，真正的突破口在于稠密执行（减少 gather 次数本身），或者让 DMA 队列始终保持满载。前者需要 NPU 与向量侧的计算量比较，后者可以先通过实测确认队列是否在批间排空。

还有什么别的建议吗？

### **最值得尝试的是把 DMA 的组织方式从"按专家逐次搬运"改为"预先生成一次、多次复用"，并从布局和对齐两个角度减少单个描述符的行数。**

### **一、描述符模板复用与链式描述符**

你的瓶颈是构建而不是传输，因此最直接的思路是尽量不重复构建。对同一个专家，每个批次的 `ROW_BYTES`、两个 pitch、`NUM_ROWS` 都相同，只有源地址和目的地址随 token id 变化。如果 DMA 硬件支持链式描述符（descriptor chain 或 linked list），可以在算子初始化时为每个"批次槽位"预先生成一条链，把地址字段放在一个固定的结构体里，运行时只做几次地址回填，再用一条提交命令把整条链挂到队列上。这样构建成本从"每个 token 一次"降为"每个批次一次"，同时还能绕开 32 个描述符上限的问题，因为一条链在硬件里可以被视为一个提交单元。

这一思路依赖 SDK 是否提供链式或描述符环接口。如果只有逐条提交的接口，可以退而求其次：把 28 个描述符的 `srcs/dsts` 数组做成模板，每次只改地址数组，不重新计算其它字段。

### **二、用 token-major 的中间布局替代 group-major**

前面已经提到布局问题，这里换一个角度看。`[g][T][128]` 布局下，一个 token 在 DDR 中被切成 `groups` 段，每段 128 字节，所以 LM 与 DDR 之间的每次搬运都要求 2D 描述符，行数等于 groups。当 n_dims 为 1024 到 3072 时，groups 为 8 到 24，每个 token 都要消耗这么多行的描述符配置。

如果 NPU 的输出（以及 `out_addr` 的累加格式）改为 token-major，即每个 token 连续存放 `n_dims` 字节，那么 LM 侧就只需要 1D 描述符，每个 token 一条，行长为 n_dims，构建开销降到约为原来的 1/groups。代价是 NPU 输入输出需要与 token-major 兼容。如果 NPU 只接受组优先的格式，可以考虑让 NPU 内部完成一次重排，或者在 DDR 端保留组优先，只在最终合并阶段转换一次布局。这一改动是否可行取决于 NPU 命令的 stride 能力，需要先核实。

### **三、拓宽 NP 粒度，减少每个 token 的行数**

NP 固定为 128 字节，是造成行数多的直接原因。如果 NPU 的通道分组允许更大的粒度（例如 256 或 512），那么 groups 会相应减少，每个 token 的 2D 描述符行数随之下降，单条描述符的有效载荷变大，DMA 的单次启动开销被摊薄。需要注意的是，NP 同时决定了 NPU 的通道切分方式和 VDSP 向量宽度的对齐，改动前应当确认 NPU 的命令格式和向量指令的步长，否则会引入错误的数据排布。

### **四、对齐与 burst 边界**

如果每个 token 的起始地址不是 DMA 的 burst 边界对齐，硬件可能把一条描述符拆成多个内部事务，实际传输效率下降，即使描述符数量没有变化。因此可以检查以下几点：`token_embedding` 与中间缓冲的基址是否按 256 字节对齐；行间 pitch（`T × 128` 或 `npu_max × 128`）是否是对齐粒度的整数倍；`n_dims` 为 1024、2048、3072 时每个 token 的字节数本身是否对齐。如果 pitch 不是 2 的幂，硬件可能需要额外的地址计算。把 `npu_max_tokens` 向上取整到对齐粒度，可以在不改变算法的前提下改善这一点。

### **五、减少 NPU 启动次数：一次命令覆盖多个专家**

前面讨论的是 DMA，但 NPU 的启动同样是每批一次的固定开销。如果 NPU 命令可以接受"多个专家的权重、多段输入"的组合形式，那么一次启动就能完成若干专家的计算，每个专家的 token 段以偏移表的形式给出。这相当于在 NPU 侧做一次分组矩阵乘（grouped GEMM）。VDSP 只需要提交一次控制字，并在完成后处理多段输出。这会显著减少寄存器写入和完成同步的次数，也让 DMA 可以一次性把多个专家的输入段排在同一个队列里。

这一方向需要 NPU 编译器支持多专家的命令合并，如果编译器只能生成单专家命令，就需要离线生成合并后的命令流，工作量较大，但对启动开销高的场景收益明显。

### **六、把累加精度的选择与 DMA 流量联动考虑**

前面提到累加可以用 f16 而不是 int8 以减少量化误差，但这会使 DDR 累加器的流量翻倍。如果 DMA 构建本身是瓶颈而不是带宽，那么翻倍的字节数反而几乎不增加时间，因此这个权衡应当重新评估：在构建受限的场景下，选择更宽的累加格式可能是无代价的。反过来，如果将来用了链式描述符，构建成本降低后，带宽又会重新成为约束，届时就需要再次权衡。这一判断依赖于 profiling 中构建时间与传输时间的实际比例，建议先测量这个比例，再决定累加格式。

这个不太行吧。每次推理，每个专家所选择的 Token 是不一样的。

你说得对，我上一条的思路不成立。模板复用只适用于结构固定、地址也固定的情况。这里每次推理的 token id 都由路由结果决定，源地址每次都会变，所以能预先固定的只有描述符中的常量字段（行长、pitch、行数）以及目的地址的等差部分。上一条把"预先生成、多次复用"放在核心位置，是我的判断错误。

### **一、真正可以预先确定的部分**

在 `gather_ddr2lm_np128_np1_2D_batch` 和 `gather_ddr2ddr_np128_2D_batched` 中，目的地址都是等差数列：`dest_ddr + t * data_bytes`，或者 `local_memory + t * data_bytes * groups`。只有源地址 `source_ddr + token_ids[t] * data_bytes` 是数据相关的。因此每个描述符的常量字段可以在算子初始化时写好，构建时只需要计算一个源地址。这种拆分与前面的标量优化一致，但它只减少了字段写入，并没有改变每个 token 都要算一次源地址的事实。

### **二、把源地址计算改为向量化**

源地址的计算是 `(token_id << 7) + base`，其中 `token_id` 是 16 位，结果是 32 位加 64 位基址。VDSP 上标量做这类运算很慢，但向量指令可以一次处理一批 token。具体做法是：用一条向量加载取 16 或 32 个 `token_ids`，做一次左移，再用向量加法加上批内偏移，把结果作为 32 位偏移写入一个连续数组。之后每个描述符只需要把 32 位偏移与 64 位基址相加，或者让 DMA 接口直接接受基址加偏移的形式。如果 SDK 没有 64 位的向量地址运算，那就让向量部分只产生 32 位偏移，64 位相加留给标量，但标量只做一次加法，远比原来的乘法加移位便宜。

### **三、让 token id 在更早的阶段就变成字节偏移**

`expert_token_search_opt` 已经在向量化地产生 id，可以让它直接输出 `id << 7`（即字节偏移）。这样批内的源地址计算就只剩一次加法。这一改动几乎没有额外成本，并且把乘移位从 DMA 构建路径上完全移除。

### **四、确认 DMA 是否支持从内存读取描述符**

如果硬件支持描述符链表，且描述符可以放在 DDR 或 LM 中由 DMA 引擎自行取用，那么构建的瓶颈就可以转移：VDSP 用向量存储一次性写出整批地址字段，DMA 引擎直接按链表执行，不需要逐条提交。这一方案的前提是 SDK 提供此接口，并且描述符格式允许运行时写入地址。需要先确认的是描述符的提交接口是否只能逐条调用，还是支持批量入队。

### **五、需要实测的判断**

在做以上改动之前，应当先测量三个时间：源地址计算、描述符字段写入和 DMA 提交本身。如果前两者占大头，向量化与偏移预计算会有明显收益；如果提交时的等待占大头，就应当转向前面提到的链表或滑动窗口方式。

具体的操作思路是什么样的 ？

### **核心思路是把"id 到地址"的换算前移到搜索阶段，批内只剩向量化的加法和一次按位写入。**

当前每个 token 都要做 `base + (uint64)id * 128`，其中包含 64 位乘法和 64 位加法，在 VDSP 上代价很高。向量化的目标是让这些运算在 32 位通道上批量完成，并尽量避免 64 位运算。具体可以分成四步。

### **第一步：确认字节偏移能放进 32 位**

`token_id` 是 16 位，但 `id × 128` 很容易超过 16 位。例如 T = 1024 时，最大偏移是 128 KB，已经超出 `uint16`。因此不能直接在 16 位向量通道里做左移，否则会溢出。

正确的做法是把偏移定义为 32 位量。若 `in1` 的总字节数小于 4 GB（对于 T 与 n_dims 的常见范围显然成立），那么 `id << 7` 可以用 32 位存储。

### **第二步：在搜索阶段直接输出 32 位字节偏移**

`expert_token_search_opt` 已经用向量指令生成 `token_ids`。可以在同一个循环中，把压缩后的 id 转为 32 位偏移，并一起写出。这样批内就不再需要任何乘法。

思路是：先把压缩结果从 16 位宽度提升到 32 位宽度（SDK 中通常是解包或拆分成高低两个 16 位向量），然后对 32 位向量做左移 7 位，最后保存。下面是伪代码，具体指令名称需要以 SDK 手册为准：

```c
// 搜索循环内，vIdx 为 SQZN 压缩后的 16 位 id 向量
// 将其扩展为 32 位，再左移 7 位（乘以 data_bytes = 128）
xb_vecN_2x32 vOff32 = IVP_WIDEN_U32(vIdx);      // 伪指令：16 位提升到 32 位
vOff32 = IVP_SLL32(vOff32, 7);                  // 伪指令：32 位左移
IVP_SAV32_XP(vOff32, vaOffOut, pOffOut, curr_count * 4);  // 按有效字节数写出
```

这一步的代价已经包含在原有的压缩流程中，不会引入新的标量循环。

### **第三步：批内地址只做一次向量加法**

有了 32 位偏移数组，源地址 `srcs[t]` 等于 `src_base + off[t]`。如果输入 `in1` 所在的 DDR 窗口是按 4 GB 对齐的，那么 `src_base` 的低 32 位为 0，地址的低 32 位就等于偏移本身，高 32 位只需写入一次。这样连加法都可以省略：

```c
// 设 src_base 低 32 位为 0，高 32 位在批首确定一次
uint32_t src_hi = (uint32_t)(src_base >> 32);
for (int i = 0; i < n; i += XCHAL_IVPN_SIMD_WIDTH) {
    // 偏移向量直接作为源地址低 32 位，无需加法
    // 写入描述符时只需拼接高 32 位
}
```

如果 `src_base` 的低 32 位不为 0，就需要一次向量加法，并处理进位。这时可以把 `src_base` 的低 32 位拆出来，用 32 位加法完成，再用比较指令计算进位，把进位加到高 32 位上。若 DMA 接口接受"基址加 32 位偏移"的形式，则不需要进位处理，直接把偏移和基址分开传入。

### **第四步：描述符字段的写入是否真正省掉**

需要说明的是，向量化能省掉的是源地址的运算，但描述符中的地址字段仍然要写入内存。如果 DMA 描述符必须是完整的 64 位地址数组，那么标量存储仍然是一次一个，这一部分不会因为向量化而消失。

因此，最好的方案是让 DMA 接受"基址加偏移数组"的形式，使描述符只保存 32 位偏移，或者直接引用偏移数组。这样，批内的写入量就从 64 位地址降为 32 位偏移，构建时间会明显下降。若 SDK 不支持这种形式，就只能保留逐条写入，此时向量化的收益主要体现在算术部分。

### **验证方式**

实现后应当分别计时：搜索阶段增加的时间、批内地址计算的时间、描述符写入与提交的时间。同时要对比向量化前后的源地址数组，确认每一项都与原来的 `base + id * 128` 完全一致，尤其要检查 `id` 接近 T 上限时的情况，因为这时最容易出现位宽溢出。

我还想优化的一点是 Token 对应的权重值。现在根据 Token 的 ID 索引，找到对应的权重值。我觉得在搜索阶段，应该把权重值也放在一个固定的 buffer 里面。然后在计算的时候，通过向量递增的方式去获取权重值。

### **思路是把权重和 token id 在搜索阶段一起压缩写入同一组固定缓冲，计算时按向量宽度整段加载，再用 lane 广播取出当前 token 的权重。**

这样权重就和 id 严格对齐，计算阶段不再需要 `expert_token_weight[cur_e][curr_token_id[...]]` 这种两级间接访存。

### **一、搜索阶段同步压缩权重**

`expert_token_search_opt` 已经用 `mask = IVP_NEQNX16(vW, zero)` 找出非零位置，并用 `IVP_SQZN` 得到压缩后的 lane 索引。要把权重也压缩到同一位置，关键是 `IVP_SQZN` 输出的是命中 lane 的下标（局部下标，范围 0 到 SIMD_WIDTH−1）。把它作为 shuffle 的索引，就能把权重重新排到前 `curr_count` 个 lane 中。

```c
int expert_token_search_opt_w(xb_f16 *expert_weights, int expert_id,
                              uint16_t *token_ids, xb_f16 *token_w, int token_nums)
{
    xb_vecNx16 *restrict pIn = (xb_vecNx16 *)expert_weights;
    xb_vecNx16 *restrict pOutI = (xb_vecNx16 *)token_ids;
    xb_vecNx16 *restrict pOutW = (xb_vecNx16 *)token_w;
    valign vaIn  = IVP_LANX16_PP(pIn);
    valign vaOutI = IVP_ZALIGN();
    valign vaOutW = IVP_ZALIGN();
    xb_vecNx16 zero = IVP_ZERONX16();
    xb_vecNx16 vChunkBase = IVP_ZERONX16();          // 本块 token 的全局下标基址
    const int W = XCHAL_IVPN_SIMD_WIDTH;
    int total_bytes = 0;

    for (int d = 0; d < token_nums / W; d++) {
        xb_vecNx16 vW;
        IVP_LANX16_XP(vW, vaIn, pIn, 2 * W);          // 每次前进 W 个 f16
        vboolN mask = IVP_NEQNX16(vW, zero);

        xb_vecNx16 vLocal;                            // 命中 lane 的局部下标
        int curr_bytes;
        IVP_SQZN(vLocal, curr_bytes, mask);

        // 权重按同一局部下标重排到前 curr_bytes/2 个 lane
        xb_vecNx16 vWc = IVP_SHFLNX16(vW, vLocal);

        // id 为全局下标 = 局部下标 + 块基址
        xb_vecNx16 vId = IVP_ADDNX16(vLocal, vChunkBase);
        IVP_SAVNX16_XP(vId, vaOutI, pOutI, curr_bytes);
        IVP_SAVNX16_XP(vWc, vaOutW, pOutW, curr_bytes);

        total_bytes += curr_bytes;
        vChunkBase = IVP_ADDNX16(vChunkBase, (xb_vecNx16)W);   // 向量递增基址
    }
    IVP_SAPOSNX16_FP(vaOutI, pOutI);
    IVP_SAPOSNX16_FP(vaOutW, pOutW);
    return total_bytes >> 1;
}
```

这里有几点需要注意。第一，`IVP_SAVNX16_XP` 的最后一个参数与原代码一致，按字节计数，所以 `token_count` 由 `total_bytes >> 1` 得到。第二，`vChunkBase` 用向量加法每块递增一次，避免了原来的 `XCHAL_IVPN_SIMD_WIDTH * d` 标量乘法。第三，`IVP_SHFLNX16` 是按索引重排的 shuffle 指令，具体名称和参数类型请以 SDK 手册为准，如果你的 SDK 只有其它形式的 permute，语义保持不变即可。

### **二、缓冲与双缓冲**

权重缓冲与 `token_id` 缓冲一一对应，也要做成双缓冲。原来 `tkp` 与 `next_token_id` 交换的地方，同时交换 `curr_w` 与 `next_w`。预取分支中的搜索要写入 `next_w`，并使用 `nxt_e` 对应的权重行。

```c
xb_f16 *w_buf[2], *next_w;
arena_alloc(&w_buf[0], /* bank */ 0, expert_token_size, 64);
arena_alloc(&w_buf[1], /* bank */ 1, expert_token_size, 64);
```

`expert_token_size` 按 `token_nums` 分配即可，因为压缩后的数据最多只占前 `token_nums` 个元素。这份空间相对 `LM_BANK_SIZE` 的增量很小，但要加入容量计算，原来的 `expert_token_size * 2` 需要相应增加。

### **三、计算阶段按向量顺序取权重**

计算循环中，每个子批次的起始位置是 `gidx_local`，它对应的权重就是 `curr_w + gidx_local` 开始的连续区间。整段权重可以按向量宽度加载，再用一个向量计数器逐个广播 lane，得到每个 token 的权重。

```c
// 进入子批次前：权重指针与 token 指针同步定位
xb_f16 *pw_base = curr_w + gidx_local;   // 与 curr_token_id + gidx_local 对齐同一下标
const int W = XCHAL_IVPN_SIMD_WIDTH;

xb_vecNx16 *restrict pW = (xb_vecNx16 *)pw_base;
valign vaW = IVP_LANX16_PP(pW);
xb_vecNx16 vLane = IVP_ZERONX16();            // 广播用的 lane 计数器
xb_vecNx16 vWblk;
int t = 0;

while (t < curr_batch_token_count) {
    IVP_LANX16_IP(vWblk, vaW, pW);            // 一次向量加载 W 个权重
    for (int j = 0; j < W && t < curr_batch_token_count; j++, t++) {
        // 把 lane j 广播到整个向量：索引向量全部为 j
        xb_vecNxf16 vBc = (xb_vecNxf16)IVP_SHFLNX16(vWblk, vLane);
        xb_vecN_2xf32 vWeight_32 = IVP_CVTF32NXF16_0(vBc);
        vLane = IVP_ADDNX16(vLane, (xb_vecNx16)1);   // 计数器递增，下一 token 取下一 lane

        pIn2 = (xb_vecNx8 *)((int8_t *)(in_acc_sum[cur]) + (size_t)t * acc_row_bytes);
        vaIn2 = IVP_LANX8S_PP(pIn2);
        for (int d = 0; d < batch_tile_size; d++) {
            MOE_FFN_WSUM_INT8_F32(/* 原有的四次调用 */ ...);
        }
    }
    vLane = IVP_ZERONX16();                   // 每个权重块结束后，lane 计数器复位
}
```

这里的 `vLane` 在每个块内从 0 递增到 W−1，块结束时复位，所以它只需要一个向量寄存器。每个 token 的 `vBc` 是广播后的向量，正好满足宏 `MOE_FFN_WSUM_INT8_F32` 对 `vWeight_32` 的要求。

`pw_base` 不一定按向量边界对齐，所以用 `IVP_LANX16_PP` 配合 `IVP_LANX16_IP` 做非对齐加载，尾部多出来的 lane 不会被使用，因此不需要额外处理。

### **四、需要注意的地方**

广播 shuffle 的开销要和原来的标量访存做比较。原来每个 token 是一次标量读加一次 CVT，现在是一次 shuffle 加一次 CVT，并且每 W 个 token 才做一次向量加载。若 shuffle 的吞吐较低，可以改为批首把所有权重一次转换成 `xb_vecN_2xf32` 数组，代价是额外的 LM 空间（每 token 约 8 字节 × 2 lane 组），但计算循环内就只剩顺序读取。这一取舍需要用 profiling 决定。

另外，搜索阶段的判定条件要与解码路径统一。前面已经指出编码用 `!= 0`，解码用 `>= 0.00001`。如果两条路径的 id 集合不一致，权重缓冲与 id 的对齐关系会在解码阶段出错，所以这一点要先统一。

最后，改动后应当对比压缩后的 `(id, w)` 对与原来 `(id, expert_token_weight[e][id])` 的结果，逐项核对，尤其是块边界（`token_nums` 不是 W 的整数倍时）的尾部情况。

但是对于加权求和这部分的计算。会分到两个不同的 VDSP 上去计算，这块怎么去区分不同的权重？

### **两个核不需要互相区分权重，只要按"全局位置"索引同一份压缩数组即可。**

每个核的计算切片是 `[c_start, c_start + c_count)`，它在当前 NPU 子批次的 token 列表中有固定的位置。只要权重数组与 token id 数组在同一个位置对齐，核就只需从自己的起点开始读，不必知道另一个核的情况。

### **一、为什么每个核都拥有完整的 (id, w) 数组**

在现有代码中，`expert_token_search_opt` 位于 `if (XMP_GET_CORE_ID_GLOBAL() == 0)` 之外，两个核都会对整个专家的权重向量做一次搜索，各自在自己的 LM 中生成完整的 `token_ids` 和压缩后的权重。因此两个核的 `curr_w` 内容是相同的。

这一点让问题变得简单：核 0 与核 1 读取的是各自私有但内容一致的数组，只是读取的区间不同。代价是搜索本身被重复执行了两次。如果想省掉这部分重复，可以让两个核各搜索一半并通过共享内存交换结果，但这需要额外的同步，而且搜索通常很便宜，因此不建议优先做这件事。

### **二、切片下标如何映射到权重下标**

关键在于权重指针的基址必须与 token 指针的基址严格同步。计算循环里的全局位置是：

```c
int gidx_local = c_start + batch * MAX_BATCH_TOKENS;   // 本核本子批次在 NPU 批内的全局位置
// 第 t 个 token 对应的 id 与权重：
//   id = curr_token_id[gidx_local + t]
//   w  = curr_w[gidx_local + t]
```

因此，权重版的子批次起点应写成 `pw_base = curr_w + gidx_local`，与原来的 `curr_token_id + gidx_local` 一一对应。这里 `c_start` 的值由核编号决定，所以核 0 从位置 0 开始，核 1 从 `c_start`（即它分到的起点）开始，两者读的是数组中不重叠的区段。

### **三、NPU 批次推进时权重指针必须同步移动**

这是最容易出错的地方。外层的 `npu_batch_idx` 循环中，原代码有一行：

```c
curr_token_id = curr_token_id + curr_expert_tokens;
```

权重指针必须做完全相同的推进：

```c
curr_token_id = curr_token_id + curr_expert_tokens;
curr_w        = curr_w        + curr_expert_tokens;
```

另外，专家预取分支中的 `tkp` 与 `next_token_id` 交换，需要同时交换 `curr_w` 与 `next_w`。否则下一个专家的第一批就会用到上一个专家的权重，而 id 仍然是正确的，这种错位不会报错，但结果会静默地错误。

### **四、每个核只读取自己的区段**

计算循环本身不需要判断核编号，因为 `c_start` 与 `c_count` 已经把区间限定好了。权重读取只依赖 `gidx_local` 与 `t`：

```c
xb_f16 *pw_base = curr_w + gidx_local;     // 本核本子批次的权重起点
xb_vecNx16 *restrict pW = (xb_vecNx16 *)pw_base;
valign vaW = IVP_LANX16_PP(pW);            // 起点不必向量对齐
// ... 之后按前面的方法逐向量广播取出每个 token 的权重
```

由于 `c_start` 不一定是向量宽度的整数倍，起点处的加载需要非对齐的 `PP` 初始化，这一点前面的代码已经处理。核 1 的尾部如果多出几个 lane，也不会被使用，所以不需要额外的边界处理。

### **五、累加结果不会因两个核而冲突**

两个核各自写入的 `acc_sum_new` 与 `out_addr` 对应的都是不同的 token 行，因为它们处理的是同一个 NPU 批次中互不相交的 token 区段。因此，按全局位置取权重之后，两个核的写回在数据上是独立的，不会出现竞争。

需要注意的是，同一个专家内部的 token 互不重复，这一性质对两个核同样成立。但跨专家仍然存在共享 token 的情况，这部分依赖仍由专家边界的同步保证，与权重如何区分无关。

### **六、验证方法**

建议用一个小规模的测试对比三组数据：核 0 与核 1 各自读出的 `(id, w)` 序列，与串行版本中 `(curr_token_id[i], expert_token_weight[e][curr_token_id[i]])` 的结果。重点检查三种情况：`c_start` 不是向量宽度整数倍的情况、`curr_expert_tokens` 不能被 `core_num` 整除的情况，以及专家预取后权重与 id 是否仍然对齐。这三种情况都是静默错误最容易出现的地方。

除了对代码性能的优化。关于整个代码的结构、函数和变量的命名等等其他一些问题，你也帮我指出来一下吧。我希望这段代码最终能看上去简单易懂。方便理解。

### **这段代码最需要改善的是抽象层次混杂、命名与实际语义不符，以及大量重复和死代码，把它拆成几个职责清晰的模块后，可读性会有明显提升。**

### **一、文件与模块划分**

目前所有逻辑都在一个文件里：入口分发、路由搜索、DMA 搬运、NPU 启动、向量计算、平台差异全部混在一起，`#if defined(IP_CORE_N03)` 在文件中出现了十余次。读者需要同时记住三四个维度才能理解一段代码。建议按职责拆分：

```text
moe_ffn/
  moe_ffn.h            对外接口、参数结构
  moe_ffn_config.h     平台与编译开关集中在这里
  moe_ffn_route.c      专家 token 搜索（权重与 id 压缩）
  moe_ffn_dma.c        gather / scatter 的描述符构建
  moe_ffn_npu.c        NPU 启动、等待、平台差异
  moe_ffn_compute.c    加权求和的向量内核
  moe_ffn_encoder.c    encoder 调度
  moe_ffn_decoder.c    decoder 调度
```

平台差异应当只在 `moe_ffn_npu.c` 和 `moe_ffn_dma.c` 内部出现，调度层不再关心自己运行在 N03 还是 S6 上。

### **二、用上下文结构体代替几十个局部变量**

encoder 的函数开头有大量局部指针，如 `in_cur_pa`、`in_cur_pb`、`in_acc_sum_pa`、`acc_sum_new_pa` 以及对应的 `[2]` 数组。它们本质上是同一组缓冲的两份副本，`pa`/`pb` 后缀只表示 ping 或 pong。建议定义一个双缓冲槽位结构：

```c
typedef struct {
    uint8_t  *in_cur;       /* 本批 NPU 输出的 int8 行 */
    uint8_t  *acc_old;      /* 从 out_addr 读回的旧累加值 */
    uint8_t  *acc_new;      /* 本批计算结果 */
    xb_f16   *weight;       /* 本批 token 权重 */
    uint16_t *token_ids;    /* 本批 token id */
} moe_ffn_slot_t;

moe_ffn_slot_t slot[2];
```

之后所有地方都写成 `slot[cur].acc_old`，`cur` 与 `nxt` 的含义一目了然，原来的 `in_cur[cur]`、`in_acc_sum[cur]`、`acc_sum_new[cur]` 三组并列数组也可以去掉。

同理，把 NPU 相关的地址、控制字和平台句柄收进一个 `moe_ffn_ctx_t`，函数之间只传这一个指针。

### **三、命名问题**

下面列出最影响理解的命名，按出现频率排列：

| 当前名称 | 问题 | 建议名称 |
|---|---|---|
| `n_dims` | 实际是隐藏维度，不是维度数 | `hidden_dim` |
| `BYTE` | 永远是 1 的大写变量，读者会误以为是常量宏 | 直接删除，写成 `1` 或 `sizeof(int8_t)` 的注释 |
| `NP`、`groups`、`data_bytes` | 含义分散：NP 是通道分组宽度，`data_bytes` 实际是一组的字节数 | `GROUP_CH`、`num_groups`、`group_bytes` |
| `gather_ddr2lm_np128_np1` | 名字编码了实现细节，不说明语义 | `gather_tokens_to_lm`，并去掉宏别名 |
| `expert_token_search` 与 `_opt` | 后缀 `_opt` 不描述差异 | `search_tokens_scalar` 与 `search_tokens_vec`，或只保留一个 |
| `expert_token_size` | 实际是权重向量的字节数 | `weight_vec_bytes` |
| `LM_BANK_SIZE`（局部 `const int`） | 大写变量，像宏 | `bank_bytes` |
| `p_s_moe_ffn`（在 `MOE_FFN` 中） | 是结构体值，名字却带 `p_` 指针前缀 | `op_param` |
| `out_scale_p`（宏参数） | 实际传入的是倒数 | `out_scale_recip` |
| `tkp`、`curr_token_id`、`token_id`、`next_token_id`、`tmp_ids` | 同一概念的多个别名，交换关系难追踪 | 统一为 `slot[x].token_ids` |
| `in_zero_point_v` 与 `npu_out_zero_point_v` | encoder 中存的是取负后的值，decoder 中却直接使用原值 | 命名为 `neg_in_zp` 或统一为原值 |

第三项中的 `neg_*` 这类命名尤其重要。encoder 把零点取负后用 `ADD`，decoder 用原值并用 `SUB`，两者都正确，但读者很难发现这一点，需要在命名中体现符号约定。

### **四、重复代码与死代码**

`expert_NPU_kick` 与 `expert_NPU_kick_multi_core` 的大部分逻辑相同，只是后者多了一个核的寄存器写入。如果 N03 路径始终使用多核版本，单核版本就可以删除，或者合并为一个函数，用参数区分核数。

encoder 与 decoder 的 arena 初始化、NPU 上下文准备、`npu_temp_addr_out` 的计算各自写了一遍，可以抽成一个共用的 `setup_npu_buffers()`。

死代码也很多：`moe_ffn_fill_bytes` 在 encoder 中已经不再使用，`gather_ddr2ddr_np128_2D` 在 `USE_DMA_OPT` 打开时无人调用，`expert_token_search` 只有解码路径调用，`gather_ddr2ddr_np128_1D` 只在非 N03 时使用。`encoder` 中 `npu_temp_addr_out[2]` 先被赋值为 `npu_temp_addr_in_ping/pong`，随即在 `#ifdef USE_NPU` 块中被覆盖，前一次赋值是无效的。`expert_count` 也被先赋值后覆盖。建议删除这些代码，而不是保留在注释或条件编译中。

### **五、注释与调试代码**

文件中大量的 `LOG_DEBUG` 占据了很多视觉空间，而且其中的格式字符串还有多余的换行符，如 `"expert_id:%d \n"` 中包含了真实的换行。注释中存在语言混用（中英文交替）、错别字（`tiken`、`barrel-load_token_weights`）以及含义模糊的注释（如 `//编译器改了shape`）。另有整段被注释掉的代码，例如 encoder 中用于清零输出的块，它与前文提到的正确性问题直接相关，应当保留为明确的设计说明，而不是注释掉的代码。

建议统一注释语言，并且只在解释"为什么"的地方写注释。例如 `// acc 行字节数 = 每 token 的 acc 行长` 这类描述代码本身的注释，可以用更好的变量名替代。

### **六、宏与控制流**

`MOE_FFN_WSUM_INT8_F32` 有十几个参数，调用处很难看出哪些是输入、哪些是状态。建议改为 `static inline` 函数，并把指针和对齐状态封装在一个结构体里，例如 `wsum_state_t`。这样调用处只需一行。

`#define gather_ddr2lm_np128_np1 gather_ddr2lm_np128_np1_2D_batch` 这类别名会让调用者无法通过名字找到实现，建议直接删去别名，在调用处使用真实函数名。

`MOE_FFN` 的核编号判断分散在三处，并且 core 0、core 1 的角色在不同函数中有不同处理，例如解码路径在非零核上提前返回，而编码路径两个核都执行。建议在入口处用一个枚举说明每个核的职责，例如 `ROLE_CONTROL`（核 0，负责 NPU 与搬运）和 `ROLE_COMPUTE`（两核都做计算），并让每个函数只接受角色参数，而不是在内部反复判断 `XMP_GET_CORE_ID_GLOBAL()`。

### **七、阅读顺序建议**

为了让新读者快速上手，建议在文件头部用几段注释说明数据流：token embedding 经 gather 进入 NPU，NPU 输出经 gather 与累加值相加，计算后 scatter 回 `out_addr`，以及 `out_addr` 作为跨专家累加器的约定。这份说明比任何单个函数的注释都更重要，因为它把整个算法的依赖关系交代清楚了。

*内容由 AI 生成仅供参考*