# 优化思路

## 优化工具

nsys：全局时间线，trace型，在驱动层记录API调用，kernel launch，内存拷贝，流与事件的时间戳，拼成一张全局时间线。哪个kernel占比大，kernel间有没有gap，CPU launch是否跟得上，多流是否真的重叠。代价低，不需要GPU性能计数器权限，任何环境都能跑，被测程序几乎不失帧。

ncu：单kernel计数器。counter replay型，会读取一个kernel上千个硬件计数器（SM吞吐、cache命中、warp stall等），而一遍执行是采不完这么多计数器的！！！所以ncu会回放kernel，每一遍采集一组，为了数据可比还会锁定时钟。会回答这个kernel内部慢在哪。代价很高，时间被串行化+放大。ncu报告的kernel耗时不能当做bench时间。

## 优化的重要性

三个真实的开发反例说明不 profile 就优化会错在哪里。

**反例一：感觉是装载瓶颈，其实是依赖链**。一个 sm_89 上的 fp8 attention kernel（persist-D 结构）对标业界最快实现慢 28%（909.4s vs 710s）。直觉方案是加深装载流水、减指令、缩 tile，全部实测无效； NCU 的 stall 剖析结果直接给出结论：`math_pipe_throttle` 1.32 主导、`wait` 0.82、`long_scoreboard` 仅 0.04，**装载根本不是瓶颈**：瓶颈是单 CTA 内 softmaxPV 的串行依赖链，唯一有效的改动是拆链（2 CTA/SM），实测 。

**反例二：感觉主 kernel 慢，其实差距在别处**。e2e 落后时先对主 kernel 跑 ncu，做完整套指标分析才发现主 kernel 已占 e2e 时间 86–92%、前处理链已优于对照，一次 nsys 的时间线本可以三分钟得出同样结论，避免在错误的 kernel 上浪费半天 ncu 分析。

**反例三：感觉融合更快，其实更慢**。把 softmax 的 bias 注入从分离 kernel 改成单 pass 融合 + smem tile，直觉上少一次读写应该更快，实测反而慢 4.2ms： NCU 显示融合把 LDS（shared load）拉进了 consumer 关键路径，`sleeping` stall 从 3.5% 升到 22.3%。指标否决了这次优化。

三个反例的共同教训：GPU 上的性能瓶颈很少出现在直觉指向的位置。成熟的优化工作流会把它固化成一条硬规则：**没有 NCU 数据，不改 kernel**；每条优化结论必须引用具体 metric 数值作为证据。

## 工具使用顺序

先nsys，后ncu。

- nsys先拿到所有kernel的时间占比，优化占比最大的那个kernel。
- nsys还能暴露三类结构性问题：launch gap（CPU跟不上）、该并行的流没重叠、意外的fallback kernel
- ncu：对nsys排出的top1、2的kernel做`—-set full`深挖，这时要注意roofline，occupancy，stall，memory各维指标
- 单变量修改→复测：每次只改一处，re-profile后用`—-diff` 对照前后指标

## 工具实践

### nsight compute

#### 最小采集

采集所需的域、最短的窗口。CPU采样、上下文切换全关掉，warmup和repeat降到最小：

```bash
nsys profile -t cuda --sample=none --cpuctxsw=none \
  -o .tmp/ch00/report.nsys-rep python bench.py
```

执行后会生成`.nsys-rep`，可以用图形界面打开，也可以用这个`nsys stats`导出统计，重点看这两个：

```bash
nsys stats -r cuda_gpu_kern_sum report.nsys-rep   # per-kernel 时间占比（最常用）
nsys stats -r cuda_gpu_trace   report.nsys-rep   # per-launch 时间线（看 gap/流重叠）
```

`cuda_gpu_kern_sum` 按 kernel 聚合总时长与占比，直接回答该优化谁的问题；`cuda_gpu_trace` 逐 launch 列时间戳，用来看相邻 kernel 间的空隙与多流 overlap。

注：nsys的中间数据会写入`/tmp/nvidia/nsight_systems` ，小心硬盘炸了。

#### 窗口化采集

只想采推理中的一小段（比如 50 个 denoise step 中的 1 步）时，用 `--capture-range=cudaProfilerApi` 配合代码里的开关，把采集窗口限定在目标区间：

```bash
nsys profile -t cuda --capture-range=cudaProfilerApi \
  --sample=none --cpuctxsw=none -o .tmp/ch00/win python bench.py
# bench.py 内：
#   torch.cuda.profiler.start()   # 窗口开始
#   ... 目标 step ...
#   torch.cuda.profiler.stop()    # 窗口结束
```

### ncu

ncu全量采集和CSV导出

```bash
ncu --set full -o .tmp/ch00/report_v1 --target-processes all ./kernel_app
ncu --import .tmp/ch00/report_v1.ncu-rep --page raw --csv > report_v1.csv
```

`--set full` 采全部 section（roofline、occupancy、warp state、 memory workload、instruction mix 等），单 kernel 回放多遍、耗时可观

## 核心指标

### SM%与MEM%（roofline定位）

`sm__throughput`（SM%）与 `gpu__compute_memory_throughput` （MEM%）分别是计算管线与内存管线的峰值利用率

roofline：SM% 高 MEM% 低是 compute-bound，反之 memory-bound

如果都低的话，就是latency-bound：两条管线都没饱和。并行度或依赖lian，得看stall指标

### Occupancy - 理论、达到与三类限制源

**理论 occupancy：kernel 资源能驻留多少 warp，受寄存器、 smem、block/warp 上限三类限制**

**达到 occupancy：**`sm__warps_active`，实际运行均值，受 tail effect 与负载不均拖累

ncu的occupancy section会指出当前的限制源：`launch__occupancy_limit_registers` / `__shared_mem` / `__blocks` 。

例子：

- 一个fp8 attn kernel，是warp specialized结构（按warp分工合作），4个warp当producer【负责准备、生产数据】+8个warp当consumer【负责计算】。
- launch设置按65536/384=170，把静态寄存器限为168。一个线程有168个线程。一个SM最多同时容纳一个这样的block。
- 但producer和consumer所需寄存器数量是不同的，所以可以按需重新分配寄存器。
- 注：一个SM的register不能被全占，需要留2048个slack
- 所以一个SM只能容纳1个block，12个warp，理论occupancy是25%。想提高并行度得降低寄存器的使用个数或换结构

但occupancy不是KPI，因为GEMM类的通常是大tile+低occupancy+高ILP来换性能

**ILP**：一个线程或 Warp 能否同时利用多条互相独立的指令进行计算。

image.png

### 寄存器与spill

`launch__registers_per_thread` 给出每线程寄存器数，硬上限 255，超出限制编译器会把超出的放到local mem里【看SASS的话会变成LDL/STL指令】

NCU 里看 `l1tex__t_bytes_pipe_lsu_mem_local_op__ld/st.sum` 是否非零

假设一个线程需要保存 256 个数据：

- 255 个可以放在寄存器里。
- 多出来的部分无法全部留在寄存器中。
- 编译器需要把一部分数据放到其他地方。

这个过程就是 Spill。

spill导致的问题是延迟。多warp是为了藏住延迟，一个warp在等local mem就会切另一个warp，如果warp数量少，Spill 即使没有产生特别大的内存带宽压力，也可能让程序明显变慢。

### warp state：stall的原因

warp每个周期不能发射的话就一定会有一个停滞的原因。sm*120 上的口径是`smsp_average_warps_issue_stalled*\*\_per_issue_active.ratio` ，即每个发射周期停在该原因上的平均 warp 数

| 指标后缀             | 含义                                  | 高值时怎么办                                                                                              |
| -------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `wait`               | 固定延迟依赖（寄存器/ALU 结果未就绪） | 依赖链问题：拆链、增并行 warp、重排指令；attention 的 softmax→PV 串行链是典型来源                         |
| `long_scoreboard`    | 等 gmem/TMA 数据                      | 装载不足：`cp.async`/TMA、加深 stage、prefetch                                                            |
| `short_scoreboard`   | 等 smem（MIO 队列）                   | LDS 链太长：swizzle 布局、减少 smem 往返                                                                  |
| `math_pipe_throttle` | 数学管线排队满                        | 数学管线饱和；是否 Tensor Core 饱和须看 `pipe_tensor`：确认则保持/减 FLOPs，否则拆链、增并行 warp（例三） |
| `sleeping`           | warp 休眠（mbarrier 退避或显式休眠）  | 通常是失衡或退避开销；须结合忙闲比判断，不能把必要休眠单独视为纯浪费                                      |
| `barrier`            | 等显式栅栏                            | 同步过频：减少 `__syncthreads` 点、缩 block                                                               |
| `not_selected`       | 就绪但调度器选中了其他 warp           | **健康**：有冗余并行度可隐藏延迟                                                                          |
| `selected`           | 正在发射（非停滞）                    | 基线，越大越好                                                                                            |

`not_selected` 高说明调度资源健康

`math_pipe_throttle` 高说明数学管线在排队

否计算饱和还须与 `pipe_tensor` 交叉验证

`sleeping` 高几乎总是结构问题

`wait` 与 `long_scoreboard` 的相对大小直接区分依赖链受限与装载受限

### memory workload：三层存储系统L1/L2/DRAM

看命中率和吞吐

**L1/TEX**：`l1tex__t_sector_hit_rate.pct` ：低于20%+数据本该复用时，可以改用tile进smem或改访问模式【smem与L1共池。GB202 实测每多占 16KB smem，kernel 约慢 4–5s】

**L2**：`lts__t_sector_hit_rate.pct` ：大GEMM上低命中可以用block swizzle或者Stream-K提升数据局部性。推理场景KV重复读的场景这个是高命中。

**DRAM**：`dram__throughput`（峰值百分比）：接近饱和>70%的时候说明带宽墙已到，优化方向只剩下流量【混合精度、fuse、去物化】

**load/store 与合并访问**：Global load的请求扇区数衡量合并访存质量。

分层归因顺序：DRAM 饱和先看是不是 L2 miss 推的（L2 hit 低 + DRAM 高 = 工作集溢出），L2 高命中但 L1 低命中 = smem/L1 复用不足。IO 压力的层定位错了，对策就全错。

### bank conflict与smem指标

`l1tex__data_bank_conflicts_pipe_lsu_mem__shared_op_ld/st.sum` 直接数冲突次数。`l1tex` 前缀的 `average_t_sectors__per_request_...` 系列指标。IO 压力要从三个正交维度一起看：吞吐（哪层饱和）、命中率（数据该由哪层负责）、合并度（流量有没有被访问模式放大

### 指令mix与tensor pipe利用率

看执行管线的活跃度占比：`pipe_fma` / `pipe_alu` / `pipe_lsu` / `pipe_tensor`

如：fp16 GEMM 类 kernel 若 `pipe_fma` 高而 `pipe_tensor` 低，说明还在用 CUDA Core 算乘加，应该换 MMA 指令

## 瓶颈判断决策树

![alt text](瓶颈判断决策树.png)

| 症状                  | 指标证据                    | 结论             | 对策                              |
| --------------------- | --------------------------- | ---------------- | --------------------------------- |
| e2e 慢但不知谁慢      | nsys kern_sum 占比          | 定位目标 kernel  | 只对 Top-1/2 跑 ncu               |
| kernel 慢、带宽未饱和 | MEM%≤40，wait/mpt 主导      | 依赖链受限       | 拆链、2 CTA/SM、增并行 warp       |
| 装载等数据            | long_scoreboard 高          | 供给不足         | TMA/cp.async、加深 stage          |
| 并行度上不去          | occupancy 低 + limiter=regs | 寄存器上限       | 缩 tile、M4N2 拆列、launch_bounds |
| local ld/st 非零      | LDL/STL、local bytes        | spill            | 降每线程状态、查 255 寄存器上限   |
| 空转严重              | sleeping 高                 | WS 失衡          | 重排 producer/consumer            |
| 带宽饱和              | DRAM >70%                   | 带宽墙           | 减流量：融合/低精度/去物化        |
| smem 访问慢           | bank conflicts 高           | 冲突重放         | swizzle/pad（ch12）               |
| TC 没用上             | pipe_tensor 低              | CUDA Core 算矩阵 | 换 mma/wgmma 指令                 |
