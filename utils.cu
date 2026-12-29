#define kWarpSize 32
template <const int kWarpWidth, typename T = float>
__device__ __forceinline__ T warp_reduce_sum(T val)
{
    // 当kwarpwidth<32时，xor被限制在segment内(通信域)
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1)
    {
        val += __shfl_xor_sync(0xffffffff, val, mask, kWarpWidth);
    }
    return val;
}

template <const int kWarpWidth, typename T = float>
__device__ __forceinline__ T warp_reduce_max(T val)
{
    // 当kwarpwidth<32时，xor被限制在segment内(通信域)
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1)
    {
        val = max(val, __shfl_xor_sync(0xffffffff, val, mask, kWarpWidth));
    }
    return val;
}

template <const int kNumThreads = 256>
__device__ float block_reduce_sum(float val, int tid)
{
    constexpr int kNumWarps = (kNumThreads + kWarpSize - 1) / kWarpSize;
    int warp_idx = tid / kWarpSize;
    int lane_idx = tid % kWarpSize;
    __shared__ float smem[kNumWarps];

    float val = warp_reduce_sum<kWarpSize>(val);
    if (lane_idx == 0)
        smem[warp_idx] = val;
    __syncthreads();
    // if (warp_idx == 0) 不是让warp0做，而是每个warp都做，虽然冗余但不用往smem里写东西
    {
        val = (lane_idx < kNumWarps) ? smem[lane_idx] : 0.0f;
        val = warp_reduce_sum<kWarpSize>(val);
        // broadcast给所有的线程
        val = __shfl_sync(0xffffffff, val, 0, 32);
        return val;
    }
}

template <const int kNumThreads = 256>
__global__ float block_all_reduce_sum(float *a, float *y, int N)
{
    // 所有block一起完成
    // Grid:  ((N + 255) / 256, 1, 1)
    // Block: (256, 1, 1)
    // 多 block 各自做 warp→smem→warp0 reduce，然后 atomicAdd 到全局 y

    int tid = threadIdx.x;
    int idx = kNumThreads * blockIdx.x + tid;
    constexpr int kNumWarps = (kNumThreads + kWarpSize - 1) / kWarpSize;

    __shared__ float smem[kNumWarps];
    float val = (idx < N) ? a[idx] : 0.0f;
    int warp_idx = tid / kWarpSize;
    int lane_idx = tid % kWarpSize;

    val = warp_reduce_sum<kWarpSize>(val);
    if (lane_idx == 0)
        smem[tid] = val;
    __syncthreads();

    val = (lane_idx < kNumWarps) ? smem[lane_idx] : 0.0f;
    if (warp_idx == 0)
        val = warp_reduce_max<kNumWarps>(val);

    if (tid == 0)
        atomicAdd(y, val);
}

template <const int kNumThreads = 256>
__global__ float block_all_prodot(float *a, float *b, float *y, int N)
{
    // 所有block一起完成
    // Grid:  ((N + 255) / 256, 1, 1)
    // Block: (256, 1, 1)
    // 多 block 各自做 warp→smem→warp0 reduce，然后 atomicAdd 到全局 y

    int tid = threadIdx.x;
    int idx = kNumThreads * blockIdx.x + tid;
    constexpr int kNumWarps = (kNumThreads + kWarpSize - 1) / kWarpSize;

    __shared__ float smem[kNumWarps];
    float val_a = (idx < N) ? a[idx] : 0.0f;
    float val_b = (idx < N) ? b[idx] : 0.0f;
    float val = val_a * val_b;
    int warp_idx = tid / kWarpSize;
    int lane_idx = tid % kWarpSize;

    val = warp_reduce_sum<kWarpSize>(val);
    if (lane_idx == 0)
    {
        smem[warp_idx] = val;
    }
    __syncthreads();

    val = (lane_idx < kNumWarps) ? smem[lane_idx] : 0.0f;
    if (warp_idx == 0)
        val = warp_reduce_max<kNumWarps>(val);

    if (tid == 0)
        atomicAdd(y, val);
}

template <const int kNumThreads = 256 / 4>
__global__ float block_all_prodot_vec4(float *a, float *b, float *y, int N)
{
    // 所有block一起完成
    // Grid:  ((N + 255) / 256, 1, 1)
    // Block: (256, 1, 1)
    // 多 block 各自做 warp→smem→warp0 reduce，然后 atomicAdd 到全局 y

    int tid = threadIdx.x;
    int idx = 4 * (kNumThreads * blockIdx.x + tid);
    constexpr int kNumWarps = (kNumThreads + kWarpSize - 1) / kWarpSize;

    __shared__ float smem[kNumWarps];
    float4 reg_a = FLOAT4(a[idx]);
    float4 reg_b = FLOAT4(b[idx]);
    float val = (idx<N?)(reg_a.x * reg_b.x + reg_a.y * reg_b.y +
                 reg_a.z * reg_b.z + reg_a.w * reg_b.w):0.0f;

    int warp_idx = tid / kWarpSize;
    int lane_idx = tid % kWarpSize;

    val = warp_reduce_sum<kWarpSize>(val);
    if (lane_idx == 0)
    {
        smem[warp_idx] = val;
    }
    __syncthreads();

    val = (lane_idx < kNumWarps) ? smem[lane_idx] : 0.0f;
    if (warp_idx == 0)
        val = warp_reduce_max<kNumWarps>(val);

    if (tid == 0)
        atomicAdd(y, val);
}

struct __align__(8) MD
{
    float m;
    float s; // running denominator (sum of exp(x - max))
};
template <const int kWarpWidth = kWarpSize>
__device__ __forceinline__ MD warp_reduce_md(MD md)
{
    for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1)
    {
        float m = __shfl_xor_sync(0xffffffff, md.m, mask, kWarpSize);
        float s = __shfl_xor_sync(0xffffffff, md.s, mask, kWarpSize);
        float m_new = max(m, md.m);
        md.s = __expf(md.m - m_new) * md.s + __expf(m - m_new) * s;
        md.m = m;
    }
    return md;
}

template <const int kWarpWidth = kWarpSize>
__device__ __forceinline__ MD warp_reduce_md(MD md1)
{
#pragma unroll
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1)
    {
        MD md2;
        md2.m = __shfl_xor_sync(0xffffffff, md1.m, mask, kWarpWidth);
        md2.d = __shfl_xor_sync(0xffffffff, md1.d, mask, kWarpWidth);

        MD b_m = (md1.m > md2.m) ? md1 : md2; // max
        MD s_m = (md1.m > md2.m) ? md2 : md1;

        // b_m.d 无需 rescale（其基准 max 已是全局 max），
        // s_m.d 需 rescale：exp(s_m.m - b_m.m)
        md1.d = b_m.d + s_m.d * __expf(s_m.m - b_m.m);
        md1.m = b_m.m;
    }
    return md1;
}