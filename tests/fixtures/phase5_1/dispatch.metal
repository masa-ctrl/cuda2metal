#include <metal_stdlib>
using namespace metal;

// 上限 L で起動しても単一要素への競合が起きないようにする。
kernel void probe(device int* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0) out[0] += 1;
}

// 読み取り専用の入力同士を共有し、出力との alias による競合を避ける。
kernel void combine(device const int* a [[buffer(0)]], device const int* b [[buffer(1)]],
                    device int* out [[buffer(2)]]) {
    out[0] = 2 * a[0] + b[0];
}

vertex float4 nonComputeShader() { return float4(0.0); }
