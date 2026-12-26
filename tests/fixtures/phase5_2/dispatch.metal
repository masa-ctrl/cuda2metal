#include <metal_stdlib>
using namespace metal;

// FM-088、FM-089。係数と整数の重みを変え、同型 slot の交換も検出する。
kernel void mixedSlots(constant int& x [[buffer(0)]],
                       constant float& a [[buffer(1)]],
                       device int* out [[buffer(2)]],
                       constant int& y [[buffer(3)]],
                       constant float& b [[buffer(4)]]) {
    out[0] = x + 10 * y + int(400.0f * a) + int(4000.0f * b);
}
