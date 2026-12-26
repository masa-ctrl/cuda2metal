#include <cuda2metal/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void verifyOrder(@PARAMS@) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    @BODY@
}

// NDEBUG でも転送・起動失敗を数値比較の前に検出する。
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

struct Allocation {
    void* ptr = nullptr;
    explicit Allocation(size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
    ~Allocation() { check(cudaFree(ptr)); }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
};

int main() {
    const int value = @VALUE@;
    const int block = 256;
    const int grid = @GRID@;
    // 起動全域とその後ろを確保し、負の n を unsigned 化した場合も安全に検出する。
    const int count = grid * block + 16;
    const size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), c(count, -8192.0f);
    for (int j = 0; j < count; ++j) {
        a[j] = 10 + 3 * j;
        b[j] = j + 1;
    }
    Allocation x(bytes), y(bytes), z(bytes);
    check(cudaMemcpy(x.ptr, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(y.ptr, b.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(z.ptr, c.data(), bytes, cudaMemcpyHostToDevice));
    const float* dA = static_cast<const float*>(x.ptr);
    const float* dB = static_cast<const float*>(y.ptr);
    float* dC = static_cast<float*>(z.ptr);
    verifyOrder<<<grid, block>>>(@ACTUAL@);
    check(cudaGetLastError());
    check(cudaMemcpy(a.data(), x.ptr, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), y.ptr, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(), z.ptr, bytes, cudaMemcpyDeviceToHost));
    for (int j = 0; j < count; ++j) {
        const float expected = @EXPECTED@;
        if (!std::isfinite(a[j]) || !std::isfinite(b[j]) || !std::isfinite(c[j]) ||
            a[j] != 10 + 3 * j || b[j] != j + 1 || c[j] != expected) {
            std::fprintf(stderr, "j=%d A=%g B=%g C=%g expected=%g\n",
                         j, a[j], b[j], c[j], expected);
            return 1;
        }
    }
    std::puts("全要素PASS");
    return 0;
}
