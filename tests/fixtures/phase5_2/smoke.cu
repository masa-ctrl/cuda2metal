#include <cuda2metal/cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

__global__ void verifySlots(@PARAMS@) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    @BODY@
}

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(int) == 4 && std::numeric_limits<int>::digits == 31);

// -0.0f と +0.0f は数値比較で区別できないため、binary32 の全ビットを比較する。
std::uint32_t bits(float value) {
    std::uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "@CASE@ CUDA expected=cudaSuccess actual=%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

struct Allocation {
    float* ptr;
    explicit Allocation(size_t bytes) {
        void* memory = nullptr;
        check(cudaMalloc(&memory, bytes));
        ptr = static_cast<float*>(memory);
    }
    ~Allocation() { check(cudaFree(ptr)); }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
};

bool matches(const char* name, int j, float expected, float actual) {
    if (std::isfinite(actual) && bits(expected) == bits(actual)) return true;
    std::fprintf(stderr, "@CASE@ %s[%d] expected=%g (0x%08x) actual=%g (0x%08x)\n",
                 name, j, expected, bits(expected), actual, bits(actual));
    return false;
}

bool verify() {
    const int grid = @GRID@;
    const int block = 256;
    // ガードを失ったスレッドによる書き込みも確保領域内で検出する。
    const int count = grid * block + 16;
    const size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), c(count, -8192.0f), expected(c);
    for (int j = 0; j < count; ++j) {
        a[j] = 10 + 3 * j;
        b[j] = 1 + j;
    }
    @EXPECTED@
    Allocation x(bytes), y(bytes), z(bytes);
    check(cudaMemcpy(x.ptr, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(y.ptr, b.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(z.ptr, c.data(), bytes, cudaMemcpyHostToDevice));
    verifySlots<<<grid, block>>>(@ACTUAL@);
    check(cudaGetLastError());
    check(cudaMemcpy(a.data(), x.ptr, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), y.ptr, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(), z.ptr, bytes, cudaMemcpyDeviceToHost));
    for (int j = 0; j < count; ++j) {
        if (!matches("A", j, 10 + 3 * j, a[j]) || !matches("B", j, 1 + j, b[j]) ||
            !matches("C", j, expected[j], c[j])) return false;
    }
    return true;
}

int main() {
    if (!verify()) return 1;
    std::puts("@CASE@ 全要素PASS");
    return 0;
}
