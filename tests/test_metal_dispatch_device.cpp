#include <cuda2metal/metal_bridge.h>
#include "fixtures/phase5_2/dispatch_checks.h"
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

static_assert(std::is_same_v<decltype(&metalSetFaultInjectionForTesting), void (*)(MetalFaultPoint)>);
static_assert(static_cast<int>(MetalFaultPoint::None) == 0 &&
              static_cast<int>(MetalFaultPoint::DeviceUnavailable) == 1 &&
              static_cast<int>(MetalFaultPoint::PsoCreation) == 2 &&
              static_cast<int>(MetalFaultPoint::CommandBufferCreation) == 3 &&
              static_cast<int>(MetalFaultPoint::EncoderCreation) == 4 &&
              static_cast<int>(MetalFaultPoint::CommandBufferExecutionError) == 5);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Buffer {
    void* ptr = nullptr;

    explicit Buffer(int seed) {
        require(cudaMalloc(&ptr, sizeof(seed)) == cudaSuccess && ptr, "cudaMalloc");
        if (cudaMemcpy(ptr, &seed, sizeof(seed), cudaMemcpyHostToDevice) != cudaSuccess) {
            release();
            throw std::runtime_error("cudaMemcpy H2D");
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void release() {
        if (ptr && cudaFree(ptr) != cudaSuccess) {
            std::cerr << "cudaFree failed\n";
            std::abort();
        }
        ptr = nullptr;
    }
    ~Buffer() { release(); }

    void expect(int expected) const {
        int value = 0;
        require(cudaMemcpy(&value, ptr, sizeof(value), cudaMemcpyDeviceToHost) == cudaSuccess,
                "cudaMemcpy D2H");
        require(value == expected, "バッファの値が期待値と異なります");
    }
};

struct Fault {
    explicit Fault(MetalFaultPoint point) { metalSetFaultInjectionForTesting(point); }
    ~Fault() { metalSetFaultInjectionForTesting(MetalFaultPoint::None); }
};

void expectDispatch(cudaError_t result, cudaError_t expected) {
    // 読み戻しで lastError が上書きされる前に観測する。
    const auto last = cudaGetLastError();
    const auto reset = cudaGetLastError();
    if (result != expected || last != expected || reset != cudaSuccess) {
        std::cerr << "result=" << result << " last=" << last << " reset=" << reset
                  << " expected=" << expected << "\n";
        throw std::runtime_error("metalDispatch");
    }
}

NS::String* stringArg(const char* text) {
    auto* value = NS::String::string(text, NS::UTF8StringEncoding);
    require(value != nullptr, "NS::String");
    return value;
}

// 対象関数まで実際に取得し、ライブラリ未生成による見かけ上の成功を防ぐ。
unsigned pipelineLimit(MTL::Device* device, const char* path, bool vertex) {
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device->newLibrary(stringArg(path), &error));
    require(library && !error, "newLibrary");
    auto function = NS::TransferPtr(library->newFunction(stringArg(vertex ? "nonComputeShader" : "probe")));
    require(static_cast<bool>(function), "newFunction");
    auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    if (vertex) {
        require(function->functionType() == MTL::FunctionTypeVertex && !pipeline && error,
                "vertex 関数で compute PSO の失敗を再現できません");
        return 0;
    }
    require(pipeline && !error && pipeline->maxTotalThreadsPerThreadgroup() > 0, "probe PSO");
    return static_cast<unsigned>(pipeline->maxTotalThreadsPerThreadgroup());
}

void testBindings(const char* path, bool alias) {
    Buffer input(7), output(-1);
    MetalArgDesc args[] = {
        {MetalArgKind::Buffer, 0, input.ptr, 0},
        {MetalArgKind::Buffer, 1, input.ptr, 0},
        {MetalArgKind::Buffer, 2, output.ptr, 0},
    };
    auto run = [&](cudaError_t expected, int value) {
        expectDispatch(metalDispatch(path, "combine", 1, 1, args, 3), expected);
        output.expect(value);
        input.expect(7);
    };
    if (alias) {
        // FM-037、FM-052。同一ポインタを共有しても slot は一意にする。
        for (int slot : {-1, 0, 3}) {
            args[1].slot = slot;
            run(cudaErrorInvalidValue, -1);
        }
        args[1].slot = 1;
        // FM-035。登録済みポインタでも Buffer の size は必ず 0。
        args[1].size = sizeof(int);
        run(cudaErrorInvalidValue, -1);
        args[1].size = 0;
        run(cudaSuccess, 21);
    } else {
        // FM-036。解放後に新規割り当てを挟まず、アドレス再利用を避ける。
        int host = 2;
        Buffer freed(4);
        const void* invalid[] = {nullptr, &host, freed.ptr};
        freed.release();
        for (auto ptr : invalid) {
            args[1].data = ptr;
            run(cudaErrorInvalidValue, -1);
        }
    }
}

void testMixed(const std::string& id, const char* path) {
    Buffer output(-1);
    int x = -7, y = 3;
    float a = 1.25f, b = -2.5f;
    MetalArgDesc args[] = {
        {MetalArgKind::Scalar, 3, &y, sizeof(y)},
        {MetalArgKind::Scalar, 1, &a, sizeof(a)},
        {MetalArgKind::Buffer, 2, output.ptr, 0},
        {MetalArgKind::Scalar, 0, &x, sizeof(x)},
        {MetalArgKind::Scalar, 4, &b, sizeof(b)},
    };
    auto dispatch = [&](cudaError_t expected, const char* reason = nullptr) {
        if (reason) {
            bool diagnostic;
            {
                cuda2metal::CaptureError capture;
                expectDispatch(metalDispatch(path, "mixedSlots", 1, 1, args, 5), expected);
                diagnostic = capture.matches(reason);
            }
            require(diagnostic, reason);
        } else {
            expectDispatch(metalDispatch(path, "mixedSlots", 1, 1, args, 5), expected);
        }
    };
    if (id == "FM-086") {
        // 登録済み Buffer で構造検査とライブラリ読み込みの境界を確認する。
        unsigned char data[4097] = {};
        for (unsigned size : {1u, 4u, 4096u, 4097u}) {
            args[4] = {MetalArgKind::Scalar, 4, data, size};
            cuda2metal::CaptureError capture;
            expectDispatch(metalDispatch("missing.metallib", "mixedSlots", 1, 1, args, 5),
                           size > 4096 ? cudaErrorInvalidValue : cudaErrorUnknown);
            require(capture.matches(size > 4096 ? "size|サイズ" : "metallib|ライブラリ"), "FM-086");
            output.expect(-1);
        }
        return;
    }
    if (id == "FM-087") {
        for (auto bad : {MetalArgDesc{MetalArgKind::Scalar, 4, nullptr, sizeof(b)},
                         MetalArgDesc{MetalArgKind::Scalar, 4, &b, 0},
                         MetalArgDesc{MetalArgKind::Scalar, 4, &b, 4097},
                         MetalArgDesc{MetalArgKind::Scalar, 0, &b, sizeof(b)},
                         MetalArgDesc{MetalArgKind::Scalar, -1, &b, sizeof(b)},
                         MetalArgDesc{MetalArgKind::Scalar, 5, &b, sizeof(b)},
                         MetalArgDesc{static_cast<MetalArgKind>(7), 4, &b, sizeof(b)},
                         MetalArgDesc{MetalArgKind::Buffer, 4, output.ptr, 4}}) {
            args[4] = bad;
            dispatch(cudaErrorInvalidValue, "引数|slot|size|null|argument");
            output.expect(-1);
        }
        return;
    }
    dispatch(cudaSuccess);
    output.expect(-9477);
    if (id == "FM-088") {
        args[4].data = &a;
        dispatch(cudaSuccess);
        return output.expect(5523);
    }
    // FM-089。引数エラー、各障害点、復旧後の正常系で全 Scalar を更新する。
    int previous = -9477;
    auto advance = [&] {
        ++x;
        y += 2;
        a += 0.25f;
        b -= 0.5f;
    };
    for (auto point : {MetalFaultPoint::None, MetalFaultPoint::DeviceUnavailable,
                       MetalFaultPoint::PsoCreation, MetalFaultPoint::CommandBufferCreation,
                       MetalFaultPoint::EncoderCreation, MetalFaultPoint::CommandBufferExecutionError}) {
        advance();
        if (point == MetalFaultPoint::None) {
            args[4].size = 0;
            dispatch(cudaErrorInvalidValue, "size|サイズ");
            args[4].size = sizeof(b);
        } else {
            Fault scoped(point);
            dispatch(cudaErrorUnknown, "デバイス|Pipeline|Command|GPU|Metal");
        }
        if (point != MetalFaultPoint::CommandBufferExecutionError) output.expect(previous);
        advance();
        dispatch(cudaSuccess);
        previous += 2 * (1 + 20 + 100 - 2000);
        output.expect(previous);
    }
}

void testDispatch(const std::string& id, const char* path, MTL::Device* device) {
    if (id == "FM-086" || id == "FM-087" || id == "FM-088" || id == "FM-089") {
        return testMixed(id, path);
    }
    if (id == "FM-036" || id == "FM-052") return testBindings(path, id == "FM-052");

    Buffer output(10);
    const MetalArgDesc arg{MetalArgKind::Buffer, 0, output.ptr, 0};
    auto run = [&](unsigned grid, unsigned block, cudaError_t expected) {
        expectDispatch(metalDispatch(path, "probe", grid, block, &arg, 1), expected);
    };
    run(1, 1, cudaSuccess);
    output.expect(11);

    if (id == "FM-040") {
        const std::string corrupt = std::string(path) + ".corrupt";
        std::ofstream file(corrupt, std::ios::binary);
        file << "invalid library";
        file.close();
        require(file.good(), "破損ファイル生成失敗");
        for (auto name : {std::string(path) + ".missing", corrupt, std::string(".")}) {
            expectDispatch(metalDispatch(name.c_str(), "probe", 1, 1, &arg, 1), cudaErrorUnknown);
            output.expect(11);
        }
    } else if (id == "FM-041") {
        expectDispatch(metalDispatch(path, "missingKernel", 1, 1, &arg, 1), cudaErrorUnknown);
    } else if (id == "FM-042-vertex") {
        pipelineLimit(device, path, true);
        expectDispatch(metalDispatch(path, "nonComputeShader", 1, 1, &arg, 1), cudaErrorUnknown);
    } else if (id == "FM-043") {
        const auto limit = pipelineLimit(device, path, false);
        run(1, limit + 1, cudaErrorInvalidValue);
        output.expect(11);
        run(1, limit, cudaSuccess);
        return output.expect(12);
    } else if (id == "FM-044") {
        run(0, 1, cudaErrorInvalidValue);
        run(1, 0, cudaErrorInvalidValue);
        output.expect(11);
        run(1, 1, cudaSuccess);
        output.expect(12);
        // エラー取得を挟まない場合にも最新の dispatch が状態を更新する。
        require(metalDispatch(path, "probe", 0, 1, &arg, 1) == cudaErrorInvalidValue, "zero grid");
        expectDispatch(metalDispatch(path, "missingKernel", 1, 1, &arg, 1), cudaErrorUnknown);
        require(metalDispatch(path, "probe", 1, 0, &arg, 1) == cudaErrorInvalidValue, "zero block");
        run(1, 1, cudaSuccess);
        return output.expect(13);
    } else if (id == "FM-050") {
        run(8388608u, 256, cudaErrorInvalidValue);
        output.expect(11);
        run(16777216u, 256, cudaErrorInvalidValue);
    } else {
        const struct { const char* name; MetalFaultPoint point; } faults[] = {
            {"FM-042-device", MetalFaultPoint::DeviceUnavailable},
            {"FM-042-pso", MetalFaultPoint::PsoCreation},
            {"FM-042-command", MetalFaultPoint::CommandBufferCreation},
            {"FM-042-encoder", MetalFaultPoint::EncoderCreation},
            {"FM-042-execution", MetalFaultPoint::CommandBufferExecutionError},
        };
        for (const auto& fault : faults) {
            if (id != fault.name) continue;
            {
                Fault scoped(fault.point);
                run(1, 1, cudaErrorUnknown);
            }
            // GPU 実行後のエラーには書き戻しの原子性を仮定しない。
            if (fault.point != MetalFaultPoint::CommandBufferExecutionError) output.expect(11);
            return;
        }
        throw std::runtime_error("不明なケース");
    }
    output.expect(11);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const char* enabled = std::getenv("CUDA2METAL_RUN_DEVICE_TESTS");
    if (!enabled || std::string(enabled) != "1" || !*argv[2]) {
        std::cout << (!*argv[2] ? "Metal ツールなし\n" : "CUDA2METAL_RUN_DEVICE_TESTS=1 が必要です\n");
        return 77;
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device) {
        std::cout << "Metal デバイスなし\n";
        return 77;
    }
    try {
        testDispatch(argv[1], argv[2], device.get());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << argv[1] << " " << e.what() << "\n";
        return 1;
    }
}
