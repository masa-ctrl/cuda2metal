// =============================================================================
// src/runtime/cuda_runtime.cpp
// CUDA ランタイム互換 API の Metal 実装
//
// このファイルは cuda_runtime.h で宣言された CUDA 互換 API を
// Apple Metal / metal-cpp を使って実装する。
//
// アーキテクチャの核心: void* ↔ MTL::Buffer* のトラッキングマップ
//   CUDA の cudaMalloc は生の void* を返すが、
//   Metal はバッファを MTL::Buffer* オブジェクトで管理する。
//   この乖離を埋めるため、内部に
//     std::unordered_map<void*, MTL::Buffer*> bufferMap
//   を保持し、ユーザーに渡した生ポインタ（contents()）から
//   対応する MTL::Buffer* を逆引きできるようにする。
//
// このファイルは Objective-C++ としてコンパイルする必要がある（CMake で設定済み）。
// metal-cpp が内部で Objective-C ランタイムを使うため。
// =============================================================================

// metal-cpp の実装定義マクロ
// 【重要】これらは1つのコンパイルユニットにのみ定義すること。
//   このプロジェクトで metal-cpp を使うファイルが複数ある場合、
//   実装マクロを定義するのは1ファイルだけにし、他は定義しないこと。
//   （重複定義するとリンク時に多重定義エラーが発生する）
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

// metal-cpp ヘッダー（Objective-C++ Metal API の C++ ラッパー）
#include <Foundation/Foundation.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <Metal/Metal.hpp>

// 自プロジェクトの公開ヘッダー
#include <cuda2metal/cuda_runtime.h>
#include <cuda2metal/metal_bridge.h>

// C++ 標準ライブラリ
#include <array>          // slot 順の引数テーブル
#include <climits>        // INT_MAX
#include <cstdint>        // std::uint64_t
#include <cstdio>         // std::fprintf
#include <cstring>        // std::memcpy
#include <filesystem>     // .metallib の存在確認
#include <system_error>   // std::error_code
#include <unordered_map>  // バッファトラッキングマップ

// =============================================================================
// 無名名前空間: このファイル内部にのみ見えるシンボルを定義する
// static よりも無名名前空間の方が C++17 のベストプラクティス
// =============================================================================
namespace {

// =============================================================================
// RuntimeContext - ランタイム全体の内部状態を保持するシングルトン構造体
//
// Metal デバイスとバッファトラッキングマップをまとめて管理する。
// getContext() 関数経由で唯一のインスタンスにアクセスする（遅延初期化）。
// =============================================================================
struct RuntimeContext {
    // Metal デバイス（GPU）: アプリ起動から終了まで保持し続ける
    NS::SharedPtr<MTL::Device> device;

    // コマンドキュー: GPU へのコマンドを投入するための通信路
    // デバイスと同じライフタイムで保持し、metalDispatch() で再利用する。
    // 毎回 newCommandQueue() するのはコスト高なため、ここで一度だけ生成する。
    NS::SharedPtr<MTL::CommandQueue> commandQueue;

    // バッファトラッキングマップ
    //   キー  : cudaMalloc がユーザーに返した生ポインタ（MTL::Buffer::contents()）
    //   値    : 対応する MTL::Buffer*（cudaFree 時に release() するために保持）
    //
    // TODO: thread-safety
    //   このマップは現在スレッドアンセーフである。
    //   Phase 3 以降でマルチスレッド対応が必要になった場合は、
    //   以下のように std::mutex + std::lock_guard で全アクセスを保護すること:
    //     std::mutex mapMutex_;
    //     std::lock_guard<std::mutex> lock(mapMutex_);
    //   Phase 2 のスコープはシングルスレッドのみを想定しているため、現時点では省略。
    std::unordered_map<void*, MTL::Buffer*> bufferMap;

    // 最後に発生したエラーコード（cudaGetLastError() で返す）
    cudaError_t lastError = cudaSuccess;

    // コンストラクタ: Metal デバイスとコマンドキューを取得する（遅延初期化の実体）
    RuntimeContext() {
        // CreateSystemDefaultDevice: システムのデフォルト GPU を取得する。
        // Apple Silicon では CPU と GPU が同一チップ内にあり、
        // UMA（Unified Memory Architecture）でメモリを共有する。
        device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        // デバイス取得失敗は isValid() で検出する（例外は投げない）

        // コマンドキューの生成: デバイスが有効な場合のみ実行する。
        // newCommandQueue() は内部でスレッドを生成するためコストが高く、
        // 一度生成して RuntimeContext が生きている間は保持し続ける。
        if (static_cast<bool>(device)) {
            commandQueue = NS::TransferPtr(device->newCommandQueue());
        }
    }

    // デストラクタ: bufferMap に残っているバッファをリーク検出のため警告する
    // （正常系では cudaFree が呼ばれて空になっているはず）
    ~RuntimeContext() {
        // TODO: リーク検出ログを将来追加する
        // 現時点では bufferMap に残ったエントリは NS::SharedPtr のデストラクタで
        // device が解放される前に手動 release が必要だが、
        // プロセス終了時は OS がメモリを回収するため実害はない
        for (auto& [ptr, buf] : bufferMap) {
            buf->release();
        }
    }

    // NS::SharedPtr は explicit operator bool() をサポートしているので
    // static_cast<bool> でヌルチェックを行う（nullptr との == 比較は未サポート）
    // device と commandQueue の両方が有効な場合のみ true を返す
    bool isValid() const {
        return static_cast<bool>(device) && static_cast<bool>(commandQueue);
    }
};

// =============================================================================
// getContext() - RuntimeContext のシングルトンアクセサ（遅延初期化）
//
// 関数ローカルの static 変数は C++11 以降「magic static」と呼ばれ、
// 初回呼び出し時に一度だけスレッドセーフに初期化される。
// これにより「Static Initialization Order Fiasco」を回避できる。
//
// なぜグローバル変数にしないか:
//   グローバル変数は main() より前に初期化されるが、その順序はコンパイラ依存。
//   metal-cpp の内部状態が準備できる前に初期化が走るリスクがある。
//   関数ローカル static にすることで、最初の CUDA API 呼び出し時に初期化される。
// =============================================================================
RuntimeContext& getContext() {
    static RuntimeContext ctx;
    return ctx;
}

// =============================================================================
// setError() - エラーコードを内部状態に記録して返す内部ヘルパー
//
// CUDA 仕様では「最後に発生したエラー」を cudaGetLastError() で取得できる。
// このヘルパーを全 API 関数のリターンパスで使うことで、
// エラー記録の漏れを防ぐ。
// =============================================================================
cudaError_t setError(cudaError_t err) {
    getContext().lastError = err;
    return err;
}

// テスト用の障害注入点。metalDispatch() だけが参照する。
MetalFaultPoint faultPoint = MetalFaultPoint::None;

bool faultAt(MetalFaultPoint point) {
    return faultPoint == point;
}

// =============================================================================
// failDispatch() - metalDispatch() の失敗を記録して返す
//
// CUDA の launch 構文は値を返さないため、利用者が cudaGetLastError() を呼ばないと
// 失敗に気づけない。原因を stderr にも出力し、失敗が無言で見過ごされるのを防ぐ。
// =============================================================================
cudaError_t failDispatch(cudaError_t err, const char* reason, const NS::Error* detail = nullptr) {
    const NS::String* description = detail ? detail->localizedDescription() : nullptr;
    const char* text = description ? description->utf8String() : nullptr;
    std::fprintf(stderr, "[cuda2metal] metalDispatch: %s%s%s\n",
                 reason, text ? ": " : "", text ? text : "");
    return setError(err);
}

}  // namespace

// =============================================================================
// 公開 API 実装
// ヘッダーで extern "C" 宣言済みのため、ここでは繰り返さない
// =============================================================================

// ---------------------------------------------------------------------------
// cudaMalloc - GPU バッファの確保
// ---------------------------------------------------------------------------
cudaError_t cudaMalloc(void** devPtr, size_t size) {
    // 引数の事前条件チェック
    if (devPtr == nullptr || size == 0) {
        return setError(cudaErrorInvalidValue);
    }

    RuntimeContext& ctx = getContext();
    if (!ctx.isValid()) {
        return setError(cudaErrorUnknown);
    }

    // MTL::Buffer を確保する
    // ResourceStorageModeShared: CPU/GPU が同じ物理メモリを共有するモード。
    //   Apple Silicon の UMA で最も効率的。
    //   CUDA の cudaMalloc に相当するが、離散 GPU と異なりゼロコストのコピー。
    MTL::Buffer* buffer = ctx.device->newBuffer(size, MTL::ResourceStorageModeShared);
    if (buffer == nullptr) {
        *devPtr = nullptr;
        return setError(cudaErrorMemoryAllocation);
    }

    // contents(): バッファが確保した共有メモリへの CPU 側ポインタを返す。
    // このアドレスは GPU カーネルからも直接アクセスできる（UMA のため）。
    // ユーザーには「GPU メモリへのポインタ」として渡す。
    void* ptr = buffer->contents();

    // トラッキングマップに登録する
    // 後の cudaFree(ptr) で「ptr に対応する MTL::Buffer*」を逆引きするために必要
    ctx.bufferMap[ptr] = buffer;

    *devPtr = ptr;
    return setError(cudaSuccess);
}

// ---------------------------------------------------------------------------
// cudaFree - GPU バッファの解放
// ---------------------------------------------------------------------------
cudaError_t cudaFree(void* devPtr) {
    // CUDA 仕様: nullptr を渡した場合は何もせず成功を返す
    if (devPtr == nullptr) {
        return setError(cudaSuccess);
    }

    RuntimeContext& ctx = getContext();

    // トラッキングマップで対応する MTL::Buffer* を検索する
    auto it = ctx.bufferMap.find(devPtr);
    if (it == ctx.bufferMap.end()) {
        // マップに存在しないポインタ = cudaMalloc で確保していないアドレス
        // 不正ポインタおよび解放済みポインタの二重解放もここで検出される
        return setError(cudaErrorInvalidValue);
    }

    // MTL::Buffer を解放する（参照カウントをデクリメント）
    // newBuffer() で取得したバッファは retain count = 1 なので、
    // release() で即座に解放される
    it->second->release();

    // マップから削除して、ダングリングエントリを残さない
    ctx.bufferMap.erase(it);

    return setError(cudaSuccess);
}

// ---------------------------------------------------------------------------
// cudaMemcpy - メモリコピー（Apple Silicon UMA 特化実装）
// ---------------------------------------------------------------------------
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    // 引数の事前条件チェック
    if (dst == nullptr || src == nullptr) {
        return setError(cudaErrorInvalidValue);
    }
    // count == 0 は仕様上成功（何もしない）
    if (count == 0) {
        return setError(cudaSuccess);
    }

    switch (kind) {
        case cudaMemcpyHostToHost:
        case cudaMemcpyHostToDevice:
        case cudaMemcpyDeviceToHost:
        case cudaMemcpyDeviceToDevice:
            // Apple Silicon UMA の恩恵:
            //   StorageModeShared バッファは CPU と GPU が同じ物理アドレスを参照する。
            //   そのため転送方向にかかわらず std::memcpy による単純なコピーで実現できる。
            //
            //   離散 GPU（NVIDIA 等）との比較:
            //     cudaMemcpyHostToDevice → PCIe バス経由の転送（数 GB/s）
            //     cudaMemcpyDeviceToHost → PCIe バス経由の転送（数 GB/s）
            //     Metal + UMA           → 同一物理メモリ内コピー（DRAM 帯域そのまま）
            //
            // TODO: GPU カーネルの実行中に非同期でコピーが走ると競合する。
            //   将来的には MTLBlitCommandEncoder + 同期フェンスによる
            //   proper な GPU コピーコマンドへの移行を検討する。
            std::memcpy(dst, src, count);
            return setError(cudaSuccess);

        default:
            // 不正な転送方向（仕様外の enum 値）
            return setError(cudaErrorInvalidMemcpyDirection);
    }
}

// ---------------------------------------------------------------------------
// cudaGetLastError - 最後のエラーコードを取得してリセット
// ---------------------------------------------------------------------------
cudaError_t cudaGetLastError() {
    RuntimeContext& ctx = getContext();
    const cudaError_t err = ctx.lastError;
    ctx.lastError = cudaSuccess;  // CUDA 仕様: 取得後はリセットする
    return err;
}

// ---------------------------------------------------------------------------
// cudaGetErrorString - エラーコードを文字列に変換
// ---------------------------------------------------------------------------
const char* cudaGetErrorString(cudaError_t error) {
    switch (error) {
        case cudaSuccess:                     return "cudaSuccess";
        case cudaErrorMemoryAllocation:       return "cudaErrorMemoryAllocation";
        case cudaErrorInvalidValue:           return "cudaErrorInvalidValue";
        case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
        case cudaErrorUnknown:                return "cudaErrorUnknown";
        default:                              return "cudaErrorUnknown";
    }
}

// =============================================================================
// metalSetFaultInjectionForTesting - テスト用の障害注入点を設定する
// =============================================================================
void metalSetFaultInjectionForTesting(MetalFaultPoint point) {
    faultPoint = point;
}

// =============================================================================
// metalDispatch - Metal カーネルの同期ディスパッチ（内部 API）
//
// CUDA の `funcName<<<grid, block>>>(args...)` に相当する Metal 実行を行う。
// metal_bridge.h で宣言され、このファイルで実装する。
// _PRIVATE_IMPLEMENTATION マクロの重複定義を防ぐため、実装をここに集約する。
//
// 検証はすべて encoder の生成前に終える。encoder は破棄前に必ず endEncoding() が
// 必要なので、生成後に早期リターンの経路を作らないことで後始末の漏れを防ぐ。
// =============================================================================
cudaError_t metalDispatch(
    const char*         metallibPath,
    const char*         kernelName,
    unsigned int        gridX,
    unsigned int        blockX,
    const MetalArgDesc* args,
    std::size_t         numArgs
) {
    // --- 1. 呼び出し側の引数を検査する（Metal のリソースには触れない） ---
    if (metallibPath == nullptr || *metallibPath == '\0' ||
        kernelName == nullptr || *kernelName == '\0') {
        return failDispatch(cudaErrorInvalidValue, "metallib のパスまたはカーネル名が空です");
    }
    if (gridX == 0 || blockX == 0) {
        return failDispatch(cudaErrorInvalidValue, "grid と block には 1 以上が必要です");
    }
    // CUDA カーネルのスレッド番号は int なので、総スレッド数を INT_MAX 以下に制限する。
    // 32-bit のまま掛けると 16777216 * 256 が 0 に折り返すため、64-bit に広げてから掛ける。
    if (static_cast<std::uint64_t>(gridX) * static_cast<std::uint64_t>(blockX) > INT_MAX) {
        return failDispatch(cudaErrorInvalidValue, "総スレッド数 (grid * block) が INT_MAX を超えています");
    }
    if (args == nullptr || numArgs == 0 || numArgs > kMetalMaxBufferSlots) {
        return failDispatch(cudaErrorInvalidValue, "カーネル引数の配列または個数が不正です");
    }

    // slot が範囲内で重複もなければ、numArgs 個の引数が全 slot を過不足なく埋める（欠番なし）。
    std::array<const MetalArgDesc*, kMetalMaxBufferSlots> argBySlot{};
    for (std::size_t i = 0; i < numArgs; ++i) {
        const MetalArgDesc& arg = args[i];
        if (arg.slot < 0 || static_cast<std::size_t>(arg.slot) >= numArgs) {
            return failDispatch(cudaErrorInvalidValue, "引数の slot が範囲外です");
        }
        if (argBySlot[arg.slot] != nullptr) {
            return failDispatch(cudaErrorInvalidValue, "引数の slot が重複しています");
        }
        if (arg.data == nullptr) {
            return failDispatch(cudaErrorInvalidValue, "引数のデータが nullptr です");
        }
        switch (arg.kind) {
            case MetalArgKind::Buffer:
                if (arg.size != 0) {
                    return failDispatch(cudaErrorInvalidValue, "Buffer 引数の size は 0 が必要です");
                }
                break;
            case MetalArgKind::Scalar:
                if (arg.size == 0 || arg.size > kMetalMaxScalarBytes) {
                    return failDispatch(cudaErrorInvalidValue, "Scalar 引数の size が範囲外です");
                }
                break;
            default:
                return failDispatch(cudaErrorInvalidValue, "引数の種別が不正です");
        }
        argBySlot[arg.slot] = &arg;
    }

    // --- 2. デバイスとデバイスポインタを確認する ---
    RuntimeContext& ctx = getContext();
    if (!ctx.isValid() || faultAt(MetalFaultPoint::DeviceUnavailable)) {
        return failDispatch(cudaErrorUnknown, "Metal デバイスまたはコマンドキューを利用できません");
    }

    // cudaMalloc が返したポインタ（contents() の値）から MTL::Buffer* を逆引きする。
    std::array<MTL::Buffer*, kMetalMaxBufferSlots> buffers{};
    for (std::size_t slot = 0; slot < numArgs; ++slot) {
        const MetalArgDesc& arg = *argBySlot[slot];
        if (arg.kind != MetalArgKind::Buffer) continue;
        // bufferMap のキーが void* なので const を外す。参照先は変更しない。
        const auto it = ctx.bufferMap.find(const_cast<void*>(arg.data));
        if (it == ctx.bufferMap.end()) {
            return failDispatch(cudaErrorInvalidValue,
                                "cudaMalloc で確保されていない、または解放済みのポインタです");
        }
        buffers[slot] = it->second;
    }

    // --- 3. .metallib とカーネル関数を読み込む ---
    // NS::String::string() や commandBuffer() の戻り値は autorelease 済みで、pool が
    // なければリークする。最初に宣言し、他のリソースより後に破棄されるようにする。
    const auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    std::error_code fileError;
    if (!std::filesystem::is_regular_file(metallibPath, fileError)) {
        return failDispatch(cudaErrorUnknown, "metallib ファイルが見つかりません");
    }
    // UTF-8 として不正な文字列では nullptr が返る。Metal に渡す前に検出する。
    const NS::String* libraryPath = NS::String::string(metallibPath, NS::UTF8StringEncoding);
    const NS::String* functionName = NS::String::string(kernelName, NS::UTF8StringEncoding);
    if (libraryPath == nullptr || functionName == nullptr) {
        return failDispatch(cudaErrorUnknown, "metallib のパスまたはカーネル名を UTF-8 として解釈できません");
    }

    // 所有権の規則: 名前が new で始まるメソッドの戻り値は呼び出し側が所有する → TransferPtr
    // https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/MemoryMgmt/Articles/mmRules.html
    NS::Error* error = nullptr;
    const auto library = NS::TransferPtr(ctx.device->newLibrary(libraryPath, &error));
    if (!library) {
        return failDispatch(cudaErrorUnknown, "metallib の読み込みに失敗しました", error);
    }
    const auto function = NS::TransferPtr(library->newFunction(functionName));
    if (!function) {
        return failDispatch(cudaErrorUnknown, "metallib に指定のカーネル関数がありません");
    }

    // --- 4. ComputePipelineState (PSO) を生成する ---
    // PSO は GPU が実行できる形にコンパイル済みのカーネル。毎回生成する（キャッシュは未対応）。
    error = nullptr;
    const auto pso = NS::TransferPtr(
        faultAt(MetalFaultPoint::PsoCreation)
            ? nullptr
            : ctx.device->newComputePipelineState(function.get(), &error));
    if (!pso) {
        return failDispatch(cudaErrorUnknown, "ComputePipelineState の生成に失敗しました", error);
    }
    // 上限はカーネルのレジスタ使用量などで変わるため、PSO の生成後でないと分からない。
    if (blockX > pso->maxTotalThreadsPerThreadgroup()) {
        return failDispatch(cudaErrorInvalidValue, "block がこのカーネルのスレッドグループ上限を超えています");
    }

    // --- 5. コマンドバッファとエンコーダーを生成する ---
    // この2つは new で始まらず、所有権は渡されない。TransferPtr で受けると過剰に解放される
    // ため、RetainPtr で参照カウントを増やして保持する。
    MTL::CommandBuffer* rawCommandBuffer =
        faultAt(MetalFaultPoint::CommandBufferCreation) ? nullptr : ctx.commandQueue->commandBuffer();
    if (rawCommandBuffer == nullptr) {
        return failDispatch(cudaErrorUnknown, "CommandBuffer の生成に失敗しました");
    }
    const auto commandBuffer = NS::RetainPtr(rawCommandBuffer);

    MTL::ComputeCommandEncoder* rawEncoder =
        faultAt(MetalFaultPoint::EncoderCreation) ? nullptr : commandBuffer->computeCommandEncoder();
    if (rawEncoder == nullptr) {
        // commit していない CommandBuffer は解放するだけでよく、GPU では何も実行されない。
        return failDispatch(cudaErrorUnknown, "ComputeCommandEncoder の生成に失敗しました");
    }
    const auto encoder = NS::RetainPtr(rawEncoder);

    // --- 6. エンコードする（ここから endEncoding() まで早期リターン禁止） ---
    encoder->setComputePipelineState(pso.get());
    for (std::size_t slot = 0; slot < numArgs; ++slot) {
        const MetalArgDesc& arg = *argBySlot[slot];
        if (arg.kind == MetalArgKind::Buffer) {
            encoder->setBuffer(buffers[slot], /*offset=*/0, slot);
        } else {
            // setBytes は値をコマンドに複製する。MSL 側は constant T& で受け取る。
            encoder->setBytes(arg.data, arg.size, slot);
        }
    }
    // dispatchThreadgroups は CUDA の <<<grid, block>>> と同じく「グループ数」と
    // 「1グループのスレッド数」を受け取る。総スレッド数を渡す dispatchThreads とは異なる。
    encoder->dispatchThreadgroups(MTL::Size::Make(gridX, 1, 1), MTL::Size::Make(blockX, 1, 1));
    encoder->endEncoding();

    // --- 7. GPU で実行し、完了を待って結果を確認する ---
    // waitUntilCompleted() は実行エラーでも戻るため、status の確認が必須になる。
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted();
    if (commandBuffer->status() != MTL::CommandBufferStatusCompleted ||
        faultAt(MetalFaultPoint::CommandBufferExecutionError)) {
        return failDispatch(cudaErrorUnknown, "GPU の実行に失敗しました", commandBuffer->error());
    }
    return setError(cudaSuccess);
}
