// =============================================================================
// vector_add.cpp - Metal ベクター加算サンプル（ホスト側 C++ コード）
//
// metal-cpp を使って GPU 上でベクター加算を実行する。
//
// 実行フロー:
//   1. Metal デバイス（GPU）の取得
//   2. コマンドキューの作成
//   3. .metallib からシェーダーライブラリを読み込み
//   4. コンピュートパイプライン状態の作成
//   5. GPU バッファへのデータ転送
//   6. コマンドのエンコードと GPU 実行
//   7. 結果の検証
//
// metal-cpp はヘッダーオンリーの C++ ラッパーライブラリ。
// 内部では Objective-C の Metal API を呼び出している。
// そのため、このファイルは Objective-C++ としてコンパイルする必要がある。
// =============================================================================

// metal-cpp の実装定義マクロ（1つのコンパイルユニットにのみ記述すること）
// これがないと「未定義シンボル」リンクエラーになる。
// 複数ファイルで定義すると「多重定義」リンクエラーになる。
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

// metal-cpp ヘッダー
// Foundation : NS::String, NS::Error, NS::SharedPtr など基本型
// QuartzCore : metal-cpp の内部で必要（直接使わなくてもインクルードが必要）
// Metal      : MTL::Device, MTL::Buffer, MTL::CommandQueue など GPU API
#include <Foundation/Foundation.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <Metal/Metal.hpp>

// macOS 固有: 実行ファイルのパスを取得する API
#include <mach-o/dyld.h>

// C++ 標準ライブラリ
#include <cassert>     // assert() - プログラミングエラーの早期検出
#include <filesystem>  // std::filesystem::path (C++17)
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// =============================================================================
// 定数
// =============================================================================

// ベクターの要素数
// この数のスレッドが GPU 上に並列起動し、各スレッドが 1 要素を担当する
static constexpr std::size_t VECTOR_SIZE = 1024 * 1024;  // 1M 要素

// =============================================================================
// RAII ラッパー: NS::AutoreleasePool
//
// metal-cpp 内部の Objective-C オブジェクトは AutoreleasePool によって
// 遅延解放される。プール破棄時にまとめて解放されるため、
// RAII で管理することでリソースリークを防ぐ。
// =============================================================================
class AutoreleasePoolGuard {
public:
    AutoreleasePoolGuard()
        : pool_(NS::AutoreleasePool::alloc()->init()) {}

    // コピー・ムーブ禁止（所有権の曖昧化を防ぐ）
    AutoreleasePoolGuard(const AutoreleasePoolGuard&) = delete;
    AutoreleasePoolGuard& operator=(const AutoreleasePoolGuard&) = delete;

    ~AutoreleasePoolGuard() { pool_->release(); }

private:
    NS::AutoreleasePool* pool_;
};

// =============================================================================
// 実行ファイルのディレクトリパスを取得する
//
// .metallib ファイルを実行ファイルと同じディレクトリから探すために使う。
// macOS 固有の _NSGetExecutablePath() API を使う（Linux の /proc/self/exe 相当）。
//
// @return 実行ファイルが置かれているディレクトリの絶対パス
// @throws std::runtime_error パス取得に失敗した場合
// =============================================================================
static std::string getExecutableDir() {
    char rawPath[2048];
    uint32_t pathSize = sizeof(rawPath);

    if (_NSGetExecutablePath(rawPath, &pathSize) != 0) {
        throw std::runtime_error("実行ファイルのパス取得に失敗しました");
    }

    // std::filesystem::canonical でシンボリックリンクを解決して絶対パスに変換し、
    // parent_path() でディレクトリ部分だけを取り出す
    return std::filesystem::canonical(rawPath).parent_path().string();
}

// =============================================================================
// Metal ベクター加算のメイン処理
//
// @param metallibPath .metallib ファイルへの絶対パス文字列
// @throws std::runtime_error Metal API の呼び出しに失敗した場合
// =============================================================================
static void runVectorAdd(const std::string& metallibPath) {

    // -------------------------------------------------------------------------
    // Step 1: Metal デバイス（GPU）の取得
    //
    // CreateSystemDefaultDevice() はシステムのデフォルト GPU を返す。
    // Apple Silicon では CPU と GPU が同一チップ内にあり（UMA: Unified Memory
    // Architecture）、CPU/GPU が物理メモリを共有するため、
    // データコピーのオーバーヘッドがほぼゼロ。
    //
    // CUDA での対応: cudaSetDevice(0) + cudaGetDeviceProperties()
    // -------------------------------------------------------------------------
    NS::SharedPtr<MTL::Device> device =
        NS::TransferPtr(MTL::CreateSystemDefaultDevice());

    if (!device) {
        throw std::runtime_error(
            "Metal デバイスの取得に失敗しました。Apple Silicon Mac が必要です。");
    }
    std::cout << "[デバイス] " << device->name()->utf8String() << "\n";

    // -------------------------------------------------------------------------
    // Step 2: コマンドキュー（CommandQueue）の作成
    //
    // コマンドキューは GPU への命令送信口。
    // CommandBuffer（命令のまとまり）をキューに積み、GPU が順次実行する。
    // 一度作成したらアプリ終了まで保持するのが一般的な使い方。
    //
    // CUDA での対応: cudaStream_t（ストリーム）に近いが、
    //               Metal では明示的に作成・管理する。
    // -------------------------------------------------------------------------
    NS::SharedPtr<MTL::CommandQueue> cmdQueue =
        NS::TransferPtr(device->newCommandQueue());

    if (!cmdQueue) {
        throw std::runtime_error("コマンドキューの作成に失敗しました");
    }

    // -------------------------------------------------------------------------
    // Step 3 & 4: シェーダーライブラリ読み込み + コンピュートパイプライン作成
    //
    // .metallib: ビルド時に xcrun metal でコンパイルした GPU バイナリ。
    //            CUDA の .cubin / .ptx に相当。
    //
    // ComputePipelineState: 使用するシェーダー関数と GPU 設定をまとめたオブジェクト。
    //   CUDA の cuModuleLoad + cuModuleGetFunction に相当。
    //   作成コストが高いため、起動時に一度だけ作成してキャッシュするのが定石。
    //
    // ネストスコープ {}:
    //   library と function は pipeline 作成後に不要になる。
    //   スコープを抜けると SharedPtr のデストラクタが release() を呼ぶ。
    //   pipeline は外側スコープで生存し続ける。
    // -------------------------------------------------------------------------
    NS::SharedPtr<MTL::ComputePipelineState> pipeline;
    {
        // .metallib ファイルパスを NS::String に変換（metal-cpp の文字列型）
        NS::String* libPathStr = NS::String::string(
            metallibPath.c_str(), NS::StringEncoding::UTF8StringEncoding);

        NS::Error* loadError = nullptr;
        NS::SharedPtr<MTL::Library> library =
            NS::TransferPtr(device->newLibrary(libPathStr, &loadError));

        if (!library) {
            std::string msg = "シェーダーライブラリの読み込み失敗: " + metallibPath;
            if (loadError) {
                msg += "\n詳細: ";
                msg += loadError->localizedDescription()->utf8String();
            }
            throw std::runtime_error(msg);
        }
        std::cout << "[シェーダー] ライブラリ読み込み完了\n";

        // ライブラリから "vectorAdd" 関数を取得する
        NS::String* funcName = NS::String::string(
            "vectorAdd", NS::StringEncoding::UTF8StringEncoding);
        NS::SharedPtr<MTL::Function> function =
            NS::TransferPtr(library->newFunction(funcName));

        if (!function) {
            throw std::runtime_error(
                "'vectorAdd' 関数がシェーダーライブラリに見つかりません");
        }

        // パイプライン状態を作成する（シェーダーのコンパイル・最適化を含む重い処理）
        NS::Error* pipelineError = nullptr;
        pipeline = NS::TransferPtr(
            device->newComputePipelineState(function.get(), &pipelineError));

        if (!pipeline) {
            std::string msg = "コンピュートパイプライン作成失敗";
            if (pipelineError) {
                msg += ": ";
                msg += pipelineError->localizedDescription()->utf8String();
            }
            throw std::runtime_error(msg);
        }
        std::cout << "[パイプライン] 作成完了 (最大スレッド数/グループ: "
                  << pipeline->maxTotalThreadsPerThreadgroup() << ")\n";
    }  // library, function がここで解放される（pipeline は内部で参照を保持）

    // -------------------------------------------------------------------------
    // Step 5: GPU バッファの確保とデータ転送
    //
    // MTL::Buffer は CPU/GPU 両方からアクセスできるメモリ領域。
    // ResourceStorageModeShared: Apple Silicon UMA で最適化されたモード。
    //   CPU と GPU が同じ物理メモリを参照するため、
    //   CUDA の cudaMemcpy のような明示的なコピーが不要。
    //
    // CUDA との比較:
    //   CUDA: cudaMalloc(&d_a, size); cudaMemcpy(d_a, h_a, size, HostToDevice);
    //   Metal: device->newBuffer(h_a, size, StorageModeShared); // コピー込み
    // -------------------------------------------------------------------------
    const std::size_t bufferSize = VECTOR_SIZE * sizeof(float);
    const MTL::ResourceOptions bufferOpts = MTL::ResourceStorageModeShared;

    // テストデータの生成: a[i] = (float)i, b[i] = (float)i * 2.0f
    // 期待する結果: result[i] = a[i] + b[i] = i * 3.0f
    std::vector<float> hostA(VECTOR_SIZE);
    std::vector<float> hostB(VECTOR_SIZE);
    for (std::size_t i = 0; i < VECTOR_SIZE; ++i) {
        hostA[i] = static_cast<float>(i);
        hostB[i] = static_cast<float>(i) * 2.0f;
    }

    // GPU バッファの確保（CPU データをコピーして初期化）
    NS::SharedPtr<MTL::Buffer> bufA =
        NS::TransferPtr(device->newBuffer(hostA.data(), bufferSize, bufferOpts));
    NS::SharedPtr<MTL::Buffer> bufB =
        NS::TransferPtr(device->newBuffer(hostB.data(), bufferSize, bufferOpts));
    // 結果バッファは初期値不要なので空で確保（後で GPU が書き込む）
    NS::SharedPtr<MTL::Buffer> bufResult =
        NS::TransferPtr(device->newBuffer(bufferSize, bufferOpts));

    if (!bufA || !bufB || !bufResult) {
        throw std::runtime_error("GPU バッファの確保に失敗しました");
    }
    std::cout << "[バッファ] 確保完了 (各 "
              << bufferSize / 1024 / 1024 << " MB × 3)\n";

    // -------------------------------------------------------------------------
    // Step 6: コマンドのエンコードと GPU 実行
    //
    // Metal の実行フロー（CUDA との対比）:
    //   Metal                        CUDA
    //   CommandBuffer              ストリーム上の非同期操作
    //   ComputeCommandEncoder      カーネル呼び出しの設定
    //   setComputePipelineState()  カーネル関数の指定
    //   setBuffer()                cudaMemcpy / ポインタ引数の設定
    //   dispatchThreadgroups()     <<<grid, block>>> カーネル起動
    //   endEncoding()              （エンコード終了の宣言）
    //   commit()                   cudaStreamSynchronize の前段（GPU へ送信）
    //   waitUntilCompleted()       cudaDeviceSynchronize()
    // -------------------------------------------------------------------------

    // CommandBuffer: GPU に送るコマンド列のコンテナ
    // commandBuffer() は autorelease オブジェクトを返す（SharedPtr 不要）
    MTL::CommandBuffer* cmdBuf = cmdQueue->commandBuffer();
    if (!cmdBuf) {
        throw std::runtime_error("コマンドバッファの作成に失敗しました");
    }

    // ComputeCommandEncoder: コンピュート命令を記録するオブジェクト
    MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
    if (!encoder) {
        throw std::runtime_error("コンピュートエンコーダーの作成に失敗しました");
    }

    // 使用するコンピュートパイプラインを設定
    encoder->setComputePipelineState(pipeline.get());

    // シェーダーの引数にバッファをバインドする
    // 第2引数 0 はバッファ内のオフセット（バイト単位）
    // 第3引数は [[buffer(N)]] アトリビュートの N と一致させる
    encoder->setBuffer(bufA.get(),      0, 0);  // [[buffer(0)]] → 入力 A
    encoder->setBuffer(bufB.get(),      0, 1);  // [[buffer(1)]] → 入力 B
    encoder->setBuffer(bufResult.get(), 0, 2);  // [[buffer(2)]] → 出力

    // 要素数 n を定数として渡す（CUDA の int n 引数に相当）
    const uint32_t nElement = static_cast<uint32_t>(VECTOR_SIZE);
    encoder->setBytes(&nElement, sizeof(nElement), 3); // [[buffer(3)]]

    // スレッドグループサイズの決定（CUDA の blockDim に相当）
    // CUDA で一般的な 256 スレッド/ブロックを手動指定して模倣する
    const NS::UInteger blockSize = 256;
    const MTL::Size threadGroupSize = MTL::Size(blockSize, 1, 1);

    // グリッドサイズ（スレッドグループの数）の計算
    // CUDA の gridDim = ceil(N / blockDim) に相当
    const NS::UInteger numBlocks = (VECTOR_SIZE + blockSize - 1) / blockSize;
    const MTL::Size gridSize = MTL::Size(numBlocks, 1, 1);

    // CUDA の <<<grid, block>>> カーネル起動セマンティクスに完全対応させるため、
    // dispatchThreadgroups() を使用し、端数処理はシェーダー側の if (i < n) に任せる
    encoder->dispatchThreadgroups(gridSize, threadGroupSize);

    // エンコード完了を宣言（以降は encoder への命令は無効）
    encoder->endEncoding();

    // GPU へのコマンド送信
    cmdBuf->commit();

    // GPU 処理の完了待ち（同期）
    // 本番アプリでは addCompletedHandler() で非同期コールバックを使うことが多い
    cmdBuf->waitUntilCompleted();

    // GPU 実行中のエラー確認
    if (cmdBuf->status() == MTL::CommandBufferStatusError) {
        std::string msg = "GPU コマンド実行エラー";
        if (cmdBuf->error()) {
            msg += ": ";
            msg += cmdBuf->error()->localizedDescription()->utf8String();
        }
        throw std::runtime_error(msg);
    }
    std::cout << "[実行] GPU カーネル完了\n";

    // -------------------------------------------------------------------------
    // Step 7: 結果の検証
    //
    // Apple Silicon UMA のおかげで、GPU が書き込んだ結果を
    // buffer->contents() で CPU から直接読み取れる。
    // CUDA では cudaMemcpy(host, device, size, DeviceToHost) が必要だった。
    // -------------------------------------------------------------------------
    const float* resultData = static_cast<const float*>(bufResult->contents());
    std::size_t errorCount = 0;

    for (std::size_t i = 0; i < VECTOR_SIZE; ++i) {
        const float expected = static_cast<float>(i) * 3.0f;  // a[i]+b[i] = i+2i = 3i
        if (std::abs(resultData[i] - expected) > 1e-4f) {
            if (errorCount < 5) {  // 最初の 5 件だけ表示（大量出力を防ぐ）
                std::cerr << "  [不一致] index=" << i
                          << " expected=" << expected
                          << " actual=" << resultData[i] << "\n";
            }
            ++errorCount;
        }
    }

    if (errorCount == 0) {
        std::cout << "[検証] 全 " << VECTOR_SIZE << " 要素が正しい\n";
        std::cout << "  result[0]=" << resultData[0]
                  << ", result[1]=" << resultData[1]
                  << ", result[999999]=" << resultData[999999] << "\n";
    } else {
        throw std::runtime_error(
            std::to_string(errorCount) + " 要素の結果が不正です");
    }
}

// =============================================================================
// エントリーポイント
// =============================================================================
int main() {
    // AutoreleasePool を RAII で管理する
    // metal-cpp 内部の Objective-C オブジェクトの安全な解放に必要
    AutoreleasePoolGuard poolGuard;

    try {
        // 実行ファイルと同じディレクトリにある .metallib を使う
        const std::string execDir      = getExecutableDir();
        const std::string metallibPath = execDir + "/vector_add.metallib";

        std::cout << "=== Metal ベクター加算サンプル ===\n";
        std::cout << "[metallib] " << metallibPath << "\n";

        runVectorAdd(metallibPath);

        std::cout << "\n=== 正常完了 ===\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[エラー] " << e.what() << "\n";
        return 1;
    }
}
