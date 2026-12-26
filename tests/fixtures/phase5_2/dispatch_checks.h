#pragma once

#include <cuda2metal/metal_bridge.h>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <regex>
#include <stdexcept>
#include <unistd.h>

namespace cuda2metal {

// FM-086～FM-089。失敗を返しても診断が消えていないか、呼び出しごとに確認する。
// stderr はプロセス共通なので、同期 dispatch 1回分だけを隔離する。
class CaptureError {
public:
    CaptureError() {
        std::fflush(stderr);
        int ends[2];
        if (pipe(ends) < 0) throw std::runtime_error("pipe");
        reader = ends[0];
        // 無言の失敗でも read が停止しないようにする。
        saved = dup(STDERR_FILENO);
        if (saved < 0 || fcntl(reader, F_SETFL, O_NONBLOCK) < 0 || dup2(ends[1], STDERR_FILENO) < 0) {
            if (saved >= 0) close(saved);
            close(reader);
            close(ends[1]);
            throw std::runtime_error("stderr capture");
        }
        close(ends[1]);
    }
    CaptureError(const CaptureError&) = delete;
    CaptureError& operator=(const CaptureError&) = delete;
    ~CaptureError() {
        std::fflush(stderr);
        if (dup2(saved, STDERR_FILENO) < 0) std::abort();
        close(saved);
        close(reader);
    }
    bool matches(const char* pattern) const {
        std::fflush(stderr);
        char bytes[4096];
        const auto count = read(reader, bytes, sizeof(bytes));
        return count > 0 && std::regex_search(bytes, bytes + count, std::regex(pattern));
    }
private:
    int reader;
    int saved;
};

}  // namespace cuda2metal
