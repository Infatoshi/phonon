// phonon_metal: Metal context (runtime-compiled library, pipeline cache, encoder helper) and the zero-copy
// safetensors mapping (mmap -> newBufferWithBytesNoCopy; tensors are byte offsets into one buffer per file).
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "shared.h"

namespace pm {

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void die(const char * fmt, ...);

struct Tensor {
    std::string dtype;            // "BF16", "F16", "F32", "U32"
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;  // byte offset within the file mapping
};

// one safetensors file, mmapped read-only and wrapped (no copy) as a shared Metal buffer
struct SafeTensors {
    std::string path;
    const uint8_t * map = nullptr;
    size_t map_len = 0;
    id<MTLBuffer> buf = nil;
    std::map<std::string, Tensor> t;

    bool open(const std::string & p, id<MTLDevice> dev, std::string * err);
    bool has(const std::string & name) const { return t.count(name) != 0; }
    const Tensor & get(const std::string & name) const;
    uint64_t off(const std::string & name) const { return get(name).off; }
    const void * ptr(const std::string & name) const { return map + get(name).off; }
    void prefault() const;  // touch every page (background thread): first pass then runs at DRAM speed
};

struct Gpu {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> ps;
    // buffers kernels reach only through GPU addresses (expert-cache slots); made resident in every compute encoder
    std::vector<id<MTLResource>> indirect;

    bool init(const std::string & shader_dir, std::string * err);
    id<MTLComputePipelineState> pipe(const char * name);
    id<MTLBuffer> buffer(size_t bytes) const {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    }
};

// thin wrapper over one serial compute encoder: kernels run in order, each sees the previous one's writes
// --prof: every dispatch runs in its own command buffer and its GPU time is charged to its kernel name
struct Prof {
    bool on = false;
    std::string phase, label;                           // key = phase + kernel + label
    std::map<std::string, std::pair<double, int>> ms;  // key -> (GPU ms, dispatches)
};
extern Prof g_prof;

struct Enc {
    Gpu * g;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> e = nil;
    int n_dispatch = 0;
    id<MTLBuffer> bound[8] = {};
    size_t bound_off[8] = {};

    Enc(Gpu * gpu) : g(gpu) { cb = [g->queue commandBufferWithUnretainedReferences]; }
    void prof_split(const char * k) {  // close the current command buffer, time it, start a new one
        if (!g_prof.on) return;
        if (e) [e endEncoding];
        e = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (k) {
            auto & m = g_prof.ms[g_prof.phase + k + g_prof.label];
            m.first += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            m.second += 1;
        }
        cb = [g->queue commandBufferWithUnretainedReferences];
        open();
        for (int i = 0; i < 8; ++i) if (bound[i]) [e setBuffer:bound[i] offset:bound_off[i] atIndex:i];
    }
    // buffer copies go first, before the compute encoder opens
    void blit(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, size_t n) {
        if (e) die("Enc::blit after compute dispatches");
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:dof size:n];
        [b endEncoding];
    }
    void open() {
        if (e) return;
        e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (!g->indirect.empty())
            [e useResources:g->indirect.data() count:g->indirect.size() usage:MTLResourceUsageRead];
    }
    // run everything encoded so far and wait (the host then reads GPU results, e.g. the routed experts), then keep
    // encoding into a fresh command buffer with the same bindings; finish() reports the GPU time of all parts
    double gpu_acc = 0;
    int n_sync = 0;
    void sync() {
        if (e) [e endEncoding];
        e = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError)
            die("Metal command buffer failed: %s", cb.error.localizedDescription.UTF8String);
        if (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime) gpu_acc += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        ++n_sync;
        cb = [g->queue commandBufferWithUnretainedReferences];
        open();
        for (int i = 0; i < 8; ++i) if (bound[i]) [e setBuffer:bound[i] offset:bound_off[i] atIndex:i];
    }
    void buf(int idx, id<MTLBuffer> b, size_t off = 0) {
        open();
        [e setBuffer:b offset:off atIndex:idx];
        bound[idx] = b;
        bound_off[idx] = off;
    }
    template <class P> void run(const char * k, const P & p, MTLSize grid, MTLSize tg) {
        open();
        [e setComputePipelineState:g->pipe(k)];
        [e setBytes:&p length:sizeof(P) atIndex:0];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ++n_dispatch;
        prof_split(k);
    }
    template <class P> void run_threads(const char * k, const P & p, MTLSize threads, MTLSize tg) {
        open();
        [e setComputePipelineState:g->pipe(k)];
        [e setBytes:&p length:sizeof(P) atIndex:0];
        [e dispatchThreads:threads threadsPerThreadgroup:tg];
        ++n_dispatch;
        prof_split(k);
    }
    template <class P> void run_indirect(const char * k, const P & p, id<MTLBuffer> ind, size_t ind_off, MTLSize tg) {
        open();
        [e setComputePipelineState:g->pipe(k)];
        [e setBytes:&p length:sizeof(P) atIndex:0];
        [e dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:ind_off threadsPerThreadgroup:tg];
        ++n_dispatch;
        prof_split(k);
    }
    // ends encoding, commits and waits; returns GPU milliseconds
    double finish() {
        if (e) [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError)
            die("Metal command buffer failed: %s", cb.error.localizedDescription.UTF8String);
        const double t0 = cb.GPUStartTime, t1 = cb.GPUEndTime;
        return t0 > 0 && t1 >= t0 ? gpu_acc + (t1 - t0) * 1e3 : -1;
    }
};

inline MTLSize sz(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }
// threadgroups of the tiled "gemm" kernel (GEMM_BN output columns x GEMM_BM rows each, 128 threads)
inline MTLSize gemm_grid(NSUInteger N, NSUInteger M) { return sz((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM); }

inline float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&x, &u, 4);
    return x;
}
inline float bf16_to_f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

}  // namespace pm
