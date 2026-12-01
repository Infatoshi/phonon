// phonon_android: minimal Vulkan compute layer. Every buffer is host-visible device memory on the Mali UMA heap
// with a buffer device address; kernels take a 48-byte push constant (params pointer + global base pointers) and
// read their parameter struct from a per-submit params arena. Dispatches in one command buffer are separated by
// compute->compute memory barriers; one fence wait per submit.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "shared.h"

namespace pa {

[[noreturn]] void die(const char * fmt, ...);
extern bool g_verbose;
#define VLOG(...) do { if (pa::g_verbose) { fprintf(stderr, "[%.0f ms] ", pa::now_ms()); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)
double now_ms();

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    uint8_t * p = nullptr;
    uint64_t addr = 0;
    size_t size = 0;
};

struct PC { uint64_t prm, arena, ints, kv, ring, cn; };

struct Prof {
    bool on = false;
    std::string phase;
    std::map<std::string, std::pair<double, int>> ms;  // phase+kernel -> (GPU ms, dispatches)
    std::map<std::string, std::pair<double, double>> mhz;  // phase -> (sum of GPU MHz x submit ms, submit ms)
};

struct Gpu {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0, mem_type = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkQueryPool qp = VK_NULL_HANDLE;
    double ts_ns = 1.0;
    std::string spv_dir, name;
    std::map<std::string, VkPipeline> pipes;
    Buf params;
    size_t prm_used = 0;
    PC base = {};
    bool recording = false;
    int n_dispatch = 0, n_submit = 0;
    size_t alloc_now = 0, alloc_peak = 0;
    Prof prof;    std::vector<std::string> ts_names;  // per-dispatch kernel names (prof mode)
    std::vector<const char *> cb_names; // kernels recorded in the current command buffer

    void init(const std::string & spv_dir);
    Buf alloc(size_t bytes);
    void free(Buf & b);
    VkPipeline pipe(const std::string & name);
    void begin();
    uint64_t param_bytes(const void * p, size_t n);
    template <class P> uint64_t param(const P & p) { return param_bytes(&p, sizeof(P)); }
    void dispatch(const char * name, uint64_t prm, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    double submit();  // end + submit + wait; returns GPU ms of the command buffer
};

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
float f16_to_f(uint16_t h);

}  // namespace pa
