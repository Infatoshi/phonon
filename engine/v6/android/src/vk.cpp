#include "vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace pa {

bool g_verbose = false;

void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "phonon_android: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

float f16_to_f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            e = 127 - 15 + 1;
            while (!(m & 1024)) { m <<= 1; e--; }
            m &= 1023;
            u = (s << 31) | (e << 23) | (m << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

#define VKC(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) die("%s failed: %d", #x, (int) r_); } while (0)

static constexpr uint32_t MAX_TS = 8192;

void Gpu::init(const std::string & dir) {
    spv_dir = dir;
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    ai.pApplicationName = "phonon_android";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &ai;
    VKC(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    if (!n) die("no Vulkan device");
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    pd = pds[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    name = props.deviceName;
    ts_ns = props.limits.timestampPeriod;
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qfs.data());
    qf = ~0u;
    for (uint32_t i = 0; i < nq; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    if (qf == ~0u) die("no compute queue");
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mem_type = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mp.memoryTypes[i].propertyFlags & want) == want) { mem_type = i; break; }
    if (mem_type == ~0u) die("no device-local host-visible coherent memory type");

    float prio = 1.f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    f13.subgroupSizeControl = VK_TRUE;
    f13.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    f12.pNext = &f13;
    f12.bufferDeviceAddress = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    f12.scalarBlockLayout = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    f11.pNext = &f12;
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &f11;
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderInt16 = VK_TRUE;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VKC(vkCreateDevice(pd, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qf, 0, &q);

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qf;
    VKC(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VKC(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VKC(vkCreateFence(dev, &fci, nullptr, &fence));
    VkQueryPoolCreateInfo qpi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = MAX_TS;
    VKC(vkCreateQueryPool(dev, &qpi, nullptr, &qp));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VKC(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));
    params = alloc(16u << 20);
}

Buf Gpu::alloc(size_t bytes) {
    Buf b;
    b.size = std::max<size_t>(bytes, 256);
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VKC(vkCreateBuffer(dev, &bci, nullptr, &b.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    VkMemoryAllocateFlagsInfo mafi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.pNext = &mafi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_type;
    VkResult r = vkAllocateMemory(dev, &mai, nullptr, &b.m);
    if (r != VK_SUCCESS) die("vkAllocateMemory(%zu MB) failed: %d", (size_t) (mr.size >> 20), (int) r);
    VKC(vkBindBufferMemory(dev, b.b, b.m, 0));
    void * p = nullptr;
    VKC(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &p));
    b.p = (uint8_t *) p;
    VkBufferDeviceAddressInfo bai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    bai.buffer = b.b;
    b.addr = vkGetBufferDeviceAddress(dev, &bai);
    alloc_now += mr.size;
    alloc_peak = std::max(alloc_peak, alloc_now);
    return b;
}

void Gpu::free(Buf & b) {
    if (!b.b) return;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    vkUnmapMemory(dev, b.m);
    vkDestroyBuffer(dev, b.b, nullptr);
    vkFreeMemory(dev, b.m, nullptr);
    alloc_now -= mr.size;
    b = Buf();
}

VkPipeline Gpu::pipe(const std::string & n) {
    auto it = pipes.find(n);
    if (it != pipes.end()) return it->second;
    const std::string path = spv_dir + "/" + n + ".spv";
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open shader %s", path.c_str());
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> code((size_t) len / 4);
    if (fread(code.data(), 1, (size_t) len, f) != (size_t) len) die("short read %s", path.c_str());
    fclose(f);
    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = (size_t) len;
    smci.pCode = code.data();
    VkShaderModule sm;
    VKC(vkCreateShaderModule(dev, &smci, nullptr, &sm));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO };
    rss.requiredSubgroupSize = 16;
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.pNext = &rss;
    cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline p;
    VKC(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
    vkDestroyShaderModule(dev, sm, nullptr);
    pipes[n] = p;
    return p;
}

void Gpu::begin() {
    if (recording) die("Gpu::begin while recording");
    VKC(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKC(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qp, 0, MAX_TS);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    recording = true;
    prm_used = 0;
    ts_names.clear();
    cb_names.clear();
}

uint64_t Gpu::param_bytes(const void * p, size_t n) {
    if (!recording) die("param outside a command buffer");
    const size_t off = (prm_used + 15) & ~(size_t) 15;
    if (off + n > params.size) die("params arena overflow");
    memcpy(params.p + off, p, n);
    prm_used = off + n;
    return params.addr + off;
}

void Gpu::dispatch(const char * k, uint64_t prm, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!gx || !gy || !gz) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe(k));
    PC pc = base;
    pc.prm = prm;
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    vkCmdDispatch(cb, gx, gy, gz);
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    ++n_dispatch;
    cb_names.push_back(k);
    if (prof.on && ts_names.size() + 2 < MAX_TS) {
        ts_names.push_back(k);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, (uint32_t) ts_names.size());
    }
}

double Gpu::submit() {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    const uint32_t last = (uint32_t) ts_names.size() + 1;
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, last);
    VKC(vkEndCommandBuffer(cb));
    recording = false;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VKC(vkQueueSubmit(q, 1, &si, fence));
    const VkResult wr = vkWaitForFences(dev, 1, &fence, VK_TRUE, 20ull * 1000 * 1000 * 1000);
    if (wr != VK_SUCCESS) {
        std::string last;
        for (size_t i = cb_names.size() > 12 ? cb_names.size() - 12 : 0; i < cb_names.size(); ++i) { last += " "; last += cb_names[i]; }
        die("GPU submit %d failed/timed out (%d) after %zu dispatches; last:%s", n_submit, (int) wr, cb_names.size(), last.c_str());
    }
    VKC(vkResetFences(dev, 1, &fence));
    ++n_submit;
    std::vector<uint64_t> ts(last + 1);
    vkGetQueryPoolResults(dev, qp, 0, last + 1, ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (prof.on) {  // Mali DVFS clock right after the submit, weighted by its GPU time
        const double gms = (double) (ts[last] - ts[0]) * ts_ns * 1e-6;
        if (FILE * f = fopen("/sys/class/misc/mali0/device/cur_freq", "r")) {
            long khz = 0;
            if (fscanf(f, "%ld", &khz) == 1) { prof.mhz[prof.phase].first += khz / 1e3 * gms; prof.mhz[prof.phase].second += gms; }
            fclose(f);
        }
    }
    if (prof.on)
        for (size_t i = 0; i < ts_names.size(); ++i) {
            auto & e = prof.ms[prof.phase + ts_names[i]];
            e.first += (double) (ts[i + 1] - ts[i]) * ts_ns * 1e-6;
            e.second += 1;
        }
    return (double) (ts[last] - ts[0]) * ts_ns * 1e-6;
}

}  // namespace pa
