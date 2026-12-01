// phonon_android vkinfo: print the Vulkan device features this engine depends on (BDA, int64, 16/8-bit storage,
// fp16 arithmetic, subgroup ops and sizes, limits, memory heaps).
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { printf("no instance\n"); return 1; }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceSubgroupSizeControlProperties ssc = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
        VkPhysicalDeviceSubgroupProperties sg = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
        sg.pNext = &ssc;
        VkPhysicalDeviceVulkan13Properties p13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
        p13.pNext = &sg;
        VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        p2.pNext = &p13;
        vkGetPhysicalDeviceProperties2(pd, &p2);
        const VkPhysicalDeviceProperties & p = p2.properties;
        printf("device %s api %u.%u.%u driver 0x%x\n", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
               VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), p.driverVersion);
        printf("subgroup size %u stages 0x%x ops 0x%x (basic 1 vote 2 arith 4 ballot 8 shuffle 0x10 shrel 0x20 clustered 0x40 quad 0x80)\n",
               sg.subgroupSize, sg.supportedStages, sg.supportedOperations);
        printf("subgroup size control min %u max %u maxWGsubgroups %u reqStages 0x%x\n", ssc.minSubgroupSize,
               ssc.maxSubgroupSize, ssc.maxComputeWorkgroupSubgroups, ssc.requiredSubgroupSizeStages);
        printf("maxPushConstants %u maxStorageBufferRange %u maxComputeSharedMem %u maxWGinv %u maxWG %u %u %u\n",
               p.limits.maxPushConstantsSize, p.limits.maxStorageBufferRange, p.limits.maxComputeSharedMemorySize,
               p.limits.maxComputeWorkGroupInvocations, p.limits.maxComputeWorkGroupSize[0],
               p.limits.maxComputeWorkGroupSize[1], p.limits.maxComputeWorkGroupSize[2]);
        printf("timestampPeriod %.3f ns, timestampComputeAndGraphics %u, maxBufferSize %llu\n", p.limits.timestampPeriod,
               p.limits.timestampComputeAndGraphics, (unsigned long long) p13.maxBufferSize);

        VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
        VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
        f12.pNext = &f11;
        f11.pNext = &f13;
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        printf("shaderInt64 %u shaderInt16 %u shaderFloat64 %u\n", f2.features.shaderInt64, f2.features.shaderInt16,
               f2.features.shaderFloat64);
        printf("bufferDeviceAddress %u storageBuffer8 %u uniformAndStorage8 %u shaderInt8 %u shaderFloat16 %u\n",
               f12.bufferDeviceAddress, f12.storageBuffer8BitAccess, f12.uniformAndStorageBuffer8BitAccess,
               f12.shaderInt8, f12.shaderFloat16);
        printf("storageBuffer16 %u uniformAndStorage16 %u subgroupExtendedTypes %u timelineSemaphore %u\n",
               f11.storageBuffer16BitAccess, f11.uniformAndStorageBuffer16BitAccess, f12.shaderSubgroupExtendedTypes,
               f12.timelineSemaphore);
        printf("subgroupSizeControl %u computeFullSubgroups %u synchronization2 %u maintenance4 %u integerDotProduct %u\n",
               f13.subgroupSizeControl, f13.computeFullSubgroups, f13.synchronization2, f13.maintenance4,
               f13.shaderIntegerDotProduct);

        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ex(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ex.data());
        const char * want[] = { "VK_KHR_16bit_storage", "VK_KHR_8bit_storage", "VK_KHR_shader_float16_int8",
                                "VK_KHR_shader_subgroup_extended_types", "VK_KHR_buffer_device_address",
                                "VK_KHR_push_descriptor", "VK_EXT_subgroup_size_control", "VK_KHR_cooperative_matrix",
                                "VK_KHR_shader_integer_dot_product", "VK_EXT_external_memory_host",
                                "VK_ARM_scheduling_controls", "VK_KHR_maintenance4" };
        for (const char * w : want) {
            bool have = false;
            for (auto & e : ex) have = have || !strcmp(e.extensionName, w);
            printf("  %-40s %s\n", w, have ? "yes" : "no");
        }
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryHeapCount; ++i)
            printf("heap %u: %llu MB flags 0x%x\n", i, (unsigned long long) (mp.memoryHeaps[i].size >> 20), mp.memoryHeaps[i].flags);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            printf("type %u: heap %u flags 0x%x\n", i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags);
    }
    vkDestroyInstance(inst, nullptr);
    return 0;
}
