// phonon_android --iobench: UFS read throughput of expert blocks (random keys, one contiguous pread per block),
// O_DIRECT vs buffered, 1..N pinned threads, into a plain host buffer and into the mapped Vulkan slot pool.
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <random>
#include <thread>

#include "engine.hpp"

namespace pa {

int iobench(Engine & eng, int nblocks) {
    ExpertCache & ex = eng.dec.ex;
    const std::string path = eng.dir + "/experts_q4_g64.bin";
    std::mt19937 rng(1234);
    printf("iobench: %d random expert blocks of %.2f MB per config\n", nblocks, ex.stride / 1048576.0);
    printf("%-10s %-14s %7s %9s %9s\n", "mode", "dest", "threads", "ms", "GB/s");
    for (int direct = 1; direct >= 0; --direct) {
        for (int dest = 0; dest < 2; ++dest) {
            for (int nt : { 1, 2, 3, 4 }) {
                if (dest == 1 && direct == 1 && !ex.direct_into_slot) continue;
                const int fd = ::open(path.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
                std::vector<int> keys(nblocks);
                for (auto & k : keys) k = (int) (rng() % (24 * 80));
                std::vector<uint8_t *> bufs(nt);
                for (auto & b : bufs) if (posix_memalign((void **) &b, 4096, ex.stride)) die("alloc");
                std::atomic<int> next(0);
                const double t0 = now_ms();
                std::vector<std::thread> th;
                for (int t = 0; t < nt; ++t)
                    th.emplace_back([&, t] {
                        pin_to_cpu(4 + t % 3);
                        for (int i; (i = next++) < nblocks;) {
                            uint8_t * dst = dest ? ex.pool.p + (uint64_t) (i % ex.nslots) * ex.stride : bufs[t];
                            pread_all(fd, dst, ex.stride, 4096 + (uint64_t) keys[i] * ex.stride);
                        }
                    });
                for (auto & t : th) t.join();
                const double ms = now_ms() - t0;
                printf("%-10s %-14s %7d %9.1f %9.2f\n", direct ? "O_DIRECT" : "buffered", dest ? "vulkan slot" : "host malloc",
                       nt, ms, (double) nblocks * ex.stride / 1e6 / ms);
                fflush(stdout);
                for (auto & b : bufs) free(b);
                if (!direct) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    }
    // memcpy host -> mapped Vulkan memory (the bounce-buffer path)
    uint8_t * h = nullptr;
    if (posix_memalign((void **) &h, 4096, ex.stride)) die("alloc");
    memset(h, 1, ex.stride);
    const double t0 = now_ms();
    for (int i = 0; i < 64; ++i) memcpy(ex.pool.p + (uint64_t) (i % ex.nslots) * ex.stride, h, ex.stride);
    const double ms = now_ms() - t0;
    printf("memcpy host -> vulkan slot: %.2f GB/s\n", 64.0 * ex.stride / 1e6 / ms);
    free(h);
    return 0;
}

}  // namespace pa
