// phonon_android: safetensors index (pread-based), resident dense weights, and the UFS-paged LRU expert cache.
#pragma once
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "vk.hpp"

namespace pa {

struct STensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;  // absolute file offset
};

struct STFile {
    std::string path;
    int fd = -1;
    std::map<std::string, STensor> t;
    void open(const std::string & p);
    void close();
    bool has(const std::string & n) const { return t.count(n) != 0; }
    const STensor & get(const std::string & n) const;
    void read(const std::string & n, void * dst) const;
    std::vector<uint8_t> load(const std::string & n) const;
};

// pread a byte range fully (retries short reads)
void pread_all(int fd, void * dst, size_t n, uint64_t off);

// Every tensor of a safetensors file except `skip` (prefix match), copied into one GPU buffer.
struct Resident {
    Buf buf;
    std::map<std::string, uint64_t> addr;  // name -> device address
    size_t bytes = 0;
    void load(Gpu & g, const STFile & f, const std::vector<std::string> & skip);
    uint64_t at(const std::string & n) const;
    void release(Gpu & g) { g.free(buf); addr.clear(); }
};

// LRU expert cache: nslots expert blocks in one UMA buffer; cold experts fetched with one contiguous pread each
// by a pool of worker threads pinned to the mid cores (cpu4..6), straight into the slot the GPU reads (zero copy).
struct ExpertCache {
    static constexpr int NL = 24, NE = 80;
    int fd = -1, dfd = -1;  // buffered fd (header), O_DIRECT fd (expert blocks)
    bool direct_into_slot = true;  // O_DIRECT straight into the GPU slot; else via per-worker bounce buffers
    uint64_t stride = 0, part[6] = {}, poff[6] = {};
    int nslots = 0;
    Buf pool;
    std::vector<int> slot_of, key_of;
    std::vector<uint64_t> last;
    uint64_t clock = 0;
    // stats
    uint64_t hits = 0, misses = 0, bytes_read = 0;
    double read_ms = 0;
    // workers
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::pair<int, int>> jobs;  // (key, slot)
    size_t next_job = 0, done_jobs = 0;
    uint64_t gen = 0;
    bool stop = false;

    void open(Gpu & g, const std::string & path, size_t budget_bytes, int nthreads);
    void close(Gpu & g);
    void stop_workers();
    ~ExpertCache() { stop_workers(); }
    // make every key resident (keys are protected from eviction during the call); returns slot per key
    void ensure(const std::vector<int> & keys, std::vector<int> & slots);
    uint64_t addr(int slot, int partidx) const { return pool.addr + (uint64_t) slot * stride + poff[partidx]; }
    void reset_stats() { hits = misses = bytes_read = 0; read_ms = 0; }

  private:
    void worker(int cpu);
    void read_block(int key, int slot, uint8_t ** bounce);
};

void pin_to_cpu(int cpu);

}  // namespace pa
