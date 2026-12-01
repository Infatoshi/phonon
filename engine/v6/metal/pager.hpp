// phonon_metal expert pager: the routed experts (24 layers x 80, 4.27 MiB each in Q4_g64) live in a packed file
// (experts_e80_q4_g64.bin, one contiguous 16 KiB-aligned block per (layer, expert)) and are paged with pread() into a
// fixed LRU cache of Metal shared-memory slots. The decoder syncs once per visit after routing: the host reads which
// experts the visit routes to, loads the misses straight into their slots (unified memory: no staging copy) and the
// expert kernels then read each expert through the slot address table (buffer 7). Output is bit-identical to the
// resident engine: same kernels, same weights, only the base address differs.
//
// File layout: a 16 KiB header holding JSON
//   {"magic":"phonon-experts-v1","nlayer":24,"nexp":80,"block":B,"data":16384,
//    "w13":o,"s13":o,"b13":o,"w2":o,"s2":o,"b2":o,"bytes":n}
// then block (l * nexp + e) at data + (l * nexp + e) * block.
#pragma once
#include "gpu.hpp"

namespace pm {

struct PagerStats {
    long lookups = 0, hits = 0, misses = 0;
    double read_ms = 0, max_batch_ms = 0;  // wall time of the pread batches (the decoder waits on them)
    double bytes = 0;
    int batches = 0;
    void reset() { *this = PagerStats(); }
    double hit_rate() const { return lookups ? 100.0 * hits / lookups : 0; }
};

struct ExpertPager {
    int fd = -1, nlayer = 0, nexp = 0, nslots = 0, per_buf = 0;
    uint64_t block = 0, data = 0, bytes = 0;
    uint64_t o_w13 = 0, o_s13 = 0, o_b13 = 0, o_w2 = 0, o_s2 = 0, o_b2 = 0;  // offsets within a block
    std::vector<id<MTLBuffer>> bufs;  // cache slots, per_buf per buffer
    id<MTLBuffer> tab = nil;          // SlotPtr per slot (GPU addresses)
    std::vector<int> where;           // (layer * nexp + e) -> slot or -1
    std::vector<int> owner;           // slot -> key or -1
    std::vector<uint64_t> last;       // slot -> tick of last use
    uint64_t tick = 0;
    PagerStats st;
    // eviction: 0 LRU; 1 LFU (fewest lookups of the owning expert since load, ties to the least recent). The decoder
    // walks the layers cyclically (core layers 3x per token), which defeats LRU once the working set exceeds the cache.
    int policy = 0;
    int read_split = 1;               // page-aligned pieces per expert read (1, 4, 8 all read 1.72 GB/s on A19 Pro)
    bool nocache = true;              // F_NOCACHE on the pack
    std::vector<uint32_t> freq;       // key -> lookups

    bool open(const std::string & path, Gpu * g, int slots, std::string * err);
    uint8_t * slot_ptr(int s) const { return (uint8_t *) bufs[s / per_buf].contents + (size_t) (s % per_buf) * block; }
    // make every expert with cnt[e] > 0 of layer resident; writes its slot to slot_out[e]
    void ensure(int layer, const int32_t * cnt, int32_t * slot_out);
    size_t cache_bytes() const { return (size_t) nslots * block; }
};

}  // namespace pm
