// phonon_metal expert pager (see pager.hpp)
#include "pager.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

namespace pm {

bool ExpertPager::open(const std::string & path, Gpu * g, int slots, std::string * err) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { *err = "cannot open " + path; return false; }
    char hdr[16384];
    if (pread(fd, hdr, sizeof hdr, 0) != (ssize_t) sizeof hdr) { *err = "short header in " + path; return false; }
    size_t n = strnlen(hdr, sizeof hdr);
    NSDictionary * h = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:hdr length:n] options:0 error:nil];
    if (![h[@"magic"] isEqual:@"phonon-experts-v1"]) { *err = "bad expert pack header in " + path; return false; }
    nlayer = [h[@"nlayer"] intValue];
    nexp = [h[@"nexp"] intValue];
    block = [h[@"block"] unsignedLongLongValue];
    data = [h[@"data"] unsignedLongLongValue];
    bytes = [h[@"bytes"] unsignedLongLongValue];
    o_w13 = [h[@"w13"] unsignedLongLongValue];
    o_s13 = [h[@"s13"] unsignedLongLongValue];
    o_b13 = [h[@"b13"] unsignedLongLongValue];
    o_w2 = [h[@"w2"] unsignedLongLongValue];
    o_s2 = [h[@"s2"] unsignedLongLongValue];
    o_b2 = [h[@"b2"] unsignedLongLongValue];
    if (nocache) fcntl(fd, F_NOCACHE, 1);  // the cache slots are the cache: keep the unified buffer cache out of it
    nslots = std::max(nexp, std::min(slots, nlayer * nexp));
    const size_t maxlen = (size_t) g->dev.maxBufferLength;
    per_buf = (int) std::min<size_t>(128, maxlen / block);
    for (int s = 0; s < nslots; s += per_buf) {
        const int k = std::min(per_buf, nslots - s);
        id<MTLBuffer> b = g->buffer((size_t) k * block);
        if (!b) { *err = "cannot allocate the expert cache (" + std::to_string(nslots) + " slots)"; return false; }
        bufs.push_back(b);
        g->indirect.push_back(b);
    }
    tab = g->buffer((size_t) nslots * 8);
    uint64_t * t = (uint64_t *) tab.contents;
    for (int s = 0; s < nslots; ++s) t[s] = bufs[s / per_buf].gpuAddress + (uint64_t) (s % per_buf) * block;
    where.assign((size_t) nlayer * nexp, -1);
    owner.assign(nslots, -1);
    freq.assign((size_t) nlayer * nexp, 0);
    last.assign(nslots, 0);
    return true;
}

void ExpertPager::ensure(int layer, const int32_t * cnt, int32_t * slot_out) {
    ++tick;
    std::vector<std::pair<int, int>> miss;  // (slot, key)
    for (int e = 0; e < nexp; ++e) {
        if (cnt[e] <= 0) continue;
        const int key = layer * nexp + e;
        ++st.lookups;
        ++freq[key];
        int s = where[key];
        if (s >= 0) {
            ++st.hits;
            last[s] = tick;
            slot_out[e] = s;
            continue;
        }
        ++st.misses;
        // victim: a free slot, else (by policy) the least recently / least frequently used one not touched by this visit
        int v = -1;
        uint64_t best = UINT64_MAX;
        for (int i = 0; i < nslots; ++i) {
            if (owner[i] < 0) { v = i; break; }
            if (last[i] == tick) continue;
            const uint64_t score = policy == 1 ? ((uint64_t) freq[owner[i]] << 40) | last[i] : last[i];
            if (score < best) { best = score; v = i; }
        }
        if (owner[v] >= 0) where[owner[v]] = -1;
        owner[v] = key;
        where[key] = v;
        last[v] = tick;
        slot_out[e] = v;
        miss.push_back({ v, key });
    }
    if (miss.empty()) return;
    const double t0 = now_s();
    const int fdl = fd;
    const uint64_t blk = block, base = data, len = block;  // whole padded block: page-aligned uncached reads
    ExpertPager * self = this;
    const std::pair<int, int> * m = miss.data();
    // each expert is read as `split` page-aligned pieces, all in flight together (NVMe queue depth)
    const size_t split = (size_t) std::max(1, read_split), piece = (len / split + 16383) / 16384 * 16384;
    dispatch_apply(miss.size() * split, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
        const size_t i = j / split, p0 = (j % split) * piece, p1 = std::min<size_t>(len, p0 + piece);
        uint8_t * dst = self->slot_ptr(m[i].first);
        const off_t off = (off_t) (base + (uint64_t) m[i].second * blk);
        size_t done = p0;
        while (done < p1) {
            const ssize_t r = pread(fdl, dst + done, p1 - done, off + (off_t) done);
            if (r <= 0) die("expert pread failed (key %d)", m[i].second);
            done += (size_t) r;
        }
    });
    const double ms = (now_s() - t0) * 1e3;
    st.read_ms += ms;
    st.max_batch_ms = std::max(st.max_batch_ms, ms);
    st.bytes += (double) miss.size() * (double) bytes;
    ++st.batches;
}

}  // namespace pm
