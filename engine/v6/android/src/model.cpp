#include "model.hpp"

#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>

#include "json.hpp"

namespace pa {

void pin_to_cpu(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    sched_setaffinity((pid_t) syscall(SYS_gettid), sizeof s, &s);
}

void pread_all(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = (uint8_t *) dst;
    while (n) {
        const ssize_t r = pread(fd, p, n, (off_t) off);
        if (r <= 0) die("pread failed at %llu (%zu left)", (unsigned long long) off, n);
        p += r;
        n -= (size_t) r;
        off += (uint64_t) r;
    }
}

void STFile::open(const std::string & p) {
    path = p;
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open %s", p.c_str());
    uint64_t hn;
    pread_all(fd, &hn, 8, 0);
    std::string h(hn, '\0');
    pread_all(fd, &h[0], hn, 8);
    ph::Json j = ph::json_parse(h.data(), h.size());
    for (auto & kv : j.obj) {
        if (kv.first == "__metadata__") continue;
        STensor s;
        s.dtype = kv.second["dtype"].str;
        for (auto & d : kv.second["shape"].arr) s.shape.push_back(d.as_int());
        const uint64_t o0 = (uint64_t) kv.second["data_offsets"][0].as_int(), o1 = (uint64_t) kv.second["data_offsets"][1].as_int();
        s.off = 8 + hn + o0;
        s.bytes = o1 - o0;
        t[kv.first] = s;
    }
}

void STFile::close() {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

const STensor & STFile::get(const std::string & n) const {
    auto it = t.find(n);
    if (it == t.end()) die("missing tensor %s in %s", n.c_str(), path.c_str());
    return it->second;
}

void STFile::read(const std::string & n, void * dst) const {
    const STensor & s = get(n);
    pread_all(fd, dst, s.bytes, s.off);
}

std::vector<uint8_t> STFile::load(const std::string & n) const {
    std::vector<uint8_t> v(get(n).bytes);
    read(n, v.data());
    return v;
}

void Resident::load(Gpu & g, const STFile & f, const std::vector<std::string> & skip) {
    std::vector<std::string> names;
    size_t total = 0;
    for (auto & kv : f.t) {
        bool sk = false;
        for (auto & s : skip) sk = sk || kv.first.rfind(s, 0) == 0;
        if (sk) continue;
        names.push_back(kv.first);
        total += (kv.second.bytes + 63) / 64 * 64;
    }
    buf = g.alloc(total);
    bytes = total;
    size_t off = 0;
    for (auto & n : names) {
        f.read(n, buf.p + off);
        posix_fadvise(f.fd, (off_t) f.get(n).off, (off_t) f.get(n).bytes, POSIX_FADV_DONTNEED);
        addr[n] = buf.addr + off;
        off += (f.get(n).bytes + 63) / 64 * 64;
    }
}

uint64_t Resident::at(const std::string & n) const {
    auto it = addr.find(n);
    if (it == addr.end()) die("tensor %s not resident", n.c_str());
    return it->second;
}

// ------------------------------------------------------------------------------------------------ expert cache
void ExpertCache::open(Gpu & g, const std::string & path, size_t budget, int nthreads) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open %s (run phonon_pack)", path.c_str());
    uint64_t head[16];
    pread_all(fd, head, sizeof head, 0);
    if (head[0] != 0x31585045484E4850ull || head[1] != NL || head[2] != NE) die("bad expert pack header in %s", path.c_str());
    stride = head[3];
    uint64_t o = 0;
    for (int j = 0; j < 6; ++j) { part[j] = head[4 + j]; poff[j] = o; o += part[j]; }
    nslots = (int) std::min<uint64_t>(budget / stride, (uint64_t) NL * NE);
    if (nslots < NE) die("expert cache budget too small: %d slots (< %d)", nslots, NE);
    pool = g.alloc((size_t) nslots * stride);
    slot_of.assign(NL * NE, -1);
    key_of.assign(nslots, -1);
    last.assign(nslots, 0);
    dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (dfd < 0) die("cannot open %s with O_DIRECT", path.c_str());
    // probe: O_DIRECT DMA straight into the mapped Vulkan memory (zero copy) or fall back to bounce buffers
    {
        const ssize_t r = pread(dfd, pool.p, stride, 4096);
        direct_into_slot = r == (ssize_t) stride;
    }
    for (int i = 0; i < nthreads; ++i) workers.emplace_back(&ExpertCache::worker, this, 4 + (i % 3));
}

void ExpertCache::stop_workers() {
    if (workers.empty()) return;
    {
        std::lock_guard<std::mutex> l(mu);
        stop = true;
    }
    cv.notify_all();
    for (auto & t : workers) t.join();
    workers.clear();
}

void ExpertCache::close(Gpu & g) {
    stop_workers();
    g.free(pool);
    if (fd >= 0) ::close(fd);
    if (dfd >= 0) ::close(dfd);
    fd = dfd = -1;
}

void ExpertCache::read_block(int key, int slot, uint8_t ** bounce) {
    const uint64_t off = 4096 + (uint64_t) key * stride;
    uint8_t * dst = pool.p + (uint64_t) slot * stride;
    if (direct_into_slot) { pread_all(dfd, dst, stride, off); return; }
    if (!*bounce && posix_memalign((void **) bounce, 4096, stride)) die("bounce alloc failed");
    pread_all(dfd, *bounce, stride, off);
    memcpy(dst, *bounce, stride);
}

void ExpertCache::worker(int cpu) {
    pin_to_cpu(cpu);
    uint8_t * bounce = nullptr;
    for (;;) {
        std::pair<int, int> job;
        {
            std::unique_lock<std::mutex> l(mu);
            cv.wait(l, [&] { return stop || next_job < jobs.size(); });
            if (stop) { free(bounce); return; }
            job = jobs[next_job++];
        }
        read_block(job.first, job.second, &bounce);
        {
            std::lock_guard<std::mutex> l(mu);
            ++done_jobs;
        }
        done_cv.notify_one();
    }
}

void ExpertCache::ensure(const std::vector<int> & keys, std::vector<int> & slots) {
    ++clock;
    slots.assign(keys.size(), -1);
    std::vector<std::pair<int, int>> todo;
    for (size_t i = 0; i < keys.size(); ++i) {
        const int s = slot_of[keys[i]];
        if (s >= 0) { slots[i] = s; last[s] = clock; ++hits; }
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (slots[i] >= 0) continue;
        const int k = keys[i];
        if (slot_of[k] >= 0) { slots[i] = slot_of[k]; continue; }  // duplicate key in this call
        int victim = -1;
        uint64_t best = UINT64_MAX;
        for (int s = 0; s < nslots; ++s) {
            if (key_of[s] < 0) { victim = s; break; }
            if (last[s] < best && last[s] != clock) { best = last[s]; victim = s; }
        }
        if (victim < 0) die("expert cache thrash: no evictable slot");
        if (key_of[victim] >= 0) slot_of[key_of[victim]] = -1;
        key_of[victim] = k;
        slot_of[k] = victim;
        last[victim] = clock;
        slots[i] = victim;
        todo.emplace_back(k, victim);
        ++misses;
    }
    if (todo.empty()) return;
    const double t0 = now_ms();
    {
        std::lock_guard<std::mutex> l(mu);
        jobs = todo;
        next_job = 0;
        done_jobs = 0;
        ++gen;
    }
    cv.notify_all();
    {
        std::unique_lock<std::mutex> l(mu);
        done_cv.wait(l, [&] { return done_jobs == jobs.size(); });
    }
    read_ms += now_ms() - t0;
    bytes_read += (uint64_t) todo.size() * stride;
}

}  // namespace pa
