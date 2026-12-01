// phonon_pack: split decoder_e80_q4_g64.safetensors into
//   dense_q4_g64.safetensors  every non-expert tensor (same names, dtypes, shapes, bytes)
//   experts_q4_g64.bin        one contiguous 4 KiB-aligned block per (layer, expert):
//                             [w13 u32 (2304,288)][s13 f16 (2304,36)][b13 f16 (2304,36)]
//                             [w2 u32 (2304,144)][s2 f16 (2304,18)][b2 f16 (2304,18)]
// so the engine pages one expert with a single pread(). Pure C++17, builds for macOS or Android.
//   phonon_pack MODEL_DIR OUT_DIR
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../src/json.hpp"

using namespace ph;

static void die(const char * m, const std::string & a = "") {
    fprintf(stderr, "phonon_pack: %s %s\n", m, a.c_str());
    exit(1);
}

struct T { std::string dtype; std::vector<int64_t> shape; uint64_t o0, o1; };

static void write_all(int fd, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    while (n) {
        const ssize_t w = write(fd, b, n);
        if (w <= 0) die("write failed");
        b += w;
        n -= (size_t) w;
    }
}

int main(int argc, char ** argv) {
    if (argc != 3) die("usage: phonon_pack MODEL_DIR OUT_DIR");
    const std::string in = std::string(argv[1]) + "/decoder_e80_q4_g64.safetensors", out = argv[2];
    const int fd = open(in.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open", in);
    struct stat st;
    fstat(fd, &st);
    const uint8_t * base = (const uint8_t *) mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die("mmap failed");
    uint64_t hn;
    memcpy(&hn, base, 8);
    Json h = json_parse((const char *) base + 8, (size_t) hn);
    const uint8_t * data = base + 8 + hn;
    std::map<std::string, T> ts;
    for (auto & kv : h.obj) {
        if (kv.first == "__metadata__") continue;
        T t;
        t.dtype = kv.second["dtype"].str;
        for (auto & s : kv.second["shape"].arr) t.shape.push_back(s.as_int());
        t.o0 = (uint64_t) kv.second["data_offsets"][0].as_int();
        t.o1 = (uint64_t) kv.second["data_offsets"][1].as_int();
        ts[kv.first] = t;
    }
    // ---- dense safetensors
    std::string hdr = "{";
    uint64_t off = 0;
    std::vector<std::string> dense;
    for (auto & kv : ts) {
        if (kv.first.find(".mlp.experts.") != std::string::npos) continue;
        dense.push_back(kv.first);
        const uint64_t n = kv.second.o1 - kv.second.o0;
        char buf[512];
        std::string shape;
        for (size_t i = 0; i < kv.second.shape.size(); ++i) shape += (i ? "," : "") + std::to_string(kv.second.shape[i]);
        snprintf(buf, sizeof buf, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
                 hdr.size() > 1 ? "," : "", kv.first.c_str(), kv.second.dtype.c_str(), shape.c_str(),
                 (unsigned long long) off, (unsigned long long) (off + n));
        hdr += buf;
        off += n;
        off = (off + 63) / 64 * 64;  // keep every tensor 64-byte aligned within the data section
    }
    hdr += "}";
    while ((8 + hdr.size()) % 64) hdr += ' ';
    {
        const std::string p = out + "/dense_q4_g64.safetensors";
        const int o = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (o < 0) die("cannot create", p);
        const uint64_t n = hdr.size();
        write_all(o, &n, 8);
        write_all(o, hdr.data(), hdr.size());
        uint64_t cur = 0;
        static const uint8_t zeros[64] = {};
        for (const std::string & name : dense) {
            const T & t = ts[name];
            write_all(o, data + t.o0, t.o1 - t.o0);
            cur += t.o1 - t.o0;
            const uint64_t pad = (cur + 63) / 64 * 64 - cur;
            write_all(o, zeros, pad);
            cur += pad;
        }
        close(o);
        fprintf(stderr, "dense: %zu tensors, %.1f MB\n", dense.size(), cur / 1e6);
    }
    // ---- experts
    const int NL = 24, NE = 80;
    const char * parts[6] = { "w13_weight", "w13_weight.scales", "w13_weight.biases", "w2_weight", "w2_weight.scales",
                              "w2_weight.biases" };
    uint64_t psz[6];
    for (int j = 0; j < 6; ++j) {
        const T & t = ts["model.llm.layers.0.mlp.experts." + std::string(parts[j])];
        psz[j] = (t.o1 - t.o0) / NE;
    }
    uint64_t esz = 0;
    for (int j = 0; j < 6; ++j) esz += psz[j];
    const uint64_t stride = (esz + 4095) / 4096 * 4096;
    const std::string p = out + "/experts_q4_g64.bin";
    const int o = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (o < 0) die("cannot create", p);
    // 4 KiB header: magic, layers, experts, block stride, 6 part sizes
    std::vector<uint8_t> blk(stride, 0);
    uint64_t head[16] = { 0x31585045484E4850ull /* PHNHEPX1 */, (uint64_t) NL, (uint64_t) NE, stride };
    for (int j = 0; j < 6; ++j) head[4 + j] = psz[j];
    memcpy(blk.data(), head, sizeof head);
    write_all(o, blk.data(), 4096);
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < NE; ++e) {
            std::fill(blk.begin(), blk.end(), 0);
            uint64_t q = 0;
            for (int j = 0; j < 6; ++j) {
                const T & t = ts["model.llm.layers." + std::to_string(l) + ".mlp.experts." + parts[j]];
                if (t.o1 - t.o0 != psz[j] * NE) die("unexpected expert tensor size", parts[j]);
                memcpy(blk.data() + q, data + t.o0 + (uint64_t) e * psz[j], psz[j]);
                q += psz[j];
            }
            write_all(o, blk.data(), stride);
        }
        fprintf(stderr, "\rexperts: layer %d/%d", l + 1, NL);
    }
    close(o);
    fprintf(stderr, "\nexperts: %d x %d blocks of %llu B (payload %llu B)\n", NL, NE, (unsigned long long) stride,
            (unsigned long long) esz);
    return 0;
}
