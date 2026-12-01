// pack_experts: split decoder_e80_q4_g64.safetensors into
//   dense_e80_q4_g64.safetensors  every tensor except the routed experts (same names, dtypes, shapes, 64 B aligned)
//   experts_e80_q4_g64.bin        16 KiB JSON header, then one contiguous 16 KiB-padded block per (layer, expert):
//                                 [w13 | w13.scales | w13.biases | w2 | w2.scales | w2.biases]
// so the iOS expert pager loads one expert with a single page-aligned pread (see metal/pager.hpp).
//
//   pack_experts SRC_DIR OUT_DIR
#import <Foundation/Foundation.h>

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void die(const char * m) { fprintf(stderr, "pack_experts: %s\n", m); exit(1); }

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
    @autoreleasepool {
        if (argc != 3) die("usage: pack_experts SRC_DIR OUT_DIR");
        const std::string src = std::string(argv[1]) + "/decoder_e80_q4_g64.safetensors", out = argv[2];
        const int fd = open(src.c_str(), O_RDONLY);
        if (fd < 0) die("cannot open source decoder");
        struct stat sb;
        fstat(fd, &sb);
        const uint8_t * m = (const uint8_t *) mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) die("mmap failed");
        uint64_t hlen;
        memcpy(&hlen, m, 8);
        NSDictionary * h = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytesNoCopy:(void *) (m + 8) length:hlen freeWhenDone:NO]
                                                           options:0 error:nil];
        if (!h) die("bad header");
        const uint64_t base = 8 + hlen;
        auto range = [&](NSString * k, uint64_t * off, uint64_t * n) {
            NSArray * o = h[k][@"data_offsets"];
            if (!o) die([[@"missing " stringByAppendingString:k] UTF8String]);
            *off = base + [o[0] unsignedLongLongValue];
            *n = [o[1] unsignedLongLongValue] - [o[0] unsignedLongLongValue];
        };

        // ---- dense safetensors (sorted by source offset so the file is written sequentially)
        NSMutableArray * names = [NSMutableArray array];
        for (NSString * k in h)
            if (![k isEqualToString:@"__metadata__"] && ![k containsString:@".mlp.experts."]) [names addObject:k];
        [names sortUsingComparator:^NSComparisonResult(NSString * a, NSString * b) {
            const uint64_t x = [h[a][@"data_offsets"][0] unsignedLongLongValue], y = [h[b][@"data_offsets"][0] unsignedLongLongValue];
            return x < y ? NSOrderedAscending : x > y ? NSOrderedDescending : NSOrderedSame;
        }];
        NSMutableDictionary * nh = [NSMutableDictionary dictionary];
        uint64_t pos = 0;
        std::vector<uint64_t> new_off;
        for (NSString * k in names) {
            uint64_t o, n;
            range(k, &o, &n);
            pos = (pos + 63) / 64 * 64;
            nh[k] = @{ @"dtype" : h[k][@"dtype"], @"shape" : h[k][@"shape"], @"data_offsets" : @[ @(pos), @(pos + n) ] };
            new_off.push_back(pos);
            pos += n;
        }
        NSData * hj = [NSJSONSerialization dataWithJSONObject:nh options:NSJSONWritingSortedKeys error:nil];
        std::string hs((const char *) hj.bytes, hj.length);
        while ((8 + hs.size()) % 64) hs += ' ';  // data starts 64 B aligned, so every tensor keeps 64 B alignment
        {
            const std::string p = out + "/dense_e80_q4_g64.safetensors";
            const int o = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (o < 0) die("cannot create dense output");
            const uint64_t n = hs.size();
            write_all(o, &n, 8);
            write_all(o, hs.data(), hs.size());
            uint64_t at = 0;
            static const char zeros[64] = {};
            for (size_t i = 0; i < names.count; ++i) {
                uint64_t so, sn;
                range(names[i], &so, &sn);
                write_all(o, zeros, new_off[i] - at);
                write_all(o, m + so, sn);
                at = new_off[i] + sn;
            }
            close(o);
            printf("dense: %zu tensors, %.1f MB\n", (size_t) names.count, (8 + hs.size() + at) / 1e6);
        }

        // ---- expert pack
        const int NL = 24, NE = 80;
        static const char * parts[6] = { "w13_weight", "w13_weight.scales", "w13_weight.biases", "w2_weight", "w2_weight.scales",
                                         "w2_weight.biases" };
        uint64_t pbytes[6], poff[6], bytes = 0;
        for (int j = 0; j < 6; ++j) {
            uint64_t o, n;
            range([NSString stringWithFormat:@"model.llm.layers.0.mlp.experts.%s", parts[j]], &o, &n);
            if (n % NE) die("expert tensor not divisible by 80");
            pbytes[j] = n / NE;
            poff[j] = bytes;
            bytes += pbytes[j];
        }
        const uint64_t page = 16384, block = (bytes + page - 1) / page * page, data = 16384;
        NSDictionary * eh = @{ @"magic" : @"phonon-experts-v1", @"nlayer" : @(NL), @"nexp" : @(NE), @"block" : @(block),
                               @"data" : @(data), @"bytes" : @(bytes), @"w13" : @(poff[0]), @"s13" : @(poff[1]),
                               @"b13" : @(poff[2]), @"w2" : @(poff[3]), @"s2" : @(poff[4]), @"b2" : @(poff[5]) };
        NSData * ej = [NSJSONSerialization dataWithJSONObject:eh options:NSJSONWritingSortedKeys error:nil];
        std::vector<uint8_t> hdr(data, 0), blk(block, 0);
        memcpy(hdr.data(), ej.bytes, ej.length);
        const std::string p = out + "/experts_e80_q4_g64.bin";
        const int o = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (o < 0) die("cannot create expert pack");
        write_all(o, hdr.data(), hdr.size());
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e) {
                for (int j = 0; j < 6; ++j) {
                    uint64_t so, sn;
                    range([NSString stringWithFormat:@"model.llm.layers.%d.mlp.experts.%s", l, parts[j]], &so, &sn);
                    memcpy(blk.data() + poff[j], m + so + (uint64_t) e * pbytes[j], pbytes[j]);
                }
                write_all(o, blk.data(), blk.size());
            }
        close(o);
        printf("experts: %d x %d blocks of %llu B (%llu payload), %.2f GB\n", NL, NE, block, bytes,
               (data + (double) NL * NE * block) / 1e9);
        return 0;
    }
}
