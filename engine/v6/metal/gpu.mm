// phonon_metal: Metal context and zero-copy safetensors mapping
#include "gpu.hpp"

#include <cstdarg>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace pm {

Prof g_prof;

void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "phonon_metal: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

bool SafeTensors::open(const std::string & p, id<MTLDevice> dev, std::string * err) {
    path = p;
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { *err = "cannot open " + p; return false; }
    struct stat st;
    fstat(fd, &st);
    const size_t page = (size_t) getpagesize();
    map_len = ((size_t) st.st_size + page - 1) / page * page;
    void * m = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) { *err = "mmap failed for " + p; return false; }
    map = (const uint8_t *) m;
    uint64_t hlen;
    memcpy(&hlen, map, 8);
    NSData * hd = [NSData dataWithBytesNoCopy:(void *) (map + 8) length:hlen freeWhenDone:NO];
    NSError * e = nil;
    NSDictionary * h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:&e];
    if (!h) { *err = "bad safetensors header in " + p; return false; }
    const uint64_t base = 8 + hlen;
    for (NSString * k in h) {
        if ([k isEqualToString:@"__metadata__"]) continue;
        NSDictionary * v = h[k];
        Tensor t;
        t.dtype = [v[@"dtype"] UTF8String];
        for (NSNumber * n in v[@"shape"]) t.shape.push_back(n.longLongValue);
        NSArray * o = v[@"data_offsets"];
        t.off = base + [o[0] unsignedLongLongValue];
        t.bytes = [o[1] unsignedLongLongValue] - [o[0] unsignedLongLongValue];
        this->t[k.UTF8String] = t;
    }
    buf = [dev newBufferWithBytesNoCopy:(void *) map length:map_len options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) { *err = "cannot wrap " + p + " as a Metal buffer"; return false; }
    return true;
}

const Tensor & SafeTensors::get(const std::string & name) const {
    auto it = t.find(name);
    if (it == t.end()) die("tensor %s missing from %s", name.c_str(), path.c_str());
    return it->second;
}

void SafeTensors::prefault() const {
    const uint8_t * m = map;
    const size_t n = map_len;
    std::thread([m, n] {
        madvise((void *) m, n, MADV_WILLNEED);
        volatile uint8_t sink = 0;
        for (size_t i = 0; i < n; i += 16384) sink += m[i];
        (void) sink;
    }).detach();
}

static std::string read_file(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return "";
    std::string s;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
    return s;
}

bool Gpu::init(const std::string & dir, std::string * err) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { *err = "no Metal device"; return false; }
    queue = [dev newCommandQueue];
    std::string src;
    for (const char * f : { "shared.h", "v6.metal", "audio.metal" }) {
        std::string s = read_file(dir + "/" + f);
        if (s.empty()) s = read_file(dir + "/" + f + ".txt");  // iOS bundles the shader sources as .txt resources
        if (s.empty()) { *err = "cannot read " + dir + "/" + f; return false; }
        if (std::string(f) == "shared.h") s.replace(s.find("#pragma once"), 12, "");
        src += s + "\n";
    }
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;  // no reassociation: decode and verify rows stay bit-identical
    NSError * e = nil;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&e];
    if (!lib) { *err = std::string("shader compile failed: ") + e.localizedDescription.UTF8String; return false; }
    return true;
}

id<MTLComputePipelineState> Gpu::pipe(const char * name) {
    auto it = ps.find(name);
    if (it != ps.end()) return it->second;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!f) die("kernel %s not found", name);
    NSError * e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) die("pipeline %s: %s", name, e.localizedDescription.UTF8String);
    ps[name] = p;
    return p;
}

}  // namespace pm
