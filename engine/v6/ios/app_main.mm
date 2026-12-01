// phonon_ios: Phonon v6 (E=80 Q4_g64) end-to-end transcription on iPhone with the phonon_metal engine
// (../metal) and its pread() LRU expert pager. Headless benchmark runner: on launch it loads the model from
// Documents/model (written by ios/pack_experts, pushed by run_ios.sh), runs every job in Documents/jobs.tsv
// (name <TAB> wav file in Documents <TAB> draft text) plain AR and speculative with the draft, writes
// Documents/bench_results.txt (one JSON object per run, flushed as it goes) and exits.
//
// Launch arguments: --pager N (expert cache slots, default 1000), --policy lru|lfu (default lfu), --bench N (timed
// warm runs per mode, default 3), --split N (pieces per expert pread, default 1), --nocache 0|1 (F_NOCACHE, default 1),
// --clips N (first N jobs only).
#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

#include "engine.hpp"

#include <algorithm>
#include <cstdarg>
#include <mach/mach.h>
#include <os/proc.h>

using namespace pm;

static FILE * g_out = nullptr;
static size_t g_min_avail = SIZE_MAX;

static void emit(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_out, fmt, ap);
    va_end(ap);
    fflush(g_out);
    fsync(fileno(g_out));
}

struct Mem { double foot_mb, peak_mb, avail_mb; };
static Mem mem() {
    task_vm_info_data_t vi = {};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vi, &n);
    const size_t av = os_proc_available_memory();
    g_min_avail = std::min(g_min_avail, av);
    return { vi.phys_footprint / 1048576.0, vi.ledger_phys_footprint_peak / 1048576.0, av / 1048576.0 };
}

static std::string jstr(const std::string & s) {
    NSData * d = [NSJSONSerialization dataWithJSONObject:@[ [NSString stringWithUTF8String:s.c_str()] ] options:0 error:nil];
    const std::string a((const char *) d.bytes, d.length);
    return a.substr(1, a.size() - 2);
}

static void run_all() {
    NSString * doc = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    const std::string D = doc.UTF8String;
    fprintf(stderr, "phonon_ios: run_all, Documents %s\n", D.c_str());
    g_out = fopen((D + "/bench_results.txt").c_str(), "w");
    if (!g_out) { fprintf(stderr, "phonon_ios: cannot open bench_results.txt\n"); return; }
    // defaults: the best measured iPhone 17 Pro config (BENCH_IPHONE17PRO.md): 1000 slots, LFU, peak 5,181 MiB
    int slots = 1000, bench = 3, policy = 1, split = 1, nocache = 1, nclips = 99;
    NSArray<NSString *> * args = NSProcessInfo.processInfo.arguments;
    for (NSUInteger i = 1; i + 1 < args.count; ++i) {
        if ([args[i] isEqualToString:@"--pager"]) slots = args[i + 1].intValue;
        if ([args[i] isEqualToString:@"--bench"]) bench = args[i + 1].intValue;
        if ([args[i] isEqualToString:@"--policy"]) policy = [args[i + 1] isEqualToString:@"lfu"] ? 1 : 0;
        if ([args[i] isEqualToString:@"--split"]) split = args[i + 1].intValue;
        if ([args[i] isEqualToString:@"--nocache"]) nocache = args[i + 1].intValue;
        if ([args[i] isEqualToString:@"--clips"]) nclips = args[i + 1].intValue;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    Mem m0 = mem();
    emit("{\"event\":\"device\",\"gpu\":\"%s\",\"os_proc_available_mb\":%.0f,\"recommended_max_working_set_mb\":%.0f,"
         "\"max_buffer_mb\":%.0f,\"foot_mb\":%.1f,\"pager_slots\":%d,\"policy\":\"%s\",\"split\":%d,\"nocache\":%d,"
         "\"bench\":%d}\n",
         dev.name.UTF8String, m0.avail_mb, dev.recommendedMaxWorkingSetSize / 1048576.0, dev.maxBufferLength / 1048576.0,
         m0.foot_mb, slots, policy ? "lfu" : "lru", split, nocache, bench);

    Engine eng;
    eng.dec.pager_slots = slots;
    eng.dec.pager.policy = policy;
    eng.dec.pager.read_split = split;
    eng.dec.pager.nocache = nocache != 0;
    std::string err;
    const double t0 = now_s();
    if (!eng.load(D + "/model", [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"shaders"].UTF8String, 4,
                  &err)) {
        emit("{\"event\":\"error\",\"msg\":%s}\n", jstr(err).c_str());
        return;
    }
    Mem m1 = mem();
    emit("{\"event\":\"loaded\",\"load_s\":%.2f,\"wall_s\":%.2f,\"pipelines\":%zu,\"cache_mb\":%.0f,\"slot_bytes\":%llu,"
         "\"foot_mb\":%.1f,\"peak_mb\":%.1f,\"avail_mb\":%.0f}\n",
         eng.load_s, now_s() - t0, eng.gpu.ps.size(), eng.dec.pager.cache_bytes() / 1048576.0,
         (unsigned long long) eng.dec.pager.block, m1.foot_mb, m1.peak_mb, m1.avail_mb);

    NSString * jobs = [NSString stringWithContentsOfFile:[doc stringByAppendingPathComponent:@"jobs.tsv"]
                                                encoding:NSUTF8StringEncoding error:nil];
    const std::string sys = Engine::build_system({}, "");
    int njob = 0;
    for (NSString * line in [jobs componentsSeparatedByString:@"\n"]) {
        NSArray<NSString *> * f = [line componentsSeparatedByString:@"\t"];
        if (f.count < 3 || njob++ >= nclips) continue;
        const std::string name = f[0].UTF8String, wavp = D + "/" + f[1].UTF8String, draft = f[2].UTF8String;
        std::vector<float> wav;
        if (!load_wav(wavp, wav, &err)) { emit("{\"event\":\"error\",\"msg\":%s}\n", jstr(err).c_str()); continue; }
        for (int mode = 0; mode < 2; ++mode) {
            const std::string d = mode ? draft : "";
            std::vector<int> ref;
            for (int i = 0; i <= bench; ++i) {
                eng.dec.pager.st.reset();
                Stats s;
                std::vector<int> ids;
                const std::string text = eng.transcribe(wav, d, sys, 160, 4, &s, &ids);
                const Mem mm = mem();
                const PagerStats & p = eng.dec.pager.st;
                if (i == 0) ref = ids;
                std::string idstr;
                for (size_t k = 0; k < ids.size(); ++k) idstr += (k ? "," : "") + std::to_string(ids[k]);
                emit("{\"event\":\"run\",\"clip\":\"%s\",\"mode\":\"%s\",\"iter\":%d,\"warm\":%s,\"audio_s\":%.2f,"
                     "\"audio_tokens\":%d,\"prompt_tokens\":%d,\"new_tokens\":%d,\"enc_ms\":%.2f,\"prefill_ms\":%.2f,"
                     "\"dec_ms\":%.2f,\"step_ms\":%.2f,\"tok_s\":%.2f,\"total_ms\":%.2f,\"passes\":%d,\"accepted\":%d,"
                     "\"enc_gpu_ms\":%.2f,\"prefill_gpu_ms\":%.2f,\"dec_gpu_ms\":%.2f,\"prefix_hit\":%d,"
                     "\"pager_lookups\":%ld,\"pager_hits\":%ld,\"pager_hit_pct\":%.2f,\"pager_misses\":%ld,"
                     "\"pread_ms\":%.2f,\"pread_max_batch_ms\":%.2f,\"pread_gb\":%.3f,\"pread_gbps\":%.2f,"
                     "\"foot_mb\":%.1f,\"peak_mb\":%.1f,\"avail_mb\":%.0f,\"min_avail_mb\":%.0f,\"same_ids\":%d,"
                     "\"text\":%s,\"ids\":[%s]}\n",
                     name.c_str(), mode ? "spec" : "ar", i, i ? "true" : "false", s.audio_s, s.n_aud, s.prompt_tokens,
                     s.new_tokens, s.enc_ms, s.prefill_ms, s.dec_ms, s.step_ms(),
                     s.dec_ms > 0 ? s.new_tokens * 1e3 / s.dec_ms : 0, s.total_ms, s.passes, s.accepted, s.enc_gpu_ms,
                     s.prefill_gpu_ms, s.dec_gpu_ms, (int) s.prefix_hit, p.lookups, p.hits, p.hit_rate(), p.misses,
                     p.read_ms, p.max_batch_ms, p.bytes / 1e9, p.read_ms > 0 ? p.bytes / 1e6 / p.read_ms : 0, mm.foot_mb,
                     mm.peak_mb, mm.avail_mb, g_min_avail / 1048576.0, (int) (ids == ref), jstr(text).c_str(),
                     idstr.c_str());
            }
        }
    }
    const Mem mf = mem();
    emit("{\"event\":\"done\",\"foot_mb\":%.1f,\"peak_mb\":%.1f,\"min_avail_mb\":%.0f}\n", mf.foot_mb, mf.peak_mb,
         g_min_avail / 1048576.0);
    emit("PHONON_IOS_DONE\n");
    fclose(g_out);
}

// iOS 27 traps apps that do not adopt the UIScene lifecycle, so the window comes from a scene delegate
@interface AppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation AppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts { return YES; }
- (UISceneConfiguration *)application:(UIApplication *)app
    configurationForConnectingSceneSession:(UISceneSession *)session
                                   options:(UISceneConnectionOptions *)opts {
    UISceneConfiguration * c = [[UISceneConfiguration alloc] initWithName:@"Default" sessionRole:session.role];
    c.delegateClass = NSClassFromString(@"SceneDelegate");
    return c;
}
@end

@interface SceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(strong, nonatomic) UIWindow * window;
@end

@implementation SceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)opts {
    static bool started = false;
    if (started) return;
    started = true;
    UIApplication * app = UIApplication.sharedApplication;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *) scene];
    UIViewController * vc = [UIViewController new];
    vc.view.backgroundColor = UIColor.blackColor;
    UILabel * l = [[UILabel alloc] initWithFrame:vc.view.bounds];
    l.text = @"phonon v6 engine: running benchmark...";
    l.textColor = UIColor.whiteColor;
    l.textAlignment = NSTextAlignmentCenter;
    [vc.view addSubview:l];
    self.window.rootViewController = vc;
    [self.window makeKeyAndVisible];
    app.idleTimerDisabled = YES;  // the GPU stops serving a backgrounded or locked app
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool { run_all(); }
        exit(0);
    });
}
@end

int main(int argc, char * argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([AppDelegate class]));
    }
}
