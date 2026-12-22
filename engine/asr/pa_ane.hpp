// macOS 14+ Core ML Neural Engine encoder runtime for pa.mm.
// Compiles static-bucket 4D channels-first Parakeet FastConformer + joint.enc graphs on-device
// with MLComputeUnitsCPUAndNeuralEngine, persistent .mlmodelc caching, and idle-trim / prewarm hooks.
#pragma once

#ifdef __APPLE__

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include "pa_ane_a8.hpp"
#include "pa_ane_mil.hpp"

#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace pa_ane {

class AneEncoder {
public:
    bool enabled() const { return enabled_; }
    bool verbose() const { return verbose_; }
    WeightMode weight_mode() const { return weight_mode_; }
    const std::string & mode_label() const { return mode_label_; }
    bool use_int8() const { return weight_mode_ == WeightMode::Int8; }
    uint32_t last_bucket() const { return last_bucket_; }

    bool init(const std::string & wpath, void * wptr, size_t wsize, bool wptr_file_backed,
              const std::map<std::string, uint32_t> & woff, uint32_t max_frames,
              bool serve_mode, int explicit_bucket, bool has_metal_only_flags) {
        verbose_ = getenv("PA_VERBOSE") != nullptr && atoi(getenv("PA_VERBOSE")) != 0;
        const AneMode mode = parse_ane_mode(getenv("PA_ANE"), has_metal_only_flags);
        char brand[128] = {};
        size_t brand_len = sizeof(brand) - 1;
        sysctlbyname("machdep.cpu.brand_string", brand, &brand_len, nullptr, 0);
        const bool fast_int8 = has_fast_int8_ane(brand);
        auto_ = mode == AneMode::Auto;
        enabled_ = mode != AneMode::Off && wptr && wsize > 0 &&
                   (!auto_ || (fast_int8 && max_frames >= kAutoMinFrames));
        if (!enabled_) return false;
        const NSOperatingSystemVersion osv = NSProcessInfo.processInfo.operatingSystemVersion;
        macos_major_ = (int) osv.majorVersion;
        os_ver_ = macos_version_string(osv);
        const unsigned long long phys_mem = NSProcessInfo.processInfo.physicalMemory;
        // Chips without the int8 path fall back to FP16, or INT8 weights below 24 GB.
        const WeightMode dflt = fast_int8 ? WeightMode::A8W8
                              : phys_mem < (24ULL << 30) ? WeightMode::Int8 : WeightMode::Fp16;
        weight_mode_ = parse_weight_mode(getenv("PA_ANE_WEIGHTS"), getenv("PA_ANE_FP16"), dflt);
        lut_group_ = parse_lut_group(getenv("PA_ANE_LUT_GROUP"));
        weight_fp_ = compute_weight_fp(wptr, wsize);
        if (weight_mode_ == WeightMode::A8W8 && weight_fp_ != kA8WeightFp) {
            if (auto_) {
                fprintf(stderr, "pa ane: no int8 activation scales for these weights; staying on Metal\n");
                enabled_ = false;
                return false;
            }
            fprintf(stderr, "pa ane: no int8 activation scales for these weights; using int8 weights only\n");
            weight_mode_ = WeightMode::Int8;
        }
        use_ios18_ = is_lut_mode(weight_mode_) && macos_major_ >= 15 && lut_group_ > 0;
        include_encoder_out_ = !serve_mode;
        mode_label_ = weight_mode_name(weight_mode_);
        if (use_ios18_) mode_label_ += "g" + std::to_string(lut_group_);

        const bool sync_init = !serve_mode || parse_bool_env(getenv("PA_ANE_SYNC"), false);

        std::vector<uint32_t> bts = parse_ane_buckets(getenv("PA_ANE_BUCKETS"), serve_mode ? max_frames : 1024u, mode);
        if (!serve_mode) {
            // CLI single-shot: compile/load only the single bucket covering this clip.
            uint32_t chosen = 0;
            if (explicit_bucket > 0 && (uint32_t) explicit_bucket >= std::max<uint32_t>(max_frames, 32u) &&
                (uint32_t) explicit_bucket <= 1024u) {
                chosen = (uint32_t) explicit_bucket;
            } else {
                const int idx = select_bucket(bts, max_frames);
                if (idx >= 0) chosen = bts[(size_t) idx];
            }
            bts.clear();
            if (chosen >= 32u) bts.push_back(chosen);
        }
        if (bts.empty()) {
            enabled_ = false;
            return false;
        }

        wpath_ = wpath;
        wptr_ = wptr;
        wsize_ = wsize;
        wptr_file_backed_ = wptr_file_backed;
        woff_ = woff;
        max_resident_ = phys_mem <= (10ULL << 30) ? 1u : 2u;
        if (const char * mr = getenv("PA_ANE_MAX_RESIDENT")) {
            const int v = atoi(mr);
            if (v >= 1 && v <= 4) max_resident_ = (uint32_t) v;
        }

        buckets_.clear();
        buckets_.reserve(bts.size());
        for (uint32_t tb : bts) {
            Bucket b;
            b.Tb = tb;
            b.cache_path = cache_model_name(wpath_, weight_mode_, lut_group_, use_ios18_, include_encoder_out_,
                                            tb, weight_fp_, os_ver_);
            b.compiled = is_valid_mlmodelc(b.cache_path);
            if (!b.compiled) {
                const std::string fb = fallback_cache_path(tb);
                if (is_valid_mlmodelc(fb)) {
                    b.cache_path = fb;
                    b.compiled = true;
                }
            }
            buckets_.push_back(std::move(b));
        }

        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        bg_queue_ = dispatch_queue_create("com.infatoshi.phonon.pa.ane", attr);
        bg_group_ = dispatch_group_create();

        if (sync_init) {
            prepare_all_buckets(/*load_models=*/true);
            if (parse_bool_env(getenv("PA_ANE_PLAN"), false))
                for (const Bucket & b : buckets_)
                    if (b.compiled && !b.failed) print_compute_plan(b.cache_path);
            return has_any_ready();
        }
        start_background_prepare();
        return true;
    }

    bool has_any_ready() const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Bucket & b : buckets_)
            if (b.compiled && !b.failed) return true;
        return false;
    }

    // Non-blocking check: returns true only when a bucket covering Tv is already compiled on disk.
    // While first-launch compilation is still in progress, pa.mm stays on Metal with zero stall.
    bool can_run(uint32_t Tv) const {
        if (!enabled_ || Tv == 0 || (auto_ && Tv < kAutoMinFrames)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int idx = pick_bucket_locked(Tv);
        return idx >= 0 && buckets_[(size_t) idx].compiled && !buckets_[(size_t) idx].failed;
    }

    // Run Parakeet encoder (+ joint.enc) on ANE. Writes [Tv][640] to out_E (and optional [Tv][1024] to out_X).
    // Returns false on any error or non-finite output so pa.mm falls back transparently to Metal.
    bool run(const float * mel_f32, uint32_t Tm, uint32_t Tv, float * out_E, float * out_X,
             double & enc_ms, double & pack_ms) {
        if (!enabled_ || !mel_f32 || !out_E || Tm == 0 || Tv == 0) return false;
        const double t_start = steady_now();

        int idx = -1;
        std::string load_path;
        uint32_t Tb = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            trimmed_ = false;
            idx = pick_bucket_locked(Tv);
            if (idx < 0) return false;
            Bucket & b = buckets_[(size_t) idx];
            if (!b.compiled || b.failed) return false;
            Tb = b.Tb;
            if (!b.model) load_path = b.cache_path;
        }

        // Load cached .mlmodelc outside the mutex if it was unloaded (after idle trim or LRU eviction).
        if (!load_path.empty()) {
            LoadedBucket loaded;
            if (!load_model_and_io(load_path, Tb, loaded)) {
                std::lock_guard<std::mutex> lk(mu_);
                buckets_[(size_t) idx].failed = true;
                return false;
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_relaxed)) return false;
            install_loaded_locked((size_t) idx, loaded);
        }

        @autoreleasepool {
            std::lock_guard<std::mutex> lk(mu_);
            Bucket & b = buckets_[(size_t) idx];
            if (!b.model || b.failed) return false;
            b.last_used = ++use_clock_;

            const uint32_t Tmb = 8 * b.Tb;
            if (!write_inputs(b, mel_f32, Tm, Tmb, b.Tb)) return false;
            const double t_pred0 = steady_now();
            NSError * err = nil;
            id<MLFeatureProvider> out = [b.model predictionFromFeatures:b.feat_in options:b.pred_opts error:&err];
            if (!out && b.pred_opts.outputBackings.count > 0) {
                // Retry once without outputBackings if Core ML rejects surface backings on this OS.
                err = nil;
                b.pred_opts.outputBackings = @{};
                out = [b.model predictionFromFeatures:b.feat_in options:b.pred_opts error:&err];
            }
            const double t_pred1 = steady_now();
            if (!out) {
                if (!pred_err_logged_) {
                    pred_err_logged_ = true;
                    fprintf(stderr, "pa ane: prediction failed (falling back to Metal): %s\n",
                            err ? err.localizedDescription.UTF8String : "unknown");
                }
                b.failed = true;
                unload_bucket_locked(b);
                return false;
            }
            MLMultiArray * arrE = [out featureValueForName:@"joint_enc"].multiArrayValue;
            if (!arrE || !read_output_4d(arrE, Tv, cfg_.HDd, out_E)) {
                if (!nan_err_logged_) {
                    nan_err_logged_ = true;
                    fprintf(stderr, "pa ane: non-finite or invalid joint_enc output; falling back to Metal\n");
                }
                return false;
            }
            if (out_X && include_encoder_out_) {
                MLMultiArray * arrX = [out featureValueForName:@"encoder_out"].multiArrayValue;
                if (!arrX || !read_output_4d(arrX, Tv, cfg_.D, out_X)) {
                    if (!nan_err_logged_) {
                        nan_err_logged_ = true;
                        fprintf(stderr, "pa ane: non-finite or invalid encoder_out output; falling back to Metal\n");
                    }
                    return false;
                }
            }
            const double t_end = steady_now();
            pack_ms = ((t_pred0 - t_start) + (t_end - t_pred1)) * 1e3;
            enc_ms = (t_pred1 - t_pred0) * 1e3;
            last_bucket_ = b.Tb;
            return true;
        }
    }

    // Idle trim (opcode 0xFFFFFFFD): release loaded MLModel and IOSurface buffers so idle ANE RAM returns to 0.
    void trim() {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(mu_);
        trimmed_ = true;
        for (Bucket & b : buckets_) unload_bucket_locked(b);
        release_logmel_scratch();
    }

    // Key-down prewarm (opcode 0xFFFFFFFC): reload the smallest cached bucket and run a wake ping asynchronously
    // so ANE wakes past its 5-6 s power-gating cliff while the user speaks without blocking 0xFFFFFFFC.
    // Returns true if ANE serves short windows (telling pa.mm not to MADV_WILLNEED Metal encoder weights).
    bool prewarm_async() {
        if (!enabled_) return false;
        int target_idx = -1;
        std::string load_path;
        uint32_t Tb = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            trimmed_ = false;
            for (size_t i = 0; i < buckets_.size(); ++i) {
                if (buckets_[i].compiled && !buckets_[i].failed) {
                    target_idx = (int) i;
                    load_path = buckets_[i].cache_path;
                    Tb = buckets_[i].Tb;
                    break;
                }
            }
        }
        if (target_idx < 0) return false;
        if (!bg_queue_ || !bg_group_) return !auto_;
        dispatch_group_async(bg_group_, bg_queue_, ^{ @autoreleasepool {
            if (stop_.load(std::memory_order_relaxed)) return;
            bool need_load = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (trimmed_ || buckets_[(size_t) target_idx].failed) return;
                need_load = (buckets_[(size_t) target_idx].model == nil);
            }
            if (need_load) {
                LoadedBucket loaded;
                if (!load_model_and_io(load_path, Tb, loaded)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    buckets_[(size_t) target_idx].failed = true;
                    return;
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_.load(std::memory_order_relaxed) || trimmed_) return;
                install_loaded_locked((size_t) target_idx, loaded);
            }
            // Fire one tiny dummy prediction to wake ANE hardware past power-gating before key-up.
            std::lock_guard<std::mutex> lk(mu_);
            Bucket & b = buckets_[(size_t) target_idx];
            if (!b.model || trimmed_ || stop_.load(std::memory_order_relaxed)) return;
            std::vector<float> zmel(128, 0.f);
            if (write_inputs(b, zmel.data(), 1, 8 * b.Tb, b.Tb)) {
                NSError * err = nil;
                (void) [b.model predictionFromFeatures:b.feat_in options:b.pred_opts error:&err];
            }
        } });
        return !auto_;
    }

    // Return true if background Core ML work is still busy past the short grace period (caller may _exit(0)).
    bool shutdown() {
        stop_.store(true, std::memory_order_relaxed);
        if (!bg_group_) return false;
        const dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, 150LL * NSEC_PER_MSEC);
        if (dispatch_group_wait(bg_group_, deadline) != 0) {
            return true;  // Core ML XPC compiler still running; fast-exit avoids hanging quit.
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (Bucket & b : buckets_) unload_bucket_locked(b);
        return false;
    }

private:
    struct LoadedBucket {
        MLModel * model = nil;
        MLMultiArray * arr_mel = nil;
        MLMultiArray * arr_mask1 = nil;
        MLMultiArray * arr_mask2 = nil;
        MLMultiArray * arr_mask_enc = nil;
        MLMultiArray * arr_att_bias = nil;
        MLMultiArray * arr_out_E = nil;
        MLMultiArray * arr_out_X = nil;
        MLDictionaryFeatureProvider * feat_in = nil;
        MLPredictionOptions * pred_opts = nil;
    };

    struct Bucket {
        uint32_t Tb = 0;
        std::string cache_path;
        bool compiled = false;
        bool failed = false;
        uint64_t last_used = 0;
        uint32_t last_Tm = UINT32_MAX;
        MLModel * model = nil;
        MLMultiArray * arr_mel = nil;
        MLMultiArray * arr_mask1 = nil;
        MLMultiArray * arr_mask2 = nil;
        MLMultiArray * arr_mask_enc = nil;
        MLMultiArray * arr_att_bias = nil;
        MLMultiArray * arr_out_E = nil;
        MLMultiArray * arr_out_X = nil;
        MLDictionaryFeatureProvider * feat_in = nil;
        MLPredictionOptions * pred_opts = nil;
    };

    static double steady_now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static uint64_t compute_weight_fp(const void * ptr, size_t len) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void * p, size_t n) {
            const uint8_t * u = (const uint8_t *) p;
            for (size_t i = 0; i < n; ++i) { h ^= (uint64_t) u[i]; h *= 1099511628211ULL; }
        };
        mix(&len, sizeof(len));
        const size_t chunk = std::min<size_t>(4096, len);
        if (chunk > 0) {
            const uint8_t * b = (const uint8_t *) ptr;
            mix(b, chunk);
            if (len > chunk) {
                const size_t last = len - chunk;
                mix(b + last / 3, chunk);
                mix(b + (last * 2) / 3, chunk);
                mix(b + last, chunk);
            }
        }
        return h;
    }

    static std::string macos_version_string(const NSOperatingSystemVersion & v) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%ld.%ld.%ld", (long) v.majorVersion, (long) v.minorVersion, (long) v.patchVersion);
        return std::string(buf);
    }

    static bool is_valid_mlmodelc(const std::string & path) {
        struct stat st;
        const std::string probe = path + "/coremldata.bin";
        return stat(probe.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    }

    std::string fallback_cache_path(uint32_t Tb) const {
        NSString * tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:@"phonon-ane-cache"];
        const size_t slash = wpath_.find_last_of('/');
        const std::string base = (slash == std::string::npos) ? wpath_ : wpath_.substr(slash + 1);
        const std::string dir = std::string(tmp.UTF8String);
        return cache_model_name(dir + "/" + base, weight_mode_, lut_group_, use_ios18_, include_encoder_out_,
                                Tb, weight_fp_, os_ver_);
    }

    int pick_bucket_locked(uint32_t Tv) const {
        for (size_t i = 0; i < buckets_.size(); ++i)
            if (buckets_[i].Tb >= Tv) return (int) i;
        return -1;
    }

    void unload_bucket_locked(Bucket & b) {
        b.model = nil;
        b.arr_mel = nil;
        b.arr_mask1 = nil;
        b.arr_mask2 = nil;
        b.arr_mask_enc = nil;
        b.arr_att_bias = nil;
        b.arr_out_E = nil;
        b.arr_out_X = nil;
        b.feat_in = nil;
        b.pred_opts = nil;
        b.last_Tm = UINT32_MAX;
    }

    void install_loaded_locked(size_t idx, LoadedBucket & ld) {
        // Enforce max_resident_ (1 on <=10 GB Macs, 2 on 16+ GB Macs) via LRU.
        uint32_t resident = 0;
        for (size_t i = 0; i < buckets_.size(); ++i)
            if (i != idx && buckets_[i].model != nil) ++resident;
        while (resident >= max_resident_) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < buckets_.size(); ++i) {
                if (i == idx || buckets_[i].model == nil) continue;
                if (buckets_[i].last_used <= oldest) {
                    oldest = buckets_[i].last_used;
                    victim = (int) i;
                }
            }
            if (victim < 0) break;
            unload_bucket_locked(buckets_[(size_t) victim]);
            --resident;
        }
        Bucket & b = buckets_[idx];
        b.model = ld.model;
        b.arr_mel = ld.arr_mel;
        b.arr_mask1 = ld.arr_mask1;
        b.arr_mask2 = ld.arr_mask2;
        b.arr_mask_enc = ld.arr_mask_enc;
        b.arr_att_bias = ld.arr_att_bias;
        b.arr_out_E = ld.arr_out_E;
        b.arr_out_X = ld.arr_out_X;
        b.feat_in = ld.feat_in;
        b.pred_opts = ld.pred_opts;
        b.last_Tm = UINT32_MAX;
        b.last_used = ++use_clock_;
    }

    static MLMultiArray * make_surface_f16(NSArray<NSNumber *> * shape, size_t width, size_t height) {
        CVPixelBufferRef pb = nullptr;
        NSDictionary * attrs = @{ (__bridge NSString *) kCVPixelBufferIOSurfacePropertiesKey : @{} };
        const CVReturn rc = CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                                kCVPixelFormatType_OneComponent16Half,
                                                (__bridge CFDictionaryRef) attrs, &pb);
        if (rc == kCVReturnSuccess && pb != nullptr) {
            MLMultiArray * arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
            CVPixelBufferRelease(pb);
            if (arr) return arr;
        }
        NSError * err = nil;
        return [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&err];
    }

    static MLMultiArray * make_array_f16(NSArray<NSNumber *> * shape) {
        NSError * err = nil;
        return [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&err];
    }

    bool load_model_and_io(const std::string & modelc_path, uint32_t Tb, LoadedBucket & out) const {
        @autoreleasepool {
            const double t0 = steady_now();
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:modelc_path.c_str()]];
            MLModelConfiguration * mcfg = [MLModelConfiguration new];
            mcfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            NSError * err = nil;
            MLModel * mdl = [MLModel modelWithContentsOfURL:url configuration:mcfg error:&err];
            if (!mdl) {
                fprintf(stderr, "pa ane: failed to load %s: %s\n", modelc_path.c_str(),
                        err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }
            const uint32_t Tmb = 8 * Tb, T1 = 4 * Tb, T2 = 2 * Tb;
            // Channels-first 4D shapes with time on W (>= 32 FP16 = 64B ANE DMA row alignment).
            MLMultiArray * arr_mel = make_surface_f16(@[ @1, @1, @(cfg_.F0), @(Tmb) ], Tmb, cfg_.F0);
            MLMultiArray * arr_m1 = make_array_f16(@[ @1, @1, @1, @(T1) ]);
            MLMultiArray * arr_m2 = make_array_f16(@[ @1, @1, @1, @(T2) ]);
            MLMultiArray * arr_me = make_array_f16(@[ @1, @1, @1, @(Tb) ]);
            MLMultiArray * arr_ab = make_array_f16(@[ @1, @1, @1, @(Tb) ]);
            MLMultiArray * arr_E = make_surface_f16(@[ @1, @(cfg_.HDd), @1, @(Tb) ], Tb, cfg_.HDd);
            MLMultiArray * arr_X = include_encoder_out_
                ? make_surface_f16(@[ @1, @(cfg_.D), @1, @(Tb) ], Tb, cfg_.D)
                : nil;
            if (!arr_mel || !arr_m1 || !arr_m2 || !arr_me || !arr_ab || !arr_E || (include_encoder_out_ && !arr_X))
                return false;
            NSDictionary * dict = @{
                @"mel" : [MLFeatureValue featureValueWithMultiArray:arr_mel],
                @"mask1" : [MLFeatureValue featureValueWithMultiArray:arr_m1],
                @"mask2" : [MLFeatureValue featureValueWithMultiArray:arr_m2],
                @"mask_enc" : [MLFeatureValue featureValueWithMultiArray:arr_me],
                @"att_bias" : [MLFeatureValue featureValueWithMultiArray:arr_ab],
            };
            MLDictionaryFeatureProvider * feat_in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
            if (!feat_in) return false;
            MLPredictionOptions * opts = [MLPredictionOptions new];
            opts.outputBackings = include_encoder_out_
                ? @{ @"joint_enc" : arr_E, @"encoder_out" : arr_X }
                : @{ @"joint_enc" : arr_E };

            out.model = mdl;
            out.arr_mel = arr_mel;
            out.arr_mask1 = arr_m1;
            out.arr_mask2 = arr_m2;
            out.arr_mask_enc = arr_me;
            out.arr_att_bias = arr_ab;
            out.arr_out_E = arr_E;
            out.arr_out_X = arr_X;
            out.feat_in = feat_in;
            out.pred_opts = opts;
            if (verbose_)
                fprintf(stderr, "pa ane: loaded bucket %u (%s) in %.0f ms\n", Tb, mode_label_.c_str(),
                        (steady_now() - t0) * 1e3);
            return true;
        }
    }

    bool write_inputs(Bucket & b, const float * mel_f32, uint32_t Tm, uint32_t Tmb, uint32_t Tb) const {
        const uint32_t f0 = cfg_.F0;
        [b.arr_mel getMutableBytesWithHandler:^(void * ptr, NSInteger /*sz*/, NSArray<NSNumber *> * strides) {
            const size_t fstride = (size_t) strides[2].unsignedLongLongValue;
            const size_t tstride = (size_t) strides[3].unsignedLongLongValue;
            pack_mel_f16_cf(mel_f32, Tm, Tmb, f0, (uint16_t *) ptr, fstride, tstride);
        }];
        if (b.last_Tm == Tm) return true;
        const uint32_t V1 = sub_len(Tm), V2 = sub_len(V1), Tv = sub_len(V2);
        const uint32_t T1 = 4 * Tb, T2 = 2 * Tb;
        const uint16_t one = f32_to_f16(1.f), zero = 0u, neg_inf = f32_to_f16(-1e4f);
        [b.arr_mask1 getMutableBytesWithHandler:^(void * ptr, NSInteger /*sz*/, NSArray<NSNumber *> * strides) {
            const size_t st = (size_t) strides[3].unsignedLongLongValue;
            uint16_t * p = (uint16_t *) ptr;
            for (uint32_t t = 0; t < T1; ++t) p[(size_t) t * st] = t < V1 ? one : zero;
        }];
        [b.arr_mask2 getMutableBytesWithHandler:^(void * ptr, NSInteger /*sz*/, NSArray<NSNumber *> * strides) {
            const size_t st = (size_t) strides[3].unsignedLongLongValue;
            uint16_t * p = (uint16_t *) ptr;
            for (uint32_t t = 0; t < T2; ++t) p[(size_t) t * st] = t < V2 ? one : zero;
        }];
        [b.arr_mask_enc getMutableBytesWithHandler:^(void * ptr, NSInteger /*sz*/, NSArray<NSNumber *> * strides) {
            const size_t st = (size_t) strides[3].unsignedLongLongValue;
            uint16_t * p = (uint16_t *) ptr;
            for (uint32_t t = 0; t < Tb; ++t) p[(size_t) t * st] = t < Tv ? one : zero;
        }];
        [b.arr_att_bias getMutableBytesWithHandler:^(void * ptr, NSInteger /*sz*/, NSArray<NSNumber *> * strides) {
            const size_t st = (size_t) strides[3].unsignedLongLongValue;
            uint16_t * p = (uint16_t *) ptr;
            for (uint32_t t = 0; t < Tb; ++t) p[(size_t) t * st] = t < Tv ? zero : neg_inf;
        }];
        b.last_Tm = Tm;
        return true;
    }

    static bool read_output_4d(MLMultiArray * arr, uint32_t Tv, uint32_t cols, float * dst) {
        NSArray<NSNumber *> * strides = arr.strides;
        if (strides.count < 4) return false;
        const size_t cstride = (size_t) strides[1].unsignedLongLongValue;
        const size_t tstride = (size_t) strides[3].unsignedLongLongValue;
        const MLMultiArrayDataType dt = arr.dataType;
        __block bool ok = false;
        [arr getBytesWithHandler:^(const void * bytes, NSInteger /*sz*/) {
            if (dt == MLMultiArrayDataTypeFloat16) {
                ok = unpack_cf_f16_to_f32_checked((const uint16_t *) bytes, Tv, cols, cstride, tstride, dst);
            } else if (dt == MLMultiArrayDataTypeFloat32) {
                ok = unpack_cf_f32_checked((const float *) bytes, Tv, cols, cstride, tstride, dst);
            }
        }];
        return ok;
    }

    // Remove same-mode caches for other weights or OS builds, and every cache from an older graph version.
    static void prune_stale_caches(const std::string & final_path, const std::string & prefix) {
        @autoreleasepool {
            NSFileManager * fm = NSFileManager.defaultManager;
            NSString * full = [NSString stringWithUTF8String:final_path.c_str()];
            NSString * dir = [full stringByDeletingLastPathComponent];
            NSString * keep = [full lastPathComponent];
            NSString * pfx = [NSString stringWithUTF8String:prefix.c_str()];
            NSString * any = [pfx substringToIndex:[pfx rangeOfString:@".ane." options:NSBackwardsSearch].location + 5];
            NSString * cur = [NSString stringWithFormat:@".%s", kAneCacheVersion];
            NSArray<NSString *> * entries = [fm contentsOfDirectoryAtPath:dir error:nil];
            for (NSString * name in entries) {
                if ([name isEqualToString:keep]) continue;
                if (![name hasPrefix:any] || ![name hasSuffix:@".mlmodelc"]) continue;
                const bool current = [name containsString:[cur stringByAppendingString:@"."]] ||
                                     [name containsString:[cur stringByAppendingString:@"x."]];
                if ([name hasPrefix:pfx] || !current) {
                    [fm removeItemAtPath:[dir stringByAppendingPathComponent:name] error:nil];
                }
            }
        }
    }

    bool compile_bucket_to_disk(uint32_t Tb, std::string & io_cache_path) const {
        if (is_valid_mlmodelc(io_cache_path)) return true;
        @autoreleasepool {
            const double t0 = steady_now();
            NSFileManager * fm = NSFileManager.defaultManager;
            std::string dst_path = io_cache_path;
            const auto parent_of = [](const std::string & p) {
                const size_t s = p.find_last_of('/');
                return s == std::string::npos ? std::string(".") : p.substr(0, s);
            };
            std::string cache_dir = parent_of(dst_path);
            const std::string uniq = std::to_string((long) getpid()) + "." + std::to_string((unsigned) arc4random());
            std::string pkg_dir = cache_dir + "/.pa-ane-pkg." + uniq + ".mlpackage";
            if (!build_parakeet_mlpackage(pkg_dir, (const uint16_t *) wptr_, woff_, Tb, weight_mode_,
                                          include_encoder_out_, lut_group_, use_ios18_, cfg_, &stop_, kA8Scales)) {
                [fm removeItemAtPath:[NSString stringWithUTF8String:pkg_dir.c_str()] error:nil];
                if (stop_.load(std::memory_order_relaxed)) return false;
                // Retry in writable temporary cache if the model weights directory is read-only.
                dst_path = fallback_cache_path(Tb);
                cache_dir = parent_of(dst_path);
                if (!mkdir_p(cache_dir)) return false;
                pkg_dir = cache_dir + "/.pa-ane-pkg." + uniq + ".mlpackage";
                if (!build_parakeet_mlpackage(pkg_dir, (const uint16_t *) wptr_, woff_, Tb, weight_mode_,
                                              include_encoder_out_, lut_group_, use_ios18_, cfg_, &stop_, kA8Scales)) {
                    [fm removeItemAtPath:[NSString stringWithUTF8String:pkg_dir.c_str()] error:nil];
                    return false;
                }
            }

            NSURL * pkg_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:pkg_dir.c_str()]];
            __block NSURL * compiled_url = nil;
            __block NSError * compile_err = nil;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [MLModel compileModelAtURL:pkg_url completionHandler:^(NSURL * _Nullable url, NSError * _Nullable err) {
                compiled_url = url;
                compile_err = err;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            [fm removeItemAtURL:pkg_url error:nil];

            if (!compiled_url) {
                fprintf(stderr, "pa ane: compile bucket %u (%s) failed: %s\n", Tb, mode_label_.c_str(),
                        compile_err ? compile_err.localizedDescription.UTF8String : "unknown");
                return false;
            }

            // Stage into cache_dir so rename() into dst_path is atomic on the same filesystem.
            const std::string staged = dst_path + ".tmp." + uniq;
            NSURL * staged_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:staged.c_str()]];
            NSError * io_err = nil;
            BOOL moved = [fm moveItemAtURL:compiled_url toURL:staged_url error:&io_err];
            if (!moved) {
                io_err = nil;
                moved = [fm copyItemAtURL:compiled_url toURL:staged_url error:&io_err];
                [fm removeItemAtURL:compiled_url error:nil];
            }
            if (!moved) {
                [fm removeItemAtURL:staged_url error:nil];
                fprintf(stderr, "pa ane: cache stage failed: %s\n",
                        io_err ? io_err.localizedDescription.UTF8String : "unknown");
                return false;
            }
            if (rename(staged.c_str(), dst_path.c_str()) != 0) {
                [fm removeItemAtURL:staged_url error:nil];
                if (!is_valid_mlmodelc(dst_path)) return false;
            }
            io_cache_path = dst_path;
            const size_t slash = dst_path.find_last_of('/');
            const std::string fname = slash == std::string::npos ? dst_path : dst_path.substr(slash + 1);
            const std::string tag = ".ane." + mode_label_ + ".b" + std::to_string(Tb) + "." + kAneCacheVersion +
                                    (include_encoder_out_ ? "x." : ".");
            const size_t pos = fname.find(tag);
            if (pos != std::string::npos) prune_stale_caches(dst_path, fname.substr(0, pos + tag.size()));
            fprintf(stderr, "pa ane: compiled bucket %u (%s) in %.1f s -> %s\n", Tb,
                    mode_label_.c_str(), steady_now() - t0, dst_path.c_str());
            return true;
        }
    }

    // PA_ANE_PLAN=1 (CLI only): print the device Core ML picks per op type, exposing any CPU fallback in the graph.
    static void print_compute_plan(const std::string & path) {
#if __has_include(<CoreML/MLComputePlan.h>)
        if (@available(macOS 14.4, *)) {
            @autoreleasepool {
                MLModelConfiguration * mc = [[MLModelConfiguration alloc] init];
                mc.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                __block MLComputePlan * plan = nil;
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [MLComputePlan loadContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]]
                                   configuration:mc
                               completionHandler:^(MLComputePlan * _Nullable p, NSError * _Nullable /*err*/) {
                    plan = p;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                MLModelStructureProgramFunction * fn = plan.modelStructure.program.functions[@"main"];
                if (!fn) { fprintf(stderr, "pa ane: compute plan unavailable\n"); return; }
                std::map<std::string, std::pair<int, double>> by_op;  // "device op" -> count, estimated cost share
                for (MLModelStructureProgramOperation * op in fn.block.operations) {
                    MLComputePlanDeviceUsage * use = [plan computeDeviceUsageForMLProgramOperation:op];
                    if (!use) continue;  // constants
                    id dev = use.preferredComputeDevice;
                    const char * d = [dev isKindOfClass:MLNeuralEngineComputeDevice.class] ? "ANE"
                                   : [dev isKindOfClass:MLCPUComputeDevice.class] ? "CPU" : "GPU";
                    MLComputePlanCost * cost = [plan estimatedCostOfMLProgramOperation:op];
                    auto & e = by_op[std::string(d) + " " + op.operatorName.UTF8String];
                    e.first += 1;
                    e.second += cost ? cost.weight : 0.0;
                }
                for (const auto & kv : by_op)
                    printf("pa ane plan: %-32s x%-4d cost %5.1f%%\n", kv.first.c_str(), kv.second.first, kv.second.second * 100.0);
            }
            return;
        }
#endif
        fprintf(stderr, "pa ane: PA_ANE_PLAN needs macOS 14.4 or newer\n");
        (void) path;
    }

    void prepare_all_buckets(bool load_models) {
        for (size_t i = 0; i < buckets_.size(); ++i) {
            if (stop_.load(std::memory_order_relaxed)) return;
            uint32_t Tb = 0;
            std::string cpath;
            {
                std::lock_guard<std::mutex> lk(mu_);
                Tb = buckets_[i].Tb;
                cpath = buckets_[i].cache_path;
            }
            if (!compile_bucket_to_disk(Tb, cpath)) {
                std::lock_guard<std::mutex> lk(mu_);
                buckets_[i].failed = true;
                continue;
            }
            bool should_load = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                buckets_[i].cache_path = cpath;
                buckets_[i].compiled = true;
                // Preload up to max_resident_ buckets unless currently idle-trimmed.
                if (load_models && !trimmed_ && buckets_[i].model == nil) {
                    uint32_t resident = 0;
                    for (const Bucket & b : buckets_)
                        if (b.model != nil) ++resident;
                    should_load = resident < max_resident_;
                }
            }
            if (!should_load || stop_.load(std::memory_order_relaxed)) continue;
            LoadedBucket loaded;
            if (!load_model_and_io(cpath, Tb, loaded)) {
                std::lock_guard<std::mutex> lk(mu_);
                buckets_[i].failed = true;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_relaxed) || trimmed_) continue;
            install_loaded_locked(i, loaded);
        }
        // Release clean file-backed Metal encoder pages once all buckets finished reading wptr_. Auto keeps them:
        // Metal still runs every window outside the auto range.
        std::lock_guard<std::mutex> lk(mu_);
        if (wptr_file_backed_ && !auto_ && !advised_dontneed_ && !stop_.load(std::memory_order_relaxed)) {
            bool any_ok = false;
            for (const Bucket & b : buckets_)
                if (b.compiled && !b.failed) { any_ok = true; break; }
            if (any_ok) {
                madvise(wptr_, wsize_, MADV_DONTNEED);
                advised_dontneed_ = true;
            }
        }
    }

    void start_background_prepare() {
        dispatch_group_async(bg_group_, bg_queue_, ^{ @autoreleasepool {
            prepare_all_buckets(/*load_models=*/true);
        } });
    }

    EncoderConfig cfg_;
    bool enabled_ = false;
    bool auto_ = false;
    bool verbose_ = false;
    WeightMode weight_mode_ = WeightMode::Fp16;
    uint32_t lut_group_ = 64;
    int macos_major_ = 14;
    bool use_ios18_ = false;
    bool include_encoder_out_ = true;
    std::string mode_label_ = "fp16";
    bool wptr_file_backed_ = false;
    bool advised_dontneed_ = false;
    bool trimmed_ = false;
    bool pred_err_logged_ = false;
    bool nan_err_logged_ = false;
    uint32_t max_resident_ = 2;
    uint32_t last_bucket_ = 0;
    uint64_t use_clock_ = 0;
    uint64_t weight_fp_ = 0;
    std::string wpath_;
    std::string os_ver_;
    void * wptr_ = nullptr;
    size_t wsize_ = 0;
    std::map<std::string, uint32_t> woff_;
    std::vector<Bucket> buckets_;
    mutable std::mutex mu_;
    std::atomic<bool> stop_{ false };
    dispatch_queue_t bg_queue_ = nil;
    dispatch_group_t bg_group_ = nil;
};

}  // namespace pa_ane

#endif  // __APPLE__
