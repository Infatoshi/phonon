// phonon_android audio front end: WAV -> 16 kHz mono, NEON log-mel on the big core, Qwen3-ASR audio tower +
// multi_modal_projector + AudioProjector on the GPU. The tower's 635 MB of weights are loaded per encode and freed
// right after (load -> encode -> release), so they never count against the decode-time RSS.
#pragma once
#include "decoder.hpp"

namespace pa {

bool load_wav(const std::string & path, std::vector<float> & out, std::string * err);
int post_cnn_len(int n);
// log-mel (128, Tm) row-major, exactly Qwen3ASRFeatureExtractor (n_fft 400, hop 160, Slaney, log10, max-8)
std::vector<float> log_mel(const std::vector<float> & wav, int * n_frames);

struct EncStats { double mel_ms = 0, load_ms = 0, gpu_ms = 0, wall_ms = 0; size_t tower_bytes = 0; };

struct AudioTower {
    std::string dir;
    void init(const std::string & model_dir) { dir = model_dir; }
    // encodes wav; writes the decoder's audio rows (N, 2304) at dec.o_aud; returns N
    int encode(Gpu & g, Decoder & dec, const std::vector<float> & wav, EncStats * es, std::vector<float> * mel_out = nullptr);
};

}  // namespace pa
