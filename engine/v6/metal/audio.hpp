// phonon_metal audio front end: WAV -> 16 kHz mono float, log-mel on the GPU, Qwen3-ASR audio tower (3x stride-2
// Conv2d stem, 24-layer windowed Transformer, multi_modal_projector) and the AudioProjector, all in one command
// buffer, writing the decoder's audio rows (N, 2304) straight into the decoder arena.
#pragma once
#include "decoder.hpp"

namespace pm {

// any PCM / float WAV -> mono float32 at 16 kHz (scipy.signal.resample_poly when the rate differs)
bool load_wav(const std::string & path, std::vector<float> & out, std::string * err);
bool decode_wav(const uint8_t * data, size_t n, std::vector<float> & out, std::string * err);

int post_cnn_len(int n);

struct AudioTower {
    Gpu * g = nullptr;
    Decoder * dec = nullptr;
    SafeTensors tw, pj;
    id<MTLBuffer> cbuf = nil;  // window, DFT tables, mel filters, positional table
    uint32_t c_pos = 0;
    // conv2d2 / conv2d3 weights permuted at load from torch (out, in, kh, kw) to tap-major (out, kh, kw, in), so the
    // im2col gather reads contiguous input channels (AM_CONVT)
    id<MTLBuffer> convw = nil;
    uint64_t convw_off[2] = { 0, 0 };

    bool load(Gpu * gpu, Decoder * d, const std::string & dir, std::string * err);
    // encodes mel + tower + projector for wav into E; returns the number of audio rows (written at dec->o_aud)
    int encode(Enc & E, const std::vector<float> & wav);
    // offsets of intermediate results of the last encode (for parity dumps)
    uint32_t o_mel = 0, o_tower = 0, n_frames = 0;
};

}  // namespace pm
