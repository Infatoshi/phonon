// phonon_cuda: WAV decoding + 16 kHz mono conversion, bit-exact with anvil_server.py
// (soundfile/libsndfile float32 read -> numpy mean(axis=1) -> np.interp(np.linspace(...)) resample).
#pragma once
#include <string>
#include <vector>

namespace ph {

// RIFF/RIFX WAVE: PCM u8/s16/s24/s32, IEEE float32/float64, WAVE_FORMAT_EXTENSIBLE (PCM/float subformat).
// Returns false with `err` set for anything else (FLAC, RF64, A-law, ...).
bool decode_audio_bytes(const std::string& raw, std::vector<float>& out, std::string& err);

// Raw little-endian int16 PCM at sample rate `sr` (== np.frombuffer(raw, "<i2") / 32768 -> to_16k_mono).
bool decode_pcm16(const std::string& raw, int sr, std::vector<float>& out, std::string& err);
// Convenience form: returns an empty vector on error (odd byte count, sr <= 0).
std::vector<float> decode_pcm16(const std::string& raw, int sr);

// to_16k_mono on interleaved float32 frames (channels >= 1). Python: mean over channels (float32 pairwise
// sum, float64 divide, float32 store) then np.interp resample to 16 kHz when sr != 16000.
bool to_16k_mono(const float* interleaved, size_t frames, int channels, int sr, std::vector<float>& out,
                 std::string& err);

}  // namespace ph
