// phonon_cuda: WAV decode + to_16k_mono (see wav.hpp). Built with -ffp-contract=off (mk/host.mk): the
// interpolation must round exactly like numpy's compiled loop (no FMA).
#include "wav.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ph {

namespace {

inline uint32_t rd_u32(const unsigned char* p, bool be) {
  return be ? (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]
            : (uint32_t(p[3]) << 24) | (uint32_t(p[2]) << 16) | (uint32_t(p[1]) << 8) | p[0];
}
inline uint16_t rd_u16(const unsigned char* p, bool be) {
  return be ? uint16_t((p[0] << 8) | p[1]) : uint16_t((p[1] << 8) | p[0]);
}
inline uint64_t rd_u64(const unsigned char* p, bool be) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v |= uint64_t(p[be ? 7 - i : i]) << (8 * i);
  return v;
}

// numpy pairwise_sum (loops_utils.h.src) for float32, unit stride
float pairwise_sum(const float* a, size_t n) {
  if (n < 8) {
    float res = 0.f;
    for (size_t i = 0; i < n; i++) res += a[i];
    return res;
  } else if (n <= 128) {
    float r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    size_t i;
    for (i = 8; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; j++) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
  } else {
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
  }
}

}  // namespace

bool to_16k_mono(const float* x, size_t frames, int channels, int sr, std::vector<float>& out, std::string& err) {
  const int SR = 16000;
  std::vector<float> mono;
  const float* a = x;
  if (channels > 1) {
    // np.mean(axis=1): add.reduce (identity 0 + pairwise sum, float32), then true_divide by intp count
    // computed in float64 and stored to float32 (out=ret, casting='unsafe').
    mono.resize(frames);
    for (size_t i = 0; i < frames; i++) {
      float s = 0.f;
      s += pairwise_sum(x + i * size_t(channels), size_t(channels));
      mono[i] = float(double(s) / double(channels));
    }
    a = mono.data();
  } else if (channels < 1) {
    err = "invalid channel count";
    return false;
  }
  size_t n = frames;
  if (sr == SR) {
    out.assign(a, a + n);
    return true;
  }
  if (sr <= 0) { err = "invalid sample rate"; return false; }
  double nn = std::nearbyint(double(n) * double(SR) / double(sr));  // Python round(): half to even
  if (nn < 0) { err = "Number of samples, -1, must be non-negative."; return false; }
  size_t n_new = size_t(nn);
  out.resize(n_new);
  if (n_new == 0) return true;  // n == 0 always lands here (numpy returns an empty array, no error)
  // np.linspace(0, n-1, n_new) in float64
  double delta = double(n) - 1.0;
  std::vector<double> xs(n_new);
  if (n_new > 1) {
    double div = double(n_new - 1);
    double step = delta / div;
    if (step == 0) {
      for (size_t i = 0; i < n_new; i++) xs[i] = (double(i) / div) * delta;
    } else {
      for (size_t i = 0; i < n_new; i++) xs[i] = double(i) * step;
    }
    for (size_t i = 0; i < n_new; i++) xs[i] += 0.0;
    xs[n_new - 1] = delta;
  } else {
    xs[0] = 0.0 * delta + 0.0;
  }
  // np.interp(xs, arange(n), a) with fp promoted to float64, result cast to float32
  if (n == 1) {
    double fp0 = a[0];
    for (size_t i = 0; i < n_new; i++) {
      double xv = xs[i];
      out[i] = std::isnan(xv) ? float(xv) : float(fp0);
    }
    return true;
  }
  const double last = double(n - 1);
  for (size_t i = 0; i < n_new; i++) {
    double xv = xs[i];
    double r;
    if (std::isnan(xv)) {
      r = xv;
    } else if (xv < 0.0) {
      r = a[0];
    } else if (xv >= last) {
      r = a[n - 1];  // j == lenxp-1 (x == xp[-1]) or x > xp[-1] (right = fp[-1])
    } else {
      size_t j = size_t(xv);  // xp[j] = j <= x < j+1
      double dj = double(j);
      double y0 = a[j], y1 = a[j + 1];
      if (dj == xv) {
        r = y0;
      } else {
        double slope = (y1 - y0) / ((dj + 1.0) - dj);
        r = slope * (xv - dj) + y0;
        if (std::isnan(r)) {
          r = slope * (xv - (dj + 1.0)) + y1;
          if (std::isnan(r) && y0 == y1) r = y0;
        }
      }
    }
    out[i] = float(r);
  }
  return true;
}

bool decode_audio_bytes(const std::string& raw, std::vector<float>& out, std::string& err) {
  const unsigned char* p = (const unsigned char*)raw.data();
  size_t n = raw.size();
  out.clear();
  if (n < 12) { err = "Error opening audio: file too short / format not recognised"; return false; }
  bool be;
  if (!memcmp(p, "RIFF", 4)) be = false;
  else if (!memcmp(p, "RIFX", 4)) be = true;
  else if (!memcmp(p, "fLaC", 4)) { err = "FLAC is not supported (WAV only)"; return false; }
  else if (!memcmp(p, "RF64", 4)) { err = "RF64 is not supported"; return false; }
  else { err = "Format not recognised (expected RIFF/RIFX WAVE)"; return false; }
  if (memcmp(p + 8, "WAVE", 4)) { err = "RIFF file is not WAVE"; return false; }

  bool have_fmt = false;
  int fmt_tag = 0, channels = 0, bits = 0;
  uint32_t sr = 0;
  size_t data_off = 0, data_len = 0;
  bool have_data = false;
  size_t pos = 12;
  while (pos + 8 <= n) {
    const unsigned char* c = p + pos;
    uint32_t csz = rd_u32(c + 4, be);
    size_t body = pos + 8;
    if (!memcmp(c, "fmt ", 4)) {
      if (csz < 16 || body + 16 > n) { err = "bad fmt chunk"; return false; }
      const unsigned char* f = p + body;
      fmt_tag = rd_u16(f, be);
      channels = rd_u16(f + 2, be);
      sr = rd_u32(f + 4, be);
      bits = rd_u16(f + 14, be);
      if (fmt_tag == 0xFFFE) {
        if (csz < 40 || body + 40 > n) { err = "bad WAVE_FORMAT_EXTENSIBLE fmt chunk"; return false; }
        fmt_tag = rd_u16(f + 24, be);  // first two bytes of the SubFormat GUID
      }
      have_fmt = true;
    } else if (!memcmp(c, "data", 4)) {
      if (!have_fmt) { err = "data chunk before fmt chunk"; return false; }
      data_off = body;
      size_t avail = n > body ? n - body : 0;
      data_len = (csz == 0xFFFFFFFFu || size_t(csz) > avail) ? avail : size_t(csz);
      have_data = true;
      break;
    }
    size_t next = body + size_t(csz) + (csz & 1);
    if (next <= pos) break;
    pos = next;
  }
  if (!have_fmt) { err = "no fmt chunk"; return false; }
  if (!have_data) { err = "no data chunk"; return false; }
  if (channels < 1) { err = "invalid channel count"; return false; }
  if (sr == 0) { err = "invalid sample rate"; return false; }
  int bw = (bits + 7) / 8;
  bool is_float;
  if (fmt_tag == 1) {
    is_float = false;
    if (bw < 1 || bw > 4) { err = "unsupported PCM bit depth"; return false; }
  } else if (fmt_tag == 3) {
    is_float = true;
    if (bw != 4 && bw != 8) { err = "unsupported float bit depth"; return false; }
  } else {
    err = "unsupported WAV format tag " + std::to_string(fmt_tag);
    return false;
  }
  size_t frame_bytes = size_t(bw) * size_t(channels);
  size_t frames = data_len / frame_bytes;
  size_t ns = frames * size_t(channels);
  std::vector<float> buf(ns);
  const unsigned char* d = p + data_off;
  // libsndfile float conversions with norm_float (SF_TRUE by default)
  if (!is_float) {
    switch (bw) {
      case 1: {
        const float k = 1.0f / 0x80;
        for (size_t i = 0; i < ns; i++) buf[i] = float(int(d[i]) - 128) * k;
        break;
      }
      case 2: {
        const float k = 1.0f / 0x8000;
        for (size_t i = 0; i < ns; i++) buf[i] = float(int16_t(rd_u16(d + 2 * i, be))) * k;
        break;
      }
      case 3: {
        const float k = 1.0f / float(0x80000000u);
        for (size_t i = 0; i < ns; i++) {
          const unsigned char* q = d + 3 * i;
          uint32_t u = be ? (uint32_t(q[0]) << 24) | (uint32_t(q[1]) << 16) | (uint32_t(q[2]) << 8)
                          : (uint32_t(q[2]) << 24) | (uint32_t(q[1]) << 16) | (uint32_t(q[0]) << 8);
          buf[i] = float(int32_t(u)) * k;
        }
        break;
      }
      case 4: {
        const float k = 1.0f / float(0x80000000u);
        for (size_t i = 0; i < ns; i++) buf[i] = float(int32_t(rd_u32(d + 4 * i, be))) * k;
        break;
      }
    }
  } else if (bw == 4) {
    for (size_t i = 0; i < ns; i++) {
      uint32_t u = rd_u32(d + 4 * i, be);
      memcpy(&buf[i], &u, 4);
    }
  } else {
    for (size_t i = 0; i < ns; i++) {
      uint64_t u = rd_u64(d + 8 * i, be);
      double v;
      memcpy(&v, &u, 8);
      buf[i] = float(v);
    }
  }
  return to_16k_mono(buf.data(), frames, channels, int(sr), out, err);
}

bool decode_pcm16(const std::string& raw, int sr, std::vector<float>& out, std::string& err) {
  if (raw.size() % 2) { err = "buffer size must be a multiple of element size"; return false; }
  size_t ns = raw.size() / 2;
  std::vector<float> buf(ns);
  const unsigned char* d = (const unsigned char*)raw.data();
  for (size_t i = 0; i < ns; i++) buf[i] = float(int16_t(uint16_t(d[2 * i] | (d[2 * i + 1] << 8)))) / 32768.0f;
  return to_16k_mono(buf.data(), ns, 1, sr, out, err);
}

std::vector<float> decode_pcm16(const std::string& raw, int sr) {
  std::vector<float> out;
  std::string err;
  if (!decode_pcm16(raw, sr, out, err)) out.clear();
  return out;
}

}  // namespace ph
