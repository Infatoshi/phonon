// phonon_metal --serve PORT: minimal HTTP/1.1 server (keep-alive, Content-Length bodies, 100-continue) speaking
// Phonon's remote ASR protocol (sidecar/remote_asr.py):
//   GET  /health                      -> {"ok":true,...}
//   POST /v1/prewarm  {vocab, screen, topk}               -> {"ok":true,"prefix_hit":..,"ms":..}
//   POST /v1/dictate  {wav_b64 | wav_path, vocab, screen, topk, draft_text, max_new} -> {"text":..., stats}
// Requests are served one at a time (the GPU is one resource); binds 127.0.0.1 only.
#include "server.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

namespace pm {

static std::string b64decode(const std::string & s) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        memset(T, -1, sizeof T);
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        T[(uint8_t) '-'] = 62; T[(uint8_t) '_'] = 63;
        init = true;
    }
    std::string out;
    out.reserve(s.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : s) {
        if (T[c] < 0) continue;
        acc = acc << 6 | (uint32_t) T[c];
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((char) ((acc >> bits) & 0xFF)); }
    }
    return out;
}

static std::string json_out(NSDictionary * d) {
    NSData * j = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    return std::string((const char *) j.bytes, j.length);
}

static bool send_all(int fd, const std::string & s) {
    size_t o = 0;
    while (o < s.size()) {
        const ssize_t k = send(fd, s.data() + o, s.size() - o, 0);
        if (k <= 0) return false;
        o += (size_t) k;
    }
    return true;
}

static bool respond(int fd, int code, const std::string & body, bool keep) {
    const char * reason = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" :
                          code == 405 ? "Method Not Allowed" : code == 413 ? "Payload Too Large" : "Internal Server Error";
    char h[256];
    snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
             code, reason, body.size(), keep ? "keep-alive" : "close");
    return send_all(fd, h + body);
}

static std::string err_json(const std::string & m) { return json_out(@{ @"ok" : @NO, @"error" : [NSString stringWithUTF8String:m.c_str()] }); }

static void request_prompt(NSDictionary * j, std::vector<std::string> & vocab, std::string & screen, int & topk) {
    id v = j[@"vocab"];
    if ([v isKindOfClass:[NSArray class]])
        for (id x in (NSArray *) v)
            if ([x isKindOfClass:[NSString class]] && [(NSString *) x length]) vocab.push_back([(NSString *) x UTF8String]);
    id s = j[@"screen"];
    if ([s isKindOfClass:[NSString class]]) screen = [(NSString *) s UTF8String];
    else if ([s isKindOfClass:[NSArray class]]) {
        for (id x in (NSArray *) s)
            if ([x isKindOfClass:[NSString class]]) screen += (screen.empty() ? "" : ", ") + std::string([(NSString *) x UTF8String]);
    }
    id k = j[@"topk"];
    if ([k isKindOfClass:[NSNumber class]]) topk = std::max(1, std::min(6, [(NSNumber *) k intValue]));
}

static int handle(Engine & eng, const std::string & method, const std::string & path, const std::string & body,
                  std::string & out, int default_topk) {
    @autoreleasepool {
        if (path == "/health") {
            out = json_out(@{ @"ok" : @YES, @"engine" : @"phonon_metal", @"model" : [NSString stringWithUTF8String:eng.dir.c_str()],
                              @"prefix_cached" : @(eng.p_len > 0), @"load_s" : @(eng.load_s) });
            return 200;
        }
        if (path != "/v1/prewarm" && path != "/v1/dictate") { out = err_json("not found"); return 404; }
        if (method != "POST") { out = err_json("method not allowed"); return 405; }
        NSData * d = [NSData dataWithBytesNoCopy:(void *) body.data() length:body.size() freeWhenDone:NO];
        id parsed = body.empty() ? @{} : [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
        if (![parsed isKindOfClass:[NSDictionary class]]) { out = err_json("body must be a JSON object"); return 400; }
        NSDictionary * j = parsed;
        std::vector<std::string> vocab;
        std::string screen;
        int topk = default_topk;
        request_prompt(j, vocab, screen, topk);
        const std::string sys = Engine::build_system(vocab, screen);
        if (path == "/v1/prewarm") {
            double ms = 0;
            const bool hit = eng.prewarm(sys, topk, &ms);
            out = json_out(@{ @"ok" : @YES, @"prefix_hit" : @(hit), @"prefix_tokens" : @(eng.p_len), @"ms" : @(ms) });
            return 200;
        }
        std::vector<float> wav;
        std::string err;
        if ([j[@"wav_b64"] isKindOfClass:[NSString class]]) {
            const std::string raw = b64decode([(NSString *) j[@"wav_b64"] UTF8String]);
            if (!decode_wav((const uint8_t *) raw.data(), raw.size(), wav, &err)) { out = err_json(err); return 400; }
        } else if ([j[@"wav_path"] isKindOfClass:[NSString class]]) {
            if (!load_wav([(NSString *) j[@"wav_path"] UTF8String], wav, &err)) { out = err_json(err); return 400; }
        } else {
            out = err_json("need wav_b64 or wav_path");
            return 400;
        }
        std::string draft;
        if ([j[@"draft_text"] isKindOfClass:[NSString class]]) draft = [(NSString *) j[@"draft_text"] UTF8String];
        else if ([j[@"draft"] isKindOfClass:[NSString class]]) draft = [(NSString *) j[@"draft"] UTF8String];
        int max_new = 160;
        if ([j[@"max_new"] isKindOfClass:[NSNumber class]]) max_new = std::max(1, std::min(512, [(NSNumber *) j[@"max_new"] intValue]));
        Stats st;
        const std::string text = eng.transcribe(wav, draft, sys, max_new, topk, &st);
        NSMutableDictionary * r = [@{
            @"ok" : @YES, @"text" : [NSString stringWithUTF8String:text.c_str()], @"ms" : @(st.total_ms),
            @"enc_ms" : @(st.enc_ms), @"prefill_ms" : @(st.prefill_ms), @"dec_ms" : @(st.dec_ms),
            @"tokens" : @(st.new_tokens), @"audio_tokens" : @(st.n_aud), @"prompt_tokens" : @(st.prompt_tokens),
            @"prefix_hit" : @(st.prefix_hit), @"engine" : @"phonon_metal"
        } mutableCopy];
        if (!draft.empty()) { r[@"spec_steps"] = @(st.passes); r[@"spec_accepted"] = @(st.accepted); }
        out = json_out(r);
        return 200;
    }
}

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

int serve(Engine & eng, int port, int default_topk) {
    signal(SIGPIPE, SIG_IGN);
    // no SA_RESTART: a blocked accept() / recv() returns EINTR so the loops see g_stop and the server exits
    struct sigaction sa = {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    const int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t) port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, (sockaddr *) &a, sizeof a) || listen(ls, 16)) { fprintf(stderr, "phonon_metal: cannot bind 127.0.0.1:%d\n", port); return 1; }
    fprintf(stderr, "phonon_metal: serving on http://127.0.0.1:%d (/health, /v1/prewarm, /v1/dictate)\n", port);
    while (!g_stop) {
        const int fd = accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval tv = { 30, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        std::string buf;
        bool keep = true;
        while (keep && !g_stop) {
            size_t he;
            while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
                char b[65536];
                const ssize_t k = recv(fd, b, sizeof b, 0);
                if (k <= 0) { keep = false; break; }
                buf.append(b, (size_t) k);
                if (buf.size() > 1 << 16 && buf.find("\r\n\r\n") == std::string::npos) { respond(fd, 400, err_json("header too large"), false); keep = false; break; }
            }
            if (!keep) break;
            const std::string head = buf.substr(0, he);
            buf.erase(0, he + 4);
            std::string method, path, version;
            {
                const size_t s1 = head.find(' '), s2 = head.find(' ', s1 + 1), e = head.find("\r\n");
                if (s1 == std::string::npos || s2 == std::string::npos) { respond(fd, 400, err_json("bad request line"), false); break; }
                method = head.substr(0, s1);
                path = head.substr(s1 + 1, s2 - s1 - 1);
                version = head.substr(s2 + 1, e == std::string::npos ? std::string::npos : e - s2 - 1);
                const size_t q = path.find('?');
                if (q != std::string::npos) path.resize(q);
            }
            size_t clen = 0;
            bool expect = false, close_hdr = version == "HTTP/1.0";
            for (size_t p = head.find("\r\n"); p != std::string::npos;) {
                const size_t e = head.find("\r\n", p + 2);
                std::string line = head.substr(p + 2, e == std::string::npos ? std::string::npos : e - p - 2);
                p = e;
                const size_t c = line.find(':');
                if (c == std::string::npos) continue;
                std::string k = line.substr(0, c), v = line.substr(c + 1);
                for (char & ch : k) ch = (char) tolower(ch);
                v.erase(0, v.find_first_not_of(" \t"));
                std::string lv = v;
                for (char & ch : lv) ch = (char) tolower(ch);
                if (k == "content-length") clen = (size_t) strtoull(v.c_str(), nullptr, 10);
                else if (k == "expect" && lv == "100-continue") expect = true;
                else if (k == "connection") close_hdr = lv == "close" ? true : lv == "keep-alive" ? false : close_hdr;
            }
            if (clen > (size_t) 256 << 20) { respond(fd, 413, err_json("body too large"), false); break; }
            if (expect && buf.size() < clen) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
            while (buf.size() < clen) {
                char b[65536];
                const ssize_t k = recv(fd, b, sizeof b, 0);
                if (k <= 0) { keep = false; break; }
                buf.append(b, (size_t) k);
            }
            if (!keep) break;
            const std::string body = buf.substr(0, clen);
            buf.erase(0, clen);
            std::string out;
            const double t0 = now_s();
            const int code = handle(eng, method, path, body, out, default_topk);
            keep = !close_hdr;
            respond(fd, code, out, keep);
            fprintf(stderr, "phonon_metal: %s %s -> %d (%.1f ms)\n", method.c_str(), path.c_str(), code, (now_s() - t0) * 1e3);
        }
        close(fd);
    }
    close(ls);
    fprintf(stderr, "phonon_metal: server stopped\n");
    return 0;
}

}  // namespace pm
