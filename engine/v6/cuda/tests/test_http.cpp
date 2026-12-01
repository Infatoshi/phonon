// test_http: echo server on an ephemeral port exercised with curl (keep-alive reuse, 100-continue with a large
// body, chunked upload, multipart, concurrency behind a blocking handler) and raw sockets (pipelining,
// HTTP/1.0, Connection: close, 413, malformed requests). Also checks base64.
// usage: test_http [--serve PORT]   (--serve: just run the echo server for manual curl)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "base64.hpp"
#include "http.hpp"
#include "json.hpp"

using namespace ph;

static std::string fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  char b[32];
  snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
  return b;
}

static std::mutex g_gpu;  // stands in for the GPU mutex in the real server

static HttpResponse handler(const HttpRequest& rq) {
  if (rq.path == "/missing") return http_error(404, "not found");
  if (rq.path == "/throw") throw std::runtime_error("boom");
  if (rq.path == "/post_only" && rq.method != "POST") return http_error(405, "method not allowed");
  if (rq.path == "/busy") return http_error(503, "no model loaded");
  if (rq.path == "/slow") {
    std::lock_guard<std::mutex> lk(g_gpu);
    std::this_thread::sleep_for(std::chrono::milliseconds(atoi(rq.query.c_str() + 3)));  // ?ms=N
  }
  Json j = Json::make_obj();
  j.set("method", Json::make_str(rq.method));
  j.set("path", Json::make_str(rq.path));
  j.set("query", Json::make_str(rq.query));
  j.set("version", Json::make_str(rq.version));
  j.set("conn", Json::make_num(double(rq.conn_id)));
  j.set("len", Json::make_num(double(rq.body.size())));
  j.set("hash", Json::make_str(fnv(rq.body)));
  std::string ct = rq.header("content-type");
  if (ct.rfind("multipart/", 0) == 0) {
    std::vector<MultipartPart> parts;
    std::string err;
    if (!parse_multipart(ct, rq.body, parts, err)) return http_error(400, err);
    Json pj = Json::make_obj();
    for (auto& p : parts) {
      Json e = Json::make_obj();
      e.set("len", Json::make_num(double(p.data.size())));
      e.set("hash", Json::make_str(fnv(p.data)));
      e.set("filename", Json::make_str(p.filename));
      if (p.data.size() < 256) e.set("text", Json::make_str(p.data));
      pj.set(p.name, e);
    }
    j.set("parts", pj);
  }
  HttpResponse r;
  r.body = json_dump(j);
  return r;
}

static std::string sh(const std::string& cmd) {
  std::string out;
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return out;
  char buf[4096];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, k);
  pclose(p);
  return out;
}

static std::string raw_exchange(int port, const std::string& req, int read_ms = 1500) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(uint16_t(port));
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a)) { close(fd); return "CONNECT FAILED"; }
  send(fd, req.data(), req.size(), MSG_NOSIGNAL);
  timeval tv{read_ms / 1000, (read_ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  std::string out;
  char buf[65536];
  for (;;) {
    ssize_t k = recv(fd, buf, sizeof buf, 0);
    if (k <= 0) { if (k == 0) out += "<EOF>"; break; }
    out.append(buf, size_t(k));
  }
  close(fd);
  return out;
}

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const char* name, const std::string& detail = "") {
  (ok ? g_pass : g_fail)++;
  printf("%s %s %s\n", ok ? "ok  " : "FAIL", name, ok ? "" : detail.substr(0, 600).c_str());
}
static size_t count(const std::string& s, const std::string& sub) {
  size_t n = 0;
  for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + 1)) n++;
  return n;
}

int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "--serve") {
    HttpServer s("0.0.0.0", atoi(argv[2]), handler);
    return s.run() ? 0 : 1;
  }
  // ---- base64
  {
    std::mt19937 rng(1);
    bool ok = true;
    for (int n = 0; n < 300 && ok; n++) {
      std::string s(size_t(n), '\0');
      for (auto& c : s) c = char(rng());
      std::string e = base64_encode(s);
      ok = base64_decode(e) == s;
      std::string nopad = e;
      while (!nopad.empty() && nopad.back() == '=') nopad.pop_back();
      ok = ok && base64_decode(nopad) == s;
      std::string ws;
      for (size_t i = 0; i < e.size(); i++) { ws += e[i]; if (i % 7 == 3) ws += (i % 2 ? "\r\n" : " "); }
      ok = ok && base64_decode(ws) == s;
    }
    check(ok, "base64 roundtrip (300 lengths, no padding, embedded whitespace)");
    check(base64_encode("hello world") == "aGVsbG8gd29ybGQ=" && base64_decode("aGVsbG8gd29ybGQ") == "hello world",
          "base64 known vector");
  }

  HttpServer srv("127.0.0.1", 0, handler);
  std::thread th([&] { srv.run(); });
  int port = srv.bound_port();
  if (port <= 0) { printf("FAIL bind\n"); return 1; }
  printf("echo server on 127.0.0.1:%d\n", port);
  std::string base = "http://127.0.0.1:" + std::to_string(port);
  std::string tmp = "/tmp/phonon_test_http_" + std::to_string(getpid());

  // payloads
  std::string big(40u << 20, '\0');
  {
    std::mt19937 rng(2);
    for (auto& c : big) c = char(rng());
    FILE* f = fopen((tmp + ".bin").c_str(), "wb");
    fwrite(big.data(), 1, big.size(), f);
    fclose(f);
  }

  // 1. keep-alive reuse with --next
  {
    std::string o = sh("curl -s " + base + "/a?x=1 --next -s " + base + "/b --next -s -X POST -d hello " + base + "/c");
    size_t c1 = o.find("\"conn\":");
    std::string conn = c1 == std::string::npos ? "" : o.substr(c1, o.find(',', c1) - c1);
    check(count(o, "{") == 3 && !conn.empty() && count(o, conn) == 3 && o.find("\"query\":\"x=1\"") != std::string::npos &&
              o.find("\"len\":5") != std::string::npos,
          "keep-alive: 3 requests via curl --next share one connection", o);
  }
  // 2. 100-continue + 40 MB body
  {
    std::string o = sh("curl -sv -H 'Expect: 100-continue' -H 'Content-Type: application/octet-stream' --data-binary @" +
                       tmp + ".bin " + base + "/upload 2>&1");
    check(o.find("100 Continue") != std::string::npos && o.find("\"len\":" + std::to_string(big.size())) != std::string::npos &&
              o.find(fnv(big)) != std::string::npos,
          "100-continue with 40 MB body (length + hash match)", o.substr(o.size() > 2000 ? o.size() - 2000 : 0));
  }
  // 3. chunked upload
  {
    std::string o = sh("curl -s -H 'Transfer-Encoding: chunked' --data-binary @" + tmp + ".bin " + base + "/chunked");
    check(o.find("\"len\":" + std::to_string(big.size())) != std::string::npos && o.find(fnv(big)) != std::string::npos,
          "chunked request body (40 MB)", o);
  }
  // 4. multipart with the dictate fields
  {
    std::string wav = big.substr(0, 300000);
    FILE* f = fopen((tmp + ".wav").c_str(), "wb");
    fwrite(wav.data(), 1, wav.size(), f);
    fclose(f);
    std::string o = sh("curl -s -F file=@" + tmp + ".wav --form-string 'vocab=[\"PyTorch\",\"CUDA\"]' --form-string "
                       "screen=hi --form-string mode=verbatim --form-string topk=4 --form-string 'draft_text=hello "
                       "world' " + base + "/v1/dictate");
    Json j;
    bool parsed = true;
    try { j = json_parse(o); } catch (...) { parsed = false; }
    const Json& p = j["parts"];
    check(parsed && p["file"]["len"].as_int() == int64_t(wav.size()) && p["file"]["hash"].str == fnv(wav) &&
              p["file"]["filename"].str.find("phonon_test_http") != std::string::npos &&
              p["vocab"]["text"].str == "[\"PyTorch\",\"CUDA\"]" && p["screen"]["text"].str == "hi" &&
              p["mode"]["text"].str == "verbatim" && p["topk"]["text"].str == "4" &&
              p["draft_text"]["text"].str == "hello world",
          "multipart/form-data: file + vocab/screen/mode/topk/draft_text", o);
  }
  // 5. concurrency: 3 slow requests serialize on the "GPU" mutex; fast ones on other connections still served
  {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    std::vector<std::string> outs(3);
    for (int i = 0; i < 3; i++) ts.emplace_back([&, i] { outs[size_t(i)] = sh("curl -s " + base + "/slow?ms=700"); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    double fast_ms = 0;
    int fast_ok = 0;
    for (int i = 0; i < 20; i++) {
      auto t1 = std::chrono::steady_clock::now();
      std::string o = sh("curl -s " + base + "/health");
      fast_ms = std::max(fast_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
      fast_ok += o.find("/health") != std::string::npos;
    }
    for (auto& t : ts) t.join();
    double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int slow_ok = 0;
    for (auto& o : outs) slow_ok += o.find("/slow") != std::string::npos;
    char d[160];
    snprintf(d, sizeof d, "slow_ok=%d fast_ok=%d worst_fast=%.0fms total=%.0fms", slow_ok, fast_ok, fast_ms, total);
    check(slow_ok == 3 && fast_ok == 20 && fast_ms < 300 && total >= 2000, "concurrent connections while handler blocks", d);
    printf("     %s\n", d);
  }
  // 6. 64 parallel clients
  {
    std::vector<std::thread> ts;
    std::atomic<int> ok{0};
    for (int i = 0; i < 64; i++)
      ts.emplace_back([&, i] {
        std::string o = sh("curl -s -d 'n=" + std::to_string(i) + "' " + base + "/p" + std::to_string(i));
        ok += o.find("\"/p" + std::to_string(i) + "\"") != std::string::npos;
      });
    for (auto& t : ts) t.join();
    check(ok == 64, "64 parallel curl clients", std::to_string(ok.load()));
  }
  // 7. raw: pipelined requests on one connection, then Connection: close
  {
    std::string o = raw_exchange(port,
                                 "GET /one HTTP/1.1\r\nHost: x\r\n\r\n"
                                 "POST /two HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nabc"
                                 "GET /three HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    check(count(o, "HTTP/1.1 200 OK") == 3 && o.find("/three") != std::string::npos && o.find("<EOF>") != std::string::npos &&
              o.find("Connection: close") != std::string::npos,
          "pipelining x3 + Connection: close closes", o);
  }
  // 8. HTTP/1.0 closes by default
  {
    std::string o = raw_exchange(port, "GET /old HTTP/1.0\r\n\r\n");
    check(o.find("HTTP/1.1 200 OK") == 0 && o.find("\"version\":\"HTTP/1.0\"") != std::string::npos &&
              o.find("<EOF>") != std::string::npos,
          "HTTP/1.0 request -> response then close", o);
  }
  // 9. status codes
  {
    std::string o = raw_exchange(port, "POST /x HTTP/1.1\r\nContent-Length: 999999999999\r\n\r\n");
    check(o.find("HTTP/1.1 413") == 0, "413 for oversized Content-Length", o);
    o = raw_exchange(port, "POST /x HTTP/1.1\r\nContent-Length: 200000000\r\nExpect: 100-continue\r\n\r\n");
    check(o.find("HTTP/1.1 413") == 0 && o.find("100 Continue") == std::string::npos, "413 instead of 100-continue", o);
    o = raw_exchange(port, "garbage\r\n\r\n");
    check(o.find("HTTP/1.1 400") == 0, "400 for malformed request line", o);
    o = raw_exchange(port, "POST /x HTTP/1.1\r\nContent-Length: abc\r\n\r\n");
    check(o.find("HTTP/1.1 400") == 0, "400 for bad Content-Length", o);
    o = raw_exchange(port, "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n");
    check(o.find("HTTP/1.1 400") == 0, "400 for bad chunk size", o);
    std::string c = sh("curl -s -o /dev/null -w '%{http_code} ' " + base + "/missing --next -s -o /dev/null -w '%{http_code} ' " + base +
                       "/throw --next -s -o /dev/null -w '%{http_code} ' " + base + "/post_only --next -s -o /dev/null -w '%{http_code}' " +
                       base + "/busy");
    check(c == "404 500 405 503", "handler statuses 404/500/405/503", c);
    o = sh("curl -s " + base + "/throw");
    check(o == "{\"detail\":\"internal error: boom\"}", "exception -> JSON 500 body", o);
  }
  // 10. keep-alive across many sequential requests on one socket
  {
    std::string req;
    for (int i = 0; i < 200; i++) req += "GET /k" + std::to_string(i) + " HTTP/1.1\r\nHost: x\r\n\r\n";
    req += "GET /last HTTP/1.1\r\nConnection: close\r\n\r\n";
    std::string o = raw_exchange(port, req);
    check(count(o, "HTTP/1.1 200 OK") == 201, "201 sequential requests on one connection", std::to_string(count(o, "HTTP/1.1 200 OK")));
  }

  srv.stop();
  th.join();
  check(true, "stop() returns");
  sh("rm -f " + tmp + ".bin " + tmp + ".wav");
  printf("%d passed, %d failed\n%s\n", g_pass, g_fail, g_fail ? "FAILED" : "ALL PASS");
  return g_fail ? 1 : 0;
}
