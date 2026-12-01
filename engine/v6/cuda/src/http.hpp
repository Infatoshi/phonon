// phonon_cuda: minimal HTTP/1.1 server (POSIX sockets, thread per connection) + multipart/form-data parser.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ph {

struct HttpRequest {
  std::string method, path, query, body;
  std::vector<std::pair<std::string, std::string>> headers;  // names lowercased, values trimmed
  std::string version;  // "HTTP/1.1" / "HTTP/1.0"
  std::string remote;   // peer address
  uint64_t conn_id = 0;  // per-connection serial (same value for keep-alive reuse)
  // first header with this (lowercase) name, or "" if absent
  std::string header(const std::string& lowercase_name) const;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;  // extra headers
};

const char* http_status_text(int status);
// {"detail": msg} JSON error body (FastAPI style)
HttpResponse http_error(int status, const std::string& msg);

class HttpServer {
 public:
  using Handler = std::function<HttpResponse(const HttpRequest&)>;
  HttpServer(std::string host, int port, Handler handler);
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Binds (port 0 = ephemeral), then accepts until stop(). Returns false if bind/listen failed.
  bool run();
  // Thread-safe; makes run() return after closing the listener and all idle connections
  // (in-flight handlers are allowed to finish).
  void stop();
  // Bound port (valid once listening; blocks until run() has bound or failed).
  int bound_port();

  size_t max_body = size_t(128) << 20;
  size_t max_header = size_t(64) << 10;
  int idle_timeout_s = 120;

 private:
  void serve_conn(int fd, std::string remote, uint64_t id);
  std::string host_;
  int port_;
  Handler handler_;
  std::atomic<bool> stop_{false};
  int listen_fd_ = -1;
  std::mutex mu_;
  std::condition_variable cv_;
  std::set<int> conns_;
  int active_ = 0;
  int bound_port_ = -1;  // -1 pending, 0 failed
  std::atomic<uint64_t> next_id_{1};
};

struct MultipartPart {
  std::string name, filename, content_type, data;
};
// Parses a multipart/form-data body given the request Content-Type (boundary taken from it).
bool parse_multipart(const std::string& content_type, const std::string& body, std::vector<MultipartPart>& parts,
                     std::string& err);
const MultipartPart* find_part(const std::vector<MultipartPart>& parts, const std::string& name);

}  // namespace ph
