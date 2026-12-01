// phonon_cuda: HTTP/1.1 server (see http.hpp).
#include "http.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <thread>

#include "json.hpp"

namespace ph {

namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = char(tolower((unsigned char)c));
  return s;
}
std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
bool ieq(const std::string& a, const char* b) { return lower(a) == b; }

bool send_all(int fd, const char* p, size_t n) {
  while (n) {
    ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
    if (k < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += k;
    n -= size_t(k);
  }
  return true;
}

// Buffered reader over a socket with idle timeout and stop flag.
struct Conn {
  int fd;
  std::string buf;
  size_t pos = 0;
  int timeout_ms;
  const std::atomic<bool>* stop;
  // read more bytes; false on EOF / error / timeout / stop
  bool fill() {
    if (pos > 0 && pos == buf.size()) { buf.clear(); pos = 0; }
    else if (pos > (1u << 20)) { buf.erase(0, pos); pos = 0; }
    int waited = 0;
    for (;;) {
      if (stop->load()) return false;
      pollfd pf{fd, POLLIN, 0};
      int r = ::poll(&pf, 1, 250);
      if (r < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (r == 0) {
        waited += 250;
        if (waited >= timeout_ms) return false;
        continue;
      }
      char tmp[65536];
      ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) return false;
      buf.append(tmp, size_t(k));
      return true;
    }
  }
  size_t avail() const { return buf.size() - pos; }
  // read a CRLF-terminated line (without CRLF); false if > limit or EOF
  bool line(std::string& out, size_t limit) {
    for (;;) {
      size_t e = buf.find("\r\n", pos);
      if (e != std::string::npos) {
        out.assign(buf, pos, e - pos);
        pos = e + 2;
        return true;
      }
      if (avail() > limit) return false;
      if (!fill()) return false;
    }
  }
  bool read_n(std::string& out, size_t n) {
    while (avail() < n)
      if (!fill()) return false;
    out.append(buf, pos, n);
    pos += n;
    return true;
  }
};

void write_response(int fd, const HttpResponse& r, bool keep_alive, bool head) {
  std::string h;
  h.reserve(256 + (head ? 0 : r.body.size()));
  char line[128];
  snprintf(line, sizeof line, "HTTP/1.1 %d %s\r\n", r.status, http_status_text(r.status));
  h += line;
  h += "Content-Type: " + r.content_type + "\r\n";
  h += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
  h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  for (auto& kv : r.headers) h += kv.first + ": " + kv.second + "\r\n";
  h += "\r\n";
  if (!head) h += r.body;
  send_all(fd, h.data(), h.size());
}

}  // namespace

std::string HttpRequest::header(const std::string& name) const {
  for (auto& kv : headers)
    if (kv.first == name) return kv.second;
  return "";
}

const char* http_status_text(int s) {
  switch (s) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 422: return "Unprocessable Entity";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Unknown";
  }
}

HttpResponse http_error(int status, const std::string& msg) {
  HttpResponse r;
  r.status = status;
  Json j = Json::make_obj();
  j.set("detail", Json::make_str(msg));
  r.body = json_dump(j);
  return r;
}

HttpServer::HttpServer(std::string host, int port, Handler handler)
    : host_(std::move(host)), port_(port), handler_(std::move(handler)) {}

HttpServer::~HttpServer() { stop(); }

int HttpServer::bound_port() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return bound_port_ >= 0; });
  return bound_port_;
}

bool HttpServer::run() {
  signal(SIGPIPE, SIG_IGN);
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
  std::string ps = std::to_string(port_);
  int fd = -1;
  if (getaddrinfo(host_.empty() ? nullptr : host_.c_str(), ps.c_str(), &hints, &res) == 0) {
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
      fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
      if (fd < 0) continue;
      int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
      if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 512) == 0) break;
      ::close(fd);
      fd = -1;
    }
    freeaddrinfo(res);
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (fd < 0) {
      fprintf(stderr, "[http] cannot bind %s:%d: %s\n", host_.c_str(), port_, strerror(errno));
      bound_port_ = 0;
      cv_.notify_all();
      return false;
    }
    sockaddr_storage ss{};
    socklen_t sl = sizeof ss;
    getsockname(fd, (sockaddr*)&ss, &sl);
    bound_port_ = ss.ss_family == AF_INET6 ? ntohs(((sockaddr_in6*)&ss)->sin6_port) : ntohs(((sockaddr_in*)&ss)->sin_port);
    listen_fd_ = fd;
    cv_.notify_all();
  }
  while (!stop_.load()) {
    pollfd pf{fd, POLLIN, 0};
    int r = ::poll(&pf, 1, 200);
    if (r <= 0) continue;
    sockaddr_storage ss{};
    socklen_t sl = sizeof ss;
    int c = ::accept4(fd, (sockaddr*)&ss, &sl, SOCK_CLOEXEC);
    if (c < 0) continue;
    int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    char addr[INET6_ADDRSTRLEN] = "?";
    if (ss.ss_family == AF_INET) inet_ntop(AF_INET, &((sockaddr_in*)&ss)->sin_addr, addr, sizeof addr);
    else if (ss.ss_family == AF_INET6) inet_ntop(AF_INET6, &((sockaddr_in6*)&ss)->sin6_addr, addr, sizeof addr);
    {
      std::lock_guard<std::mutex> lk(mu_);
      conns_.insert(c);
      active_++;
    }
    uint64_t id = next_id_.fetch_add(1);
    try {
      std::thread([this, c, a = std::string(addr), id] { serve_conn(c, a, id); }).detach();
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu_);
      conns_.erase(c);
      active_--;
      ::close(c);
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    ::close(listen_fd_);
    listen_fd_ = -1;
    for (int c : conns_) ::shutdown(c, SHUT_RD);  // wake idle readers; in-flight responses still go out
  }
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return active_ == 0; });
  return true;
}

void HttpServer::stop() { stop_.store(true); }

void HttpServer::serve_conn(int fd, std::string remote, uint64_t id) {
  Conn cn{fd, {}, 0, idle_timeout_s * 1000, &stop_};
  for (;;) {
    HttpRequest req;
    req.remote = remote;
    req.conn_id = id;
    std::string line;
    // request line (tolerate leading empty lines)
    do {
      if (!cn.line(line, max_header)) goto done;
    } while (line.empty());
    {
      size_t s1 = line.find(' '), s2 = line.rfind(' ');
      if (s1 == std::string::npos || s2 == s1) {
        write_response(fd, http_error(400, "malformed request line"), false, false);
        goto done;
      }
      req.method = line.substr(0, s1);
      std::string target = line.substr(s1 + 1, s2 - s1 - 1);
      req.version = line.substr(s2 + 1);
      if (req.version != "HTTP/1.1" && req.version != "HTTP/1.0") {
        write_response(fd, http_error(400, "unsupported HTTP version"), false, false);
        goto done;
      }
      size_t q = target.find('?');
      req.path = target.substr(0, q);
      if (q != std::string::npos) req.query = target.substr(q + 1);
    }
    {
      size_t hbytes = 0;
      for (;;) {
        if (!cn.line(line, max_header)) {
          if (cn.avail() > max_header) write_response(fd, http_error(431, "headers too large"), false, false);
          goto done;
        }
        if (line.empty()) break;
        hbytes += line.size() + 2;
        if (hbytes > max_header) {
          write_response(fd, http_error(431, "headers too large"), false, false);
          goto done;
        }
        size_t c = line.find(':');
        if (c == std::string::npos) {
          write_response(fd, http_error(400, "malformed header"), false, false);
          goto done;
        }
        req.headers.emplace_back(lower(trim(line.substr(0, c))), trim(line.substr(c + 1)));
      }
    }
    {
      std::string conn_hdr = lower(req.header("connection"));
      bool keep = req.version == "HTTP/1.1" ? conn_hdr.find("close") == std::string::npos
                                            : conn_hdr.find("keep-alive") != std::string::npos;
      bool head = req.method == "HEAD";
      std::string te = lower(req.header("transfer-encoding"));
      std::string cl = req.header("content-length");
      bool expect = ieq(req.header("expect"), "100-continue");
      bool chunked = !te.empty() && te.find("chunked") != std::string::npos;
      if (!te.empty() && !chunked) {
        write_response(fd, http_error(501, "unsupported transfer-encoding"), false, head);
        goto done;
      }
      size_t len = 0;
      if (!chunked && !cl.empty()) {
        char* end = nullptr;
        errno = 0;
        unsigned long long v = strtoull(cl.c_str(), &end, 10);
        if (errno || end == cl.c_str() || *end || cl[0] == '-') {
          write_response(fd, http_error(400, "invalid content-length"), false, head);
          goto done;
        }
        if (v > max_body) {
          write_response(fd, http_error(413, "request body too large"), false, head);
          goto done;
        }
        len = size_t(v);
      }
      if (expect && (chunked || len > 0) && cn.avail() == 0) {
        static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all(fd, cont, sizeof cont - 1)) goto done;
      }
      if (chunked) {
        for (;;) {
          if (!cn.line(line, 4096)) {
            write_response(fd, http_error(400, "bad chunk header"), false, head);
            goto done;
          }
          char* end = nullptr;
          unsigned long long csz = strtoull(line.c_str(), &end, 16);
          if (end == line.c_str()) {
            write_response(fd, http_error(400, "bad chunk size"), false, head);
            goto done;
          }
          if (csz == 0) {
            // trailers until empty line
            for (;;) {
              if (!cn.line(line, max_header)) goto done;
              if (line.empty()) break;
            }
            break;
          }
          if (req.body.size() + csz > max_body) {
            write_response(fd, http_error(413, "request body too large"), false, head);
            goto done;
          }
          if (!cn.read_n(req.body, size_t(csz))) goto done;
          if (!cn.line(line, 16) || !line.empty()) {
            write_response(fd, http_error(400, "bad chunk terminator"), false, head);
            goto done;
          }
        }
      } else if (len > 0) {
        req.body.reserve(len);
        if (!cn.read_n(req.body, len)) goto done;
      }

      HttpResponse resp;
      try {
        resp = handler_(req);
      } catch (const std::exception& e) {
        resp = http_error(500, std::string("internal error: ") + e.what());
      } catch (...) {
        resp = http_error(500, "internal error");
      }
      if (stop_.load()) keep = false;
      write_response(fd, resp, keep, head);
      if (!keep) goto done;
    }
  }
done:
  ::shutdown(fd, SHUT_WR);
  std::lock_guard<std::mutex> lk(mu_);
  ::close(fd);  // under the lock so stop() never shuts down a recycled fd number
  conns_.erase(fd);
  active_--;
  cv_.notify_all();
}

// ---------------------------------------------------------------- multipart/form-data
namespace {
// parse `; key=value; key2="quoted"` params (keys lowercased)
std::vector<std::pair<std::string, std::string>> parse_params(const std::string& s, size_t from) {
  std::vector<std::pair<std::string, std::string>> out;
  size_t i = from, n = s.size();
  while (i < n) {
    while (i < n && (s[i] == ';' || s[i] == ' ' || s[i] == '\t')) i++;
    size_t k0 = i;
    while (i < n && s[i] != '=' && s[i] != ';') i++;
    std::string key = lower(trim(s.substr(k0, i - k0)));
    std::string val;
    if (i < n && s[i] == '=') {
      i++;
      while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
      if (i < n && s[i] == '"') {
        i++;
        while (i < n && s[i] != '"') {
          if (s[i] == '\\' && i + 1 < n) i++;
          val += s[i++];
        }
        if (i < n) i++;
      } else {
        size_t v0 = i;
        while (i < n && s[i] != ';') i++;
        val = trim(s.substr(v0, i - v0));
      }
    }
    if (!key.empty()) out.emplace_back(key, val);
  }
  return out;
}
}  // namespace

bool parse_multipart(const std::string& content_type, const std::string& body, std::vector<MultipartPart>& parts,
                     std::string& err) {
  parts.clear();
  size_t semi = content_type.find(';');
  if (lower(trim(content_type.substr(0, semi))) != "multipart/form-data") { err = "not multipart/form-data"; return false; }
  std::string boundary;
  if (semi != std::string::npos)
    for (auto& kv : parse_params(content_type, semi + 1))
      if (kv.first == "boundary") boundary = kv.second;
  if (boundary.empty()) { err = "missing multipart boundary"; return false; }
  const std::string delim = "--" + boundary;
  const std::string sep = "\r\n" + delim;
  size_t pos;
  if (body.compare(0, delim.size(), delim) == 0) pos = delim.size();
  else {
    pos = body.find(sep);
    if (pos == std::string::npos) { err = "multipart boundary not found"; return false; }
    pos += sep.size();
  }
  for (;;) {
    if (body.compare(pos, 2, "--") == 0) return true;  // closing delimiter
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) pos++;
    if (body.compare(pos, 2, "\r\n") != 0) { err = "malformed multipart delimiter"; return false; }
    pos += 2;
    MultipartPart part;
    size_t hend = body.compare(pos, 2, "\r\n") == 0 ? pos - 2 : body.find("\r\n\r\n", pos);  // pos-2: no headers
    if (hend == std::string::npos) { err = "malformed multipart headers"; return false; }
    size_t hp = pos;
    while (hp < hend) {
      size_t le = body.find("\r\n", hp);
      if (le == std::string::npos || le > hend) le = hend;
      std::string h = body.substr(hp, le - hp);
      hp = le + 2;
      size_t c = h.find(':');
      if (c == std::string::npos) continue;
      std::string name = lower(trim(h.substr(0, c)));
      std::string val = trim(h.substr(c + 1));
      if (name == "content-disposition") {
        for (auto& kv : parse_params(val, val.find(';') == std::string::npos ? val.size() : val.find(';') + 1)) {
          if (kv.first == "name") part.name = kv.second;
          else if (kv.first == "filename") part.filename = kv.second;
        }
      } else if (name == "content-type") {
        part.content_type = val;
      }
    }
    size_t dstart = hend + 4;
    size_t dend = body.find(sep, dstart);
    if (dend == std::string::npos) { err = "unterminated multipart part"; return false; }
    part.data.assign(body, dstart, dend - dstart);
    parts.push_back(std::move(part));
    pos = dend + sep.size();
  }
}

const MultipartPart* find_part(const std::vector<MultipartPart>& parts, const std::string& name) {
  for (auto& p : parts)
    if (p.name == name) return &p;
  return nullptr;
}

}  // namespace ph
