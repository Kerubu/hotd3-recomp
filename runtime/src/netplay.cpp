#include "netplay.h"

#include "updater.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t kNoSock = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kNoSock = -1;
static void close_sock(sock_t s) { ::close(s); }
#endif

namespace hotd3::netplay {
namespace {

// Packets: "HD3N", protocol version, type, then the type's fields (little endian).
constexpr char kMagic[4] = {'H', 'D', '3', 'N'};
constexpr uint8_t kProto = 1;
enum Type : uint8_t { kHello = 1, kWelcome, kDeny, kLobby, kRequest, kReady, kPing, kPong, kBye };

constexpr auto kResend = std::chrono::milliseconds(400);    // hello / lobby / ping repeats
constexpr auto kJoinTimeout = std::chrono::seconds(15);     // no answer from the host
constexpr auto kLostTimeout = std::chrono::seconds(6);      // nothing heard while connected
using Clock = std::chrono::steady_clock;

// What both sides must match: this build's version and when it was compiled.
std::string build_id() { return updater::current_version() + " " __DATE__ " " __TIME__; }

std::mutex g_mu;
Status g_st;
sockaddr_in g_peer{};
sock_t g_sock = kNoSock;
std::thread g_thread;
std::atomic<bool> g_run{false};
Clock::time_point g_last_heard, g_started;
// Guest: a settings change asked of the host (repeated until its lobby has it, for 3 s), and the
// Ready mark wanted (repeated; dropped when the host's settings change).
bool g_pending = false;
Lobby g_pending_lobby;
Clock::time_point g_pending_since;
bool g_want_ready = false;
uint32_t g_ready_for = 0;  // the settings_seq the Ready mark was given for

bool same_settings(const Lobby& a, const Lobby& b) {
    return a.host_slot == b.host_slot && a.buffer == b.buffer && a.delay_auto == b.delay_auto &&
           a.delay_frames == b.delay_frames && a.cheats == b.cheats;
}
void copy_settings(Lobby& to, const Lobby& from) {
    to.host_slot = from.host_slot; to.buffer = from.buffer; to.delay_auto = from.delay_auto;
    to.delay_frames = from.delay_frames; to.cheats = from.cheats;
}

struct Buf {
    uint8_t b[512];
    size_t n = 0;
    void u8(uint8_t v) { if (n < sizeof b) b[n++] = v; }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) u8(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) u8(uint8_t(v >> (8 * i))); }
    void str(const std::string& s) {
        const size_t k = std::min<size_t>(s.size(), 64);
        u8(uint8_t(k));
        for (size_t i = 0; i < k; ++i) u8(uint8_t(s[i]));
    }
};
struct Reader {
    const uint8_t* p;
    size_t n, at = 0;
    bool ok = true;
    uint8_t u8() { if (at >= n) { ok = false; return 0; } return p[at++]; }
    uint32_t u32() { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= uint32_t(u8()) << (8 * i); return v; }
    uint64_t u64() { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(u8()) << (8 * i); return v; }
    std::string str() { const size_t k = u8(); std::string s; for (size_t i = 0; i < k && ok; ++i) s += char(u8()); return s; }
};

Buf packet(Type t) {
    Buf b;
    for (char c : kMagic) b.u8(uint8_t(c));
    b.u8(kProto);
    b.u8(t);
    return b;
}
void put_lobby(Buf& b, const Lobby& l) {
    b.u32(l.seq); b.u32(l.settings_seq); b.u8(l.host_slot); b.u8(uint8_t(l.buffer)); b.u8(l.delay_auto); b.u8(l.delay_frames);
    b.u8(l.cheats); b.u8(l.host_ready); b.u8(l.guest_ready); b.u8(l.starting);
}
Lobby get_lobby(Reader& r) {
    Lobby l;
    l.seq = r.u32(); l.settings_seq = r.u32(); l.host_slot = r.u8() & 1; l.buffer = Buffer(r.u8() & 1); l.delay_auto = r.u8() & 1;
    l.delay_frames = std::min<uint8_t>(r.u8(), 10); l.cheats = r.u8() & 15; l.host_ready = r.u8() & 1;
    l.guest_ready = r.u8() & 1; l.starting = r.u8() & 1;
    return l;
}

void send_to(const Buf& b, const sockaddr_in& to) {
    if (g_sock != kNoSock)
        sendto(g_sock, reinterpret_cast<const char*>(b.b), int(b.n), 0, reinterpret_cast<const sockaddr*>(&to), sizeof to);
}
void send_peer(const Buf& b) { send_to(b, g_peer); }

std::string addr_text(const sockaddr_in& a) {
    char ip[64] = "?";
    inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip);
    return std::string(ip) + ":" + std::to_string(ntohs(a.sin_port));
}
bool same_addr(const sockaddr_in& a, const sockaddr_in& b) {
    return a.sin_addr.s_addr == b.sin_addr.s_addr && a.sin_port == b.sin_port;
}
uint64_t now_us() { return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count()); }

void send_lobby_locked() {  // (host)
    Buf b = packet(kLobby);
    put_lobby(b, g_st.lobby);
    send_peer(b);
}

void lose(const char* why) {  // (locked)
    g_st.message = why;
    g_st.state = g_st.is_host ? State::Hosting : State::Idle;
    g_st.peer_name.clear();
    g_st.peer_address.clear();
    g_st.ping_ms = -1;
    g_st.lobby = Lobby{};
    if (!g_st.is_host) g_run = false;  // a guest stops; a host goes on listening for the next player
}

void handle(const uint8_t* p, size_t n, const sockaddr_in& from) {
    if (n < 6 || std::memcmp(p, kMagic, 4) || p[4] != kProto) return;
    Reader r{p + 6, n - 6};
    const Type t = Type(p[5]);
    std::lock_guard lk(g_mu);
    const bool from_peer = g_st.state == State::Connected && same_addr(from, g_peer);
    if (g_st.is_host) {
        if (t == kHello) {
            const std::string name = r.str(), build = r.str();
            if (!r.ok) return;
            if (g_st.state == State::Connected && !from_peer) {
                Buf b = packet(kDeny);
                b.str("The host already has a player");
                send_to(b, from);
                return;
            }
            if (build != build_id()) {
                Buf b = packet(kDeny);
                b.str("Different version");
                send_to(b, from);
                g_st.message = name + " tried to join with a different version";
                return;
            }
            if (g_st.state != State::Connected) {
                g_peer = from;
                g_st.state = State::Connected;
                g_st.peer_name = name.empty() ? "Player" : name;
                g_st.peer_address = addr_text(from);
                g_st.message = g_st.peer_name + " joined";
                g_st.lobby = Lobby{};
                g_st.lobby.seq = 1;
                g_st.lobby.settings_seq = 1;
            }
            g_last_heard = Clock::now();
            Buf b = packet(kWelcome);
            b.str(g_st.my_name);
            send_peer(b);
            send_lobby_locked();
            return;
        }
        if (!from_peer) return;
        g_last_heard = Clock::now();
        if (t == kRequest) {
            const Lobby want = get_lobby(r);
            if (!r.ok) return;
            Lobby& l = g_st.lobby;
            // (The input buffer, delay and cheats are the host's to set: the guest only swaps sides.)
            Lobby merged = l;
            merged.host_slot = want.host_slot;
            if (!same_settings(merged, l)) {
                copy_settings(l, merged);
                l.host_ready = l.guest_ready = 0;
                l.starting = 0;
                ++l.settings_seq;
                ++l.seq;
            }
            send_lobby_locked();
        } else if (t == kReady) {
            const uint8_t ready = r.u8() & 1;
            const uint32_t for_seq = r.u32();
            if (!r.ok) return;
            // (A Ready given before the last settings change doesn't count.)
            if (ready && for_seq != g_st.lobby.settings_seq) return;
            if (g_st.lobby.guest_ready != ready && !g_st.lobby.starting) {
                g_st.lobby.guest_ready = ready;
                ++g_st.lobby.seq;
                send_lobby_locked();
            }
        }
    } else {
        // Guest: only the host we asked for.
        if (!same_addr(from, g_peer)) return;
        if (t == kWelcome) {
            const std::string name = r.str();
            if (!r.ok) return;
            if (g_st.state != State::Connected) {
                g_st.state = State::Connected;
                g_st.peer_name = name.empty() ? "Host" : name;
                g_st.peer_address = addr_text(from);
                g_st.message = "Connected to " + g_st.peer_name;
            }
            g_last_heard = Clock::now();
            return;
        }
        if (t == kDeny) {
            std::string why = r.str();
            if (why.rfind("Different version", 0) == 0) why = "The host is running a different build of the game: use the same download";
            g_st.message = why;
            g_st.state = State::Idle;
            g_run = false;
            return;
        }
        if (g_st.state != State::Connected) return;
        g_last_heard = Clock::now();
        if (t == kLobby) {
            const Lobby l = get_lobby(r);
            if (!r.ok || (l.seq < g_st.lobby.seq && l.seq != 1)) return;
            if (l.settings_seq != g_ready_for) g_want_ready = false;  // settings changed: Ready again
            g_st.lobby = l;
            if (g_pending) {
                if (same_settings(l, g_pending_lobby) || Clock::now() - g_pending_since > std::chrono::seconds(3))
                    g_pending = false;
                else
                    copy_settings(g_st.lobby, g_pending_lobby);  // (still shown as asked until the host has it)
            }
        }
    }
    if (t == kPing && from_peer) {
        const uint64_t stamp = r.u64();
        if (!r.ok) return;
        Buf b = packet(kPong);
        b.u64(stamp);
        send_peer(b);
    } else if (t == kPong && from_peer) {
        const uint64_t stamp = r.u64(), now = now_us();
        if (!r.ok || stamp > now) return;
        const int ms = int((now - stamp + 500) / 1000);
        g_st.ping_ms = g_st.ping_ms < 0 ? ms : (g_st.ping_ms * 3 + ms + 2) / 4;
    } else if (t == kBye && from_peer) {
        lose(g_st.is_host ? "The other player left" : "The host closed the lobby");
    }
}

void loop() {
    auto next_send = Clock::now();
    while (g_run) {
        // Wait up to 10 ms for a packet.
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(g_sock, &fds);
        timeval tv{0, 10000};
        if (select(int(g_sock) + 1, &fds, nullptr, nullptr, &tv) > 0) {
            for (int k = 0; k < 32; ++k) {
                uint8_t buf[600];
                sockaddr_in from{};
                socklen_t fl = sizeof from;
                const int n = int(recvfrom(g_sock, reinterpret_cast<char*>(buf), sizeof buf, 0, reinterpret_cast<sockaddr*>(&from), &fl));
                if (n <= 0) break;
                handle(buf, size_t(n), from);
                if (!g_run) break;
            }
        }
        const auto now = Clock::now();
        std::lock_guard lk(g_mu);
        if (g_st.state == State::Connected && now - g_last_heard > kLostTimeout) {
            lose("Connection lost");
            continue;
        }
        if (g_st.state == State::Joining && now - g_started > kJoinTimeout) {
            g_st.message = "No answer from the host (check the address, the port, and the host's port forwarding)";
            g_st.state = State::Idle;
            g_run = false;
            break;
        }
        if (now < next_send) continue;
        next_send = now + kResend;
        if (g_st.state == State::Joining) {
            Buf b = packet(kHello);
            b.str(g_st.my_name);
            b.str(build_id());
            send_peer(b);
        } else if (g_st.state == State::Connected) {
            Buf ping = packet(kPing);
            ping.u64(now_us());
            send_peer(ping);
            if (g_st.is_host) {
                send_lobby_locked();
            } else {
                if (g_pending) {
                    Buf b = packet(kRequest);
                    put_lobby(b, g_pending_lobby);
                    send_peer(b);
                }
                if (g_want_ready != bool(g_st.lobby.guest_ready)) {
                    Buf b = packet(kReady);
                    b.u8(g_want_ready);
                    b.u32(g_ready_for);
                    send_peer(b);
                }
            }
        }
    }
}

bool net_init(std::string& err) {
#ifdef _WIN32
    static bool done = false;
    if (!done) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { err = "Windows networking didn't start"; return false; }
        done = true;
    }
#endif
    (void)err;
    return true;
}

bool open_socket(uint16_t port, std::string& err) {
    if (!net_init(err)) return false;
    g_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_sock == kNoSock) { err = "Couldn't open a network socket"; return false; }
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons(port);
    if (bind(g_sock, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        close_sock(g_sock);
        g_sock = kNoSock;
        err = port ? "Port " + std::to_string(port) + " is already in use on this PC" : "Couldn't open a network port";
        return false;
    }
#ifdef _WIN32
    u_long nb = 1;
    ioctlsocket(g_sock, FIONBIO, &nb);
#else
    fcntl(g_sock, F_SETFL, fcntl(g_sock, F_GETFL, 0) | O_NONBLOCK);
#endif
    return true;
}

void stop_thread() {
    g_run = false;
    if (g_thread.joinable()) g_thread.join();
    if (g_sock != kNoSock) { close_sock(g_sock); g_sock = kNoSock; }
}

void start_thread() {
    g_run = true;
    g_started = Clock::now();
    g_thread = std::thread(loop);
}

}  // namespace

bool host(const std::string& name, uint16_t port, std::string& err) {
    disconnect();
    if (!open_socket(port, err)) return false;
    {
        std::lock_guard lk(g_mu);
        g_st = Status{};
        g_st.state = State::Hosting;
        g_st.is_host = true;
        g_st.my_name = name.empty() ? "Host" : name;
        g_st.message = "Waiting for the other player on port " + std::to_string(port);
    }
    start_thread();
    return true;
}

bool join(const std::string& name, const std::string& address, std::string& err) {
    disconnect();
    std::string hostpart = address;
    uint16_t port = kDefaultPort;
    hostpart.erase(std::remove_if(hostpart.begin(), hostpart.end(), [](char c) { return c == ' ' || c == '\t'; }), hostpart.end());
    if (const size_t c = hostpart.rfind(':'); c != std::string::npos) {
        const int p = std::atoi(hostpart.c_str() + c + 1);
        if (p <= 0 || p > 65535) { err = "The port after ':' isn't a number from 1 to 65535"; return false; }
        port = uint16_t(p);
        hostpart.resize(c);
    }
    if (hostpart.empty()) { err = "Enter the host's IP address"; return false; }
    if (!net_init(err)) return false;
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    if (getaddrinfo(hostpart.c_str(), nullptr, &hints, &res) != 0 || !res) { err = "Couldn't find the address " + hostpart; return false; }
    sockaddr_in to{};
    std::memcpy(&to, res->ai_addr, sizeof to);
    freeaddrinfo(res);
    to.sin_port = htons(port);
    if (!open_socket(0, err)) return false;
    {
        std::lock_guard lk(g_mu);
        g_st = Status{};
        g_st.state = State::Joining;
        g_st.is_host = false;
        g_st.my_name = name.empty() ? "Player" : name;
        g_st.message = "Connecting to " + addr_text(to) + "...";
        g_peer = to;
        g_pending = false;
        g_want_ready = false;
        g_ready_for = 0;
    }
    start_thread();
    return true;
}

void disconnect() {
    {
        std::lock_guard lk(g_mu);
        if (g_st.state == State::Connected) {
            const Buf b = packet(kBye);
            for (int i = 0; i < 3; ++i) send_peer(b);  // (no answer awaited: sent a few times)
        }
    }
    stop_thread();
    std::lock_guard lk(g_mu);
    const std::string keep = g_st.message;
    g_st = Status{};
    g_st.message = keep;
}

Status status() {
    // (The thread ended by itself -- a failed join, a deny or a lost host: tidy up.)
    if (!g_run && g_thread.joinable()) stop_thread();
    std::lock_guard lk(g_mu);
    return g_st;
}

void change_settings(const Lobby& want) {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || g_st.lobby.starting) return;
    Lobby& l = g_st.lobby;
    if (same_settings(want, l)) return;
    if (g_st.is_host) {
        copy_settings(l, want);
        l.host_ready = l.guest_ready = 0;
        ++l.settings_seq;
        ++l.seq;
        send_lobby_locked();
    } else {
        g_pending = true;
        g_pending_lobby = want;
        g_pending_since = Clock::now();
        Buf b = packet(kRequest);
        put_lobby(b, want);
        send_peer(b);
        copy_settings(l, want);  // shown at once
        l.host_ready = l.guest_ready = 0;
        g_want_ready = false;
    }
}

void set_ready(bool ready) {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || g_st.lobby.starting) return;
    if (g_st.is_host) {
        if (g_st.lobby.host_ready == uint8_t(ready)) return;
        g_st.lobby.host_ready = ready;
        ++g_st.lobby.seq;
        send_lobby_locked();
    } else {
        g_want_ready = ready;
        g_ready_for = g_st.lobby.settings_seq;
        g_st.lobby.guest_ready = ready;  // shown at once
        Buf b = packet(kReady);
        b.u8(ready);
        b.u32(g_ready_for);
        send_peer(b);
    }
}

void start() {
    std::lock_guard lk(g_mu);
    Lobby& l = g_st.lobby;
    if (g_st.state != State::Connected || !g_st.is_host || !l.host_ready || !l.guest_ready || l.starting) return;
    l.starting = 1;
    ++l.seq;
    send_lobby_locked();
}

int input_delay_frames(const Status& s) {
    if (!s.lobby.delay_auto) return s.lobby.delay_frames;
    if (s.ping_ms < 0) return 2;
    return std::min(10, int(std::ceil(s.ping_ms / 2.0 / 16.6667)) + 1);
}

std::string local_addresses() {
    std::string err;
    if (!net_init(err)) return "";
    // The address the system would use to reach the internet (a UDP "connect" sends nothing).
    std::string out;
    const sock_t s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s != kNoSock) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(53);
        inet_pton(AF_INET, "192.0.2.1", &a.sin_addr);  // (a documentation address: never reached)
        if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) {
            sockaddr_in me{};
            socklen_t ml = sizeof me;
            if (getsockname(s, reinterpret_cast<sockaddr*>(&me), &ml) == 0 && me.sin_addr.s_addr != 0) {
                char ip[64];
                if (inet_ntop(AF_INET, &me.sin_addr, ip, sizeof ip)) out = ip;
            }
        }
        close_sock(s);
    }
    return out;
}

}  // namespace hotd3::netplay
