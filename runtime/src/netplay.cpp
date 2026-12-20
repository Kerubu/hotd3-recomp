#include "netplay.h"

#include "updater.h"
#include "netplay_internal.h"
#include "det.h"
#include "hotd3/memory.h"
#include "hotd3/recomp.h"
#include "io/baseboard.h"
#include "io/jvs.h"
#include "io/mediaboard.h"
#include "gpu/gl_backend.h"
#include "platform.h"
#include "settings.h"

#include <SDL3/SDL.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBIW_WINDOWS_UTF8
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <mutex>
#include <vector>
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
std::atomic<int> g_ping_dev{0};  // round trip's typical deviation from its average (ms, smoothed)
static void load_game_assignments(Lobby& l);  // (below: the host's saved lobby settings)
namespace {

// Packets: "HD3N", protocol version, type, then the type's fields (little endian).
constexpr char kMagic[4] = {'H', 'D', '3', 'N'};
constexpr uint8_t kProto = 11;  // (9: the lobby's Game mode; 10: its HOTD2 Elevator, and three more cheats; 11: Set credits)
// (Read once: the network thread must not call getenv while the main thread sets variables -- setenv
// can move the environment under it: a crash seen in testing.)
bool g_trace_on() { static const bool on = std::getenv("HOTD3_NETPLAY_TRACE") != nullptr; return on; }
bool g_stream_on() { static const bool on = std::getenv("HOTD3_NETPLAY_STREAM") != nullptr; return on; }
int g_test_latency() { const char* e = std::getenv("HOTD3_NETPLAY_TEST_LATENCY"); return e ? std::atoi(e) : 0; }  // (read each time: the Debug page sets it)
enum Type : uint8_t { kHello = 1, kWelcome, kDeny, kLobby, kRequest, kReady, kPing, kPong, kBye, kVideo, kAudio, kInput,
                    kSyncIn, kSyncAuth, kSyncHash, kNotice };

constexpr auto kResend = std::chrono::milliseconds(400);    // hello / lobby / ping repeats
constexpr auto kJoinTimeout = std::chrono::seconds(15);     // no answer from the host
constexpr auto kLostTimeout = std::chrono::seconds(15);      // nothing heard while connected ("Timed out" in game)
using Clock = std::chrono::steady_clock;

// What both sides must match: this build's version and when it was compiled.
// The version and the netplay protocol, not when this copy was compiled: the Windows and the Linux download of one
// release were built apart, and so never matched (Harry: a PC and a Steam Deck on v1.2.0, "a different build").
std::string build_id() { return updater::current_version() + " net" + std::to_string(int(kProto)); }

std::mutex g_mu;
Status g_st;
std::atomic<int> g_role{0};  // Role (in game)
uint8_t g_notice = 0;  // (guest) the host's last notice, for the launcher (take_notice): 0 none, else the OpenGL reason bits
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
           a.delay_frames == b.delay_frames && a.cheats == b.cheats && a.quality == b.quality &&
           a.synced_pause == b.synced_pause && a.difficulty == b.difficulty && a.initial_life == b.initial_life &&
           a.max_life == b.max_life && a.violence == b.violence && a.blood == b.blood &&
           a.advertise == b.advertise && a.game_mode == b.game_mode && a.set_credits == b.set_credits;
}
void copy_settings(Lobby& to, const Lobby& from) {
    to.host_slot = from.host_slot; to.buffer = from.buffer; to.delay_auto = from.delay_auto;
    to.delay_frames = from.delay_frames; to.cheats = from.cheats; to.quality = from.quality;
    to.synced_pause = from.synced_pause;
    to.difficulty = from.difficulty; to.initial_life = from.initial_life; to.max_life = from.max_life;
    to.violence = from.violence; to.blood = from.blood; to.advertise = from.advertise;
    to.game_mode = from.game_mode;
    to.set_credits = from.set_credits;
}

struct Buf {
    uint8_t b[1400];  // (a picture chunk: 1100 bytes plus headers)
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
    b.u8(l.cheats); b.u8(l.quality); b.u8(l.host_ready); b.u8(l.guest_ready); b.u8(l.starting);
    b.u8(l.delay_fixed); b.u8(l.widescreen); b.u8(l.wide_aim); b.u8(l.wide_hud); b.u8(l.cutscene_zoom); b.u8(l.subtitles);
    b.u8(l.region); b.u8(l.free_play); b.u8(l.coin_chute); b.u8(l.synced_pause);
    b.u8(l.difficulty); b.u8(l.initial_life); b.u8(l.max_life); b.u8(l.violence); b.u8(l.blood); b.u8(l.advertise);
    b.u8(l.language); b.u8(l.game_mode); b.u8(l.set_credits);
}
Lobby get_lobby(Reader& r) {
    Lobby l;
    l.seq = r.u32(); l.settings_seq = r.u32(); l.host_slot = r.u8() & 1; l.buffer = Buffer(r.u8() & 1); l.delay_auto = r.u8() & 1;
    l.delay_frames = std::min<uint8_t>(r.u8(), 10); l.cheats = r.u8() & kCheatMask; l.quality = std::min<uint8_t>(r.u8(), 3); l.host_ready = r.u8() & 1;
    l.guest_ready = r.u8() & 1; l.starting = r.u8() & 1;
    l.delay_fixed = std::min<uint8_t>(r.u8(), 10); l.widescreen = std::min<uint8_t>(r.u8(), 3); l.wide_aim = r.u8() & 1;
    l.wide_hud = r.u8() & 1; l.cutscene_zoom = std::min<uint8_t>(r.u8(), 2); l.subtitles = r.u8() & 1;
    l.region = std::min<uint8_t>(r.u8(), 3); l.free_play = std::min<uint8_t>(r.u8(), 2); l.coin_chute = std::min<uint8_t>(r.u8(), 2);
    l.synced_pause = r.u8() & 1;
    l.difficulty = std::min<uint8_t>(r.u8(), 4);
    l.initial_life = std::clamp<uint8_t>(r.u8(), 1, 9);
    l.max_life = std::clamp<uint8_t>(r.u8(), l.initial_life, 9);
    l.violence = std::min<uint8_t>(r.u8(), 2);
    l.blood = std::min<uint8_t>(r.u8(), 7);
    l.advertise = std::min<uint8_t>(r.u8(), 1);
    l.language = std::min<uint8_t>(r.u8(), 5);
    l.game_mode = std::min<uint8_t>(r.u8(), 2);
    {
        const uint8_t c = r.u8();
        l.set_credits = c >= 2 && c <= 9 ? c : 0;
    }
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

void sync_lost(const char* why);  // (lockstep: ends the game)
void lose(const char* why) {  // (locked)
    std::fprintf(stderr, "[netplay] %s\n", why);
    if (g_role.load() != 0) sync_lost(why);
    g_st.message = why;
    g_st.state = g_st.is_host ? State::Hosting : State::Idle;
    g_st.peer_name.clear();
    g_st.peer_address.clear();
    g_st.peer_renderer.clear();
    g_st.ping_ms = -1;
    g_st.lobby = Lobby{};
    if (!g_st.is_host) g_run = false;  // a guest stops; a host goes on listening for the next player
}

void on_sync(Type t, Reader& r);         // (lockstep, in game; below)
void on_input(Reader& r);                 // (host, in game)
void on_video(Reader& r);                 // (guest, in game)
void on_audio(Reader& r);                 // (guest, in game)

void handle(const uint8_t* p, size_t n, const sockaddr_in& from) {
    if (n < 6 || std::memcmp(p, kMagic, 4) || p[4] != kProto) return;
    Reader r{p + 6, n - 6};
    const Type t = Type(p[5]);
    std::lock_guard lk(g_mu);
    const bool from_peer = g_st.state == State::Connected && same_addr(from, g_peer);
    if (from_peer && (t == kSyncIn || t == kSyncAuth || t == kSyncHash)) {
        g_last_heard = Clock::now();
        on_sync(t, r);
        return;
    }
    if (g_st.is_host) {
        if (t == kHello) {
            const std::string name = r.str(), build = r.str();
            if (!r.ok) return;
            const std::string renderer = r.str();  // (the joining player's Renderer: the host is warned about OpenGL)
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
                g_st.peer_name = name.empty() ? "Player" : name.substr(0, 12);
                g_st.peer_address = addr_text(from);
                g_st.peer_renderer = r.ok ? renderer : "";
                g_st.message = g_st.peer_name + " joined";
                g_st.lobby = Lobby{};
                load_game_assignments(g_st.lobby);  // (the host's saved settings: they were reset to the defaults here)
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
        if (t == kInput) {
            on_input(r);
            return;
        }
        if (t == kRequest) {
            const Lobby want = get_lobby(r);
            if (!r.ok) return;
            Lobby& l = g_st.lobby;
            // (Every lobby setting is the host's now, sides too: the guest's request changes nothing, and the
            // lobby sent back puts the guest's view right.)
            (void)want;
            Lobby merged = l;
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
                g_st.peer_name = name.empty() ? "Host" : name.substr(0, 12);
                g_st.peer_address = addr_text(from);
                g_st.message.clear();  // (no "Connected to ...": the lobby shows the host by name -- Harry)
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
        if (t == kNotice) {  // (the host stopped the launch: why, once per notice -- each is sent a few times)
            const uint32_t id = r.u32();
            const uint8_t why = r.u8();
            static uint32_t last_id = 0;
            if (r.ok && id != last_id) last_id = id, g_notice = why;
            return;
        }
        if (t == kVideo) { on_video(r); return; }
        if (t == kAudio) { on_audio(r); return; }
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
        // (and how much it varies: the input delay in play covers the spread, not just the average)
        if (g_st.ping_ms >= 0) g_ping_dev = (g_ping_dev.load() * 3 + std::abs(ms - g_st.ping_ms) + 2) / 4;
        g_st.ping_ms = g_st.ping_ms < 0 ? ms : (g_st.ping_ms * 3 + ms + 2) / 4;
    } else if (t == kBye && from_peer) {
        lose(g_st.is_host ? "The other player left" : "The host closed the lobby");
    }
}

void adapt_stream(Clock::time_point now);  // (host, in game; below)

void loop() {
    auto next_send = Clock::now();
    while (g_run) {
        // Wait up to 10 ms for a packet.
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(g_sock, &fds);
        // (Testing: HOTD3_NETPLAY_TEST_LATENCY=ms holds every received packet that long, as a far-away connection.)
        const int test_latency = g_test_latency();
        struct Held { Clock::time_point due; std::vector<uint8_t> data; sockaddr_in from; };
        static std::vector<Held> held;
        timeval tv{0, test_latency > 0 ? 1000 : 10000};
        if (select(int(g_sock) + 1, &fds, nullptr, nullptr, &tv) > 0) {
            for (int k = 0; k < 32; ++k) {
                uint8_t buf[1500];
                sockaddr_in from{};
                socklen_t fl = sizeof from;
                const int n = int(recvfrom(g_sock, reinterpret_cast<char*>(buf), sizeof buf, 0, reinterpret_cast<sockaddr*>(&from), &fl));
                if (n <= 0) break;
                if (test_latency > 0) {
                    held.push_back({Clock::now() + std::chrono::milliseconds(test_latency), std::vector<uint8_t>(buf, buf + n), from});
                    continue;
                }
                handle(buf, size_t(n), from);
                if (!g_run) break;
            }
        }
        if (!held.empty()) {
            const auto t = Clock::now();
            size_t i = 0;
            for (; i < held.size() && held[i].due <= t; ++i) handle(held[i].data.data(), held[i].data.size(), held[i].from);
            held.erase(held.begin(), held.begin() + long(i));
        }
        const auto now = Clock::now();
        if (g_trace_on()) {
            static auto last = now;
            if (now - last > std::chrono::seconds(2)) {
                last = now;
                std::fprintf(stderr, "[netplay] trace: state %d, heard %lld ms ago\n", int(g_st.state),
                             (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - g_last_heard).count());
            }
        }
        std::lock_guard lk(g_mu);
        if (g_st.state == State::Connected && now - g_last_heard > kLostTimeout) {
            lose(g_role.load() != 0 ? "Timed out" : "Connection lost");
            continue;
        }
        if (g_st.state == State::Joining && now - g_started > kJoinTimeout) {
            g_st.message = "No answer from the host (check the address, the port, and the host's port forwarding)";
            g_st.state = State::Idle;
            g_run = false;
            break;
        }
        if (g_st.state == State::Connected && g_role.load() == int(Role::Host)) adapt_stream(now);
        if (now < next_send) continue;
        next_send = now + kResend;
        if (g_st.state == State::Joining) {
            Buf b = packet(kHello);
            b.str(g_st.my_name);
            b.str(build_id());
            b.str(settings::get("renderer"));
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
    // Room for a picture's worth of packets each way (a frame is dozens of them).
    const int big = 4 << 20;
    setsockopt(g_sock, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&big), sizeof big);
    setsockopt(g_sock, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&big), sizeof big);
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
    g_trace_on(); g_stream_on(); g_test_latency();  // (read here, on this thread, before the network thread runs)
    g_run = true;
    g_started = Clock::now();
    g_thread = std::thread(loop);
}



// ---- In game: shared state (g_role: above)
Lobby g_game_lobby;
int g_my_player = 0;

// Host: the stream's picture steps (lines, JPEG quality, pictures a second), lowest first. Automatic
// quality moves between them by what reaches the other player: pictures lost, or the round trip
// growing (the connection's queue filling up), step down; a clean while steps back up.
struct Level { int lines, q, fps; };
constexpr Level kLevels[] = {{360, 40, 30}, {360, 55, 30}, {480, 50, 30}, {480, 60, 45}, {480, 65, 60}};
constexpr int kLevelCount = int(sizeof kLevels / sizeof kLevels[0]);
std::atomic<int> g_level{2};
int level_max() {  // the lobby's quality: the highest step allowed
    switch (g_game_lobby.quality) { case 1: return 1; case 2: return 2; default: return kLevelCount - 1; }
}
int level_min() { return g_game_lobby.quality == 3 ? 2 : 0; }
// Feedback (from the other player's control packets): pictures put together, and lost, so far.
std::atomic<uint32_t> g_fb_frames{0}, g_fb_dropped{0};
std::atomic<uint64_t> g_sent_bytes{0}, g_sent_pics{0};

// Host: the guest's latest controls.
struct RemoteIn { uint32_t seq = 0; float x = 320, y = 240; uint8_t held = 0; uint16_t count[6] = {}; bool any = false; };
std::mutex g_in_mu;
RemoteIn g_in;
uint16_t g_in_taken[6] = {};

void on_input(Reader& r) {
    RemoteIn in;
    in.seq = r.u32();
    const uint32_t xb = r.u32(), yb = r.u32();
    in.held = r.u8();
    for (auto& c : in.count) c = uint16_t(r.u8() | (r.u8() << 8));
    const uint32_t fb_frames = r.u32(), fb_dropped = r.u32();
    if (!r.ok) return;
    g_fb_frames = fb_frames;
    g_fb_dropped = fb_dropped;
    std::memcpy(&in.x, &xb, 4);
    std::memcpy(&in.y, &yb, 4);
    if (!std::isfinite(in.x) || !std::isfinite(in.y)) return;
    std::lock_guard lk(g_in_mu);
    if (g_in.any && int32_t(in.seq - g_in.seq) <= 0) return;  // (an older packet, late)
    if (g_trace_on()) {
        static uint32_t n = 0;
        if (++n % 500 == 1 || std::memcmp(in.count, g_in.count, sizeof in.count))
            std::fprintf(stderr, "[netplay] trace: input %u from the other player (start presses %u)\n", n, in.count[4]);
    }
    if (!g_in.any) std::memcpy(g_in_taken, in.count, sizeof g_in_taken);  // (presses from before don't count)
    in.any = true;
    g_in = in;
}

// Guest: pictures being put together from their packets, and the newest whole one.
struct Assembly { uint32_t id = 0; uint16_t parts = 0, have = 0; std::vector<std::vector<uint8_t>> chunk; };
std::mutex g_vid_mu;
Assembly g_asm[2];
std::vector<uint8_t> g_whole;  // the newest complete picture (meta + size + JPEG)
uint32_t g_whole_id = 0;
bool g_whole_new = false;
uint64_t g_vid_frames = 0, g_vid_dropped = 0;

void on_video(Reader& r) {
    const uint32_t id = r.u32();
    const uint16_t part = uint16_t(r.u8() | (r.u8() << 8)), parts = uint16_t(r.u8() | (r.u8() << 8));
    if (!r.ok || parts == 0 || parts > 2000 || part >= parts) return;
    std::lock_guard lk(g_vid_mu);
    if (g_whole_id && int32_t(id - g_whole_id) <= 0) return;  // older than what's shown
    Assembly* a = nullptr;
    for (auto& x : g_asm)
        if (x.parts && x.id == id) a = &x;
    if (!a) {  // a new picture: in place of the oldest one being put together
        a = !g_asm[0].parts ? &g_asm[0] : !g_asm[1].parts ? &g_asm[1]
                                       : (int32_t(g_asm[0].id - g_asm[1].id) < 0 ? &g_asm[0] : &g_asm[1]);
        if (a->parts && a->have < a->parts) ++g_vid_dropped;
        a->id = id;
        a->parts = parts;
        a->have = 0;
        a->chunk.assign(parts, {});
    }
    if (a->parts != parts || !a->chunk[part].empty()) return;
    a->chunk[part].assign(r.p + r.at, r.p + r.n);
    if (a->chunk[part].empty()) a->chunk[part].push_back(0);  // (never empty: marks it received)
    if (++a->have < a->parts) return;
    g_whole.clear();
    for (auto& c : a->chunk) g_whole.insert(g_whole.end(), c.begin(), c.end());
    g_whole_id = id;
    g_whole_new = true;
    ++g_vid_frames;
    a->parts = 0;
    a->chunk.clear();
    for (auto& x : g_asm)  // (older pictures still being put together won't be shown)
        if (x.parts && int32_t(x.id - id) < 0) { x.parts = 0; x.chunk.clear(); ++g_vid_dropped; }
}

// Guest: sound into the viewer's audio stream.
std::atomic<SDL_AudioStream*> g_audio_out{nullptr};
void on_audio(Reader& r) {
    r.u32();  // (sequence: not needed, a late packet just plays late)
    const size_t bytes = r.n - r.at;
    SDL_AudioStream* as = g_audio_out.load();
    if (!r.ok || !as || bytes % 4) return;
    // Keep the delay down: more than 150 ms waiting (the network bunched packets up) starts over.
    if (SDL_GetAudioStreamQueued(as) > 48000 * 4 * 150 / 1000) SDL_ClearAudioStream(as);
    SDL_PutAudioStreamData(as, r.p + r.at, int(bytes));
}

// Host: the picture encoder (its own thread; the newest picture wins).
std::mutex g_enc_mu;
std::condition_variable g_enc_cv;
std::vector<uint8_t> g_enc_pic;  // BGRA
int g_enc_w = 0, g_enc_h = 0;
FrameMeta g_enc_meta;
bool g_enc_new = false;
std::thread g_enc_thread;
std::atomic<bool> g_enc_run{false};

void put_f32(Buf& b, float f) { uint32_t u; std::memcpy(&u, &f, 4); b.u32(u); }

void encoder() {
    std::vector<uint8_t> rgb, jpg, pic;
    uint32_t id = 0;
    while (g_enc_run) {
        int w, h;
        FrameMeta m;
        {
            std::unique_lock lk(g_enc_mu);
            g_enc_cv.wait_for(lk, std::chrono::milliseconds(100), [] { return g_enc_new || !g_enc_run; });
            if (!g_enc_new) continue;
            g_enc_new = false;
            pic.swap(g_enc_pic);
            w = g_enc_w;
            h = g_enc_h;
            m = g_enc_meta;
        }
        const int level = g_level.load();
        rgb.resize(size_t(w) * size_t(h) * 3);
        for (size_t i = 0, n = size_t(w) * size_t(h); i < n; ++i) {
            rgb[i * 3] = pic[i * 4 + 2];
            rgb[i * 3 + 1] = pic[i * 4 + 1];
            rgb[i * 3 + 2] = pic[i * 4];
        }
        // The blob: what the guest draws over it, the size, then the JPEG.
        Buf head;
        put_f32(head, m.aim_ext);
        head.u8(m.cross_on[0]);
        head.u8(m.cross_on[1]);
        head.u8(uint8_t(level));
        head.u8(0);
        for (int p = 0; p < 2; ++p) { put_f32(head, m.cx[p]); put_f32(head, m.cy[p]); }
        head.u8(uint8_t(w)); head.u8(uint8_t(w >> 8)); head.u8(uint8_t(h)); head.u8(uint8_t(h >> 8));
        jpg.assign(head.b, head.b + head.n);
        stbi_write_jpg_to_func([](void* ctx, void* data, int size) {
            auto* v = static_cast<std::vector<uint8_t>*>(ctx);
            v->insert(v->end(), static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + size);
        }, &jpg, w, h, 3, rgb.data(), kLevels[level].q);
        // Out in packets of up to 1100 bytes (under any internet path's packet size).
        constexpr size_t kChunk = 1100;
        const size_t parts = (jpg.size() + kChunk - 1) / kChunk;
        if (parts > 2000) continue;
        ++id;
        sockaddr_in to;
        {
            std::lock_guard lk(g_mu);
            if (g_st.state != State::Connected) continue;
            to = g_peer;
        }
        for (size_t i = 0; i < parts; ++i) {
            Buf b = packet(kVideo);
            b.u32(id);
            b.u8(uint8_t(i)); b.u8(uint8_t(i >> 8));
            b.u8(uint8_t(parts)); b.u8(uint8_t(parts >> 8));
            const size_t at = i * kChunk, k = std::min(kChunk, jpg.size() - at);
            std::memcpy(b.b + b.n, jpg.data() + at, k);
            b.n += k;
            send_to(b, to);
            // Spread out a little (8 packets a millisecond): a whole picture at once overflows the
            // small queues of home routers and relays, which then lose the end of it.
            if (i % 8 == 7 && i + 1 < parts) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        g_sent_bytes += jpg.size();
        ++g_sent_pics;
    }
}


// (Locked: g_mu.) Once a second: step the stream down on loss or a growing round trip, up after a
// clean five seconds; every ten, a line in the log.
void adapt_stream(Clock::time_point now) {
    static Clock::time_point next = now, hold_until = now, next_log = now + std::chrono::seconds(10);
    static uint32_t last_frames = 0, last_dropped = 0;
    static int clean = 0, base_rtt = -1;
    static uint64_t log_bytes = 0, log_pics = 0;
    static double last_loss = 0;
    if (now < next) return;
    next = now + std::chrono::seconds(1);
    const uint32_t f = g_fb_frames, d = g_fb_dropped;
    const uint32_t df = f - last_frames, dd = d - last_dropped;
    last_frames = f;
    last_dropped = d;
    const double loss = df + dd ? double(dd) / double(df + dd) : 0.0;
    last_loss = loss;
    const int rtt = g_st.ping_ms;
    if (rtt >= 0) base_rtt = base_rtt < 0 ? rtt : std::min(base_rtt + 1, std::max(rtt, 0)) ;  // (lowest seen, creeping up)
    if (rtt >= 0 && rtt < base_rtt) base_rtt = rtt;
    const bool queueing = rtt >= 0 && base_rtt >= 0 && rtt > base_rtt * 2 + 40;
    int lv = g_level.load();
    if ((loss > 0.08 || queueing) && lv > level_min()) {
        --lv;
        hold_until = now + std::chrono::seconds(4);
        clean = 0;
        std::fprintf(stderr, "[netplay] stream down to step %d (%dp, %d/s): %.0f%% of pictures lost, round trip %d ms (best %d)\n",
                     lv, kLevels[lv].lines, kLevels[lv].fps, loss * 100, rtt, base_rtt);
    } else if (loss == 0 && !queueing && df > 0) {
        if (++clean >= 5 && now >= hold_until && lv < level_max()) {
            ++lv;
            clean = 0;
            std::fprintf(stderr, "[netplay] stream up to step %d (%dp, %d/s)\n", lv, kLevels[lv].lines, kLevels[lv].fps);
        }
    } else {
        clean = 0;
    }
    lv = std::clamp(lv, level_min(), level_max());
    g_level = lv;
    if (now >= next_log) {
        next_log = now + std::chrono::seconds(10);
        const uint64_t b = g_sent_bytes.load(), p = g_sent_pics.load();
        std::fprintf(stderr, "[netplay] stream: step %d, %.0f pictures/s, %.1f Mbit/s, %.0f%% lost, round trip %d ms\n", lv,
                     double(p - log_pics) / 10.0, double(b - log_bytes) * 8 / 10.0 / 1e6, last_loss * 100, rtt);
        log_bytes = b;
        log_pics = p;
    }
}
}  // namespace

// The netplay lobby's Game Assignments are kept apart from the single-player ones (the test menu's,
// in the EEPROM): in the settings file as netplay_game_assign = "difficulty,initial life,max life,
// violence,blood,advertise sound". Only the host's count (the guest gets them in the lobby).
static void load_game_assignments(Lobby& l) {
    unsigned v[6] = {2, 3, 5, 1, 1, 1};  // the game's defaults: NORMAL, 3, 5, MEDIUM, GREEN, ON
    const std::string s = settings::get("netplay_game_assign");
    if (!s.empty()) std::sscanf(s.c_str(), "%u,%u,%u,%u,%u,%u", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
    l.difficulty = uint8_t(std::min(v[0], 4u));
    l.initial_life = uint8_t(std::clamp(v[1], 1u, 9u));
    l.max_life = uint8_t(std::clamp(v[2], unsigned(l.initial_life), 9u));
    l.violence = uint8_t(std::min(v[3], 2u));
    l.blood = uint8_t(std::min(v[4], 1u));  // (the game has red and green only)
    l.advertise = uint8_t(std::min(v[5], 1u));
    // The host's other lobby settings from last time: side, input buffer, delay, cheats, synced pause, game mode.
    unsigned o[8] = {0, 0, 1, 2, 0, 1, 0, 0};
    const std::string t = settings::get("netplay_lobby");
    if (!t.empty()) std::sscanf(t.c_str(), "%u,%u,%u,%u,%u,%u,%u,%u", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7]);
    l.host_slot = uint8_t(std::min(o[0], 1u));
    l.buffer = o[1] ? Buffer::HostInputAuthority : Buffer::FairInputDelay;
    l.delay_auto = uint8_t(std::min(o[2], 1u));
    l.delay_frames = uint8_t(std::min(o[3], 10u));
    l.cheats = uint8_t(o[4] & kCheatMask);
    l.synced_pause = uint8_t(std::min(o[5], 1u));
    l.game_mode = uint8_t(std::min(o[6], 2u));
    l.set_credits = uint8_t(o[7] >= 2 && o[7] <= 9 ? o[7] : 0);
}

static void save_game_assignments(const Lobby& l) {
    char s[48];
    std::snprintf(s, sizeof s, "%u,%u,%u,%u,%u,%u", l.difficulty, l.initial_life, l.max_life, l.violence, l.blood, l.advertise);
    char t[48];
    std::snprintf(t, sizeof t, "%u,%u,%u,%u,%u,%u,%u,%u", l.host_slot, unsigned(l.buffer), l.delay_auto, l.delay_frames, l.cheats,
                  l.synced_pause, l.game_mode, l.set_credits);
    if (settings::get("netplay_game_assign") == s && settings::get("netplay_lobby") == t) return;
    settings::set("netplay_game_assign", s);
    settings::set("netplay_lobby", t);
    settings::save();
}

bool host(const std::string& name, uint16_t port, std::string& err) {
    disconnect();
    if (!open_socket(port, err)) return false;
    {
        std::lock_guard lk(g_mu);
        g_st = Status{};
        g_st.state = State::Hosting;
        g_st.is_host = true;
        g_st.my_name = name.empty() ? "Host" : name;
        load_game_assignments(g_st.lobby);
        g_st.message = "Waiting for the other player on port " + std::to_string(port);
    }
    start_thread();
    return true;
}

// Debug mode's "Test netplay menu" (Harry: "open the netplay menu with a fake 2nd player that does nothing"): the
// lobby as the host sees it with a player joined, with no network at all. The other player never readies, so no
// game starts from it; Disconnect leaves it.
void test_lobby(const std::string& name) {
    disconnect();
    std::lock_guard lk(g_mu);
    g_st = Status{};
    g_st.state = State::Connected;
    g_st.is_host = true;
    g_st.my_name = name.empty() ? "Host" : name;
    g_st.peer_name = "Test player";
    g_st.peer_address = "127.0.0.1:" + std::to_string(kDefaultPort);
    g_st.ping_ms = 20;
    load_game_assignments(g_st.lobby);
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

void send_opengl_notice(bool guest_gl, bool host_gl) {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || !g_st.is_host) return;
    static uint32_t id = 0;
    Buf b = packet(kNotice);
    b.u32(++id);
    b.u8(uint8_t((guest_gl ? 1 : 0) | (host_gl ? 2 : 0)));
    for (int i = 0; i < 3; ++i) send_peer(b);  // (no answer awaited: sent a few times)
}

int take_notice() {
    std::lock_guard lk(g_mu);
    const int n = g_notice;
    g_notice = 0;
    return n;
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
        save_game_assignments(l);  // (the host's own netplay ones, for next time)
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
    // What the game must see the same on both PCs: fixed now, from this (the host's) side.
    l.delay_fixed = uint8_t(input_delay_frames(g_st));
    {
        std::string ws = settings::get("widescreen");
        if (ws == "auto") {  // "Match display": this PC's screen shape
            SDL_Rect r{};
            const SDL_DisplayID d = SDL_GetPrimaryDisplay();
            const double a = d && SDL_GetDisplayBounds(d, &r) && r.h > 0 ? double(r.w) / r.h : 4.0 / 3.0;
            ws = a < 1.45 ? "0" : a < 1.7 ? "16:10" : a < 2.0 ? "16:9" : "21:9";
        }
        l.widescreen = ws == "16:9" ? 1 : ws == "16:10" ? 2 : ws == "21:9" ? 3 : 0;
    }
    l.wide_aim = settings::get("wide_aim") != "0";
    l.wide_hud = settings::get("wide_hud") != "0";
    l.cutscene_zoom = uint8_t(std::clamp(std::atoi(settings::get("cutscene_zoom").c_str()), 0, 2));
    l.subtitles = settings::get("subtitles") != "0";
    {
        std::string rg = settings::get("region");
        if (rg == "system") rg = io::baseboard::system_region();
        l.region = rg == "japan" ? 0 : rg == "usa" ? 1 : rg == "export" ? 2 : 3;
    }
    {
        // (The game's language, for the Export region: each PC's own before -- the two games then went apart and
        // crashed, a GitHub report: "connecting in Japanese" against English.)
        std::string lg = settings::get("language");
        if (lg == "system") lg = io::baseboard::system_language();
        l.language = lg == "english" ? 1 : lg == "german" ? 2 : lg == "french" ? 3 : lg == "spanish" ? 4 : lg == "italian" ? 5 : 0;
    }
    {
        const std::string fp = settings::get("free_play"), ch = settings::get("coin_chute");
        l.free_play = fp == "on" ? 1 : fp == "off" ? 2 : 0;
        l.coin_chute = ch == "common" ? 1 : ch == "individual" ? 2 : 0;
    }
    ++l.seq;
    send_lobby_locked();
}

// ---- In game

void begin_game() {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || !g_st.lobby.starting) return;
    g_game_lobby = g_st.lobby;
    const bool host_p1 = g_game_lobby.host_slot == 0;
    g_my_player = g_st.is_host == host_p1 ? 0 : 1;
    g_role = int(g_st.is_host ? Role::Host : Role::Guest);
    g_level = g_game_lobby.quality == 1 ? 1 : g_game_lobby.quality == 3 ? kLevelCount - 1 : 2;
    if (g_st.is_host && !g_enc_run && g_stream_on()) {
        g_enc_run = true;
        g_enc_thread = std::thread(encoder);
    }
}

Role game_role() { return Role(g_role.load()); }
bool streaming() {  // (the picture-streaming mode, HOTD3_NETPLAY_STREAM: else lockstep, with no picture or sound sent)
    static const bool stream = std::getenv("HOTD3_NETPLAY_STREAM") != nullptr;
    return stream && game_role() == Role::Host;
}
int my_player() { return g_my_player; }
int remote_player() { return g_my_player ^ 1; }
Lobby game_lobby() { return g_game_lobby; }
bool peer_present() {
    std::lock_guard lk(g_mu);
    return g_st.state == State::Connected;
}

void stream_size(int pic_w, int pic_h, int& w, int& h) {
    // 480 lines (the arcade's own), as wide as the picture's shape, even sizes for the JPEG.
    h = std::min(kLevels[g_level.load()].lines, pic_h > 0 ? pic_h : 480);
    w = pic_h > 0 ? int(std::lround(double(pic_w) * h / pic_h)) : 640;
    w &= ~1;
    h &= ~1;
}

void host_frame(const uint8_t* bgra, int w, int h, const FrameMeta& m) {
    if (game_role() != Role::Host || w <= 0 || h <= 0) return;
    // The step's pictures a second (the game makes 60): the rest aren't sent.
    {
        static auto next = Clock::now();
        const auto now = Clock::now();
        if (now < next) return;
        const auto step = std::chrono::microseconds(1'000'000 / kLevels[g_level.load()].fps);
        next = std::max(next + step, now + step - std::chrono::milliseconds(4));
    }
    {
        std::lock_guard lk(g_enc_mu);
        g_enc_pic.assign(bgra, bgra + size_t(w) * size_t(h) * 4);
        g_enc_w = w;
        g_enc_h = h;
        g_enc_meta = m;
        g_enc_new = true;
    }
    g_enc_cv.notify_one();
}

void host_audio(const int16_t* pcm, int frames) {
    if (!streaming()) return;
    // 5 ms packets (240 frames: 960 bytes).
    static int16_t acc[240 * 2];
    static int have = 0;
    static uint32_t seq = 0;
    sockaddr_in to;
    {
        std::lock_guard lk(g_mu);
        if (g_st.state != State::Connected) return;
        to = g_peer;
    }
    for (int i = 0; i < frames; ++i) {
        acc[have * 2] = pcm[i * 2];
        acc[have * 2 + 1] = pcm[i * 2 + 1];
        if (++have == 240) {
            Buf b = packet(kAudio);
            b.u32(++seq);
            std::memcpy(b.b + b.n, acc, sizeof acc);
            b.n += sizeof acc;
            send_to(b, to);
            have = 0;
        }
    }
}

bool remote_input(float& x, float& y, unsigned& held, int presses[6]) {
    std::lock_guard lk(g_in_mu);
    for (int a = 0; a < 6; ++a) presses[a] = 0;
    if (!g_in.any || !peer_present()) { held = 0; return false; }
    x = g_in.x;
    y = g_in.y;
    held = g_in.held;
    for (int a = 0; a < 6; ++a) {
        presses[a] = std::min(5, int(uint16_t(g_in.count[a] - g_in_taken[a])));
        g_in_taken[a] = g_in.count[a];
        if (presses[a] && g_trace_on())
            std::fprintf(stderr, "[netplay] trace: the other player pressed action %d (aim %.0f,%.0f)\n", a, x, y);
    }
    return true;
}

// Frames of input delay a round trip needs: the controls travel one way, plus room for the spread of the
// round trip and for each PC sending once per frame.
int delay_for(int rtt_ms, int dev_ms) {
    return std::clamp(int(std::ceil((rtt_ms / 2.0 + 1.5 * dev_ms + 12.0) / 16.6667)), 1, 12);
}
int input_delay_frames(const Status& s) {
    if (!s.lobby.delay_auto) return s.lobby.delay_frames;
    if (s.ping_ms < 0) return 2;
    return delay_for(s.ping_ms, g_ping_dev.load());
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

namespace hotd3::netplay::detail {

bool take_picture(std::vector<uint8_t>& blob, uint64_t* frames, uint64_t* dropped) {
    std::lock_guard lk(g_vid_mu);
    if (frames) *frames = g_vid_frames;
    if (dropped) *dropped = g_vid_dropped;
    if (!g_whole_new) return false;
    g_whole_new = false;
    blob.swap(g_whole);
    return true;
}

void set_audio_out(SDL_AudioStream* s) { g_audio_out = s; }

void picture_counts(uint64_t& frames, uint64_t& dropped) {
    std::lock_guard lk(g_vid_mu);
    frames = g_vid_frames;
    dropped = g_vid_dropped;
}

void send_input(float x, float y, unsigned held, const uint16_t counts[6]) {
    static uint32_t seq = 0;
    Buf b = packet(kInput);
    b.u32(++seq);
    put_f32(b, x);
    put_f32(b, y);
    b.u8(uint8_t(held));
    for (int a = 0; a < 6; ++a) { b.u8(uint8_t(counts[a])); b.u8(uint8_t(counts[a] >> 8)); }
    {
        std::lock_guard vk(g_vid_mu);
        b.u32(uint32_t(g_vid_frames));
        b.u32(uint32_t(g_vid_dropped));
    }
    std::lock_guard lk(g_mu);
    if (g_st.state == State::Connected) send_peer(b);
}

std::string peer_name() {
    std::lock_guard lk(g_mu);
    return g_st.peer_name;
}
int ping_ms() {
    std::lock_guard lk(g_mu);
    return g_st.ping_ms;
}

}  // namespace hotd3::netplay::detail

namespace hotd3::netplay {

// ================================================================ lockstep
// Both PCs run the game in deterministic mode (det.h); each vblank they agree on both players'
// controls for that frame before the game sees them.
// - Fair Input Delay: each side's own controls take effect `delay_fixed` frames after they were read,
//   on both PCs alike; a frame waits (the game frozen) until the other side's controls for it arrive.
// - Host Input Authority: the host's controls take effect at once with the guest's newest that have
//   arrived; the host sends the pair it used for each frame, and the guest plays exactly those.
// Every 128 frames both sides compare a fingerprint of the game's memory (a slice per frame): a
// difference means the games went apart (a desync), shown in the window title and the log.
namespace {
constexpr uint32_t kRing = 1024, kNone = UINT32_MAX;
constexpr uint32_t kResendFrames = 24;  // frames of controls repeated in each packet (losses)
struct PadSlot { uint32_t frame = kNone; io::PadFrame pad; };
struct PairSlot { uint32_t frame = kNone; io::PadFrame pad[2]; };
std::mutex g_sy_mu;
std::condition_variable g_sy_cv;
PadSlot g_mine[kRing], g_theirs[kRing];
PairSlot g_auth[kRing];
uint32_t g_mine_newest = kNone, g_auth_newest = kNone;
io::PadFrame g_theirs_latest;
// Synced pause: a player's pause flag rising in a frame's controls freezes both games at that frame, until
// neither player wants the pause (each PC's wish rides on its lockstep packets).
std::atomic<bool> g_pause_want{false};
uint32_t g_frozen_at = 0xFFFFFFFFu;     // the frame both games are frozen at (kNone: not frozen)
int g_paused_by = -1;                   // who paused (player index), while frozen
uint32_t g_peer_pause_frame = 0xFFFFFFFFu;  // the other PC's latest report: frozen at this frame...
bool g_peer_pause_want = false;             // ...and still wanting the pause
bool g_last_pause[2] = {false, false};
uint32_t g_theirs_newest = 0xFFFFFFFFu;  // the newest frame the other PC has sent controls for (where its game is)
constexpr uint32_t kHiaLead = 12;  // Host Input Authority: how far the host's game may run ahead of the other PC's
bool g_sync_on = false, g_hia = false;
int g_delay = 2;
int auto_delay_target() { return g_st.ping_ms < 0 ? g_delay : delay_for(g_st.ping_ms, g_ping_dev.load()); }
std::string g_end_msg;
bool g_peer_started = false;  // the other side's game sent its first frame (the synced start)
uint32_t g_return_frame = 0xFFFFFFFFu;  // the frame the game reached the logo screen (the session ends)
std::atomic<bool> g_end_pending{false};  // (sync_mark_game_end: the session ends at the next frame)
bool g_played = false;        // a start button was pressed in this session (the logo screen after it ends it)
// Desync check
std::map<uint32_t, uint64_t> g_fp_mine, g_fp_theirs;
uint32_t g_desync_cycle = kNone;

void put_pad(Buf& b, const io::PadFrame& f) {
    b.u8(uint8_t(f.x)); b.u8(uint8_t(f.x >> 8)); b.u8(uint8_t(f.y)); b.u8(uint8_t(f.y >> 8));
    b.u8(uint8_t(f.px)); b.u8(uint8_t(uint16_t(f.px) >> 8)); b.u8(uint8_t(f.py)); b.u8(uint8_t(uint16_t(f.py) >> 8));
    b.u8(f.bits);
    b.u8(f.flags);
}
io::PadFrame get_pad(Reader& r) {
    io::PadFrame f;
    f.x = uint16_t(r.u8() | r.u8() << 8);
    f.y = uint16_t(r.u8() | r.u8() << 8);
    f.px = int16_t(uint16_t(r.u8() | r.u8() << 8));
    f.py = int16_t(uint16_t(r.u8() | r.u8() << 8));
    f.bits = r.u8();
    f.flags = r.u8();
    return f;
}

// Lockstep packets wait here (g_sy_mu held) and go out from flush_outbox (g_sy_mu not held): the
// network thread takes g_mu then g_sy_mu, so g_mu is never taken while g_sy_mu is held.
std::vector<Buf> g_outbox;
void queue_peer(const Buf& b) { g_outbox.push_back(b); }
void flush_outbox() {  // (neither lock held)
    std::vector<Buf> out;
    {
        std::lock_guard lk(g_sy_mu);
        out.swap(g_outbox);
    }
    if (out.empty()) return;
    std::lock_guard lk(g_mu);
    if (g_st.state == State::Connected)
        for (const Buf& b : out) send_peer(b);
}
void send_mine() {  // (g_sy_mu held) this side's newest controls, repeated
    if (g_mine_newest == kNone) return;
    Buf b = packet(kSyncIn);
    const uint32_t count = std::min(kResendFrames, g_mine_newest + 1);
    b.u32(g_mine_newest);
    b.u8(uint8_t(count));
    for (uint32_t f = g_mine_newest + 1 - count; f <= g_mine_newest; ++f) put_pad(b, g_mine[f % kRing].pad);
    b.u32(g_frozen_at);
    b.u8(g_pause_want.load() ? 1 : 0);
    queue_peer(b);
}
void send_auth() {  // (g_sy_mu held; host, Host Input Authority)
    if (g_auth_newest == kNone) return;
    Buf b = packet(kSyncAuth);
    const uint32_t count = std::min(kResendFrames, g_auth_newest + 1);
    b.u32(g_auth_newest);
    b.u8(uint8_t(count));
    for (uint32_t f = g_auth_newest + 1 - count; f <= g_auth_newest; ++f) {
        put_pad(b, g_auth[f % kRing].pad[0]);
        put_pad(b, g_auth[f % kRing].pad[1]);
    }
    b.u32(g_frozen_at);
    b.u8(g_pause_want.load() ? 1 : 0);
    queue_peer(b);
}

void check_fingerprints() {  // (g_sy_mu held)
    for (auto it = g_fp_mine.begin(); it != g_fp_mine.end();) {
        auto t = g_fp_theirs.find(it->first);
        if (t == g_fp_theirs.end()) { ++it; continue; }
        if (t->second != it->second && g_desync_cycle == kNone) {
            g_desync_cycle = it->first;
            std::fprintf(stderr, "[netplay] DESYNC: the two games went apart by frame %u (fingerprints %016llx / %016llx)\n",
                         (it->first + 1) * 128, (unsigned long long)it->second, (unsigned long long)t->second);
        }
        g_fp_theirs.erase(t);
        it = g_fp_mine.erase(it);
    }
    while (g_fp_mine.size() > 64) g_fp_mine.erase(g_fp_mine.begin());
    while (g_fp_theirs.size() > 64) g_fp_theirs.erase(g_fp_theirs.begin());
}

// Each frame, one 1/128 slice of guest RAM (1 MiB) into the running fingerprint.
void fingerprint_step(uint32_t frame) {
    static uint64_t h = 0;
    const uint32_t k = frame % 128;
    if (k == 0) h = 0x9E3779B97F4A7C15ull;
    const uint32_t slice = mem::kRamSize / 128;
    for (uint32_t pg = k * slice; pg < (k + 1) * slice; pg += 4096) {
        if (det::gpu_page(pg >> 12)) continue;  // (render targets: renderer-dependent, not game state)
        const uint64_t* w = reinterpret_cast<const uint64_t*>(host_ptr(pg));
        for (uint32_t i = 0; i < 512; ++i) h = (h ^ w[i]) * 0x100000001B3ull + (h >> 29);
    }
    if (k == 127) {
        const uint32_t cycle = frame / 128;
        std::lock_guard lk(g_sy_mu);
        g_fp_mine[cycle] = h;
        if (cycle < 4) std::fprintf(stderr, "[netplay] fingerprint %u: %016llx\n", cycle, (unsigned long long)h);
        check_fingerprints();
        Buf b = packet(kSyncHash);
        b.u32(cycle);
        b.u64(h);
        queue_peer(b);
    }
    flush_outbox();
}
}  // namespace

namespace {
void read_pause_state(Reader& r) {  // (g_sy_mu held) the pause report at the end of a controls packet
    const uint32_t frozen = r.u32();
    const uint8_t want = r.u8();
    if (!r.ok) return;
    g_peer_pause_frame = frozen;
    g_peer_pause_want = want & 1;
}
void on_sync(Type t, Reader& r) {  // (g_mu held)
    std::lock_guard lk(g_sy_mu);
    if (t != kSyncHash) g_peer_started = true;
    if (t == kSyncIn) {
        const uint32_t newest = r.u32(), count = r.u8();
        if (!r.ok || count == 0 || count > newest + 1) return;
        for (uint32_t f = newest + 1 - count; f <= newest; ++f) {
            const io::PadFrame p = get_pad(r);
            if (!r.ok) return;
            g_theirs[f % kRing] = PadSlot{f, p};
            if (f == newest && (g_theirs_newest == kNone || newest >= g_theirs_newest)) g_theirs_latest = p, g_theirs_newest = newest;
        }
        read_pause_state(r);
    } else if (t == kSyncAuth) {
        const uint32_t newest = r.u32(), count = r.u8();
        if (!r.ok || count == 0 || count > newest + 1) return;
        for (uint32_t f = newest + 1 - count; f <= newest; ++f) {
            PairSlot s{f, {get_pad(r), get_pad(r)}};
            if (!r.ok) return;
            g_auth[f % kRing] = s;
        }
        read_pause_state(r);
    } else if (t == kSyncHash) {
        const uint32_t cycle = r.u32();
        const uint64_t h = r.u64();
        if (!r.ok) return;
        g_fp_theirs[cycle] = h;
        check_fingerprints();
    }
    g_sy_cv.notify_all();
}

void sync_lost(const char* why) {  // (g_mu held)
    std::lock_guard lk(g_sy_mu);
    if (g_end_msg.empty()) g_end_msg = why;
    g_sy_cv.notify_all();
}
}  // namespace

void force_game_settings() {
    const Lobby l = g_game_lobby;
    platform::set_env("HOTD3_CHEAT_AMMO", (l.cheats & kCheatAmmo) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_LIVES", (l.cheats & kCheatLives) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_OFFSCREEN_RELOAD", (l.cheats & kCheatOffscreenReload) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_SHOW_SCORE", (l.cheats & kCheatShowScore) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_FAST_FORWARD", "0");
    platform::set_env("HOTD3_CHEAT_TURBO", (l.cheats & kCheatTurbo) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_INSTANT_RELOAD", (l.cheats & kCheatInstantReload) ? "1" : "0");
    platform::set_env("HOTD3_CHEAT_SLOW_RELOAD", (l.cheats & kCheatSlowReload) ? "1" : "0");
    static const char* const ws[] = {"0", "16:9", "16:10", "21:9"};
    platform::set_env("HOTD3_WIDESCREEN", ws[l.widescreen & 3]);
    platform::set_env("HOTD3_WIDE_AIM", l.wide_aim ? "1" : "0");
    platform::set_env("HOTD3_UNCENSORED", "1");
    // (Custom music: its own BGM.AFS, whose tracks the game streams into its memory -- with one PC's own music the
    // games went apart as the music played. The game's own on both.)
    platform::set_env("HOTD3_CUSTOM_MUSIC", "0");
    // (Full zombie shadows: each zombie's spawn data in the game's memory -- the same on both, off.)
    platform::set_env("HOTD3_FULL_SHADOWS", "off");
    platform::set_env("HOTD3_GAME_MODE", l.game_mode == 2 ? "hotd2_elevator" : l.game_mode == 1 ? "time_attack" : "arcade");  // (the lobby's, the host's to set)
    platform::set_env("HOTD3_RECOMP_CREDITS", "1");
    platform::unset_env("HOTD3_BOARD_ID_LINE1");  // (custom Board ID text: written in RAM, so the board's own for both)
    platform::unset_env("HOTD3_BOARD_ID_LINE2");  // (the staff roll's list in RAM: the same for both players)  // (cutscene timing differs: the same for both players)
    // HUD in widescreen, cutscene bars and subtitles: each player's own (only drawn differently). Except
    // "Zoomed to fill", which changes the game's camera: in netplay it shows as "On, without borders".
    if (const char* z = std::getenv("HOTD3_CUTSCENE_ZOOM"); z && (!std::strcmp(z, "1") || !std::strcmp(z, "on")))
        platform::set_env("HOTD3_CUTSCENE_ZOOM", "2");
    static const char* const rg[] = {"japan", "usa", "export", "auto"};
    static const char* const lg[] = {"auto", "english", "german", "french", "spanish", "italian"};
    // (Each PC on its own region was tried: the games went apart within 2 seconds -- Harry's test 63.)
    platform::set_env("HOTD3_REGION", rg[std::min<int>(l.region, 3)]);
    // (The language too: with each PC's own, the games went apart within 2 seconds -- Harry's test 64.)
    platform::set_env("HOTD3_LANGUAGE", lg[std::min<int>(l.language, 5)]);
    std::fprintf(stderr, "[netplay] the host's region %s and language %s on both PCs\n", rg[std::min<int>(l.region, 3)], lg[std::min<int>(l.language, 5)]);
    platform::set_env("HOTD3_RATING_SCREEN", "0");  // (the USA region's age rating screen: the same)
    platform::set_env("HOTD3_JAPAN_WARNING", "0");  // (the Japan region's start-up warning: skipped on both PCs)
    // (Netplay: always free play, with a common coin chute -- one PRESS START BUTTON / FREE PLAY prompt.)
    // (Or the lobby's Set credits: that many credits in one pool for both, no coins, free play off.)
    platform::set_env("HOTD3_FREE_PLAY", l.set_credits ? "off" : "on");
    platform::set_env("HOTD3_COIN_CHUTE", "common");
    platform::set_env("HOTD3_SET_CREDITS", l.set_credits ? std::to_string(l.set_credits).c_str() : "off");
    platform::set_env("HOTD3_TEST_MODE", "");
    const std::string ga = std::to_string(l.difficulty) + "," + std::to_string(l.initial_life) + "," + std::to_string(l.max_life) + "," +
                           std::to_string(l.violence) + "," + std::to_string(l.blood) + "," + std::to_string(l.advertise);
    platform::set_env("HOTD3_GAME_ASSIGN", ga.c_str());
}

void sync_begin() {
    if (!det::g_on || game_role() == Role::None) return;
    // A fresh save folder for the session on both PCs (the game starts from the same saves; this
    // PC's own saves are left alone). (Here, right before the game: not for helper runs before it.)
    std::error_code ec;
    std::filesystem::remove_all("work/netplay_hdd", ec);
    std::filesystem::create_directories("work/netplay_hdd", ec);
    platform::set_env("HOTD3_HDD_DIR", "work/netplay_hdd");
    // (and the same board on both: the optional dumps in work/bios aren't used)
    io::baseboard::forget_dumps();
    io::mediaboard::forget_flash();
    std::lock_guard lk(g_sy_mu);
    g_sync_on = true;
    g_hia = g_game_lobby.buffer == Buffer::HostInputAuthority;
    g_delay = g_hia ? 0 : std::clamp<int>(g_game_lobby.delay_fixed, 1, 12);
    std::fprintf(stderr, "[netplay] lockstep: %s, input delay %d frames; you are Player %d\n",
                 g_hia ? "Host Input Authority" : "Fair Input Delay", g_delay, g_my_player + 1);
}

bool sync_active() { return g_sync_on; }
int sync_input_delay() { std::lock_guard lk(g_sy_mu); return g_delay; }
bool sync_host_authority() { return g_hia; }

std::string sync_end_message() {
    std::lock_guard lk(g_sy_mu);
    if (!g_end_msg.empty()) return g_end_msg;
    return "";
}

std::string sync_desync_note() {
    std::lock_guard lk(g_sy_mu);
    return g_desync_cycle == kNone ? "" : "desync at frame " + std::to_string((g_desync_cycle + 1) * 128);
}

// Every 10 s of play, how long this PC waited for the other one (the log shows a slow connection or PC).
int64_t g_wait_ns = 0, g_wait_max_ns = 0;
void wait_stats(uint32_t n) {
    static Clock::time_point since = Clock::now();
    static uint32_t frames = 0;
    ++frames;
    const auto now = Clock::now();
    if (now - since < std::chrono::seconds(10)) return;
    const double secs = std::chrono::duration<double>(now - since).count();
    std::fprintf(stderr, "[netplay] frame %u: %.0f frames/s over %.0f s; waited %lld ms for the other PC (longest %lld ms); round trip %d ms\n",
                 n, frames / secs, secs, (long long)(g_wait_ns / 1000000), (long long)(g_wait_max_ns / 1000000), g_st.ping_ms);
    since = now;
    frames = 0;
    g_wait_ns = g_wait_max_ns = 0;
}

void sync_frame(uint64_t frame64, io::PadFrame* pads) {
    const uint32_t n = uint32_t(frame64);
    wait_stats(n);
    const int me = g_my_player, other = me ^ 1;
    const io::PadFrame local = pads[me], neutral{};
    std::unique_lock lk(g_sy_mu);
    if (!g_end_msg.empty()) { pads[0] = pads[1] = neutral; return; }  // (the session is over: the game closes)
    const bool host = game_role() == Role::Host;
    auto wait_for = [&](auto ready, auto resend) {
        auto last_send = Clock::now();
        const auto wait0 = Clock::now();
        struct Skip {  // (waiting for the other PC: virtual time doesn't rush to catch up afterwards)
            Clock::time_point t0;
            ~Skip() {
                const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
                det::skip_wall(ns);
                g_wait_ns += ns;
                g_wait_max_ns = std::max<int64_t>(g_wait_max_ns, ns);
            }
        } skip{wait0};
        lk.unlock();
        flush_outbox();
        lk.lock();
        while (!ready()) {
            if (!g_end_msg.empty()) return false;
            g_sy_cv.wait_for(lk, std::chrono::milliseconds(5));
            if (Clock::now() - last_send > std::chrono::milliseconds(30)) {  // (the other side may be waiting on a lost packet)
                resend();
                lk.unlock();
                flush_outbox();
                lk.lock();
                last_send = Clock::now();
            }
        }
        return true;
    };
    // The synced start: the first frame waits until the other PC's game has started too (whoever loads
    // faster waits), so both play from the same moment.
    if (!g_peer_started) {
        if (g_mine_newest == kNone) {  // (something for the other side to see: our first frame)
            g_mine[n % kRing] = PadSlot{n, neutral};
            g_mine_newest = n;
        }
        send_mine();
        if (!wait_for([&] { return g_peer_started; }, [&] { send_mine(); })) { pads[0] = pads[1] = neutral; return; }
        std::fprintf(stderr, "[netplay] both games started (frame %u)\n", n);
    }
    if (g_hia && host) {
        // (The other PC's game may fall behind -- a slower PC, a lost packet: the host waits for it rather than
        // running away, as in Fair Input Delay; the packets repeat only the newest frames.)
        if (n > kHiaLead &&
            !wait_for([&] { return g_theirs_newest != kNone && g_theirs_newest + kHiaLead >= n; }, [&] { send_auth(); })) {
            pads[0] = pads[1] = neutral;
            return;
        }
        pads[me] = local;
        pads[other] = g_theirs_latest;
        g_auth[n % kRing] = PairSlot{n, {pads[0], pads[1]}};
        g_auth_newest = n;
        send_auth();
    } else if (g_hia) {
        g_mine[n % kRing] = PadSlot{n, local};
        g_mine_newest = n;
        send_mine();
        if (!wait_for([&] { return g_auth[n % kRing].frame == n; }, [&] { send_mine(); })) { pads[0] = pads[1] = neutral; return; }
        pads[0] = g_auth[n % kRing].pad[0];
        pads[1] = g_auth[n % kRing].pad[1];
    } else {
        // Auto input delay: follow the connection during play. Each PC sets its own controls' delay, and the
        // stream of them stays whole either way, so both games still see the same controls on every frame:
        // one longer = this frame's controls fill two frames; one shorter = this frame's read is dropped
        // (the frame it would go to already has controls, sent last frame).
        bool skip = false;
        if (g_game_lobby.delay_auto && n >= uint32_t(g_delay)) {
            const int want = auto_delay_target();
            static uint32_t last_change = 0, low_since = kNone;
            if (want > g_delay && n - last_change >= 30) {
                const uint32_t gap = n + uint32_t(g_delay);
                g_mine[gap % kRing] = PadSlot{gap, local};
                ++g_delay;
                last_change = n;
                low_since = kNone;
                std::fprintf(stderr, "[netplay] frame %u: input delay up to %d frames (round trip %d ms, varies %d ms)\n", n, g_delay,
                             g_st.ping_ms, g_ping_dev.load());
            } else if (want < g_delay) {
                if (low_since == kNone) low_since = n;
                if (n - low_since >= 600 && n - last_change >= 600) {  // (down only after 10 s of a steadier connection)
                    --g_delay;
                    skip = true;
                    last_change = n;
                    low_since = kNone;
                    std::fprintf(stderr, "[netplay] frame %u: input delay down to %d frames (round trip %d ms, varies %d ms)\n", n,
                                 g_delay, g_st.ping_ms, g_ping_dev.load());
                }
            } else {
                low_since = kNone;
            }
        }
        const uint32_t at = n + uint32_t(g_delay);
        if (!skip) {
            g_mine[at % kRing] = PadSlot{at, local};
            g_mine_newest = at;
        }
        send_mine();
        if (n < uint32_t(g_delay)) {
            pads[0] = pads[1] = neutral;
        } else {
            if (!wait_for([&] { return g_theirs[n % kRing].frame == n; }, [&] { send_mine(); })) { pads[0] = pads[1] = neutral; return; }
            pads[me] = g_mine[n % kRing].pad;
            pads[other] = g_theirs[n % kRing].pad;
        }
    }
    // Synced pause: a pause flag that rises in this frame's controls freezes both games here.
    {
        const bool pz[2] = {bool(pads[0].flags & io::kPadFlagPause), bool(pads[1].flags & io::kPadFlagPause)};
        const bool rise0 = pz[0] && !g_last_pause[0], rise1 = pz[1] && !g_last_pause[1];
        g_last_pause[0] = pz[0];
        g_last_pause[1] = pz[1];
        if ((rise0 || rise1) && g_game_lobby.synced_pause) {
            g_frozen_at = n;
            g_paused_by = rise0 ? 0 : 1;
            std::fprintf(stderr, "[netplay] frame %u: paused by Player %d\n", n, g_paused_by + 1);
            const bool ok = wait_for([&] { return !g_pause_want.load() && g_peer_pause_frame == n && !g_peer_pause_want; },
                                     [&] { if (g_hia && host) send_auth(); else send_mine(); });
            // (the other PC may still be waiting for this side's "resume": the next packets say so too)
            g_frozen_at = n;
            g_paused_by = -1;
            if (!ok) { pads[0] = pads[1] = neutral; return; }
            std::fprintf(stderr, "[netplay] frame %u: resumed\n", n);
        }
        pads[0].flags = pads[1].flags = 0;
    }
    if ((pads[0].bits | pads[1].bits) & io::kPadStart) g_played = true;
    // (A game mode's own end with no logos after it: the HOTD2 Elevator -- Harry: "its supposed to take the players back
    // to the netplay menu, not return them to the title screen".)
    if (g_end_pending.exchange(false) && g_return_frame == kNone) {
        g_return_frame = n;
        std::fprintf(stderr, "[netplay] the game mode ended at frame %u: the session ends\n", n);
    }
    // Back at the SEGA / WOW logos after the game was played (the board ID lines under them drawn again
    // after none for 5 s): decided here, by game frames, so both PCs decide on the same frame.
    {
        static uint64_t last_draws = gpu::pgraph::glb::board_id_draws();
        static uint32_t quiet_frames = 0;
        static const bool test_played = std::getenv("HOTD3_NETPLAY_TEST_PLAYED") != nullptr;
        uint64_t d = gpu::pgraph::glb::board_id_draws();
        static const uint32_t test_logo_at = std::getenv("HOTD3_NETPLAY_TEST_LOGO_AT") ? uint32_t(std::atoi(std::getenv("HOTD3_NETPLAY_TEST_LOGO_AT"))) : 0;
        if (test_logo_at && n == test_logo_at) d = last_draws + 1, quiet_frames = 300;  // (testing: as if the logos came up now)
        if (d != last_draws) {
            last_draws = d;
            if (quiet_frames >= 300) std::fprintf(stderr, "[netplay] board ID lines again at frame %u (after %u frames without)\n", n, quiet_frames);
            if ((g_played || test_played) && quiet_frames >= 300 && g_return_frame == kNone) {
                g_return_frame = n;
                std::fprintf(stderr, "[netplay] logo screen at frame %u: the session ends\n", n);
            }
            quiet_frames = 0;
        } else if (quiet_frames < 1000000) {
            ++quiet_frames;
        }
    }
    lk.unlock();
    fingerprint_step(n);
}

void set_pause_wanted(bool want) { g_pause_want = want; g_sy_cv.notify_all(); }
bool pause_wanted() { return g_pause_want.load(); }
int sync_paused_by() {
    std::lock_guard lk(g_sy_mu);
    return g_paused_by;
}

void sync_mark_game_end() { g_end_pending.store(true); }

bool sync_return_due() {
    std::lock_guard lk(g_sy_mu);
    return g_return_frame != kNone;
}

void sync_mark_played() {
    std::lock_guard lk(g_sy_mu);
    g_played = true;
}

bool sync_played() {
    static const bool test = std::getenv("HOTD3_NETPLAY_TEST_PLAYED") != nullptr;  // (testing: as if played from the start)
    std::lock_guard lk(g_sy_mu);
    return g_played || test;
}

// The netplay game's set-up, gone (the launcher and a single-player game after it must not get it).
void clear_game_env() {
    settings::forget_applied_env();
    for (const char* e : {"HOTD3_DETERMINISTIC", "HOTD3_HDD_DIR", "HOTD3_TEST_MODE", "HOTD3_CHEAT_AMMO", "HOTD3_CHEAT_LIVES",
                          "HOTD3_CHEAT_OFFSCREEN_RELOAD", "HOTD3_CHEAT_SHOW_SCORE", "HOTD3_CHEAT_FAST_FORWARD", "HOTD3_CHEAT_TURBO", "HOTD3_CHEAT_INSTANT_RELOAD", "HOTD3_CHEAT_SLOW_RELOAD",
                          "HOTD3_WIDESCREEN", "HOTD3_WIDE_AIM", "HOTD3_UNCENSORED", "HOTD3_CUSTOM_MUSIC", "HOTD3_FULL_SHADOWS", "HOTD3_GAME_MODE", "HOTD3_RECOMP_CREDITS", "HOTD3_BOARD_ID_LINE1", "HOTD3_BOARD_ID_LINE2", "HOTD3_CUTSCENE_ZOOM", "HOTD3_REGION", "HOTD3_LANGUAGE", "HOTD3_JAPAN_WARNING", "HOTD3_RATING_SCREEN", "HOTD3_FREE_PLAY", "HOTD3_COIN_CHUTE", "HOTD3_SET_CREDITS"})
        platform::unset_env(e);
}

void return_to_lobby() {
    // Both PCs reach the logo screen on the same frame and come back on their own: the host hosts
    // again (its lobby settings kept), the guest joins it again.
    const Lobby l = g_game_lobby;
    char lobby[112];
    std::snprintf(lobby, sizeof lobby, "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u", l.host_slot, unsigned(l.buffer), l.delay_auto, l.delay_frames,
                  l.cheats, l.quality, l.synced_pause, l.difficulty, l.initial_life, l.max_life, l.violence, l.blood, l.advertise);
    platform::set_env("HOTD3_NETPLAY_LOBBY", lobby);
    platform::unset_env("HOTD3_GAME_ASSIGN");  // (the next game sets it again; a single-player game must not get it)
    // (Nor the rest of the netplay game's set-up: single player after a netplay session still ran in lockstep mode --
    // the slow, synced start -- on the netplay save folder with the lobby's cheats. Harry: "single player runs like
    // netplay".)
    clear_game_env();
    platform::set_env("HOTD3_NETPLAY_RESUME", game_role() == Role::Host ? "host" : "join");
    std::fprintf(stderr, "[netplay] the game is back at the logo screen: back to the Netplay lobby\n");
    {
        std::lock_guard lk(g_mu);
        if (g_sock != kNoSock) { close_sock(g_sock); g_sock = kNoSock; }  // (frees the port for the new run; no goodbye)
    }
    platform::relaunch_launcher();
}

// The other PC left or the games went apart, and its message was seen: to the launcher's main page (not the
// Netplay lobby), without this game's set-up. (Harry: halt the game, then straight back to the launcher on OK.)
void end_to_launcher() {
    platform::unset_env("HOTD3_GAME_ASSIGN");
    clear_game_env();
    platform::unset_env("HOTD3_NETPLAY_RESUME");
    disconnect();
    {
        std::lock_guard lk(g_mu);
        if (g_sock != kNoSock) { close_sock(g_sock); g_sock = kNoSock; }
    }
    std::fprintf(stderr, "[netplay] session over: back to the launcher\n");
    platform::relaunch_launcher();
}

void apply_resumed_lobby() {
    const char* e = std::getenv("HOTD3_NETPLAY_LOBBY");
    if (!e) return;
    Lobby want = status().lobby;
    unsigned v[13] = {0, 0, 1, 2, 0, 0, 1, want.difficulty, want.initial_life, want.max_life, want.violence, want.blood, want.advertise};
    if (std::sscanf(e, "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9],
                    &v[10], &v[11], &v[12]) < 6) return;
    want.host_slot = uint8_t(v[0] & 1);
    want.buffer = Buffer(v[1] & 1);
    want.delay_auto = uint8_t(v[2] & 1);
    want.delay_frames = uint8_t(std::min(v[3], 10u));
    want.cheats = uint8_t(v[4] & kCheatMask);
    want.quality = uint8_t(std::min(v[5], 3u));
    want.synced_pause = uint8_t(v[6] & 1);
    want.difficulty = uint8_t(std::min(v[7], 4u));
    want.initial_life = uint8_t(std::clamp(v[8], 1u, 9u));
    want.max_life = uint8_t(std::clamp(v[9], unsigned(want.initial_life), 9u));
    want.violence = uint8_t(std::min(v[10], 2u));
    want.blood = uint8_t(std::min(v[11], 7u));
    want.advertise = uint8_t(std::min(v[12], 1u));
    change_settings(want);
    platform::unset_env("HOTD3_NETPLAY_LOBBY");
}

}  // namespace hotd3::netplay

