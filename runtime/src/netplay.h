// Netplay: two players' launchers connect over UDP (one hosts, one joins) and share a lobby.
//
// The host owns the lobby: either side may change a setting (the guest's change goes to the host
// as a request), the host applies it and sends the whole lobby back, so both screens always show
// the same thing. Any change clears both Ready marks. Pings measure the round trip for the
// automatic input delay.
#pragma once
#include <cstdint>
#include <string>

namespace hotd3::netplay {

constexpr uint16_t kDefaultPort = 27030;

enum class State { Idle, Hosting, Joining, Connected };
enum class Buffer : uint8_t { FairInputDelay = 0, HostInputAuthority = 1 };

// Cheats both games use (applied the same on both sides).
enum Cheat : uint8_t { kCheatAmmo = 1, kCheatLives = 2, kCheatOffscreenReload = 4, kCheatShowScore = 8 };

struct Lobby {
    uint32_t seq = 0;           // any change
    uint32_t settings_seq = 0;  // a settings change (clears both Ready marks)
    uint8_t host_slot = 0;      // 0: the host plays P1 (the guest P2); 1: the other way round
    Buffer buffer = Buffer::FairInputDelay;
    uint8_t delay_auto = 1;     // input delay from the measured round trip
    uint8_t delay_frames = 2;   // the delay when not automatic (0..10 frames)
    uint8_t cheats = 0;         // Cheat bits
    uint8_t host_ready = 0, guest_ready = 0;
    uint8_t starting = 0;       // the host pressed Start with both ready
};

struct Status {
    State state = State::Idle;
    bool is_host = false;
    std::string my_name, peer_name;
    std::string peer_address;   // ip:port of the other side
    std::string message;        // last event ("Connection lost", "Wrong version", ...)
    int ping_ms = -1;           // round trip, smoothed (-1: not measured yet)
    Lobby lobby;
};

// Start listening on `port` (all interfaces).
bool host(const std::string& name, uint16_t port, std::string& err);
// Connect to "address" or "address:port" (port defaults to kDefaultPort).
bool join(const std::string& name, const std::string& address, std::string& err);
// Leave: tells the other side, then back to Idle.
void disconnect();

Status status();
// Change the lobby's settings (slots, buffer, delay, cheats): the host applies and sends them; the
// guest asks the host (shown at once, repeated until the host's lobby has it).
void change_settings(const Lobby& want);
void set_ready(bool ready);
// (Host) both ready: start.
void start();
// The input delay in frames the lobby settles on (automatic: half the round trip, rounded up, plus one).
int input_delay_frames(const Status& s);

// This PC's local network addresses (for the host to tell the other player), best first.
std::string local_addresses();

}  // namespace hotd3::netplay
