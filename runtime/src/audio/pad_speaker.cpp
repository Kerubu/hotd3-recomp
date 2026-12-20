#include "audio/pad_speaker.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <cfgmgr32.h>
#include <mmdeviceapi.h>
#include <propsys.h>
// (In cfgmgr32.dll since Vista, but not in this MinGW's header.)
extern "C" CMAPI CONFIGRET WINAPI CM_Get_Device_Interface_PropertyW(LPCWSTR pszDeviceInterface, const DEVPROPKEY* PropertyKey,
                                                                    DEVPROPTYPE* PropertyType, PBYTE PropertyBuffer,
                                                                    PULONG PropertyBufferSize, ULONG ulFlags);
#endif

#include "settings.h"
#include "log.h"

namespace hotd3::kernel { int game_voice(uint32_t& n); }

namespace hotd3::audio::pad_speaker {
namespace {
using Clock = std::chrono::steady_clock;
int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }

// The setting: what goes to the controllers (menu: the choice, coin and start sounds -- Harry: "On, only menu
// sounds").
// (kVoice: the characters' lines alone; kNoGun: everything but the gun's shots and pumps -- Harry: "On, only voice
// dialogue", "On, no gun sounds".)
enum Mode { kOff, kAll, kItems, kGun, kMenu, kVoice, kNoGun };
Mode mode() {
    static const Mode m = [] {
        const std::string v = settings::get("ds_speaker");
        return v == "off" ? kOff : v == "items" ? kItems : v == "gun" ? kGun : v == "menu" ? kMenu
             : v == "voiceonly" ? kVoice : v == "nogun" ? kNoGun : kAll;
    }();
    return m;
}
// ("On": all of the above, and the lines of the character each player plays as -- Harry: "make the Voice dialogue the
// default option ... change the current setting to "On, without Voice Dialogue"". ("voice", its old name, the same.)
bool with_dialogue() {
    static const bool d = [] { const std::string v = settings::get("ds_speaker"); return v == "on" || v == "voice" || v == "voiceonly" || v == "nogun"; }();
    return d;
}
std::atomic<char> g_char[2] = {0, 0};
std::atomic<bool> g_someone_else[2] = {false, false}, g_joined[2] = {true, true};
// (G and Daniel are the second player's, never both in play: which one is known only from their arms once play is on,
// so in a chapter's opening scene it could still read as the other -- Harry: "G's dialogue in the first chapter intro
// doesnt play on the controller speaker", his log had Player 2 as Daniel until after G's first line.)
bool same_side(char player, char speaker) {
    const auto p2 = [](char c) { return c == 'g' || c == 'd'; };
    // (And Thomas Rogan's to Lisa's player, P1 -- his lines in the ending went to no one, Harry: "it would be nice if we
    // could have the audio for Thomas Rogan playing in the ending cutscene", "for player 1".)
    return player && (player == speaker || (p2(player) && p2(speaker)) || (player == 'l' && speaker == 'r'));
}
// Whose a line of VOICE_US.AFS is (Harry's list). 624 is Yukio's by its name, never used as his: the game plays it
// as Player 2's "How many of these things are there!?" -- Harry: "it was actually Yukios unused line", "but the game
// uses it as player 2s line"; it went to no controller. '2': Player 2's, whoever they play as.
char speaker(int id) {
    if (id == 624) return '2';
    if (id == 745) return 0;                   // "Lisa! What's wrong?" (Harry: "can you not make Rogan say this?")
    if (id >= 21 && id <= 126) return 'd';     // Daniel Curien
    if (id >= 127 && id <= 335) return 'g';    // G
    if (id >= 336 && id <= 574) return 'l';    // Lisa Rogan
    if (id >= 630 && id <= 688) return 'n';    // Dan Taylor
    if (id >= 689 && id <= 804) return 'r';    // Thomas Rogan
    if (id >= 812 && id <= 829) return 'd';    // Daniel again (voice_d_110 to voice_d_129, stored after Rogan's)
    // (James Taylor's 830-831 and Gary Stewart's 832, the HOTD2 Elevator's closing lines: on no controller -- Harry:
    // "can you remove the dialogue talking to you on the controller in this mode?")
    if (id >= 830 && id <= 832) return 0;
    return 0;
}

std::atomic<int64_t> g_event[2][kEvents] = {};
// (A sound the game starts within this long after what a player did is taken for theirs: the game starts it in the
// same vblank, and the sound processor picks it up within a chunk or two.)
constexpr int64_t kWindowNs = 120'000'000;

// Each player's sound, a frame at a time, then a chunk for the device.
constexpr int kMaxSamples = 48000 / 4;  // (a quarter of a second at most waiting: dropped past that)
float g_frame[2][64] = {};
std::vector<float> g_chunk[2];

// The devices: each player's pad's index among the wired DualSenses (input.cpp), and the stream open for it.
std::atomic<int> g_want[2] = {-1, -1};
int g_have[2] = {-1, -1};
SDL_AudioStream* g_stream[2] = {nullptr, nullptr};
int g_ch[2] = {4, 4};  // (the stream's channels: 4 for a DualSense, 2 for a DualShock 4)
float g_gain = 1.0f;
std::atomic<float> g_volume{-1.0f};  // (-1: not read from the settings yet)

// (And each player's pad's device path, to find its own speaker by the hardware they share -- Harry: "what if there
// are 2 controllers connected? how will it sort out the controller speakers correctly?", "sure sort the controllers
// out that way".)
std::mutex g_path_mutex;
std::string g_want_path[2], g_have_path[2];

#ifdef _WIN32
// The pad's and its speaker's container: Windows' one ID for all the parts of one device (its HID controls, its sound
// endpoint). Spelled out here, not from devpkey.h / functiondiscoverykeys (their definitions need INITGUID).
std::string utf8(const wchar_t* w) {
    if (!w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
    out.resize(size_t(n - 1));
    return out;
}
bool pad_container(const std::string& path, GUID& out) {
    if (path.empty()) return false;
    static const DEVPROPKEY kInstanceId = {{0x78c34fc8, 0x104a, 0x4aca, {0x9e, 0xa4, 0x52, 0x4d, 0x52, 0x99, 0x6e, 0x57}}, 256};
    static const DEVPROPKEY kContainer = {{0x8c7ed206, 0x3f8a, 0x4827, {0xb3, 0xab, 0xae, 0x9e, 0x1f, 0xae, 0xfc, 0x6c}}, 2};
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 1) return false;
    std::wstring wpath(size_t(wn), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn);
    wchar_t inst[512] = {};
    DEVPROPTYPE type = 0;
    ULONG size = sizeof inst;
    if (CM_Get_Device_Interface_PropertyW(wpath.c_str(), &kInstanceId, &type, reinterpret_cast<PBYTE>(inst), &size, 0) != CR_SUCCESS) return false;
    DEVINST dev = 0;
    if (CM_Locate_DevNodeW(&dev, inst, CM_LOCATE_DEVNODE_NORMAL) != CR_SUCCESS) return false;
    size = sizeof out;
    return CM_Get_DevNode_PropertyW(dev, &kContainer, &type, reinterpret_cast<PBYTE>(&out), &size, 0) == CR_SUCCESS;
}
// The name (as SDL lists it: the endpoint's friendly name) of the sound output in the same container, "" none.
std::string speaker_in(const GUID& container) {
    static const CLSID kEnumerator = {0xbcde0395, 0xe52f, 0x467c, {0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e}};
    static const IID kIEnumerator = {0xa95664d2, 0x9614, 0x4f35, {0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6}};
    static const PROPERTYKEY kName = {{0xa45c254e, 0xdf1c, 0x4efd, {0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0}}, 14};
    static const PROPERTYKEY kContainer = {{0x8c7ed206, 0x3f8a, 0x4827, {0xb3, 0xab, 0xae, 0x9e, 0x1f, 0xae, 0xfc, 0x6c}}, 2};
    const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);  // (RPC_E_CHANGED_MODE: already, another way -- usable)
    std::string found;
    IMMDeviceEnumerator* en = nullptr;
    IMMDeviceCollection* list = nullptr;
    if (SUCCEEDED(CoCreateInstance(kEnumerator, nullptr, CLSCTX_ALL, kIEnumerator, reinterpret_cast<void**>(&en))) &&
        SUCCEEDED(en->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &list))) {
        UINT n = 0;
        list->GetCount(&n);
        for (UINT i = 0; i < n && found.empty(); ++i) {
            IMMDevice* d = nullptr;
            IPropertyStore* props = nullptr;
            if (SUCCEEDED(list->Item(i, &d)) && SUCCEEDED(d->OpenPropertyStore(STGM_READ, &props))) {
                PROPVARIANT c, name;
                PropVariantInit(&c);
                PropVariantInit(&name);
                if (SUCCEEDED(props->GetValue(kContainer, &c)) && c.vt == VT_CLSID && c.puuid && IsEqualGUID(*c.puuid, container) &&
                    SUCCEEDED(props->GetValue(kName, &name)) && name.vt == VT_LPWSTR)
                    found = utf8(name.pwszVal);
                PropVariantClear(&c);
                PropVariantClear(&name);
            }
            if (props) props->Release();
            if (d) d->Release();
        }
    }
    if (list) list->Release();
    if (en) en->Release();
    if (SUCCEEDED(co)) CoUninitialize();
    return found;
}
#endif

bool is_dualsense_audio(const char* name) {
    if (!name) return false;
    std::string n = name;
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    // (By "Wireless Controller", wired too -- Harry: "instead of the game looking for the word Dualsense in the list of
    // connected speaker, use the word "Wireless Controller" even though its not wireless".)
    return n.find("wireless controller") != std::string::npos;
}

void open_streams() {
    std::string path[2];
    {
        std::lock_guard<std::mutex> lock(g_path_mutex);
        for (int p = 0; p < 2; ++p) path[p] = g_have_path[p] = g_want_path[p];
    }
    for (int p = 0; p < 2; ++p) {
        if (g_stream[p]) SDL_DestroyAudioStream(g_stream[p]), g_stream[p] = nullptr;
        g_have[p] = g_want[p].load();
    }
    int count = 0;
    SDL_AudioDeviceID* ids = SDL_GetAudioPlaybackDevices(&count);
    std::vector<SDL_AudioDeviceID> ds;
    for (int i = 0; i < count; ++i)
        if (is_dualsense_audio(SDL_GetAudioDeviceName(ids[i]))) ds.push_back(ids[i]);
    std::fprintf(stderr, "[ds-speaker] %zu DualSense sound device(s) of %d; players' pads %d, %d\n", ds.size(), count, g_have[0], g_have[1]);
    for (int p = 0; p < 2; ++p) {
        if (g_have[p] < 0) continue;
        // (Its own speaker, by their container; else the one in the same place in the list as the pad among the pads.)
        SDL_AudioDeviceID dev = 0;
#ifdef _WIN32
        GUID container{};
        if (pad_container(path[p], container)) {
            const std::string name = speaker_in(container);
            for (int i = 0; i < count && !dev; ++i)
                if (const char* n = SDL_GetAudioDeviceName(ids[i]); n && !name.empty() && name == n) dev = ids[i];
            std::fprintf(stderr, "[ds-speaker] P%d: its controller's own speaker %s\n", p + 1, dev ? name.c_str() : "not found, by order instead");
        } else std::fprintf(stderr, "[ds-speaker] P%d: its controller's hardware not found (%s), its speaker by order\n", p + 1, path[p].c_str());
#endif
        if (!dev && g_have[p] < int(ds.size())) dev = ds[size_t(g_have[p])];
        if (!dev) continue;
        // (4 channels, as the controller has them: front left and right its headphones and speaker -- the speaker takes
        // the right one once routed there (input.cpp) -- the back two its haptics, left silent.)
        // (A DualShock 4's has two, its right one the speaker's once routed there: the same sound on both, sent as
        // two -- four turned into two would come out at under half the level.)
        g_ch[p] = 4;
        {
            std::string n = SDL_GetAudioDeviceName(dev) ? SDL_GetAudioDeviceName(dev) : "";
            std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            SDL_AudioSpec have{};
            if (n.find("dualsense") == std::string::npos && SDL_GetAudioDeviceFormat(dev, &have, nullptr) && have.channels > 0 && have.channels < 4) g_ch[p] = 2;
        }
        const SDL_AudioSpec spec{SDL_AUDIO_F32, g_ch[p], 48000};
        g_stream[p] = SDL_OpenAudioDeviceStream(dev, &spec, nullptr, nullptr);
        if (!g_stream[p]) std::fprintf(stderr, "[ds-speaker] P%d: can't open %s: %s\n", p + 1, SDL_GetAudioDeviceName(dev), SDL_GetError());
        else {
            SDL_ResumeAudioStreamDevice(g_stream[p]);
            std::fprintf(stderr, "[ds-speaker] P%d's sounds to %s (%d channels)\n", p + 1, SDL_GetAudioDeviceName(dev), g_ch[p]);
        }
    }
    SDL_free(ids);
}
}  // namespace

bool enabled() { return mode() != kOff; }

void note(int p, Event e) {
    if (p < 0 || p > 1 || e < 0 || e >= kEvents) return;  // (with the speaker off too: the light bars' pickups go by the shots)
    g_event[p][e].store(now_ns(), std::memory_order_relaxed);
}

// Sounds known by what they are, by their signature (their length and first bytes: the same wherever the game
// loads them -- the gun's was at 0x5FDF8 in the Bio Lab and 0x1766C in Chapter 1, Harry's logs): filled in from the
// [ds-speaker] lines of Harry's runs.
// (The bonus items' -- a coin hit, a coin collected, the frog, the doll -- Harry: "the sound of the coin being hit
// too", "and when you collect a coin too".)
constexpr uint32_t kItemSigs[] = {
    0xb0d1bc11,  // a bonus picked up (se_common 13, Harry)
    0x52f21cf3,  // a bonus picked up (se_common 14, Harry)
    0x4e777049,  // a coin collected (se_common 15, Harry: "also a coin selected sound")
    0xb4b34d2d,  // a silver coin shot (se_common 117, Harry: "the coin sound is se_common_117"; "shoot it around 16 times")
};
// (Sounds only for "On": the jeep at Chapter 1's start -- Harry: "the sound of the car would be a very nice addition",
// "make this only work when All is selected".)
constexpr uint32_t kAllOnlySigs[] = {
    0x935c732f,  // the jeep (se_stage1 sound 4, Harry)
};
// (Menu sounds, to every controller: the choice screens' -- Harry: se_coin sound 6 "is the Button Select sound", sound
// 3 "the button highlight sound, we could also add that".)
constexpr uint32_t kMenuSigs[] = {
    0xa384df25,  // a button selected (se_coin 6)
    0x4b050dab,  // a button highlighted (se_coin 3)
};
// (A life or item gained: only its own sound -- by timing alone, Lisa's scream in a rescue went too, Harry: "Lisa's
// scream was heard when she was attacked on the RESCUE! event" (se_common 1, in his log).)
constexpr uint32_t kLifeSigs[] = {
    0x62222ef9,  // se_common 134, with the bonus items in Harry's log
};
// (The shotgun's pump, to the player who reloaded last -- in Harry's log of test 127, the short sound right after his
// reload; with all 6 shells in, the game sends it like any other sound, and later -- Harry: "the reload sound still
// wont play if the player has 6 or more bullets".)
constexpr uint32_t kPumpSigs[] = {
    0x8ea96b05,  // se_common 84
};
// (The gun's shot: only its own sounds after a shot -- any effects-only sound right after one went too, Chapter 4's
// birds among them, Harry: "the birds in Chapter 4 can be heard thru the speaker". One for each player's gun: P1's in
// test 127's log, P2's in 126's.)
constexpr uint32_t kGunSigs[] = {
    0x11b1c381,  // se_common 75, P1's shot
    0x6f276d81,  // se_common 76, P2's shot
};
constexpr uint32_t kSilverCoin = 0xb4b34d2d;
// (Being hit: its thud and the characters' cries, se_common 89-90 and 101-108 -- by timing alone, the zombies' and the
// stage's sounds around a hit went too, Lisa's scream among them, in Harry's log of test 133.)
constexpr uint32_t kHitSigs[] = {0x5c0069fd, 0xfe55e5e5, 0x60559be1, 0xc67f793f, 0x9eae495f, 0x037094a7,
                                 0xcd20ccfb, 0xf3fc5913, 0x70074067, 0x874fdc73};
// (Joining, continuing, a coin in: se_coin's sounds (not 7 and 11, the same as an in-game one) -- by timing alone, the
// shutter opening at Chapter 4's start went too, as a player joined -- Harry: "the controller will play the sound of the
// shutter gate opening".)
constexpr uint32_t kCoinBankSigs[] = {0x41389f5f, 0x869cdfe7, 0x9f456fc7, 0x4b050dab, 0x045098af, 0x8ba300f5,
                                      0xa384df25, 0xcde1eb69, 0xaef97441, 0x41760851, 0x7c48efcf};
bool in(const uint32_t* b, const uint32_t* e, uint32_t sig) { return sig && std::find(b, e, sig) != e; }
// (Whose cry a hit's sound is, in pairs: se_common 101-102 Rogan's, 103-104 Dan Taylor's, 105-106 Lisa's, 107-108 G's --
// G's 107 and 108 with Harry's hits as G, and Lisa's 105 too, "for whatever reason, Lisa's hit sound played on my
// controllers speaker". 0 for the thuds, anyone's.)
// (And by a second signature, 16 bytes from 0x400 in: three of the cries share their first one -- same length, same
// silent start -- with other sounds, Dan Taylor's 104 with se_common 67, a zombie's voice: Harry, as Dan Taylor, "it was
// picking up zombie grunts when you defeat them", "its from one particular zombie though"; in his log of test 159,
// "sound 037094a7 (cry) to P2" 0.2 s after P2's first shot. 103 shares its with se_stage5 26, Lisa's 105 with se_stage1
// 86 and se_stage4 6.)
constexpr uint32_t kCrySig2[] = {0x842e928b, 0xc6905465, 0x00f144cf, 0x9d00a28b, 0xf5e70303, 0x36c1b80d, 0x467a0155, 0xc5149b57};
char cry_of(uint32_t sig, uint32_t sig2) {
    for (int i = 2; i < 10; ++i)
        if (kHitSigs[i] == sig) return kCrySig2[i - 2] == sig2 ? "rrnnllgg"[i - 2] : 0;
    return 0;
}
// (A sound that only looks like a cry: nobody's.)
bool false_cry(uint32_t sig, uint32_t sig2) {
    for (int i = 2; i < 10; ++i)
        if (kHitSigs[i] == sig) return kCrySig2[i - 2] != sig2;
    return false;
}

// (A bonus item picked up: the player who shot last, in the 3 s before, for their light bar's green flash (input.cpp) --
// Harry: "when the player picks up a bonus item, make it flash green and bright green fast for about a 0.8 seconds".
// The pickups' sounds, not the silver coin's hits.)
constexpr uint32_t kPickupSigs[] = {0xb0d1bc11, 0x52f21cf3, 0x4e777049};
std::atomic<bool> g_pickup[2] = {false, false};
void watch_pickup(uint32_t sig) {
    if (!in(std::begin(kPickupSigs), std::end(kPickupSigs), sig)) return;
    static int64_t last[2] = {0, 0};
    const int64_t t = now_ns();
    int who = -1;
    int64_t best = 0;
    for (int p = 0; p < 2; ++p) {
        const int64_t at = g_event[p][kShot].load(std::memory_order_relaxed);
        if (at && t - at >= 0 && t - at < 3'000'000'000 && at > best) best = at, who = p;
    }
    if (who < 0 || t - last[who] < 1'000'000'000) return;  // (once a pickup: its sound is looked at again, frame after frame, while no controller takes it)
    last[who] = t;
    g_pickup[who].store(true, std::memory_order_relaxed);
}

int tag_voice(bool fx_only, bool positioned, uint32_t sig, uint32_t sample_addr, bool dialogue, bool looping, uint32_t sig2) {
    const Mode m = mode();
    if (!dialogue) watch_pickup(sig);
    // (Development: each cry-like sound's two signatures and what they make it, once.)
    if (static const bool tr = std::getenv("HOTD3_TRACE_CRY") != nullptr; tr && !dialogue && in(std::begin(kHitSigs) + 2, std::end(kHitSigs), sig)) {
        static std::mutex mu;
        static std::vector<std::pair<uint32_t, uint32_t>> told;
        const std::lock_guard lock(mu);
        if (told.size() < 64 && std::find(told.begin(), told.end(), std::make_pair(sig, sig2)) == told.end())
            told.emplace_back(sig, sig2), std::fprintf(stderr, "[cry] sound %08x second %08x: %s\n", sig, sig2, cry_of(sig, sig2) ? std::string(1, cry_of(sig, sig2)).c_str() : "not a cry");
    }
    if (m == kOff) return 0;
    // (The game's spoken lines: to the controller of the player whose character says it -- the line the game loaded
    // last, just before it starts its voice (kernel/io.cpp).)
    if (dialogue) {
        if (!with_dialogue()) return 0;
        uint32_t n = 0;
        const int id = kernel::game_voice(n);
        const char who = speaker(id);
        int mask = 0;
        for (int p = 0; p < 2; ++p)
            if (who && (who == '2' ? p == 1 && g_char[p].load(std::memory_order_relaxed) != 0 : same_side(g_char[p].load(std::memory_order_relaxed), who)) && g_want[p].load(std::memory_order_relaxed) >= 0 &&
                !g_someone_else[p].load(std::memory_order_relaxed)) mask |= 1 << p;
        static int logged = 0;
        static uint32_t logged_n = ~0u;  // (once a line: the voice is asked again each frame while it's nobody's)
        if (logged < 200 && n != logged_n) ++logged, logged_n = n, std::fprintf(stderr, "[ds-speaker] %.1f s: line %d (%c's) to %s\n", log::uptime(), id, who ? who : '-', mask == 3 ? "both" : mask == 1 ? "P1" : mask == 2 ? "P2" : "nobody");
        return mask;
    }
    if (m == kVoice) return 0;
    const int64_t t = now_ns();
    const auto lately = [&](int p, Event e) {
        const int64_t at = g_event[p][e].load(std::memory_order_relaxed);
        return at && t - at >= 0 && t - at < kWindowNs;
    };
    int mask = 0;
    const char* what = "";
    static int64_t item_hit[2] = {0, 0}, cut_gun[2] = {0, 0};
    const auto since = [&](int p, Event e, int64_t ns) {
        const int64_t at = g_event[p][e].load(std::memory_order_relaxed);
        return at && t - at >= 0 && t - at < ns;
    };
    // (Or, a bonus sound well after the shot that freed it -- a coin flies to the player before it's collected: the
    // player who shot last, in the 3 s before.)
    int last_shooter = -1, reloader = -1;
    {
        int64_t best = 0, best_reload = 0;
        for (int p = 0; p < 2; ++p) {
            const int64_t at = g_event[p][kShot].load(std::memory_order_relaxed);
            if (at && t - at >= 0 && t - at < 3'000'000'000 && at > best) best = at, last_shooter = p;
            const int64_t r = g_event[p][kReload].load(std::memory_order_relaxed);
            if (r && t - r >= 0 && t - r < 1'500'000'000 && r > best_reload) best_reload = r, reloader = p;
        }
    }
    const bool item = in(std::begin(kItemSigs), std::end(kItemSigs), sig),
               all_only = in(std::begin(kAllOnlySigs), std::end(kAllOnlySigs), sig),
               menu_sound = in(std::begin(kMenuSigs), std::end(kMenuSigs), sig),
               pump_sound = in(std::begin(kPumpSigs), std::end(kPumpSigs), sig),
               gun_sound = in(std::begin(kGunSigs), std::end(kGunSigs), sig);
    const bool all = m == kAll || m == kNoGun;
    const bool anyone_shot = since(0, kShot, 1'000'000'000) || since(1, kShot, 1'000'000'000);
    for (int p = 0; p < 2; ++p) {
        if (g_want[p].load(std::memory_order_relaxed) < 0) continue;  // (no controller to play it on)
        if (g_someone_else[p].load(std::memory_order_relaxed)) continue;  // (the AI's or netplay's other side's player)
        const bool joined = g_joined[p].load(std::memory_order_relaxed);
        // (A bonus item: hit right after the player's shot; collected in the 3 s after their hit.)
        // (The silver coin's hits: only the one who shot it, the latest shot -- Harry: "play it for the player that shot it".)
        if (item && sig == kSilverCoin) { if ((all || m == kItems) && p == last_shooter) mask |= 1 << p, what = "item"; }
        else if (item && (all || m == kItems) && (lately(p, kShot) || (item_hit[p] && t - item_hit[p] < 3'000'000'000) || p == last_shooter)) {
            if (lately(p, kShot)) item_hit[p] = t;
            mask |= 1 << p, what = "item";
        }
        // (The gun: its shot to the player who just shot, its pump to the one who just reloaded.)
        else if (gun_sound) {
            if ((m == kAll || m == kGun) && since(p, kShot, 300'000'000)) mask |= 1 << p, what = "gun";
            // (A gun's shot with nobody's shot before it: a cutscene's -- G shooting the gate open at Chapter 1's start,
            // with P2's gun sound, Harry: "the shotgun sound that plays when you open the gate as G in the chapter 1
            // cutscene doesnt play on the controller". To that gun's side, P1's or P2's, if a person plays it.)
            else if ((m == kAll || m == kGun) && !anyone_shot && sig == kGunSigs[p] && joined) mask |= 1 << p, what = "cutscene gun", cut_gun[p] = t;
        }
        // (And the pump that follows a cutscene's shot, with nobody's reload before it: to the one who got the shot --
        // Harry, of G's at the gate: "It doesnt have the reload sound after it for Player 2".)
        else if (pump_sound) {
            if ((m == kAll || m == kGun) && p == reloader) mask |= 1 << p, what = "pump";
            else if ((m == kAll || m == kGun) && reloader < 0 && cut_gun[p] && t - cut_gun[p] < 2'500'000'000) mask |= 1 << p, what = "cutscene pump";
        }
        else if (all_only) { if (all && joined) mask |= 1 << p, what = "car"; }
        else if (menu_sound) { if ((all || m == kMenu) && joined) mask |= 1 << p, what = "menu"; }
        // (Not by timing alone, a sound that loops: it could be the stage's own, going on long after.)
        else if (looping) continue;
        // (Not the chapter movies' sounds -- Harry: "it might not be best to use the FMV cutscenes for the speaker";
        // the choice screens' buttons come by their sounds above.)
        // (The rest: not the sounds the game places around the player -- the enemies' -- Harry: "it played one of the
        // zombie noises ... the short zombies with the daggers that lunge at the players".)
        else if (positioned) continue;
        // (The player hit, by timing: their character's cry with it -- Harry: "the sound of the characters voice when taking
        // damage doesnt play anymore" when only se_common 89 went; the zombie's voice that went too was the old pump rule's,
        // "G didnt take damage when the zombie voice played".)
        // (Its cry too, sent only to the effects and a little after the hit's sound: se_common 101 Rogan's, 103 Dan Taylor's,
        // 108 G's, in Harry's logs -- "i still dont hear the character hit voice lines".)
        // (A character's cry, hit or not: to whoever plays them -- in a rescue the one grabbed cries with nobody hit, just
        // before their line, G's 108 and Lisa's 105 in Harry's log of test 136 -- "the grunt as the player needs rescuing
        // does not play on the controllers speaker".)
        else if (false_cry(sig, sig2)) continue;
        else if (all && cry_of(sig, sig2)) { if (cry_of(sig, sig2) == g_char[p].load(std::memory_order_relaxed)) mask |= 1 << p, what = "cry"; }
        else if (all && since(p, kHurt, 500'000'000) && in(std::begin(kHitSigs), std::end(kHitSigs), sig)) mask |= 1 << p, what = "hit";
        else if (!fx_only && (all || m == kItems) && (lately(p, kLifeUp) || lately(p, kItem)) &&
                 in(std::begin(kLifeSigs), std::end(kLifeSigs), sig)) mask |= 1 << p, what = "life";
        // (Joining or continuing, and a coin in -- Harry: "the noise when you start the game too", "or when you use a
        // continue", "the noise when you add a credit".)
        else if (!fx_only && (all || m == kMenu) && (lately(p, kStart) || lately(p, kCoin)) &&
                 in(std::begin(kCoinBankSigs), std::end(kCoinBankSigs), sig)) mask |= 1 << p, what = lately(p, kCoin) ? "coin" : "start";
    }
    // (Development, for the bonus items: each other sound that starts right after a player's shot, by its signature
    // -- a coin's, a frog's, a doll's among them; Harry's F9 right after a pickup pins it down.)
    if (!mask && !fx_only) {
        static std::vector<uint32_t> seen;
        for (int p = 0; p < 2; ++p)
            if (lately(p, kShot) && seen.size() < 400 && std::find(seen.begin(), seen.end(), sig) == seen.end()) {
                seen.push_back(sig);
                std::fprintf(stderr, "[ds-speaker] %.1f s: sound %08x (at %06x%s) right after P%d's shot (not sent)\n", log::uptime(), sig, sample_addr,
                             positioned ? ", positioned" : "", p + 1);
            }
    }
    // (Development, for the car and the rest: each sound not sent, once, by its signature and when -- Harry's F9
    // right after it pins it down.)
    if (!mask) {
        static std::vector<uint32_t> unsent;
        if (unsent.size() < 800 && std::find(unsent.begin(), unsent.end(), sig) == unsent.end())
            unsent.push_back(sig), std::fprintf(stderr, "[ds-speaker] %.1f s: sound %08x (at %06x%s%s) not sent\n", log::uptime(), sig, sample_addr,
                                                positioned ? ", positioned" : "", fx_only ? ", effects only" : "");
    }
    // (Each kind of sound once, by its signature and what it was taken for.)
    static std::vector<std::pair<uint32_t, const char*>> logged;
    if (mask && logged.size() < 400 && std::find(logged.begin(), logged.end(), std::make_pair(sig, what)) == logged.end())
        logged.push_back({sig, what}), std::fprintf(stderr, "[ds-speaker] %.1f s: sound %08x (at %06x%s, %s) to %s\n", log::uptime(), sig, sample_addr,
                                                    positioned ? ", positioned" : "", what, mask == 3 ? "both" : mask == 1 ? "P1" : "P2");
    return mask;
}

void add(int p, const float* samples, int n, float gain) {
    n = std::min(n, 64);
    for (int i = 0; i < n; ++i) g_frame[p][i] += samples[i] * gain;
}

void end_frame(int n) {
    if (mode() == kOff) return;
    n = std::min(n, 64);
    for (int p = 0; p < 2; ++p) {
        if (g_chunk[p].size() + size_t(n) <= size_t(kMaxSamples)) g_chunk[p].insert(g_chunk[p].end(), g_frame[p], g_frame[p] + n);
        std::fill(g_frame[p], g_frame[p] + 64, 0.0f);
    }
}

void flush() {
    if (mode() == kOff) return;
    static bool init = false;
    if (!init) {
        init = true;
        if (const char* s = std::getenv("HOTD3_DS_SPEAKER_GAIN")) g_gain = std::strtof(s, nullptr);
    }
    bool moved = g_want[0].load() != g_have[0] || g_want[1].load() != g_have[1];
    {
        std::lock_guard<std::mutex> lock(g_path_mutex);
        moved = moved || g_want_path[0] != g_have_path[0] || g_want_path[1] != g_have_path[1];
    }
    if (moved) open_streams();
    if (g_volume.load() < 0) g_volume = std::clamp(float(std::atof(settings::get("ds_speaker_volume").c_str())), 0.0f, 1.0f);
    const float vol = g_volume.load();
    for (int p = 0; p < 2; ++p) {
        std::vector<float>& c = g_chunk[p];
        if (g_stream[p] && !c.empty()) {
            // (Kept short, or the sounds come late -- Harry: "its laggy". The controller's clock isn't the main device's:
            // silence past 20 ms queued is left out, and a sound with more than 60 ms before it clears what's queued.)
            const int queued = SDL_GetAudioStreamQueued(g_stream[p]);
            const bool silent = std::all_of(c.begin(), c.end(), [](float x) { return x == 0.0f; });
            const size_t ch = size_t(g_ch[p]);
            const int kMs = 48000 * 4 * int(ch) / 1000;  // (bytes a millisecond: its channels of floats)
            if (!silent && queued > 60 * kMs) SDL_ClearAudioStream(g_stream[p]);
            if (!silent || queued < 20 * kMs) {
                std::vector<float> quad(c.size() * ch, 0.0f);
                for (size_t i = 0; i < c.size(); ++i) {
                    const float x = std::tanh(c[i] * g_gain * vol);  // (soft limit: the little speaker crackles when clipped)
                    quad[ch * i] = quad[ch * i + 1] = x;
                }
                SDL_PutAudioStreamData(g_stream[p], quad.data(), int(quad.size() * sizeof(float)));
            }
        }
        c.clear();
    }
}

void set_characters(char p1, char p2) {
    g_char[0].store(p1, std::memory_order_relaxed);
    g_char[1].store(p2, std::memory_order_relaxed);
}

void set_player_state(int p, bool someone_else, bool joined) {
    if (p < 0 || p > 1) return;
    g_someone_else[p].store(someone_else, std::memory_order_relaxed);
    g_joined[p].store(joined, std::memory_order_relaxed);
}

bool take_pickup(int p) { return g_pickup[p & 1].exchange(false, std::memory_order_relaxed); }

void set_volume(float v) { g_volume = std::clamp(v, 0.0f, 1.0f); }

void set_players(int p1, int p2, const char* p1_path, const char* p2_path) {
    {
        std::lock_guard<std::mutex> lock(g_path_mutex);
        g_want_path[0] = p1_path ? p1_path : "";
        g_want_path[1] = p2_path ? p2_path : "";
    }
    g_want[0].store(p1, std::memory_order_relaxed);
    g_want[1].store(p2, std::memory_order_relaxed);
}

}  // namespace hotd3::audio::pad_speaker
