#include "../install.h"
#include <string>
#include "kernel.h"

#include <algorithm>
#include <chrono>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <unordered_map>

#include "det.h"

namespace hotd3::kernel {

namespace {

struct ExportInfo {
    uint32_t ordinal;
    const char* name;
    bool is_variable;
    Conv conv;
    int nargs;
};

constexpr ExportInfo kExports[] = {
#define X(ord, nm, var, conv, nargs) {ord, #nm, var != 0, Conv(conv), nargs},
#include "exports.inc"
#undef X
};

const ExportInfo* find_export(uint32_t ordinal) {
    for (const auto& e : kExports)
        if (e.ordinal == ordinal) return &e;
    return nullptr;
}
const ExportInfo* find_export(std::string_view name) {
    for (const auto& e : kExports)
        if (name == e.name) return &e;
    return nullptr;
}

std::map<std::string, Handler>& pending_registrations() {
    static std::map<std::string, Handler> m;
    return m;
}

Handler g_handlers[512] = {};
std::unordered_map<uint32_t, uint32_t> g_data_addr;
bool g_initialized = false;

// Sizes of the data exports (bytes). Anything not listed gets 0x100.
uint32_t data_export_size(std::string_view n) {
    if (n == "XboxHardwareInfo" || n == "XboxKrnlVersion" || n == "XeImageFileName") return 8;
    if (n == "XboxHDKey" || n == "XboxSignatureKey") return 16;
    if (n == "XboxAlternateSignatureKeys") return 16 * 16;
    if (n == "XePublicKeyData") return 284;
    if (n.find("ObjectType") != std::string_view::npos) return 0x20;  // OBJECT_TYPE
    return 0x100;
}

}  // namespace

Registrar::Registrar(const char* name, Handler h) { pending_registrations()[name] = h; }

bool trace_enabled() {
    static const bool on = std::getenv("HOTD3_TRACE_KERNEL") != nullptr;
    return on;
}

void init() {
    if (g_initialized) return;
    g_initialized = true;

    for (const auto& [name, h] : pending_registrations()) {
        const auto* e = find_export(name);
        if (!e || e->is_variable) {
            std::fprintf(stderr, "[kernel] handler for unknown export %s\n", name.c_str());
            std::abort();
        }
        g_handlers[e->ordinal] = h;
    }

    uint32_t p = kKernelDataBase;
    for (const auto& e : kExports) {
        if (!e.is_variable) continue;
        g_data_addr[e.ordinal] = p;
        std::memset(host_ptr(p), 0, data_export_size(e.name));
        p += (data_export_size(e.name) + 15) & ~15u;
    }
    if (p > kKernelDataBase + kKernelDataSize) std::abort();

    // KeTimeIncrement: 1 ms in 100 ns units.
    wr<u32>(data_export_addr("KeTimeIncrement"), 10000);
    // XboxKrnlVersion. TODO: use the version of the actual Chihiro BIOS kernel.
    const u32 kv = data_export_addr("XboxKrnlVersion");
    wr<u16>(kv + 0, 1); wr<u16>(kv + 2, 0); wr<u16>(kv + 4, 5838); wr<u16>(kv + 6, 1);
    // XboxHardwareInfo: Flags (8 = arcade/Chihiro), GpuRevision, McpRevision.
    const u32 hw = data_export_addr("XboxHardwareInfo");
    wr<u32>(hw, 0xC0000030 | 0x8);
    wr<u8>(hw + 4, 0xD3);
    // XeImageFileName: ANSI_STRING pointing at a path buffer after it.
    const u32 xe = data_export_addr("XeImageFileName");
    // (the installed executable's own name, see install::xbe_name)
    const std::string image = "\\Device\\CdRom0\\" + install::xbe_name();
    const u32 buf = kKernelDataBase + kKernelDataSize - 0x100;
    std::memcpy(host_ptr(buf), image.c_str(), image.size() + 1);
    wr<u16>(xe, u16(image.size())); wr<u16>(xe + 2, u16(image.size() + 1)); wr<u32>(xe + 4, buf);
    // LaunchDataPage stays NULL (cold boot). HalDiskCachePartitionCount: 3.
    wr<u32>(data_export_addr("HalDiskCachePartitionCount"), 3);
}

uint32_t data_export_addr(uint32_t ordinal) {
    if (!g_initialized) init();
    auto it = g_data_addr.find(ordinal);
    return it == g_data_addr.end() ? 0 : it->second;
}
uint32_t data_export_addr(const char* name) {
    const auto* e = find_export(name);
    return e ? data_export_addr(e->ordinal) : 0;
}

const char* name(uint32_t ordinal) {
    const auto* e = find_export(ordinal);
    return e ? e->name : "?";
}

std::atomic<int64_t> g_loading_until_ns{0};
thread_local uint32_t t_kcaller = 0, t_kcaller2 = 0, t_kcaller3 = 0;
uint32_t current_caller() { return t_kcaller; }
uint32_t current_caller2() { return t_kcaller2; }
uint32_t current_caller3() { return t_kcaller3; }

// (200 ns of virtual time; HOTD3_DET_CALL_TICKS overrides, for testing -- both PCs must agree)
const uint64_t kDetTicksPerCall = std::getenv("HOTD3_DET_CALL_TICKS") ? uint64_t(std::atoi(std::getenv("HOTD3_DET_CALL_TICKS"))) : 10;
int64_t g_det_call_ns[512] = {};
uint32_t g_det_call_n[512] = {};
std::string take_det_calls() {
    std::vector<std::pair<int64_t, int>> v;
    int64_t total = 0;
    for (int i = 0; i < 512; ++i) {
        if (!g_det_call_ns[i]) continue;
        const char* n = name(uint32_t(i));
        if (!std::strstr(n, "Wait") && !std::strstr(n, "Delay") && !std::strstr(n, "Yield") && !std::strstr(n, "Sleep") &&
            !std::strstr(n, "SuspendThread")) {  // (a thread suspending itself waits there)
            v.push_back({g_det_call_ns[i], i});
            total += g_det_call_ns[i];
        }
    }
    std::sort(v.begin(), v.end(), std::greater<>());
    char b[512];
    int k = std::snprintf(b, sizeof b, "kernel calls %.0f ms", double(total) / 1e6);
    for (size_t j = 0; j < v.size() && j < 4 && k < int(sizeof b) - 80; ++j)
        k += std::snprintf(b + k, sizeof b - size_t(k), "%s %s %.0f ms x%u", j ? "," : " (", name(uint32_t(v[j].second)), double(v[j].first) / 1e6,
                           g_det_call_n[v[j].second]);
    if (!v.empty() && k < int(sizeof b) - 2) std::snprintf(b + k, sizeof b - size_t(k), ")");
    std::memset(g_det_call_ns, 0, sizeof g_det_call_ns);
    std::memset(g_det_call_n, 0, sizeof g_det_call_n);
    return b;
}

void call(Cpu& c, uint32_t ordinal) {
    const auto* e = find_export(ordinal);
    Handler h = ordinal < 512 ? g_handlers[ordinal] : nullptr;
    if (!e || !h) {
        std::fprintf(stderr, "[kernel] unimplemented export #%u %s (ret=%08x)\n", ordinal, name(ordinal),
                     rd<uint32_t>(c.esp));
        std::abort();
    }
    const Args a{c, e->conv};
    if (trace_enabled()) {
        std::fprintf(stderr, "[kernel] %s(", e->name);
        for (int i = 0; i < e->nargs; ++i) std::fprintf(stderr, "%s%08x", i ? ", " : "", a[unsigned(i)]);
        std::fprintf(stderr, ") from %08x\n", rd<u32>(c.esp));
    }
    if (static const char* w = std::getenv("HOTD3_DET_TRACE_WIN"); w && det::g_on) {  // (dev) kernel calls in a tick window
        static const unsigned long long lo = std::strtoull(w, nullptr, 10), hi = std::strchr(w, '-') ? std::strtoull(std::strchr(w, '-') + 1, nullptr, 10) : ~0ull;
        if (det::g_ticks >= lo && det::g_ticks <= hi)
            std::fprintf(stderr, "[detw] %llu kpcr %08x %s from %08x a0 %08x\n", (unsigned long long)det::g_ticks, unsigned(c.fs_base), e->name, rd<u32>(c.esp), a[0]);
    }
    t_kcaller = rd<u32>(c.esp);
    t_kcaller2 = (c.ebp >= 0x1000 && c.ebp < 0x08000000u - 0x20) ? rd<u32>(c.ebp + 4) : 0;
    // (XAPI's Sleep -> SleepEx: the game's call into Sleep sits 0x10 above SleepEx's frame)
    t_kcaller3 = (c.ebp >= 0x1000 && c.ebp < 0x08000000u - 0x20) ? rd<u32>(c.ebp + 0x10) : 0;
    // (D3D's BlockUntilVerticalBlank has no frame: who called it is just above its 5 arguments,
    // and the one before that wherever its caller kept it: take the next return-looking word)
    if (t_kcaller == 0x00135C33u) {
        t_kcaller2 = rd<u32>(c.esp + 24);
        t_kcaller3 = 0;
        for (u32 i = 7; i < 64; ++i) {
            const u32 v = rd<u32>(c.esp + 4 * i);
            if (v >= 0x00011008u && v < 0x0016D000u && rd<u8>(v - 5) == 0xE8) { t_kcaller3 = v; break; }
        }
    }
    u32 ret;
    // Deterministic mode: a system call takes virtual time too (about what it took on the Xbox), not only the
    // guest's loops. While loading, the game walks a request list that enters and leaves a critical section
    // for every item (~80,000 times a frame) with few loop back-edges in between, so the virtual clock -- and
    // with it the vblanks, and the frame rate -- crawled at a quarter of real time (Harry: "around 15fps").
    if (det::g_on) det::g_ticks += kDetTicksPerCall;
    if (det::g_on && ordinal < 512) {  // (timing report: wall time in each kernel call, waits left out -- other threads run inside them)
        // Timed one call in 32, counted as 32: reading the clock around every call cost more than the calls
        // themselves (the game enters and leaves critical sections ~100,000 times a frame while loading).
        if ((++g_det_call_n[ordinal] & 31) == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            ret = h(c, a);
            g_det_call_ns[ordinal] += 32 * std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        } else {
            ret = h(c, a);
        }
    } else {
        ret = h(c, a);
    }
    c.eax = ret;
    // Pop the return address, then stack arguments for callee-cleaned conventions.
    u32 pop = 4;
    if (e->conv == kStdcall) pop += 4 * u32(std::max(e->nargs, 0));
    else if (e->conv == kFastcall) pop += 4 * u32(std::max(e->nargs - 2, 0));
    c.esp += pop;
    if (trace_enabled()) std::fprintf(stderr, "[kernel]   %s -> %08x\n", e->name, ret);
}

// ---------------------------------------------------------------- helpers
std::string read_cstr(u32 addr, size_t max) {
    std::string s;
    for (size_t i = 0; i < max; ++i) {
        const char ch = char(rd<u8>(addr + u32(i)));
        if (!ch) break;
        s += ch;
    }
    return s;
}

std::string read_ansi_string(u32 str) {
    if (!str) return {};
    const u16 len = rd<u16>(str);
    const u32 buf = rd<u32>(str + 4);
    std::string s(len, '\0');
    if (buf) std::memcpy(s.data(), host_ptr(buf), len);
    return s;
}

s64 now_100ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 100;
}

s64 system_time_100ns() {
    using namespace std::chrono;
    // Deterministic mode: a fixed date (1 Jan 2026) plus virtual time, the same on both PCs.
    if (det::g_on) return 134116992000000000LL + det::now_ns() / 100;
    const s64 unix_100ns = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count() / 100;
    return unix_100ns + 116444736000000000LL;
}

}  // namespace hotd3::kernel
