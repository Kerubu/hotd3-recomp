#include "game.h"
#include "platform.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

#include <cstdio>
#include <thread>
#include <cmath>
#include <atomic>
#include <mutex>
#include <vector>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#endif

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#include <dwmapi.h>
#include <winioctl.h>
#include <timeapi.h>
#endif

namespace hotd3::platform {

std::filesystem::path exe_path() {
#ifdef _WIN32
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(nullptr, buf, DWORD(std::size(buf)));
    return n ? std::filesystem::path(std::wstring(buf, n)) : std::filesystem::path();
#else
    std::error_code ec;
    return std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
}

std::filesystem::path program_dir() {
    if (const char* ai = std::getenv("APPIMAGE"); ai && *ai) return std::filesystem::path(ai).parent_path();
    const std::filesystem::path p = exe_path();
    return p.empty() ? std::filesystem::current_path() : p.parent_path();
}

bool under_launcher() {
    static const bool on = [] { const char* e = std::getenv("RECOMPLAUNCHER"); return e && !std::strcmp(e, "1"); }();
    return on;
}

std::filesystem::path launcher_data_dir() {
    static const std::filesystem::path dir = [] {
        const char* e = std::getenv("RECOMPLAUNCHER_DATA");
        return e && *e ? std::filesystem::path(e) : std::filesystem::path();
    }();
    return dir;
}

std::filesystem::path legacy_user_data_dir() {
#ifdef _WIN32
    const char* base = std::getenv("APPDATA");
    const std::filesystem::path root = base && *base ? std::filesystem::path(base) : std::filesystem::current_path();
#else
    std::filesystem::path root;
    if (const char* x = std::getenv("XDG_DATA_HOME"); x && *x) root = x;
    else if (const char* h = std::getenv("HOME"); h && *h) root = std::filesystem::path(h) / ".local" / "share";
    else root = std::filesystem::current_path();
#endif
    return root / game::kProject / game::kProject;
}

#ifdef _WIN32
namespace {
// Whether a file can be made in the folder (a program folder under Program Files can't).
bool writable_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return false;
    const std::filesystem::path probe = dir / ".hotd3-write-test";
    const HANDLE h = CreateFileW(probe.wstring().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    CloseHandle(h);
    return true;
}
}  // namespace
#endif

std::filesystem::path user_data_dir() {
    if (const std::filesystem::path d = launcher_data_dir(); !d.empty()) return d;
#ifdef _WIN32
    // Portable: everything beside the program, unless its folder can't be written.
    static const std::filesystem::path dir = [] {
        const std::filesystem::path p = program_dir();
        return writable_dir(p) ? p : legacy_user_data_dir();
    }();
    return dir;
#else
    return legacy_user_data_dir();
#endif
}

std::string migrate_legacy_data() {
#ifdef _WIN32
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!launcher_data_dir().empty()) return {};  // (RecompLauncher's folder starts clean: nothing is brought over)
    const fs::path from = legacy_user_data_dir(), to = user_data_dir();
    if (fs::equivalent(from, to, ec) || !fs::is_directory(from, ec) || fs::exists(to / "settings.ini", ec)) return {};
    int moved = 0, left = 0;
    for (const auto& e : fs::directory_iterator(from, ec)) {
        const fs::path dst = to / e.path().filename();
        std::error_code e2;
        if (fs::exists(dst, e2)) { ++left; continue; }
        fs::rename(e.path(), dst, e2);
        if (e2) {  // (another drive: copy, then remove the old copy)
            e2.clear();
            fs::copy(e.path(), dst, fs::copy_options::recursive, e2);
            if (e2) { fs::remove_all(dst, e2); ++left; continue; }
            fs::remove_all(e.path(), e2);
        }
        ++moved;
    }
    fs::remove(from, ec);  // (only if empty)
    fs::remove(from.parent_path(), ec);
    if (!moved && !left) return {};
    return "[main] portable: moved " + std::to_string(moved) + " item(s) from the old per-user folder beside the program" +
           (left ? " (" + std::to_string(left) + " left there: already beside the program or couldn't be moved)" : std::string());
#else
    return {};
#endif
}

#ifdef _WIN32
bool make_sparse(int fd) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD ret = 0;
    return DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr) != 0;
}
bool free_zero_range(int fd, long long off, long long len) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE || len <= 0) return false;
    FILE_ZERO_DATA_INFORMATION z;
    z.FileOffset.QuadPart = off;
    z.BeyondFinalZero.QuadPart = off + len;
    DWORD ret = 0;
    return DeviceIoControl(h, FSCTL_SET_ZERO_DATA, &z, sizeof z, nullptr, 0, &ret, nullptr) != 0;
}
#else
bool make_sparse(int) { return true; }
bool free_zero_range(int fd, long long off, long long len) {
    return len > 0 && fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off, len) == 0;
}
#endif

#ifdef _WIN32
bool set_file_size(int fd, long long size) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD ret = 0;
    DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr);  // (fails on FAT32: fine)
    LARGE_INTEGER end;
    end.QuadPart = size;
    return SetFilePointerEx(h, end, nullptr, FILE_BEGIN) && SetEndOfFile(h);
}
#endif

bool coarse_sleep() {
    static const bool on = std::getenv("HOTD3_COARSE_SLEEP") != nullptr;
    return on;
}

void sleep_until(std::chrono::steady_clock::time_point t) {
    const auto now = std::chrono::steady_clock::now();
    if (t <= now) return;
    sleep_for(t - now);
}

void sleep_for(std::chrono::nanoseconds d) {
    if (d.count() <= 0) return;
#ifdef _WIN32
    // A high-resolution waitable timer (Windows 10 1803+) per thread; the last few
    // microseconds are yielded away rather than overslept.
    thread_local HANDLE timer = [] {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /*CREATE_WAITABLE_TIMER_HIGH_RESOLUTION*/,
                                          TIMER_ALL_ACCESS);
        return h ? h : CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    }();
    const auto end = std::chrono::steady_clock::now() + d;
    const auto slack = std::chrono::microseconds(300);
    if (timer && d > slack) {
        LARGE_INTEGER due;
        due.QuadPart = -(long long)((d - slack).count() / 100);  // relative, 100 ns units
        if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, INFINITE);
    }
    while (std::chrono::steady_clock::now() < end) std::this_thread::yield();
#else
    if (coarse_sleep()) {  // like Windows' Sleep(): whole milliseconds, rounded up, then late
        const long long ms = (d.count() + 999999) / 1000000;
        d = std::chrono::milliseconds(ms + 1);
    }
    std::this_thread::sleep_for(d);
#endif
}

#ifdef _WIN32
void* make_event() { return CreateEventW(nullptr, FALSE, FALSE, nullptr); }
void set_event(void* e) { SetEvent(static_cast<HANDLE>(e)); }
void wait_event(void* e, unsigned ms) { WaitForSingleObject(static_cast<HANDLE>(e), ms == ~0u ? INFINITE : DWORD(ms)); }
#endif

void set_thread_priority(Priority p) {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), p == Priority::kTimeCritical ? THREAD_PRIORITY_HIGHEST : THREAD_PRIORITY_BELOW_NORMAL);
#else
    (void)p;
#endif
}

#ifdef _WIN32
bool dwm_timing(long long& vblank_ns, long long& period_ns, unsigned long long& count) {
    using Fn = HRESULT(WINAPI*)(HWND, DWM_TIMING_INFO*);
    static const Fn fn = [] {
        HMODULE m = LoadLibraryW(L"dwmapi.dll");
        return m ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(m, "DwmGetCompositionTimingInfo"))) : Fn(nullptr);
    }();
    if (!fn) return false;
    DWM_TIMING_INFO info{};
    info.cbSize = sizeof info;
    if (FAILED(fn(nullptr, &info)) || !info.qpcRefreshPeriod || !info.qpcVBlank) return false;
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    const long long steady =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const double ns_per_tick = 1e9 / double(freq.QuadPart);
    vblank_ns = steady - (long long)(double(now.QuadPart - (long long)info.qpcVBlank) * ns_per_tick);
    period_ns = (long long)(double(info.qpcRefreshPeriod) * ns_per_tick);
    count = info.cRefresh;
    return true;
}

// The vertical blanks of the monitor a window is on, from the display driver (D3DKMTWaitForVerticalBlankEvent on a
// thread of its own). The compositor's timing (dwm_timing) is one for the whole desktop: with two monitors at
// different rates it can be the other one's -- Harry's case screen at 74 Hz beside a 60 Hz monitor, and the
// game's timer never locked on the screen it was on.
namespace {
using KmtHandle = UINT;
struct KmtOpenFromHdc { HDC hDc; KmtHandle hAdapter; LUID AdapterLuid; UINT VidPnSourceId; };
struct KmtWaitVblank { KmtHandle hAdapter; KmtHandle hDevice; UINT VidPnSourceId; };
struct KmtClose { KmtHandle hAdapter; };
using KmtOpenFn = LONG(APIENTRY*)(KmtOpenFromHdc*);
using KmtWaitFn = LONG(APIENTRY*)(const KmtWaitVblank*);
using KmtCloseFn = LONG(APIENTRY*)(const KmtClose*);
struct VblankWatch {
    std::mutex m;
    HMONITOR mon = nullptr;
    long long last_ns = 0;      // the latest vblank (steady clock)
    double period_ns = 0;       // smoothed interval
    unsigned long long count = 0;
    double irregular = 0;       // share of late intervals more than 10% off the smoothed one (variable refresh)
    double mean_ns = 0;         // average interval, every one counted
    bool failed = false;
    bool off = false;           // compatibility mode: never watched
    std::atomic<unsigned> gen{0};  // bumped to stop the thread for the old monitor
};
VblankWatch g_vbw;
void vblank_thread(HMONITOR mon, unsigned gen) {
    static const HMODULE gdi = LoadLibraryW(L"gdi32.dll");
    const auto open = gdi ? reinterpret_cast<KmtOpenFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromHdc"))) : nullptr;
    const auto wait = gdi ? reinterpret_cast<KmtWaitFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTWaitForVerticalBlankEvent"))) : nullptr;
    const auto close = gdi ? reinterpret_cast<KmtCloseFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTCloseAdapter"))) : nullptr;
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof mi;
    KmtOpenFromHdc oa{};
    bool ok = open && wait && GetMonitorInfoW(mon, &mi);
    if (ok) {
        oa.hDc = CreateDCW(nullptr, mi.szDevice, nullptr, nullptr);
        ok = oa.hDc && open(&oa) >= 0;
        if (oa.hDc) DeleteDC(oa.hDc);
    }
    if (!ok) {
        std::lock_guard lk(g_vbw.m);
        if (g_vbw.gen == gen) g_vbw.failed = true;
        return;
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    const KmtWaitVblank wv{oa.hAdapter, 0, oa.VidPnSourceId};
    long long prev = 0;
    while (g_vbw.gen.load() == gen) {
        if (wait(&wv) < 0) {
            std::lock_guard lk(g_vbw.m);
            if (g_vbw.gen == gen) g_vbw.failed = true;
            break;
        }
        const long long t =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        std::lock_guard lk(g_vbw.m);
        if (g_vbw.gen != gen) break;
        if (prev) {
            const double d = double(t - prev);
            // (A missed or doubled wake-up is left out of the average: within 25% of it only.)
            if (g_vbw.period_ns <= 0) g_vbw.period_ns = d;
            else if (std::fabs(d - g_vbw.period_ns) < 0.25 * g_vbw.period_ns) g_vbw.period_ns += (d - g_vbw.period_ns) * 0.02;
            if (d < 1e9) g_vbw.mean_ns = g_vbw.mean_ns > 0 ? g_vbw.mean_ns + (d - g_vbw.mean_ns) * 0.01 : d;
            if (g_vbw.period_ns > 0)
                g_vbw.irregular += ((std::fabs(d - g_vbw.period_ns) > 0.10 * g_vbw.period_ns ? 1.0 : 0.0) - g_vbw.irregular) * 0.01;
        }
        prev = t;
        g_vbw.last_ns = t;
        ++g_vbw.count;
    }
    if (close) {
        const KmtClose ca{oa.hAdapter};
        close(&ca);
    }
}
}  // namespace

bool monitor_timing(void* hwnd, long long& vblank_ns, long long& period_ns, unsigned long long& count) {
    if (!hwnd) return false;
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(hwnd), MONITOR_DEFAULTTONEAREST);
    std::lock_guard lk(g_vbw.m);
    if (g_vbw.off) return false;
    if (mon != g_vbw.mon) {
        g_vbw.mon = mon;
        g_vbw.last_ns = 0;
        g_vbw.period_ns = 0;
        g_vbw.count = 0;
        g_vbw.irregular = 0;
        g_vbw.mean_ns = 0;
        g_vbw.failed = false;
        const unsigned gen = ++g_vbw.gen;
        std::thread(vblank_thread, mon, gen).detach();
        return false;
    }
    if (g_vbw.failed || !g_vbw.last_ns || g_vbw.count < 30 || g_vbw.period_ns <= 0) return false;
    vblank_ns = g_vbw.last_ns;
    period_ns = (long long)g_vbw.period_ns;
    count = g_vbw.count;
    return true;
}
double monitor_irregular(double& mean_ns) {
    std::lock_guard lk(g_vbw.m);
    mean_ns = g_vbw.mean_ns;
    return g_vbw.irregular;
}
void* monitor_of(void* hwnd) { return hwnd ? MonitorFromWindow(static_cast<HWND>(hwnd), MONITOR_DEFAULTTONEAREST) : nullptr; }
bool monitor_timing_failed() {
    std::lock_guard lk(g_vbw.m);
    return g_vbw.failed || g_vbw.off;
}
#endif

namespace {
const char* const kLostNote = "work/gpu_lost.txt";
std::string g_gpu_id;  // the GPU and driver, as the note names them
}
bool gpu_compat(const char* gpu_name, const char* driver, bool amd, bool integrated) {
    g_gpu_id = std::string(gpu_name ? gpu_name : "?") + " driver " + (driver ? driver : "?");
    const char* e = std::getenv("HOTD3_GPU_SAFE");
    bool on = false;
    const char* why = "";
    if (e && !std::strcmp(e, "1")) on = true, why = "set in the launcher";
    else if (e && !std::strcmp(e, "0")) why = "set in the launcher";
    else {
#ifdef _WIN32
        // Issue #19 (Radeon 890M, Adrenalin 26.11.2): v1.0.0 ran; from v1.1.1 the GPU stopped finishing the Vulkan
        // queue's work within seconds (Windows reset it: VK_ERROR_DEVICE_LOST) and OpenGL presents took 30-50 ms
        // with next to nothing to draw. Not reproducible here (an RX 550 on the same driver family is fine), so
        // on these GPUs what changed in that path goes back to how v1.0.0 did it.
        if (amd && integrated) on = true, why = "AMD integrated graphics on Windows";
#else
        (void)amd; (void)integrated;
#endif
        if (std::FILE* f = std::fopen(kLostNote, "rb")) {
            char was[400] = "";
            const size_t n = std::fread(was, 1, sizeof was - 1, f);
            std::fclose(f);
            was[n] = 0;
            if (g_gpu_id == was) {
                if (!on) on = true, why = "an earlier run lost the graphics device";
            } else {
                std::remove(kLostNote);  // (another GPU or a new driver: tried afresh)
            }
        }
    }
    std::fprintf(stderr, "[gpu] compatibility mode: %s%s%s%s\n", on ? "on" : "off", *why ? " (" : "", why, *why ? ")" : "");
#ifdef _WIN32
    if (on) {
        std::lock_guard lk(g_vbw.m);
        g_vbw.off = true;
        ++g_vbw.gen;  // (a watch already begun ends)
    }
#endif
    return on;
}
void gpu_lost_note() {
    if (g_gpu_id.empty()) return;
    if (std::FILE* f = std::fopen(kLostNote, "wb")) {
        std::fwrite(g_gpu_id.data(), 1, g_gpu_id.size(), f);
        std::fclose(f);
    }
}

void init_process() {
#ifdef _WIN32
    timeBeginPeriod(1);  // for the life of the process (Windows restores it on exit)
#endif
}

std::vector<std::string> g_args;
void set_args(int argc, char** argv) { g_args.assign(argv, argv + argc); }
std::vector<std::string> args() { return g_args; }

static void relaunch_as(bool launcher);
void relaunch(bool test_mode) {
    if (test_mode) set_env("HOTD3_TEST_MODE", "1");
    else unset_env("HOTD3_TEST_MODE");
    relaunch_as(false);
}
void bring_to_front(void* hwnd) {
#ifdef _WIN32
    HWND w = static_cast<HWND>(hwnd);
    if (!w) return;
    // Borrow the foreground window's input queue for a moment: Windows then lets this window take the front.
    const HWND fg = GetForegroundWindow();
    const DWORD fg_thread = fg ? GetWindowThreadProcessId(fg, nullptr) : 0, me = GetCurrentThreadId();
    const bool attached = fg_thread && fg_thread != me && AttachThreadInput(me, fg_thread, TRUE);
    ShowWindow(w, SW_SHOW);
    SetWindowPos(w, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
    SetWindowPos(w, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
    BringWindowToTop(w);
    SetForegroundWindow(w);
    SetFocus(w);
    if (attached) AttachThreadInput(me, fg_thread, FALSE);
#else
    (void)hwnd;
#endif
}
void relaunch_launcher() { relaunch_as(true); }
static void relaunch_as(bool launcher) {
    std::vector<std::string> args;
    for (size_t i = 0; i < g_args.size(); ++i)
        if (!i || (g_args[i] != "--launcher" && g_args[i] != "--no-launcher")) args.push_back(g_args[i]);
    if (args.empty()) args.push_back("hotd3");
    args.push_back(launcher ? "--launcher" : "--no-launcher");  // (straight back into the game, or the launcher)
    std::fflush(stderr);
    std::fflush(stdout);
#ifdef _WIN32
    std::wstring cmd;
    for (const std::string& a : args) {
        const int n = MultiByteToWideChar(CP_UTF8, 0, a.c_str(), -1, nullptr, 0);
        std::wstring w(n > 0 ? size_t(n - 1) : 0, L'\0');
        if (n > 1) MultiByteToWideChar(CP_UTF8, 0, a.c_str(), -1, w.data(), n);
        if (!cmd.empty()) cmd += L' ';
        cmd += L'"' + w + L'"';
    }
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    const std::wstring exe = exe_path().wstring();
    if (CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        AllowSetForegroundWindow(pi.dwProcessId);  // (its window may come to the front)
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        // (Ended outright: the normal exit runs every library's shutdown, which can hang with the game's threads
        // stopped mid-way -- the window gone, the program left running.)
        TerminateProcess(GetCurrentProcess(), 0);
        std::_Exit(0);
    }
#else
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execv(exe_path().c_str(), argv.data());  // (inside an AppImage: its mounted binary, still mounted)
#endif
}

int run_self_and_wait(const std::vector<std::string>& args, unsigned timeout_ms) {
    std::fflush(stderr);
    std::fflush(stdout);
#ifdef _WIN32
    std::wstring cmd = L'"' + exe_path().wstring() + L'"';
    for (const std::string& a : args) {
        const int n = MultiByteToWideChar(CP_UTF8, 0, a.c_str(), -1, nullptr, 0);
        std::wstring w(n > 0 ? size_t(n - 1) : 0, L'\0');
        if (n > 1) MultiByteToWideChar(CP_UTF8, 0, a.c_str(), -1, w.data(), n);
        cmd += L" \"" + w + L'"';
    }
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    const std::wstring exe = exe_path().wstring();
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return -1;
    CloseHandle(pi.hThread);
    int rc = -1;
    if (WaitForSingleObject(pi.hProcess, timeout_ms) == WAIT_OBJECT_0) {
        DWORD code = 0;
        if (GetExitCodeProcess(pi.hProcess, &code)) rc = int(code);
    } else {
        TerminateProcess(pi.hProcess, 1);
    }
    CloseHandle(pi.hProcess);
    return rc;
#else
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<std::string> a{exe_path().string()};
        a.insert(a.end(), args.begin(), args.end());
        std::vector<char*> argv;
        for (std::string& x : a) argv.push_back(x.data());
        argv.push_back(nullptr);
        execv(exe_path().c_str(), argv.data());
        _exit(127);
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        int status = 0;
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (r < 0) return -1;
        if (std::chrono::steady_clock::now() > end) {
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#endif
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
    // (The C runtime's copy is gone, but the process's own environment, which a started program inherits,
    // kept the name with an empty value: "Exit to launcher" found every setting set by the environment.)
    SetEnvironmentVariableA(name, nullptr);
#else
    unsetenv(name);
#endif
}

}  // namespace hotd3::platform
