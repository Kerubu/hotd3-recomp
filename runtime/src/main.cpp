// hotd3 — runs the recompiled The House of the Dead III executable.
//
//   hotd3 [path/to/hotd3.xbe] [--headless] [--launcher | --no-launcher] [--no-settings]
//
// The launcher (settings window) shows first unless the settings say to skip it or
// --no-launcher is given; --launcher shows it regardless. --no-settings ignores the
// settings file (environment variables and built-in defaults only: tests use it).
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>  // (Windows: the WinMain entry point)
#include <fcntl.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "game.h"
#include "profiler.h"
#include "audio/apu.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "io/baseboard.h"
#include "io/input.h"
#include "io/jvs.h"
#include "io/mediaboard.h"
#include "io/ohci.h"
#include "io/outputs.h"
#include "kernel/ke.h"
#include "kernel/objects.h"
#include "scheduler.h"
#include "kernel/kernel.h"
#include "kernel/ps.h"
#include "install.h"
#include "updater.h"
#include "pause.h"
#include "pause_menu.h"
#include "log.h"
#include "privacy.h"
#include "launcher.h"
#include "gpu/crosshair_image.h"
#include "netplay.h"
#include "det.h"
#include "loader.h"
#include "settings.h"
#include "mmio.h"
#include "platform.h"
#include "gpu/pgraph.h"
#include "hotd3/memory.h"
#include "hotd3/recomp.h"
#include "xbe.h"

using namespace hotd3;

namespace hotd3::hwwatch { void init(); }
namespace hotd3::ai { bool both_over(); }

namespace {
// F9: save what's needed to look into a problem seen on screen, in work/captures/<time>/:
// every draw of the next frame (images + draws.txt, with the widescreen HUD decisions), the
// window as shown, all of guest RAM, and the settings in effect.
void capture() {
    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
    const std::string dir = std::string("work/captures/") + stamp;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return;
    hotd3::gpu::pgraph::glb::request_draw_trace(dir);
    hotd3::gpu::request_window_shot(dir + "/window.ppm");
    if (std::FILE* f = std::fopen((dir + "/ram.bin").c_str(), "wb")) {  // all of guest RAM (textures too)
        std::fwrite(hotd3::host_ptr(0), 1, hotd3::mem::kRamSize, f);
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen((dir + "/settings.txt").c_str(), "w")) {
        for (const auto& o : hotd3::settings::options())
            if (std::strncmp(o.key, "netplay_", 8))  // (a name and an address)
                std::fprintf(f, "%s = %s\n", o.key, hotd3::settings::get(o.key).c_str());
        std::fprintf(f, "debug: depth test %s (F6), alpha test %s (F7), face culling %s (F8)\n",
                     hotd3::gpu::pgraph::glb::debug_no_depth() ? "OFF" : "on", hotd3::gpu::pgraph::glb::debug_no_alpha() ? "OFF" : "on",
                     hotd3::gpu::pgraph::glb::no_cull() ? "OFF" : "on");
        std::fclose(f);
    }
    std::fprintf(stderr, "[capture] %.1f s: saved to %s\n", log::uptime(), dir.c_str());
}
}  // namespace

int main(int argc, char** argv) {
    platform::set_args(argc, argv);
    updater::cleanup();  // (what an earlier update left behind)
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep logs when the guest aborts
    platform::init_process();
    if (std::getenv("HOTD3_VP_SELFTEST")) return gpu::pgraph::vp_selftest_main();  // (testing)
    std::string xbe_path;  // empty: the installed one (install::xbe_path())
    bool headless = false, want_launcher = false, no_launcher = false, no_settings = false, extract_gunmarks = false;
    std::string install_pic, install_chd, install_netboot;
    bool setup = false;  // "--setup": a launcher's setup step (below)
    std::string setup_game, setup_pic;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--headless")) headless = true;
        else if (!std::strcmp(argv[i], "--launcher")) want_launcher = true;
        else if (!std::strcmp(argv[i], "--no-launcher")) no_launcher = true;
        else if (!std::strcmp(argv[i], "--no-settings")) no_settings = true;
        else if (!std::strcmp(argv[i], "--extract-gunmarks")) extract_gunmarks = true;
        else if (!std::strcmp(argv[i], "--debug-mode")) platform::set_env("HOTD3_DEBUG_MODE", "1");
        else if (!std::strcmp(argv[i], "--setup")) setup = true;
        else if (!std::strncmp(argv[i], "--game=", 7)) setup_game = argv[i][7] ? std::filesystem::absolute(argv[i] + 7).string() : std::string();
        else if (!std::strncmp(argv[i], "--pic=", 6)) setup_pic = argv[i][6] ? std::filesystem::absolute(argv[i] + 6).string() : std::string();
        else if (!std::strcmp(argv[i], "--install") && i + 1 < argc) {
            // hotd3 --install <netboot.bin>
            // hotd3 --install <hotd3.zip | 317-0348-com.data> <gdx-0001.chd>: import the game files
            const std::string a = std::filesystem::absolute(argv[++i]).string();
            const bool bin = std::filesystem::path(a).extension() == ".bin" || std::filesystem::path(a).extension() == ".BIN";
            if (install::is_netboot_image(a) || bin) install_netboot = a;
            else if (i + 1 < argc) install_pic = a, install_chd = std::filesystem::absolute(argv[++i]).string();
            else install_pic = a;  // (run() explains what's missing)
        }
        else xbe_path = std::filesystem::absolute(argv[i]).string();  // before any chdir below
    }
    // Game data and state live under work/ in a data folder: the current directory or the
    // project root above the executable if either has the game or is a source checkout, otherwise
    // the per-user data folder (installed builds: ~/.local/share/hotd3-recomp/hotd3-recomp/).
    const std::string migrated = no_settings ? std::string() : platform::migrate_legacy_data();
    if (!no_settings) settings::load();
    pause_menu::set_saving(!no_settings);  // (the pause menu saves its changes to settings.ini)
    if (!platform::launcher_data_dir().empty()) {
        install::use_location(platform::launcher_data_dir().string());  // RecompLauncher's folder for the game: everything is there
    } else if (!no_settings && !settings::get("install_dir").empty()) {
        install::use_location(settings::get("install_dir"));  // the player's chosen folder
    } else if (!std::filesystem::exists("work/fs")) {
        std::error_code ec;
        bool found = false;
        auto dir = platform::exe_path().parent_path();
        for (; !ec && !dir.empty() && dir != dir.root_path(); dir = dir.parent_path())
            // (a source checkout counts before the game is installed: --install fills its work/)
            if (std::filesystem::exists(dir / "work" / "fs") || std::filesystem::exists(dir / "config" / "hotd3_entries.txt")) {
                std::filesystem::current_path(dir, ec);
                std::printf("[main] using a project directory\n");
                found = true;
                break;
            }
        if (!found) install::use_location(install::default_location());
    }
    if (no_settings || settings::get("install_dir").empty()) install::set_default_location(std::filesystem::current_path().string());
    // The log: in the data folder, with everything else (a player's own install folder is portable).
    // (Not for a setup step: what it prints goes to the launcher that started it, which keeps it.)
    if (!getenv("HOTD3_NO_LOG") && !setup) log::start(std::filesystem::current_path().string(), extract_gunmarks ? "hotd3.gunmarks" : "hotd3");
    if (!migrated.empty()) std::fprintf(stderr, "%s\n", migrated.c_str());
    if (!install_pic.empty() || !install_netboot.empty()) return install::run({install_pic, install_chd, install_netboot}) ? 0 : 1;
    // hotd3 --setup [--game=<gdx-0001.chd | netboot.bin>] [--pic=<hotd3.zip | 317-0348-com.data>]
    // The setup step RecompLauncher runs (recomplauncher.json, "prepare"), without a window: imports the game files
    // from the player's copy as --install does, into the data folder. It prints "progress <0-1> <text>" lines as it
    // goes; when a picked file is the wrong one, "wrong-input <game|pic> <why>", so the launcher asks for that file
    // again; and ends with 0 when the game files are there. It runs again after every update: with the game files
    // already installed for this build there is nothing to do, with or without the copy.
    if (setup) {
        const auto done = [](const char* line, int rc) {
            std::printf("%s\n", line);
            std::fflush(stdout);
            return rc;
        };
        if (install::installed()) return done("progress 1 Already built", 0);
        if (setup_game.empty()) return done("The game files aren't installed yet, and no copy of the game was given to install them from.", 1);
        std::string ext = std::filesystem::path(setup_game).extension().string();
        for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
        install::Files f;
        if (install::is_netboot_image(setup_game) || ext == ".bin") f.netboot = setup_game;
        else f.chd = setup_game, f.pic = setup_pic;
        if (f.netboot.empty() && f.pic.empty())
            return done("wrong-input pic A .chd needs hotd3.zip (or 317-0348-com.data) from the same MAME set to unlock it. Choose that file.", 1);
        install::print_progress(true);
        if (install::run(f)) return done("progress 1 Game files installed", 0);
        std::string why;
        {
            std::lock_guard lk(install::progress().m);
            why = privacy::scrub(install::progress().message);
        }
        const int bad = install::progress().bad_input;
        if (bad == 1) why = "wrong-input pic That isn't this game's hotd3.zip or 317-0348-com.data, or it's a bad dump (" + why + ").";
        else if (bad) why = "wrong-input game That isn't a working dump of The House of the Dead III's arcade disc (" + why + ").";
        return done(why.c_str(), 1);
    }
    if (xbe_path.empty()) xbe_path = install::xbe_path();

    if (hotd3_func_table_size == 0) {
        std::fprintf(stderr,
                     "No recompiled code is linked in. Run the recompiler first:\n"
                     "  build/recompiler/hotd3recomp work/fs/<game>.xbe generated\n"
                     "then re-run cmake and rebuild.\n");
        return 1;
    }

    std::string err;
    if (!mem::init(err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    hwwatch::init();  // HOTD3_HW_WATCH (dev): before any guest thread exists
    kernel::init();
    mmio::install();
    io::ohci::init();
    io::baseboard::init();
    io::mediaboard::init();
    // SDL would turn SIGINT/SIGTERM into a quit event, which nobody polls in headless
    // mode; let them end the process directly (shutdown is an exit anyway).
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    profiler::init();
#ifndef _WIN32
    // The GL renderer shares an EGL context with the window: before SDL's video starts.
    // (Windows: WGL contexts through SDL, see gpu::init.)
    SDL_SetHint(SDL_HINT_VIDEO_FORCE_EGL, "1");
#endif
    // Settings, and the launcher to change them (before anything reads the options).
    if (!no_settings) {
        const bool show = !headless && !no_launcher &&
                          (want_launcher || (settings::get("skip_launcher") != "1" && !platform::under_launcher()) || !install::installed());
        if (show) {
            if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
                std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
                return 1;
            }
            if (!launcher::run()) {
                log::end("launcher closed");
                SDL_Quit();
                return 0;
            }
            // The launcher may have installed into, or picked, another folder: play from there.
            if (!settings::get("install_dir").empty()) install::use_location(settings::get("install_dir"));
            // Netplay, the joining player, with streaming (HOTD3_NETPLAY_STREAM=1, the old way): the host
            // runs the game and this side shows it. Otherwise both PCs run the game in lockstep (below).
            if (netplay::game_role() == netplay::Role::Guest && std::getenv("HOTD3_NETPLAY_STREAM")) {
                const int rc = netplay::run_viewer();
                log::end("netplay session ended");
                SDL_Quit();
                return rc;
            }
        }
        settings::apply();
        // Netplay host: the lobby's cheats for this game (not saved), and no fast-forward.
        if (netplay::game_role() != netplay::Role::None) {
            const netplay::Lobby l = netplay::game_lobby();
            netplay::force_game_settings();  // everything the game can see, the same on both PCs
            if (!std::getenv("HOTD3_NETPLAY_STREAM")) platform::set_env("HOTD3_DETERMINISTIC", "1");
            platform::set_env("HOTD3_CHEAT_AMMO", (l.cheats & netplay::kCheatAmmo) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_LIVES", (l.cheats & netplay::kCheatLives) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_OFFSCREEN_RELOAD", (l.cheats & netplay::kCheatOffscreenReload) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_SHOW_SCORE", (l.cheats & netplay::kCheatShowScore) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_TURBO", (l.cheats & netplay::kCheatTurbo) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_INSTANT_RELOAD", (l.cheats & netplay::kCheatInstantReload) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_SLOW_RELOAD", (l.cheats & netplay::kCheatSlowReload) ? "1" : "0");
            platform::set_env("HOTD3_CHEAT_FAST_FORWARD", "0");
            std::fprintf(stderr, "[netplay] %s: you are Player %d, the other player is Player %d\n",
                         netplay::game_role() == netplay::Role::Host ? "hosting" : "joined", netplay::my_player() + 1,
                         netplay::remote_player() + 1);
        }
        // Debug mode: the Debug page's choices, for this run only (nothing here is saved).
        if (game::debug_mode()) {
            if (!std::getenv("HOTD3_MODEL_TRACE")) platform::set_env("HOTD3_MODEL_TRACE", settings::get("debug_model_trace").c_str());
            platform::set_env("HOTD3_NETPLAY_TEST_LATENCY", settings::get("debug_net_lag").c_str());
            platform::set_env("HOTD3_DEBUG_FPS", settings::get("debug_fps") == "on" ? "1" : "0");
            platform::set_env("HOTD3_DEBUG_GUNS", settings::get("debug_gun_readout") == "on" ? "1" : "0");
            platform::set_env("HOTD3_DEBUG_OUTPUTS", settings::get("debug_outputs") == "on" ? "1" : "0");
            platform::set_env("HOTD3_DEBUG_AI", settings::get("debug_ai") == "on" ? "1" : "0");
            platform::set_env("HOTD3_DEBUG_AI_LEVEL", settings::get("debug_ai_level").c_str());  // (auto, or 1-5)
            platform::set_env("HOTD3_DEBUG_AI_CROSSHAIR", settings::get("debug_ai_crosshair") == "on" ? "1" : "0");
            if (settings::get("debug_native") == "on") {
                std::fprintf(stderr, "[debug] native graphics for this run\n");
                for (const auto& kv : std::initializer_list<std::pair<const char*, const char*>>{
                         {"HOTD3_RES_SCALE", "1"}, {"HOTD3_WIDESCREEN", "0"}, {"HOTD3_CUTSCENE_ZOOM", "0"}, {"HOTD3_FMV_ZOOM", "0"},
                         {"HOTD3_WIDE_HUD", "0"}, {"HOTD3_WIDE_AIM", "0"}, {"HOTD3_ANISOTROPIC", "1"}, {"HOTD3_SMAA", "off"},
                         {"HOTD3_CROSSHAIR", "off"}, {"HOTD3_CONTRAST", "0"}, {"HOTD3_SUBTITLES", "1"}, {"HOTD3_HIDE_BOARD_ID", "off"}, {"HOTD3_PIXEL_SHIFT", "1"}})
                    platform::set_env(kv.first, kv.second);
            }
        }
        // Stage Selection (the Cheats page; its ending, return and start-as choices are on the Debug page).
        {
            platform::unset_env("HOTD3_DEBUG_STAGE");
            if (netplay::game_role() == netplay::Role::None && settings::get("debug_stage_select") == "on") {
                // (Outside Debug mode: no "Ending only" chapter and no chosen ending -- the game picks its own.)
                const std::string stage = settings::get("debug_stage");
                platform::set_env("HOTD3_DEBUG_STAGE", !game::debug_mode() && stage == "6" ? "5" : stage.c_str());
                platform::set_env("HOTD3_DEBUG_START_AS", settings::get("debug_start_as").c_str());
                if (game::debug_mode()) platform::set_env("HOTD3_DEBUG_ENDING", settings::get("debug_ending").c_str());
                else platform::unset_env("HOTD3_DEBUG_ENDING");
                platform::set_env("HOTD3_DEBUG_REVERSED", settings::get("debug_reversed").c_str());
                // (Keeps playing after the chapter unless the Debug page says back to the launcher. Harry.)
                platform::set_env("HOTD3_DEBUG_STAGE_RETURN", game::debug_mode() ? settings::get("debug_stage_return").c_str() : "off");
                platform::set_env("HOTD3_FREE_PLAY", "on");
                platform::set_env("HOTD3_COIN_CHUTE", "common");
                platform::set_env("HOTD3_SET_CREDITS", "off");
                // On a copy of the saves (free play would otherwise be kept in the board's settings).
                std::error_code ec;
                std::filesystem::remove_all("work/debug_hdd", ec);
                std::filesystem::copy("work/hdd", "work/debug_hdd", std::filesystem::copy_options::recursive, ec);
                platform::set_env("HOTD3_HDD_DIR", "work/debug_hdd");
                std::fprintf(stderr, "[debug] stage selection: chapter %s, start as %s\n", settings::get("debug_stage").c_str(),
                             settings::get("debug_start_as").c_str());
            }
        }
        // Debug mode: the AI plays both sides (ai_player.cpp), with free play on a copy of the saves -- so its
        // scores are never kept.
        {
            platform::unset_env("HOTD3_AI_BOTH");
            if (netplay::game_role() == netplay::Role::None && game::debug_mode() && settings::get("debug_ai_both") == "on") {
                platform::set_env("HOTD3_AI_BOTH", "1");
                platform::set_env("HOTD3_FREE_PLAY", "on");
                platform::set_env("HOTD3_COIN_CHUTE", "common");
                platform::set_env("HOTD3_SET_CREDITS", "off");
                if (!std::getenv("HOTD3_HDD_DIR")) {
                    std::error_code ec;
                    std::filesystem::remove_all("work/debug_hdd", ec);
                    std::filesystem::copy("work/hdd", "work/debug_hdd", std::filesystem::copy_options::recursive, ec);
                    platform::set_env("HOTD3_HDD_DIR", "work/debug_hdd");
                }
                std::fprintf(stderr, "[debug] the AI plays both sides\n");
            }
        }
        // Launcher skipped: still look for an update (the window title tells about one).
        if (!headless && settings::get("check_updates") != "0") updater::start_check();
    }
    if (!install::installed()) {
        std::string why;
        install::installed(&why);
        std::fprintf(stderr, "%s. Start without --no-launcher to import them, or:\n"
                             "  hotd3 --install <hotd3.zip> <gdx-0001.chd>\n  hotd3 --install <netboot.bin>\n", why.c_str());
        return 1;
    }
    // The crosshairs are the game's own gun marks (its Test Menu draws them; the game loads them
    // only there): taken once from the player's game files by a short run of the Test Menu in a
    // second copy of this program (--extract-gunmarks), saved next to the hard-disk images.
    if (extract_gunmarks) {
        platform::set_env("HOTD3_TEST_MODE", "1");
        platform::set_env("HOTD3_EXTRACT_GUNMARKS", "1");
        platform::set_env("HOTD3_SCRIPT_BY_FLIP", "1");
        platform::set_env("HOTD3_WIDESCREEN", "0");
        platform::set_env("HOTD3_VOLUME", "0");
        platform::set_env("HOTD3_CROSSHAIR", "off");
        // Out of sight: players saw this run's Test Menu (GUN MARK CHECK) on their first start and took it
        // for the game itself (issue #3). Its window is hidden; OpenGL reads the picture from the game's own
        // texture, not the window, and without vsync a hidden window's swaps can't stall (Wayland).
        platform::set_env("HOTD3_RENDERER", "opengl");
        platform::set_env("HOTD3_VSYNC", "0");
        platform::set_env("HOTD3_FULLSCREEN", "0");
        std::error_code ec;
        std::filesystem::create_directories("work/hdd", ec);
        // TEST MENU (cursor on EXIT) -> GUN SETTING -> GUN MARK CHECK, guns aimed apart.
        if (std::FILE* f = std::fopen("work/hdd/gunmark_script.txt", "w")) {
            std::fputs("200 aim1 0.3 0.5\n200 aim2 0.7 0.5\n300 service\n340 service\n380 service\n420 service\n460 test\n"
                       "520 service\n560 test\n", f);
            std::fclose(f);
        }
        platform::set_env("HOTD3_INPUT_SCRIPT", "work/hdd/gunmark_script.txt");
    } else if (!no_settings && !headless && !io::scripted() && settings::get("crosshair") != "off" &&
               settings::get("crosshair_style") != "simple" && settings::get("gunmarks_tried") != "1" &&
               !gpu::crosshair::game_marks() &&  // (read straight from SPR.AFS: no Test Menu run)
               !(std::filesystem::exists("work/hdd/gunmark_p1.tga") && std::filesystem::exists("work/hdd/gunmark_p2.tga"))) {
        settings::set("gunmarks_tried", "1");  // (once: a failed try isn't repeated at every start)
        settings::save();
        std::printf("[main] taking the crosshairs from the game's Test Menu\n");
        const int rc = platform::run_self_and_wait({"--extract-gunmarks", "--no-launcher"}, 120000);
        std::printf("[main] gun marks: %s\n", rc == 0 ? "saved" : "not saved (the built-in crosshair is used)");
    }
    // First run: the default gun calibration is slightly off, so offer the game's Test Menu
    // (Gun Adjustment) before playing. Asked once; "Yes" holds TEST when the game is up.
    // (Off: the game now starts with a gun adjustment that suits a mouse -- io/baseboard.cpp.)
    if (false && !no_settings && !headless && !io::scripted() && settings::get("calibration_prompted") != "1") {
        const SDL_MessageBoxButtonData buttons[] = {
            {SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT, 1, "Yes"},
            {SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT, 0, "No"},
        };
        const SDL_MessageBoxData box = {
            SDL_MESSAGEBOX_INFORMATION | SDL_MESSAGEBOX_BUTTONS_LEFT_TO_RIGHT, nullptr, "The House of the Dead III",
            "This is your first time running the game. The gun aiming calibration has not been set. "
            "Would you like to enter the Test Menu first to configure it?",
            2, buttons, nullptr};
        int pressed = 0;
        if (SDL_ShowMessageBox(&box, &pressed)) {
            settings::set("calibration_prompted", "1");
            settings::save();
            if (pressed == 1) {
                io::press_test_at(120);  // 2 s of game frames in: the start-up checks are done
                std::printf("[main] first run: opening the Test Menu for gun calibration\n");
            }
        }
    }
    if (const char* t = std::getenv("HOTD3_PRESS_TEST_AT")) io::press_test_at(std::strtoull(t, nullptr, 10));  // (testing)
    auto xbe = Xbe::load(xbe_path, err);
    if (!xbe) { std::fprintf(stderr, "error: %s: %s\n", privacy::short_path(xbe_path).c_str(), err.c_str()); return 1; }
    if (xbe->entry != hotd3_entry_point) {
        std::fprintf(stderr, "error: %s entry %08x does not match the recompiled code (%08x)\n",
                     xbe_path.c_str(), xbe->entry, hotd3_entry_point);
        return 1;
    }
    gpu::pgraph::glb::configure();
    // The window (and its GL context, which the renderer shares) comes first, so the
    // GPU thread can share with it when the guest starts drawing.
    SDL_Window* win = nullptr;
    if (!headless) {
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
            std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
            return 1;
        }
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_ALPHA_SIZE, 0);  // an alpha channel would make the window translucent
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0);
        const bool vulkan = gpu::wants_vulkan_window();
        int ww = 640, wh = 480;  // HOTD3_WINDOW_SIZE=WxH, or auto
        if (const char* ws = std::getenv("HOTD3_WINDOW_SIZE"); ws && std::strchr(ws, 'x')) {
            ww = std::max(320, std::atoi(ws));
            wh = std::max(240, std::atoi(std::strchr(ws, 'x') + 1));
            // Larger than the screen's free area (a 1920x1080 window on a 1080p screen with a taskbar,
            // or any of the larger sizes on a small arcade monitor): scaled down to fit, same shape.
            SDL_Rect r{};
            if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &r) && r.w > 0 && r.h > 0) {
                const double k = std::min({1.0, r.w * 0.95 / ww, (r.h - 40.0) / wh});  // (40: the title bar)
                if (k < 1.0) {
                    ww = std::max(320, int(ww * k) & ~1);
                    wh = std::max(240, int(wh * k) & ~1);
                    std::fprintf(stderr, "[main] window %dx%d (the chosen size scaled down to fit the screen)\n", ww, wh);
                }
            }
        } else if (ws && !std::strcmp(ws, "auto")) {
            // The picture's shape (the aspect ratio setting), about 80% of the screen's height.
            const double aspect = (4.0 / 3.0) / gpu::pgraph::glb::widescreen_factor();
            SDL_Rect r{};
            if (SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &r) && r.w > 0 && r.h > 0) {
                double h = r.h * 0.8, w = h * aspect;
                if (w > r.w * 0.9) {
                    w = r.w * 0.9;
                    h = w / aspect;
                }
                ww = std::max(320, int(w) & ~1);
                wh = std::max(240, int(h) & ~1);
            }
            std::fprintf(stderr, "[main] window %dx%d\n", ww, wh);
        }
        win = SDL_CreateWindow(game::window_title(), ww, wh,
                               SDL_WINDOW_RESIZABLE | (vulkan ? SDL_WINDOW_VULKAN : SDL_WINDOW_OPENGL) |
                                   (extract_gunmarks ? SDL_WINDOW_HIDDEN : 0));
        if (vulkan && (!win || !gpu::init(win))) {
            // No usable Vulkan: a Vulkan window can't host GL, so start over with OpenGL
            // (the renderer reads HOTD3_RENDERER too).
            std::fprintf(stderr, "[main] Vulkan unavailable (%s), using OpenGL\n", SDL_GetError());
            if (win) SDL_DestroyWindow(win);
            platform::set_env("HOTD3_RENDERER", "opengl");
            win = SDL_CreateWindow(game::window_title(), ww, wh, SDL_WINDOW_RESIZABLE | SDL_WINDOW_OPENGL);
            if (win && !gpu::init(win)) win = nullptr;
        } else if (win && !vulkan && !gpu::init(win)) {
            win = nullptr;
        }
        launcher::set_window_icon(win);  // (the red III from the game files; null-safe)
        if (!win) {
            std::fprintf(stderr, "window/graphics: %s\n", SDL_GetError());
            return 1;
        }
    }
    if (!headless) {
        io::input::apply_api_hints();
        io::input::init();
    }
    det::init();  // (HOTD3_DETERMINISTIC: netplay above, or set for a test)
    if (det::g_on) io::ohci::start_det();
    netplay::sync_begin();  // lockstep inputs (netplay in deterministic mode)
    audio::apu::init(!headless);
    gpu::init_hardware();
    log::header();
    if (!load_xbe(*xbe, err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }

    io::outputs::start();
    std::printf("[main] starting guest at %08x\n", xbe->entry);
    kernel::ke::start_worker();
    kernel::ps::start_boot_thread(xbe->entry, xbe->stack_size);
    if (headless) {
        kernel::ps::wait_all_threads();
        std::printf("[main] all guest threads exited\n");
        log::end("closed (headless)");
        return 0;
    }


    if (const char* fs = std::getenv("HOTD3_FULLSCREEN"); fs && std::strcmp(fs, "0")) gpu::toggle_fullscreen();
    // No system cursor over the game (the crosshair shows the aim), unless the Mouse cursor setting shows it.
    // In the Test Menu (HOTD3_TEST_MODE), also when the Test Menu cursor setting shows it.
    const auto on = [](const char* e) { const char* v = std::getenv(e); return v && (!std::strcmp(v, "on") || !std::strcmp(v, "1")); };
    const char* tm = std::getenv("HOTD3_TEST_MODE");
    if (on("HOTD3_SHOW_CURSOR") || (tm && std::atoi(tm) && on("HOTD3_TEST_MENU_CURSOR"))) SDL_ShowCursor();
    else SDL_HideCursor();
    bool running = true;
    // HOTD3_QUIT_AFTER=S (testing): quit the normal way (as closing the window does) after S seconds.
    const double quit_after = std::getenv("HOTD3_QUIT_AFTER") ? std::atof(std::getenv("HOTD3_QUIT_AFTER")) : 0;
    const Uint64 started = SDL_GetTicks();
    // HOTD3_TRACE_PRESENT: a main-loop pass over 25 ms is logged with where its time went (frame pacing).
    static const bool trace_loop = std::getenv("HOTD3_TRACE_PRESENT") != nullptr;
    while (running) {
        const Uint64 loop_t0 = SDL_GetTicksNS();
        Uint64 t_events = 0, t_menu = 0, t_present = 0, t_dbg = 0, n_events = 0;
        if (quit_after > 0 && double(SDL_GetTicks() - started) >= quit_after * 1000) running = false;
        // HOTD3_TEST_F11_AT=S1,S2,... (testing): toggle fullscreen at those seconds, as F11 would.
        if (static const char* f11 = std::getenv("HOTD3_TEST_F11_AT"); f11) {
            static const char* next = f11;
            if (*next && double(SDL_GetTicks() - started) >= std::atof(next) * 1000) {
                gpu::toggle_fullscreen();
                const char* comma = std::strchr(next, ',');
                next = comma ? comma + 1 : next + std::strlen(next);
            }
        }
        // HOTD3_TEST_KEYS=S:Key,S:Key:D,... (testing): press and release a key at those seconds (SDL key
        // names); with :D, hold it for D seconds.
        if (static const char* tk = std::getenv("HOTD3_TEST_KEYS"); tk) {
            static std::string rest = tk;
            static std::vector<std::pair<double, SDL_Keycode>> releases;
            const double t = double(SDL_GetTicks() - started) / 1000.0;
            auto push = [](SDL_Keycode key, bool down) {
                SDL_Event k{};
                k.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
                k.key.key = key;
                k.key.scancode = SDL_GetScancodeFromKey(key, nullptr);  // bindings match the key's place
                k.key.down = down;
                SDL_PushEvent(&k);
            };
            while (!rest.empty() && t >= std::atof(rest.c_str())) {
                const size_t comma = rest.find(',');
                const std::string item = rest.substr(0, comma);
                rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
                const size_t c1 = item.find(':'), c2 = item.find(':', c1 + 1);
                const std::string name = item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1);
                const SDL_Keycode key = SDL_GetKeyFromName(name.c_str());
                push(key, true);
                if (c2 == std::string::npos) push(key, false);
                else releases.push_back({t + std::atof(item.c_str() + c2 + 1), key});
            }
            for (size_t i = 0; i < releases.size();)
                if (t >= releases[i].first) push(releases[i].second, false), releases.erase(releases.begin() + long(i));
                else ++i;
        }
        // HOTD3_TEST_PAUSE=S:D (testing): pause at S seconds for D seconds.
        if (static const char* tp = std::getenv("HOTD3_TEST_PAUSE"); tp && std::strchr(tp, ':')) {
            static int state = 0;
            const double t = double(SDL_GetTicks() - started) / 1000.0, at = std::atof(tp), d = std::atof(std::strchr(tp, ':') + 1);
            static const bool options = std::getenv("HOTD3_TEST_PAUSE_PAGE") && !std::strcmp(std::getenv("HOTD3_TEST_PAUSE_PAGE"), "options");
            if (state == 0 && t >= at) state = 1, pause_menu::test_open(true, options);
            if (state == 1 && t >= at + d) state = 2, pause_menu::test_open(false);
        }
        // HOTD3_CAPTURE_AFTER=S[,S2,...] (testing): an F9 capture after S seconds (and after each later time).
        static std::vector<double> capture_at = [] {
            std::vector<double> v;
            for (const char* e = std::getenv("HOTD3_CAPTURE_AFTER"); e && *e;) {
                v.push_back(std::atof(e));
                e = std::strchr(e, ',');
                if (e) ++e;
            }
            std::sort(v.begin(), v.end(), std::greater<double>());  // (next one at the back)
            return v;
        }();
        if (!capture_at.empty() && capture_at.back() > 0 && double(SDL_GetTicks() - started) >= capture_at.back() * 1000) {
            capture_at.pop_back();
            capture();
        }
        // (A frame step under way: held again once the game's next picture is out.)
        static unsigned long long frame_step_to = 0;
        // (Not held and no step: nothing stopped -- the pause menu over a held frame lets it go on when it closes.)
        if (!frame_step_to && !pause::held() && !pause::active()) gpu::stop_vblanks_at_flip(0);
        if (frame_step_to && gpu::flip_count() >= frame_step_to) {
            frame_step_to = 0;
            pause::hold(true);  // (the GPU stays stopped at the picture until the next step or F3)
            std::fprintf(stderr, "[debug] one frame on (F4): picture %llu\n", (unsigned long long)gpu::flip_count());
        }
        SDL_Event e;
        const Uint64 ev_t0 = SDL_GetTicksNS();
        while (SDL_PollEvent(&e)) {
            ++n_events;
            if (e.type == SDL_EVENT_QUIT) running = false;
            if (pause_menu::handle_event(win, e)) continue;  // the pause menu (opening it; its input)
            // F11 or Alt+Enter: toggle fullscreen (desktop resolution; picture scaled to fit).
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat &&
                (e.key.key == SDLK_F11 || (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT))))
                gpu::toggle_fullscreen();
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F9 && game::debug_mode()) {
                capture();
                // (A held frame has no next frame for the capture to trace: F9 then steps one frame, as F4 does, and
                // that frame is the one saved -- Harry: "it is too hard to land on one frame".)
                if (pause::held() && !frame_step_to && !pause::active()) {
                    frame_step_to = gpu::flip_count() + 1;
                    gpu::stop_vblanks_at_flip(frame_step_to);
                    pause::hold(false);
                }
            }
            // F3 / F4 (Debug page's "Frame step keys"): hold the game on its frame or let it play on; while held, one
            // frame on (it runs until its next picture, then is held again).
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && (e.key.key == SDLK_F3 || e.key.key == SDLK_F4) && game::debug_mode() &&
                settings::get("debug_frame_step") == "on" && !pause::active()) {
                if (e.key.key == SDLK_F3) {
                    frame_step_to = 0;
                    gpu::stop_vblanks_at_flip(0);
                    pause::hold(!pause::held());
                    std::fprintf(stderr, "[debug] frame %s (F3), picture %llu\n", pause::held() ? "held" : "playing", (unsigned long long)gpu::flip_count());
                    SDL_SetWindowTitle(win, pause::held() ? (std::string(game::window_title()) + " - frame held (F3: play, F4: next frame)").c_str() : game::window_title());
                } else if (pause::held() && !frame_step_to) {
                    frame_step_to = gpu::flip_count() + 1;
                    gpu::stop_vblanks_at_flip(frame_step_to);
                    pause::hold(false);
                }
            }
            // F6 (developer): depth test off / on, for telling a surface hidden by a wrong depth.
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F6 && game::debug_mode()) {
                const bool off = gpu::pgraph::glb::toggle_no_depth_test();
                std::fprintf(stderr, "[debug] depth test %s (F6)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? (std::string(game::window_title()) + " - depth test OFF (F6)").c_str() : game::window_title());
            }
            // F7 (developer): alpha test off / on, for telling a surface discarded by its alpha.
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F7 && game::debug_mode()) {
                const bool off = gpu::pgraph::glb::toggle_no_alpha_test();
                std::fprintf(stderr, "[debug] alpha test %s (F7)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? (std::string(game::window_title()) + " - alpha test OFF (F7)").c_str() : game::window_title());
            }
            // F8 (developer): face culling off / on, for telling a wrongly culled surface.
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.key == SDLK_F8 && game::debug_mode()) {
                const bool off = gpu::pgraph::glb::toggle_no_cull();
                std::fprintf(stderr, "[debug] face culling %s (F8)\n", off ? "OFF" : "on");
                SDL_SetWindowTitle(win, off ? (std::string(game::window_title()) + " - face culling OFF (F8)").c_str() : game::window_title());
            }
            gpu::to_screen_coords(e);
            io::input::handle_event(e);
        }
        t_events = SDL_GetTicksNS() - ev_t0;
        const Uint64 menu_t0 = SDL_GetTicksNS();
        if (!pause::active()) io::input::update();  // (paused: the game gets no input)
        pause_menu::frame(win);
        t_menu = SDL_GetTicksNS() - menu_t0;
        if (pause_menu::exit_requested()) running = false;  // "Exit to desktop"
        // The game has made no new picture for 10 s (it isn't paused): say where it stands, once per stop.
        // (A start that stayed on a black screen now and then left nothing in the log to go by.)
        {
            static unsigned long long seen = ~0ull;
            static Uint64 since = 0;
            static bool told = false;
            const unsigned long long fc = gpu::flip_count();
            const Uint64 now_ms = SDL_GetTicks();
            if (fc != seen || pause::active()) seen = fc, since = now_ms, told = false;
            else if (!told && now_ms - since >= 10000) {
                told = true;
                std::fprintf(stderr, "[stuck] %.1f s: no new picture for 10 s after %llu. GPU: %s. Waits:%s\n", log::uptime(), fc,
                             gpu::state_line().c_str(), kernel::waits_in_progress().c_str());
                std::fprintf(stderr, "[stuck] threads:%s\n", sched::take_thread_report().c_str());
            }
        }
        // "Exit to launcher": tidied up as for Exit to desktop, then the launcher again (the same arguments).
        if (pause_menu::launcher_requested()) {
            SDL_HideWindow(win);
            if (netplay::game_role() != netplay::Role::None) {
                // (And none of the netplay game's set-up into the next game: the lockstep mode stayed on, so the
                // next single-player game had no fast-forward and a pause menu that didn't pause -- Harry.)
                netplay::disconnect();
                platform::unset_env("HOTD3_GAME_ASSIGN");
                platform::unset_env("HOTD3_NETPLAY_RESUME");
                netplay::clear_game_env();
            }
            settings::forget_applied_env();
            for (const char* v : {"HOTD3_DEBUG_STAGE", "HOTD3_DEBUG_START_AS", "HOTD3_DEBUG_ENDING", "HOTD3_DEBUG_REVERSED", "HOTD3_DEBUG_STAGE_RETURN", "HOTD3_AI_BOTH", "HOTD3_FREE_PLAY", "HOTD3_COIN_CHUTE", "HOTD3_SET_CREDITS", "HOTD3_HDD_DIR"})
                platform::unset_env(v);
            io::input::reset_feedback();
            audio::apu::shutdown();
            SDL_SetWindowFullscreen(win, false);
            SDL_SyncWindow(win);
            io::outputs::stop();
            log::end("exit to launcher");
            platform::relaunch_launcher();
            std::_Exit(0);
        }
        // Netplay (lockstep): the session ended (15 s without the other PC: "Timed out"), or the games went apart.
        if (netplay::sync_active()) {
            if (const std::string why = netplay::sync_end_message(); !why.empty()) {
                // The game halts at once (no frames, no sound) while the message shows; on OK the window goes and
                // the launcher comes back. (Harry: the game kept running behind the message; "halt the game
                // immediately, then when OK is pressed ... returns the player back to the launcher page".)
                pause::freeze_now();
                SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, game::window_title(), why.c_str(), win);
                SDL_HideWindow(win);
                settings::forget_applied_env();
                for (const char* v : {"HOTD3_DEBUG_STAGE", "HOTD3_DEBUG_START_AS", "HOTD3_DEBUG_ENDING", "HOTD3_DEBUG_REVERSED", "HOTD3_DEBUG_STAGE_RETURN", "HOTD3_AI_BOTH", "HOTD3_FREE_PLAY", "HOTD3_COIN_CHUTE", "HOTD3_SET_CREDITS", "HOTD3_HDD_DIR"})
                    platform::unset_env(v);
                io::input::reset_feedback();
                audio::apu::shutdown();
                SDL_SetWindowFullscreen(win, false);
                io::outputs::stop();
                log::end(("netplay: " + why).c_str());
                netplay::end_to_launcher();
                std::_Exit(0);
            }
            // The game was played and is back at the SEGA / WOW logos (the board ID lines under them are drawn
            // again, after none for a while): back to the Netplay lobby, both PCs alike.
            // The game was played and is back at the SEGA / WOW logos (decided on the same game frame on both
            // PCs): back to the Netplay lobby a moment later (the other PC may still need this one's last frames).
            // The SEGA logo is never shown: the window goes at once (no new picture is presented from that frame on)
            // and the launcher comes back half a second later, the game running on unseen meanwhile so the other PC
            // gets this one's last frames. (Harry: "make it NOT show the sega logo and make it quit instantly back
            // to the launcher".)
            if (netplay::sync_return_due()) {
                static const Uint64 due_at = SDL_GetTicks();
                static bool hidden = false;
                if (!hidden) {
                    hidden = true;
                    SDL_HideWindow(win);
                }
                if (SDL_GetTicks() - due_at > 500) netplay::return_to_lobby();
                SDL_Delay(5);
                continue;
            }
            static bool desync_shown = false;
            if (!desync_shown) {
                if (const std::string d = netplay::sync_desync_note(); !d.empty()) {
                    desync_shown = true;
                    SDL_SetWindowTitle(win, (std::string(game::window_title()) + " - netplay: " + d + " (the two games no longer match)").c_str());
                }
            }
        }
        // Debug mode, Stage Selection: the chosen chapter is over: straight back to the launcher (this run's free
        // play, coin chute and save copy left behind).
        // Set credits: after a game that ended with no credits left, the launcher again instead of the SEGA logo
        // (Harry: "Id like it so the launcher reopens instead of fully quitting"; hooks.cpp set_credits_tick). Not in
        // netplay: there the game goes back to the lobby at the logos, as after any netplay game.
        if (debug_stage_return_due() || ai::both_over() || (set_credits_quit_due() && netplay::game_role() == netplay::Role::None)) {
            SDL_HideWindow(win);
            settings::forget_applied_env();
            for (const char* v : {"HOTD3_DEBUG_STAGE", "HOTD3_DEBUG_START_AS", "HOTD3_DEBUG_ENDING", "HOTD3_DEBUG_REVERSED", "HOTD3_DEBUG_STAGE_RETURN", "HOTD3_AI_BOTH", "HOTD3_FREE_PLAY", "HOTD3_COIN_CHUTE", "HOTD3_SET_CREDITS", "HOTD3_HDD_DIR"})
                platform::unset_env(v);
            io::input::reset_feedback();
            audio::apu::shutdown();
            SDL_SetWindowFullscreen(win, false);
            log::end(set_credits_quit_due() ? "set credits: the game is over" : "debug stage selection: chapter cleared");
            platform::relaunch_launcher();
            std::_Exit(0);
        }
        // Startup shader compilation (new machine or driver): show progress in the title.
        {
            static bool shown = false;
            int done = 0, total = 0;
            gpu::pgraph::glb::shader_warmup_progress(done, total);
            static int last = -1;
            if (total > 0 && done < total && done != last) {
                last = done;
                shown = true;
                const std::string t = std::string(game::window_title()) + " - compiling shaders " + std::to_string(done) + "/" + std::to_string(total);
                SDL_SetWindowTitle(win, t.c_str());
            } else if (shown && (total == 0 || done >= total)) {
                shown = false;
                SDL_SetWindowTitle(win, game::window_title());
            }
            // A newer version was found (launcher skipped): say so in the title, once.
            static bool update_noted = false;
            if (!update_noted && !shown && updater::state() == updater::State::kAvailable) {
                update_noted = true;
                const std::string t = std::string(game::window_title()) + " - version " + updater::latest_version() +
                                      " is available: start with the launcher to update";
                SDL_SetWindowTitle(win, t.c_str());
            }
        }
        // A present blocks for the display refresh (vsync); with no new frame, poll again shortly.
        const Uint64 pr_t0 = SDL_GetTicksNS();
        const unsigned long long wakes = gpu::wake_count();
        const bool presented = gpu::present();
        t_present = SDL_GetTicksNS() - pr_t0;
        pause_menu::debug_frame(win, presented);
        t_dbg = SDL_GetTicksNS() - pr_t0 - t_present;
        const Uint64 w_t0 = SDL_GetTicksNS();
        if (!presented) gpu::wait_for_picture(1, wakes);
        const Uint64 t_wait = SDL_GetTicksNS() - w_t0;  // (idle: not counted as work below)
        {
            const Uint64 total = SDL_GetTicksNS() - loop_t0;
            // (Also a pass whose work outside the present took over 8 ms: a fresh tick's pass began 13-16 ms late
            // dozens of times a minute in Harry's test17 log.) Without HOTD3_TRACE_PRESENT: a pass over 30 ms
            // only (a picture late on screen while the game kept time -- Harry's rare stutters), the first 60.
            static int untraced = 0;
            const bool long_pass = total > 30'000'000ull && untraced < 60 && log::uptime() > 30.0;  // (not the start-up)
            if (long_pass && !trace_loop) ++untraced;
            if ((trace_loop && (total > 25'000'000ull || total - t_present - t_wait > 8'000'000ull)) || (!trace_loop && long_pass))
                std::fprintf(stderr, "[loop] %.1f s: pass took %.1f ms: events %.1f ms (%llu), input+menu %.1f ms (controller feedback %.1f ms), "
                                     "present %.1f ms, debug overlay %.1f ms, waiting for a picture %.1f ms, other %.1f ms\n", log::uptime(),
                             total / 1e6, t_events / 1e6, (unsigned long long)n_events, t_menu / 1e6, io::input::last_feedback_ns() / 1e6,
                             t_present / 1e6, t_dbg / 1e6, t_wait / 1e6, (total - t_events - t_menu - t_present - t_dbg - t_wait) / 1e6);
        }
    }
    // Exit without tearing the renderer down: guest threads (the GPU thread included) are
    // detached and keep running until the process ends, so destroying the Vulkan device or
    // the GL context under them can crash. Only the audio thread is stopped (it polls the
    // SDL audio stream), and fullscreen is left so a changed display mode is restored.
    // (Netplay: the other PC is told at once -- "The other player left" -- rather than timing out.)
    if (netplay::game_role() != netplay::Role::None) netplay::disconnect();
    io::input::reset_feedback();  // (the DualSense's triggers back to normal)
    audio::apu::shutdown();
    SDL_SetWindowFullscreen(win, false);
    SDL_SyncWindow(win);
    io::outputs::stop();
    log::end("closed normally");
    std::_Exit(0);
}
