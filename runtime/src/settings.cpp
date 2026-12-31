#include "platform.h"
#include "settings.h"
#include "game.h"
#include "io/baseboard.h"

#include <SDL3/SDL.h>

#include <cstdio>
#include <set>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>

namespace hotd3::settings {
namespace {
std::map<std::string, std::string> g_values;

const std::vector<Option> kOptions = {
#if defined(_WIN32) && defined(HOTD3_HAVE_VULKAN)  // Windows: Vulkan by default (most dependable there); OpenGL works too
    {"renderer", "HOTD3_RENDERER", "Graphics", "Renderer",
     "Vulkan (default on Windows) or OpenGL 4.5. Try the other one if a game scene looks wrong or stutters.",
     {{"opengl", "OpenGL"}, {"vulkan", "Vulkan"}}, "vulkan"},
#else
    {"renderer", "HOTD3_RENDERER", "Graphics", "Renderer",
     "OpenGL works everywhere. Vulkan can be smoother; if it isn't available the game uses OpenGL.",
     {{"opengl", "OpenGL"}, {"vulkan", "Vulkan"}}, "vulkan"},
#endif
    // (Issue #19: a Radeon 890M lost the graphics device within seconds from v1.1.1 on; v1.0.0 ran. platform.h.)
    {"gpu_safe", "HOTD3_GPU_SAFE", "Graphics", "Compatibility mode",
     "Runs the graphics the plainer way the first release did. Slower in the busiest scenes, but it avoids crashes "
     "and slow motion on some graphics chips. Auto turns it on for AMD integrated graphics on Windows, and after "
     "a start where the graphics driver crashed. Turn it on if the game closes by itself soon after starting.",
     {{"auto", "Auto"}, {"1", "On"}, {"0", "Off"}}, "auto"},
    {"res_scale", "HOTD3_RES_SCALE", "Graphics", "Resolution",
     "Internal 3D resolution as a multiple of the original 640x480. Match display picks the "
     "first multiple at least as tall as your screen (3x for 1440p and 1080p, 2x for the Steam Deck).",
     {{"auto", "Match display"}, {"1", "1x (640x480)"}, {"2", "2x (1280x960)"}, {"3", "3x (1920x1440)"}, {"4", "4x (2560x1920)"},
      {"6", "6x (3840x2880)"}, {"8", "8x (5120x3840)"}},
     "auto"},
    {"scale_filter", "HOTD3_SCALE_FILTER", "Graphics", "Scale Filtering",
     "How the finished picture is stretched to the window or screen. Linear: smooth (soft edges when the picture is "
     "much smaller than the screen). Point sampling: sharp, blocky pixels, like nearest-neighbour scaling (best with a "
     "low resolution such as 1x).",
     {{"linear", "Linear"}, {"point", "Point sampling"}}, "linear"},
    {"hud_filter", "HOTD3_HUD_FILTER", "Graphics", "HUD Scale Filtering",
     "How the HUD's pictures and text (lives, score, messages) and the crosshair are scaled. Point sampling: sharp, "
     "blocky pixels. Linear: smooth, also when Scale Filtering is on Point sampling -- the 3D picture then keeps "
     "its hard pixels and only the HUD is smoothed.",
     {{"linear", "Linear"}, {"point", "Point sampling"}}, "point"},
    {"widescreen", "HOTD3_WIDESCREEN", "Graphics", "Aspect ratio",
     "Widescreen shows more of the 3D scene at the sides; aiming stays exact. Match display "
     "uses your screen's shape (16:9, 16:10 on the Steam Deck, ultrawide; 4:3 on 4:3 screens).",
     {{"auto", "Match display"}, {"0", "4:3 (original)"}, {"16:9", "16:9"}, {"16:10", "16:10"}, {"21:9", "21:9"}}, "0"},  // 4:3 until HOTD3's widescreen hooks exist (hooks.cpp)
    {"cutscene_zoom", "HOTD3_CUTSCENE_ZOOM", "Display", "Cutscene border settings",
     "Only takes effect when playing in widescreen. "
     "On, with borders: the widened view with the arcade's black bars at the top and bottom. "
     "On, without borders: the same widened view with the bars taken away, so the picture behind them shows. "
     "Zoomed to fill (Experimental): the camera zooms in to fill the screen (and back out as the bars would "
     "slide away when play resumes); character profiles go to the screen's corners. This feature is unlikely "
     "to be improved on in later builds.",
     {{"0", "On, with borders"}, {"2", "On, without borders"}, {"1", "Zoomed to fill (Experimental)"}}, "0"},
    {"subtitles", "HOTD3_SUBTITLES", "Display", "Subtitles",
     "The subtitles under the cutscenes' dialogue. Off hides the lines and the dark box behind them.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"cutscene_prompts", "HOTD3_CUTSCENE_PROMPTS", "Display", "Cutscene prompts",
     "The blinking prompts over the cutscenes: the start button's skip prompt at the top, HOLD YOUR FIRE!, and "
     "PRESS START BUTTON, FREE PLAY and the INSERT COIN(S) prompts at the bottom. Off hides them.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"fmv_zoom", "HOTD3_FMV_ZOOM", "Graphics", "Movies in widescreen",
     "How the game's movies (the intro and story scenes played as video) fill a widescreen display. Zoom "
     "fills the width and cuts off a little at the top and bottom.",
     {{"0", "4:3 with black sides"}, {"1", "Zoom to fill"}}, "1"},
    {"wide_hud", "HOTD3_WIDE_HUD", "Graphics", "HUD in widescreen",
     "Move the score, ammo and lives panels out to the screen edges in widescreen.",
     {{"1", "At the edges"}, {"0", "In the 4:3 area"}}, "1"},
    {"wide_aim", "HOTD3_WIDE_AIM", "Graphics", "Aim in widescreen",
     "Whole picture: aim and shoot anywhere, the widescreen side areas included. 4:3 area: only the "
     "middle part, as on the arcade (the sides just show more of the scene).",
     {{"1", "Whole picture"}, {"0", "4:3 area"}}, "1"},
    {"anisotropic", "HOTD3_ANISOTROPIC", "Graphics", "Anisotropic filtering",
     "Sharper textures on surfaces seen at an angle (floors, roads, walls).",
     {{"1", "Off"}, {"2", "2x"}, {"4", "4x"}, {"8", "8x"}, {"16", "16x"}}, "16"},
    {"smaa", "HOTD3_SMAA", "Graphics", "Anti-aliasing (SMAA)",
     "Smooths jagged edges of the finished picture. Higher presets find more edges and cost a "
     "little more GPU time.",
     {{"off", "Off"}, {"low", "Low"}, {"medium", "Medium"}, {"high", "High"}, {"ultra", "Ultra"}}, "off"},
    {"contrast", "HOTD3_CONTRAST", "Graphics", "Contrast Level",
     "Original: the picture as the game draws it. Adjusted: darker blacks and a steeper low end, closer to how "
     "the arcade's CRT screen showed it. Adjusted - Darker: the same, twice as strong. Adjusted - Darkest: as Darker, "
     "with a deeper black level, so dark areas look blacker. Applies to the whole screen, HUD included.",
     {{"0", "Original"}, {"1", "Adjusted"}, {"2", "Adjusted - Darker"}, {"3", "Adjusted - Darkest"}}, "0"},
    // (Issue #28: the game gives the zombies in its crowded scenes a round shadow on the ground, not their own shape's.)
    {"full_shadows", "HOTD3_FULL_SHADOWS", "Graphics", "Full zombie shadows",
     "Gives the zombies in crowded scenes the same full shadows they have elsewhere, not the simple round ones the "
     "arcade game uses there. Not how the original looks; a few zombie types only have round shadows.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    // Debug page (only with --debug-mode). Launcher-only values: main.cpp turns them into the run's own
    // environment, for that run only (the saved settings stay as they are).
    {"debug_ending", nullptr, "Debug", "Ending",
     "Which ending plays when the final chapter is cleared (or with Chapter: Ending only). Ending 3 is the one with "
     "Lisa's car.",
     {{"2", "Ending 1 (Normal)"}, {"3", "Ending 2 (Bad)"}, {"4", "Ending 3 (Zombie)"}, {"5", "Ending 4 (Thornheart)"}}, "2"},
    {"debug_stage_return", nullptr, "Debug", "When the chapter ends",
     "Back to launcher: the run ends at the chapter's results. Keep playing: the game carries on (on to the "
     "ending after the final chapter) until you quit.",
     {{"on", "Back to launcher"}, {"off", "Keep playing"}}, "off"},
    {"debug_ai_both", "HOTD3_DEBUG_AI_BOTH", "Debug", "AI plays both sides",
     "On: the AI plays as Player 1 and Player 2. The game starts by itself (free play, on a copy of your saves, so "
     "nothing is kept), the AI continues when it runs out of lives, and once the game is over the run goes back to "
     "the launcher after the rankings, as a netplay game does. Not in netplay.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_ai_level", nullptr, "Debug", "AI level",
     "Auto: the AI Partner's level follows the chapter, one up for a boss and two up while it must make a rescue. "
     "Level 1-5: that level for the whole run, bosses and rescues included.",
     {{"auto", "Auto"}, {"1", "Level 1"}, {"2", "Level 2"}, {"3", "Level 3"}, {"4", "Level 4"}, {"5", "Level 5"}}, "auto"},
    {"debug_ai_crosshair", nullptr, "Debug", "AI crosshair",
     "On: a crosshair where the AI Partner aims. Off: the AI's side has no crosshair.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_native", nullptr, "Debug", "Use Native Graphics",
     "On: this run shows the game as the arcade did: 640x480, 4:3, no widescreen HUD, aim or cutscene changes, no "
     "anti-aliasing, no anisotropic filtering, no added crosshair, original contrast. Your saved graphics settings "
     "are not changed. Useful to tell a problem of the recompilation's enhancements from one of the game itself.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_fps", nullptr, "Debug", "FPS overlay",
     "Frames per second and frame time in the top left corner of the game window.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    // (Harry: "a button that toggles the game between holding 1 frame and playing the game fps normally, with another
    // button to advance the game by one frame".)
    {"debug_frame_step", nullptr, "Debug", "Frame step keys",
     "On: F3 holds the game on its current frame (and lets it play on again), and while it's held F4 moves it on by "
     "one frame. For looking at problems that only last a frame or two.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_gun_readout", nullptr, "Debug", "Gun position readout",
     "Each gun's position (window and game screen), trigger, reload and start state, in the top left corner.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_outputs", nullptr, "Debug", "Outputs readout",
     "The recoil / lamp outputs sent to MAMEHooker, QMamehook and the like, live in the top left corner: each one's "
     "value, a * for half a second when it changes, and how many times recoil and damage have fired.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_ai", nullptr, "Debug", "AI readout",
     "The AI Partner's state, live in the top left corner: each AI side's level (and when a boss puts it up one), "
     "what it is doing, the kind of thing it aims at, its aim and target point, the enemies it sees, its shells and "
     "its shots a second over the last 2 seconds.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_model_trace", nullptr, "Debug", "Lift/model trace",
     "Writes which models the game's objects ask for into hotd3.log (for the final chapter's missing lift).",
     {{"st5", "Final chapter models"}, {"all", "Every model"}, {"0", "Off"}}, "st5"},
    {"debug_net_lag", nullptr, "Debug", "Simulated netplay lag",
     "Holds every netplay packet this PC receives for this long, as a far-away connection would. Both PCs should "
     "use the same value.",
     {{"0", "None"}, {"50", "50 ms"}, {"100", "100 ms"}, {"150", "150 ms (about UK to Australia)"}, {"200", "200 ms"}, {"400", "400 ms"}}, "0"},
    {"shader_cache", "HOTD3_SHADER_CACHE", "Graphics", "Shader cache",
     "On: shaders the game has used are kept on disk (about 50 MB in work/shadercache) and built at "
     "startup, so play is smooth. Off: nothing is kept; every shader is built the first time it is "
     "needed, which WILL CAUSE STUTTERING whenever a new effect or scene appears, every run. Off also "
     "asks Mesa and NVIDIA drivers not to keep their own cache (the AMD Windows driver can't be told; "
     "its cache can be limited or cleared in AMD Software).",
     {{"1", "On"}, {"0", "Off (stutters)"}}, "1"},
    // Shaders are always precompiled at startup (every one the game used before) and new ones
    // built in the background, for smooth play from the start. (HOTD3_SHADER_PRECOMPILE=0 and
    // HOTD3_ASYNC_SHADERS=0 turn those off for testing.)
    {"fullscreen", "HOTD3_FULLSCREEN", "Display", "Display mode",
     "Fullscreen or in a window. F11 or Alt+Enter switches while playing.", {{"1", "Fullscreen"}, {"0", "Windowed"}}, "1"},
    // (Harry, issue #19: "Fullscreen (Desktop) and Fullscreen (Exclusive)". Desktop: a borderless window the size
    // of the screen, shown by the desktop; on AMD the driver may not turn it into exclusive on its own. Exclusive:
    // the screen to the game alone.)
    {"fullscreen_mode", "HOTD3_FULLSCREEN_MODE", "Display", "Fullscreen type",
     "Desktop: a borderless window that fills the screen; Alt+Tab is instant and the desktop stays reachable if "
     "the game stops (recommended). Exclusive: the game takes the screen for itself (Windows only). It can "
     "lower input delay on some PCs, but motion looked less smooth on others. If the picture stutters, flickers "
     "or goes black on Exclusive, go back to Desktop.",
     {{"desktop", "Fullscreen (Desktop)"}, {"exclusive", "Fullscreen (Exclusive)"}}, "desktop"},
    {"pixel_shift", "HOTD3_PIXEL_SHIFT", "Display", "Picture shift",
     "The arcade game places its picture a few pixels off centre, differently from one play to the next (it looks "
     "like burn-in protection for the cabinet's monitor), which leaves a thin black bar at one edge. Off: the "
     "picture is kept centred. On: as the arcade does it.",
     {{"0", "Off"}, {"1", "On"}}, "0"},
    {"window_size", "HOTD3_WINDOW_SIZE", "Display", "Window size (windowed)",
     "Size of the game window when not fullscreen (it can also be resized by dragging). A size larger "
     "than the screen is scaled down to fit it.",
     {{"640x480", "640x480"}, {"960x720", "960x720"}, {"1280x960", "1280x960"}, {"1280x720", "1280x720"},
      {"1600x900", "1600x900"}, {"1920x1080", "1920x1080"}, {"2560x1440", "2560x1440"}, {"3840x2160", "3840x2160"}},
     "640x480"},
    {"vsync", "HOTD3_VSYNC", "Display", "Vertical sync",
     "Wait for the display refresh (no tearing). Leave on unless you know you need it off.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"vrr_double", "HOTD3_VRR_DOUBLE", "Display", "G-Sync / FreeSync stutter fix",
     "Try this if the game stutters on a 120 Hz or faster G-Sync / FreeSync display. It sends each of the game's 60 "
     "pictures a second to the screen twice, so the display holds a steady 120 Hz instead of switching between 60 "
     "and 120 Hz by itself (FPS counters then read 120; the game still runs at 60).",
     {{"1", "On"}, {"0", "Off"}}, "0"},
    {"crosshair", "HOTD3_CROSSHAIR", "Display", "Crosshair",
     "A crosshair at each player's aim point, shown while that player can shoot.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    {"crosshair_style", "HOTD3_CROSSHAIR_STYLE", "Display", "Crosshair look",
     "Gun marks: the game's own (as in its Test Menu and the home versions), read from your game files. "
     "A custom image below replaces them.",
     {{"gunmark", "Gun marks"}}, "gunmark"},  // (one choice: not shown; the plain cross was removed -- HOTD3_CROSSHAIR_STYLE=simple for testing)
    {"gunmark_style", "HOTD3_GUNMARK_STYLE", "Display", "Gun mark",
     "Which of the game's four gun marks to use (the Test Menu's GUN MARK choices). Each has its own reload "
     "mark with an X. A custom crosshair image below replaces it.",
     {{"a", "Wheel"}, {"b", "Star"}, {"c", "Ring (default)"}, {"d", "Brackets"}}, "c"},
    {"crosshair_reload", "HOTD3_CROSSHAIR_RELOAD", "Display", "Reload mark",
     "With the game's gun marks: while you reload, the mark shows an X in place of the centre dot "
     "(the game's own reload mark, as in the home versions), until you can shoot again.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    {"crosshair_glow", "HOTD3_CROSSHAIR_GLOW", "Display", "Glowing crosshair",
     "The crosshair pulses brighter and back, as in the PlayStation 3 version.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"show_gun", "HOTD3_SHOW_GUN", "Display", "Show the gun",
     "Keeps your shotgun on screen during play, following your aim, as the home versions do when you play with "
     "a gamepad. Off: as in the arcade, it only comes up while you reload.",
     {{"0", "Off"}, {"1", "On"}}, "0"},
    {"crosshair_menus", "HOTD3_CROSSHAIR_MENUS", "Display", "Crosshair on menu screens",
     "Also show it on the route and floor choices and the name entry, where you shoot to choose. "
     "In play it shows while your shotgun shells are on screen.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    {"crosshair_mount", "HOTD3_CROSSHAIR_MOUNT", "Display", "Crosshair mounting",
     "Mouse Position: the crosshair follows your mouse or gun as you move it (more smooth, less accurate). "
     "In-Game Aim: during play it sits where the game itself aims, after the gun adjustment, which is where "
     "your shots land; it moves with the game's 60 frames a second (more accurate, less smooth).",
     {{"mouse", "Mouse Position"}, {"game", "In-Game Aim"}}, "mouse"},
    {"crosshair_size", "HOTD3_CROSSHAIR_SIZE", "Display", "Crosshair size",
     "Relative to the window's height (the screen's when fullscreen); 100% is 5% of it across.",
     {{"0.5", "50%"}, {"0.75", "75%"}, {"1", "100%"}, {"1.25", "125%"}, {"1.5", "150%"}, {"2", "200%"}, {"2.5", "250%"},
      {"3", "300%"}}, "1"},
    // Custom crosshair images (file paths; empty: the built-in crosshair). Edited by their own launcher rows.
    {"crosshair_image_p1", "HOTD3_CROSSHAIR_IMAGE_P1", "Display", "", "", {}, ""},
    {"crosshair_image_p2", "HOTD3_CROSSHAIR_IMAGE_P2", "Display", "", "", {}, ""},
    // Custom music (Audio page, launcher.cpp custom_music_box): a file per track of BGM.AFS; empty: the game's own.
    {"music_01", "HOTD3_MUSIC_01", "Audio", "", "", {}, ""},
    {"music_02", "HOTD3_MUSIC_02", "Audio", "", "", {}, ""},
    {"music_03", "HOTD3_MUSIC_03", "Audio", "", "", {}, ""},
    {"music_04", "HOTD3_MUSIC_04", "Audio", "", "", {}, ""},
    {"music_05", "HOTD3_MUSIC_05", "Audio", "", "", {}, ""},
    {"music_06", "HOTD3_MUSIC_06", "Audio", "", "", {}, ""},
    {"music_07", "HOTD3_MUSIC_07", "Audio", "", "", {}, ""},
    {"music_08", "HOTD3_MUSIC_08", "Audio", "", "", {}, ""},
    {"music_09", "HOTD3_MUSIC_09", "Audio", "", "", {}, ""},
    {"music_10", "HOTD3_MUSIC_10", "Audio", "", "", {}, ""},
    {"music_11", "HOTD3_MUSIC_11", "Audio", "", "", {}, ""},
    {"music_12", "HOTD3_MUSIC_12", "Audio", "", "", {}, ""},
    {"music_13", "HOTD3_MUSIC_13", "Audio", "", "", {}, ""},
    {"music_14", "HOTD3_MUSIC_14", "Audio", "", "", {}, ""},
    {"music_15", "HOTD3_MUSIC_15", "Audio", "", "", {}, ""},
    {"music_16", "HOTD3_MUSIC_16", "Audio", "", "", {}, ""},
    {"music_17", "HOTD3_MUSIC_17", "Audio", "", "", {}, ""},
    {"music_18", "HOTD3_MUSIC_18", "Audio", "", "", {}, ""},
    {"music_19", "HOTD3_MUSIC_19", "Audio", "", "", {}, ""},
    {"music_20", "HOTD3_MUSIC_20", "Audio", "", "", {}, ""},
    {"show_cursor", "HOTD3_SHOW_CURSOR", "Display", "Mouse cursor",
     "Show the system mouse pointer over the game while playing, whether the crosshair is on or off.",
     {{"off", "Hidden"}, {"on", "Shown"}}, "off"},
    {"test_menu_cursor", "HOTD3_TEST_MENU_CURSOR", "Display", "Mouse cursor in the Test Menu",
     "Show the system mouse pointer in the game's Test Menu (TEST key), to see where you point while setting up "
     "the guns. Always shown while \"Mouse cursor\" above is on.",
     {{"off", "Hidden"}, {"on", "Shown"}}, "on"},
    {"sinden_border", "HOTD3_SINDEN_BORDER", "Display", "Sinden lightgun border",
     "A white border at the screen's edges for Sinden lightguns (their camera finds the screen by it), "
     "as thick as this share of the screen height: thicker tracks more reliably, thinner hides less "
     "of the picture. Play fullscreen and aim with the system mouse.",
     {{"0", "Off"}, {"1", "1%"}, {"1.5", "1.5%"}, {"2", "2%"}, {"3", "3%"}, {"4", "4%"}, {"5", "5%"}, {"7", "7%"}},
     "0"},
    {"hide_board_id", "HOTD3_HIDE_BOARD_ID", "Display", "Board ID text",
     "The \"MAIN BD ID / MEDIA BD ID\" lines the arcade board prints under the SEGA and WOW logos at start-up "
     "and in the attract loop.",
     {{"off", "Shown (as the arcade)"}, {"on", "Hidden"}}, "off"},
    // (Text fields under "Board ID text" in the launcher while it's shown; empty: the board's own line.)
    {"board_id_line1", "HOTD3_BOARD_ID_LINE1", "Display", "", "", {}, ""},
    {"board_id_line2", "HOTD3_BOARD_ID_LINE2", "Display", "", "", {}, ""},
    {"recomp_credits", "HOTD3_RECOMP_CREDITS", "Display", "Recompilation credits",
     "The recompilation team's names after the copyright line at the end of the staff roll, in the credits' own "
     "lettering (made from your game files).\nWe won't judge you for turning this off...",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"audio", "HOTD3_AUDIO", "Audio", "Sound", "", {{"1", "On"}, {"0", "Off"}}, "1"},
    {"volume", "HOTD3_VOLUME", "Audio", "Master volume", "Loudness of everything: music and sound together.",
     {{"1", "100%"}, {"0.9", "90%"}, {"0.8", "80%"}, {"0.7", "70%"}, {"0.6", "60%"}, {"0.5", "50%"},
      {"0.4", "40%"}, {"0.3", "30%"}, {"0.2", "20%"}, {"0.1", "10%"}, {"0", "0% (muted)"}},
     "1"},
    {"music_volume", "HOTD3_MUSIC_VOLUME", "Audio", "Music volume", "Loudness of the music tracks (under the master volume).",
     {{"1", "100%"}, {"0.9", "90%"}, {"0.8", "80%"}, {"0.7", "70%"}, {"0.6", "60%"}, {"0.5", "50%"},
      {"0.4", "40%"}, {"0.3", "30%"}, {"0.2", "20%"}, {"0.1", "10%"}, {"0", "0% (muted)"}},
     "1"},
    {"sfx_volume", "HOTD3_SFX_VOLUME", "Audio", "Sound volume",
     "Loudness of everything that isn't music: guns, voices, enemies and effects (under the master volume).",
     {{"1", "100%"}, {"0.9", "90%"}, {"0.8", "80%"}, {"0.7", "70%"}, {"0.6", "60%"}, {"0.5", "50%"},
      {"0.4", "40%"}, {"0.3", "30%"}, {"0.2", "20%"}, {"0.1", "10%"}, {"0", "0% (muted)"}},
     "1"},
    // (Harry's choices; in Audio since Harry's "and move it into the Audio settings menu?".)
    // (Named for both pads -- Harry: "rename the DualSense speaker setting", "since it works on DualShock 4 too".)
    {"ds_speaker", nullptr, "Audio", "Controller speaker",
     "Your own gun sounds, hits, bonus item pickups and menu sounds (choices, coins, start) also come out of the "
     "speaker in your DualSense or DualShock 4. Your character's lines do too, unless you pick without voice dialogue. "
     "The controller has to be plugged in with a USB cable: over Bluetooth it stays silent.",
     {{"on", "On"}, {"nodialogue", "On, without voice dialogue"}, {"voiceonly", "On, only voice dialogue"}, {"nogun", "On, no gun sounds"}, {"items", "On, only bonus items"}, {"gun", "On, only gun sounds"}, {"menu", "On, only menu sounds"}, {"off", "Off"}}, "on"},
    // (The DualSense speaker's own level, apart from the main sound -- Harry: "a Controller speaker volume option in
    // the Audio settings and in the in-game pause settings menu".)
    {"ds_speaker_volume", nullptr, "Audio", "Controller speaker volume",
     "Loudness of the sounds from your controller's speaker (Audio > Controller speaker).",
     {{"1", "100%"}, {"0.9", "90%"}, {"0.8", "80%"}, {"0.7", "70%"}, {"0.6", "60%"}, {"0.5", "50%"},
      {"0.4", "40%"}, {"0.3", "30%"}, {"0.2", "20%"}, {"0.1", "10%"}, {"0", "0% (muted)"}},
     "1"},
    {"sfx_3d_level", "HOTD3_3D_GAIN", "Audio", "Positioned sounds",
     "Level of the sounds the game places around you (bosses, the chapter title cards, enemies) against "
     "the music, guns and voices. Balanced matches them to the gunshots.",
     {{"0.18", "Quieter"}, {"0.25", "Balanced"}, {"0.4", "Louder"}, {"0.586", "As in v3"}, {"1", "Original (very loud)"}}, "0.586"},
    {"custom_music", "HOTD3_CUSTOM_MUSIC", "Audio", "Custom music",
     "On: the tracks you have replaced below play your files. Off: the game's own music plays; your choices "
     "below are kept for when you turn it back on.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"check_updates", "HOTD3_CHECK_UPDATES", "Updates", "Check for updates",
     "When the program starts, look on GitHub for a newer version. If there is one, its changes are shown "
     "and you choose whether to update (only the program is replaced: the installed game, settings and "
     "saves stay as they are).",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"game_mode", "HOTD3_GAME_MODE", "Game", "Game mode",
     "Arcade is the original game. Time Attack is the home versions' mode, found unused in the arcade game's own "
     "files: a clock replaces the lives. It runs down as you play, each hit takes time off, and the game ends "
     "when it reaches zero. In netplay the host picks the mode in the lobby.",
     {{"arcade", "Arcade"}, {"time_attack", "Time Attack"}, {"hotd2_elevator", "HOTD2 Elevator"}}, "arcade"},
    {"pause_key_action", "HOTD3_PAUSE_KEY_ACTION", "Game", "Pause key (Esc)",
     "What the pause key does during play: open the pause menu, or quit the game straight away.",
     {{"pause", "Open the pause menu"}, {"quit", "Quit the game"}}, "pause"},
    {"region", "HOTD3_REGION", "Game", "Region",
     "The cabinet's region, as the Chihiro's system menu sets it. \"From your system\" picks it from your "
     "computer's region: USA for the USA and Canada, Japan for Japan, Export anywhere else. \"From the board "
     "dump\" keeps the base board EEPROM's setting. Japan shows the Japan-only warning at start-up.",
     {{"system", "From your system"}, {"auto", "From the board dump"}, {"japan", "Japan"}, {"usa", "USA"}, {"export", "Export"}}, "system"},
    {"language", "HOTD3_LANGUAGE", "Game", "Game language",
     "The game's language (the test menu's GAME ASSIGNMENTS > LANGUAGE), for the Export region. Japan always "
     "plays in Japanese and the USA in English. \"From the Test Menu\" keeps what was last set there. \"From your "
     "system\" uses your computer's language if the game has it, and English otherwise.",
     {{"auto", "From the Test Menu"}, {"system", "From your system"}, {"english", "English"}, {"german", "Deutsch"}, {"french", "Fran\u00e7ais"},
      {"spanish", "Espa\u00f1ol"}, {"italian", "Italiano"}}, "auto"},
    // The test menu's GAME ASSIGNMENTS (io/baseboard.cpp: apply_own_game_assignments). Single player only: netplay
    // uses the host's lobby ones.
    {"ga_difficulty", "HOTD3_GA_DIFFICULTY", "Game", "Game difficulty",
     "How hard the game is (the test menu's GAME ASSIGNMENTS > GAME DIFFICULTY). \"From the Test Menu\" keeps "
     "what was last set there. In netplay the host's lobby settings are used instead.",
     {{"auto", "From the Test Menu"}, {"0", "Very easy"}, {"1", "Medium easy"}, {"2", "Normal"}, {"3", "Medium hard"}, {"4", "Very hard"}}, "auto"},
    {"ga_initial_life", "HOTD3_GA_INITIAL_LIFE", "Game", "Initial life",
     "The lives each player starts with (GAME ASSIGNMENTS > INITIAL LIFE). \"From the Test Menu\" keeps what was "
     "last set there.",
     {{"auto", "From the Test Menu"}, {"1", "1"}, {"2", "2"}, {"3", "3"}, {"4", "4"}, {"5", "5"}, {"6", "6"}, {"7", "7"}, {"8", "8"}, {"9", "9"}}, "auto"},
    {"ga_max_life", "HOTD3_GA_MAX_LIFE", "Game", "Max life",
     "The most lives a player can hold (GAME ASSIGNMENTS > MAX LIFE). Never less than the initial life. \"From the "
     "Test Menu\" keeps what was last set there.",
     {{"auto", "From the Test Menu"}, {"1", "1"}, {"2", "2"}, {"3", "3"}, {"4", "4"}, {"5", "5"}, {"6", "6"}, {"7", "7"}, {"8", "8"}, {"9", "9"}}, "auto"},
    {"ga_blood", "HOTD3_GA_BLOOD", "Game", "Blood color",
     "The colour of the blood (GAME ASSIGNMENTS > BLOOD COLOR). \"From the Test Menu\" keeps what was last set there.",
     {{"auto", "From the Test Menu"}, {"0", "Red"}, {"1", "Green"}}, "auto"},
    {"ga_violence", "HOTD3_GA_VIOLENCE", "Game", "Violence",
     "How much gore is shown (GAME ASSIGNMENTS > VIOLENCE). \"From the Test Menu\" keeps what was last set there.",
     {{"auto", "From the Test Menu"}, {"0", "Gratuitous"}, {"1", "Medium"}, {"2", "Mild"}}, "auto"},
    {"ga_advertise", "HOTD3_GA_ADVERTISE", "Game", "Advertise sound",
     "Sound during the attract mode, while nobody is playing (GAME ASSIGNMENTS > ADVERTISE SOUND). \"From the "
     "Test Menu\" keeps what was last set there.",
     {{"auto", "From the Test Menu"}, {"1", "On"}, {"0", "Off"}}, "auto"},
    {"japan_warning", "HOTD3_JAPAN_WARNING", "Game", "Japan warning screen",
     "The Japan region's copyright warning at start-up (\"THIS GAME IS TO BE USED ONLY IN JAPAN\", for 10 "
     "seconds). Skip goes straight on to the SEGA logo. Always skipped in netplay.",
     {{"1", "Show"}, {"0", "Skip"}}, "1"},
    {"rating_screen", "HOTD3_RATING_SCREEN", "Game", "USA age rating screen",
     "The USA region's AAMA/AMOA parental advisory screen at start-up (about 5 seconds). Skip goes straight on to "
     "the SEGA logo. Always skipped in netplay.",
     {{"1", "Show"}, {"0", "Skip"}}, "1"},
    {"uncensored", "HOTD3_UNCENSORED", "Game", "Uncensored dialogue",
     "Restores the cutscene lines the arcade version toned down, as in the home versions. For example, Lisa's "
     "line about her car. Made from your own game files.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    // (Harry's: a set number of credits each time the game starts, 1 coin to 1 credit, the coin buttons off, and the
    // credits the save had before put back when the game closes -- baseboard.cpp.)
    {"set_credits", "HOTD3_SET_CREDITS", "Coin settings", "Set credits",
     "Starts the game with this many credits, every time. You cannot add anymore credits with this setting. A player "
     "with no lives or credits left gets GAME OVER at once, and the game ends when both players are out. The game "
     "closes after its ranking screen. The credits your "
     "save had before are kept: they are back when this is Off.",
     {{"off", "Off"}, {"1", "1 credit"}, {"2", "2 credits"}, {"3", "3 credits"}, {"4", "4 credits"}, {"5", "5 credits"},
      {"6", "6 credits"}, {"7", "7 credits"}, {"8", "8 credits"}, {"9", "9 credits"}}, "off"},
    {"free_play", "HOTD3_FREE_PLAY", "Coin settings", "Free play",
     "Start and continue without inserting coins (the Chihiro's coin/credit setting). \"From the board "
     "dump\" keeps what the base board EEPROM says.",
     {{"auto", "From the board dump"}, {"on", "On"}, {"off", "Off"}}, "on"},
    {"coin_chute", "HOTD3_COIN_CHUTE", "Coin settings", "Coin chute type",
     "Common: both players share the same credits. Individual: each player has their own credits.",
     {{"auto", "From the board dump"}, {"common", "Common"}, {"individual", "Individual"}}, "common"},
    // (Shown only with Set credits on and individual chutes.) io/baseboard.cpp write_credits.
    {"credit_sharing", "HOTD3_CREDIT_SHARING", "Coin settings", "Credit sharing",
     "With individual coin chutes, Set credits are shared out between the players (odd numbers round down, at "
     "least 1 each). Off: each player gets the full amount.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    // (Shown only with Free play off.) The game's own table of coin/credit settings 1-9.
    {"coin_rate", "HOTD3_COIN_RATE", "Coin settings", "Coin to credit rate",
     "How many coins buy how many credits (the Chihiro's COIN CHUTE COIN TO CREDIT RATE). With individual "
     "chutes it is the same for both chutes.",
     {{"1", "1 coin, 1 credit"}, {"2", "2 coins, 1 credit"}, {"3", "3 coins, 1 credit"}, {"4", "4 coins, 1 credit"},
      {"5", "5 coins, 1 credit"}, {"6", "1 coin, 2 credits"}, {"7", "1 coin, 3 credits"}, {"8", "1 coin, 4 credits"},
      {"9", "1 coin, 5 credits"}}, "1"},
    // (Both descriptions are shown whole under their rows, launcher.cpp -- Harry's wording.)
    {"ai_partner", "HOTD3_AI_PARTNER", "Cheats", "AI Partner",
     "Don't want to play solo, or don't have a friend to play with?\nYou can have an AI Partner that will help you "
     "throughout the game!\n\nYour partner will improve its skill throughout your playthrough.",
     {{"0", "Off"}, {"1", "On"}}, "0"},
    {"ai_dialogue", "HOTD3_AI_DIALOGUE", "Cheats", "AI dialogue",
     "Your partner can talk to you as you play through the game!\nEach character has their own entertaining and "
     "helpful dialogue depending on which player you are.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    {"cheat_fast_forward", "HOTD3_CHEAT_FAST_FORWARD", "Cheats", "Fast-forward",
     "While its key (Tab unless changed, next to this) is held, the game runs this many times as fast -- to "
     "get through a section quickly. Sound and music don't keep up while it's held.",
     {{"0", "Off"}, {"2", "2x"}, {"4", "4x"}, {"8", "8x"}}, "8"},
    {"cheat_show_score", "HOTD3_CHEAT_SHOW_SCORE", "Cheats", "Show score",
     "Always shows the score during play, as the attract-screen trigger code does.", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_offscreen_reload", "HOTD3_CHEAT_OFFSCREEN_RELOAD", "Cheats", "Off Screen Reload",
     "Aiming at the edge of the screen reloads the shotgun, as shooting off screen does in other gun games. "
     "The crosshair hides while you aim there.", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_slow_reload", "HOTD3_CHEAT_SLOW_RELOAD", "Cheats", "Slower reloading",
     "A reload takes about half as long again as the arcade's (0.55 seconds against 0.35), nearer the pace of "
     "the home versions. Does nothing with Instant Reload on.", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_ammo", "HOTD3_CHEAT_AMMO", "Cheats", "Infinite ammo",
     "The shotgun never runs out of shells (no reloading needed).", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_lives", "HOTD3_CHEAT_LIVES", "Cheats", "Infinite lives",
     "Getting hit doesn't cost a life.", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_turbo", "HOTD3_CHEAT_TURBO", "Cheats", "Rapid Fire",
     "Hold the trigger and the shotgun keeps firing, about 15 shots a second, until it is empty. With Infinite ammo "
     "it never stops.", {{"0", "Off"}, {"1", "On"}}, "0"},
    {"cheat_instant_reload", "HOTD3_CHEAT_INSTANT_RELOAD", "Cheats", "Instant Reload",
     "The shotgun is full again the moment you reload: no pump and no wait.", {{"0", "Off"}, {"1", "On"}}, "0"},
    // Stage Selection (moved here from the Debug page, Harry: for everyone). Its other choices -- the ending and
    // what happens when the chapter ends -- stay on the Debug page; without it they keep their values.
    {"debug_stage_select", nullptr, "Cheats", "Stage Selection",
     "On: PLAY starts the game straight at the chapter below, with free play and a common coin chute for this run "
     "only (your coin settings are not changed). The START buttons are pressed for you, and the game carries on "
     "into the next chapters after that one.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_stage", nullptr, "Cheats", "Chapter",
     "The chapter the game starts at. Chapters 1 to 4 each start on one fixed route (the route choice is skipped); "
     "Chapter 5 is the final chapter.",
     {{"0", "Prologue (Chapter 0)"}, {"1", "Chapter 1"}, {"2", "Chapter 2"}, {"3", "Chapter 3"}, {"4", "Chapter 4"},
      {"5", "Chapter 5 (final chapter)"}, {"6", "Ending only"}},
     "5"},
    {"debug_reversed", nullptr, "Cheats", "Reversed Stage",
     "Chapters 2 to 4 only. Plays the chapter's stage in reverse, as the game does depending on the route you "
     "took before it.",
     {{"off", "Off"}, {"on", "On"}}, "off"},
    {"debug_start_as", nullptr, "Cheats", "Start as",
     "Whose START button is pressed: Player 1, Player 2, or both.",
     {{"1", "P1"}, {"2", "P2"}, {"3", "P1 & P2"}}, "1"},
    // Controls (the launcher's Controls page; see io/input.h for the formats).
    {"input_api", nullptr, "Controls", "Controller API",
     "Windows: which system API reads controllers (Auto lets SDL choose per device). Linux always uses evdev.",
     {{"auto", "Auto"}, {"xinput", "XInput"}, {"dinput", "DirectInput"}, {"rawinput", "Raw Input"}}, "auto"},
    {"pad_sensitivity", nullptr, "Controls", "Gamepad aim speed",
     "How fast a gamepad stick moves the crosshair.",
     {{"0.5", "50%"}, {"0.75", "75%"}, {"1", "100%"}, {"1.25", "125%"}, {"1.5", "150%"}, {"2", "200%"}, {"3", "300%"}}, "1"},
    {"pad_gyro_x", nullptr, "Controls", "Motion sensitivity, left and right",
     "Aim with \"Gamepad (motion)\": how far the crosshair moves sideways as you turn the gamepad.",
     {{"0.25", "25%"}, {"0.5", "50%"}, {"0.75", "75%"}, {"1", "100%"}, {"1.25", "125%"}, {"1.5", "150%"}, {"2", "200%"}, {"3", "300%"}, {"4", "400%"}}, "1"},
    {"pad_gyro_y", nullptr, "Controls", "Motion sensitivity, up and down",
     "Aim with \"Gamepad (motion)\": how far the crosshair moves up and down as you tilt the gamepad.",
     {{"0.25", "25%"}, {"0.5", "50%"}, {"0.75", "75%"}, {"1", "100%"}, {"1.25", "125%"}, {"1.5", "150%"}, {"2", "200%"}, {"3", "300%"}, {"4", "400%"}}, "1"},
    {"pad_rumble", nullptr, "Controls", "Gamepad vibration",
     "A short click of vibration when your shotgun fires, and a heavy one when you take a hit.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    {"ds_triggers", nullptr, "Controls", "DualSense adaptive triggers",
     "The DualSense's triggers take the feel of what they're bound to: a gun trigger's break for Trigger (while "
     "your crosshair is up), a shotgun pump's resistance for Reload.",
     {{"on", "On"}, {"off", "Off"}}, "on"},
    {"outputs", "HOTD3_OUTPUTS", "Controls", "Recoil / lamp outputs",
     "Sends the game's outputs the way MAME does, for MAMEHooker, QMamehook and similar tools (gun "
     "recoil, rumble, lamps): P1/P2_CtmRecoil at each shot, _Ammo, _Clip, _Life, _Damaged when hit, "
     "_LmpStart, under the game name \"hotd3\". Windows: MAME's window messages; all systems: TCP "
     "port 8000, reachable from this PC only.",
     {{"1", "On"}, {"0", "Off"}}, "1"},
    // How long the recoil and damage outputs stay on (issue #18: solenoids want different pulses, rumble motors
    // longer ones). Counted in screen refreshes of the game (60 a second), so rounded to 1/60 s.
    {"outputs_recoil_ms", "HOTD3_OUTPUTS_RECOIL_MS", "Controls", "Recoil output length",
     "How long P1/P2_CtmRecoil stays on for each shot. Longer for rumble motors, shorter or longer to suit your "
     "solenoid. (Shots closer together than this still give one pulse each.)",
     {{"17", "17 ms"}, {"33", "33 ms"}, {"50", "50 ms (default)"}, {"67", "67 ms"}, {"83", "83 ms"}, {"100", "100 ms"},
      {"150", "150 ms"}, {"200", "200 ms"}},
     "50"},
    {"outputs_damage_ms", "HOTD3_OUTPUTS_DAMAGE_MS", "Controls", "Damage output length",
     "How long P1/P2_Damaged stays on when the player is hit.",
     {{"100", "100 ms"}, {"250", "250 ms (default)"}, {"500", "500 ms"}, {"750", "750 ms"}, {"1000", "1 s"},
      {"1500", "1.5 s"}, {"2000", "2 s"}},
     "250"},
    {"p1_aim", nullptr, "Controls", "", "", {}, "mouse"},
    {"p1_pad", nullptr, "Controls", "", "", {}, "1"},
    {"p1_trigger", nullptr, "Controls", "", "", {}, "mouse:left"},
    {"p1_reload", nullptr, "Controls", "", "", {}, "mouse:right"},
    {"p1_pedal", nullptr, "Controls", "", "", {}, "key:Space,pad:a"},
    {"p1_change", nullptr, "Controls", "", "", {}, "mouse:middle,key:E,pad:x"},
    {"p1_start", nullptr, "Controls", "", "", {}, "key:1"},
    {"p1_coin", nullptr, "Controls", "", "", {}, "key:5"},
    {"p1_recenter", nullptr, "Controls", "", "", {}, "pad:rightstick"},  // (Aim with "Gamepad (motion)": the crosshair back to the middle)
    {"p2_aim", nullptr, "Controls", "", "", {}, "pad_left"},  // (the left stick: Harry, "it should be left")
    {"p2_pad", nullptr, "Controls", "", "", {}, "2"},
    {"p2_trigger", nullptr, "Controls", "", "", {}, "pad:righttrigger,pad:rightshoulder"},
    {"p2_reload", nullptr, "Controls", "", "", {}, "pad:lefttrigger,pad:leftshoulder"},
    {"p2_pedal", nullptr, "Controls", "", "", {}, "pad:a"},
    {"p2_change", nullptr, "Controls", "", "", {}, "mouse:middle,pad:x"},
    {"p2_start", nullptr, "Controls", "", "", {}, "pad:start"},
    {"p2_coin", nullptr, "Controls", "", "", {}, "pad:back"},
    {"p2_recenter", nullptr, "Controls", "", "", {}, "pad:rightstick"},
    {"test", nullptr, "Controls", "", "", {}, "key:F2"},
    {"service", nullptr, "Controls", "", "", {}, "key:F1"},
    {"service2", nullptr, "Controls", "", "", {}, "key:F3"},  // player 2's SERVICE (individual coin chutes)
    {"pause", nullptr, "Controls", "", "", {}, "key:Escape,pad:guide"},
    {"fast_forward", nullptr, "Controls", "", "", {}, "key:Tab"},  // held: fast-forward (cheat_fast_forward)
    {"install_dir", nullptr, "Files", "", "", {}, ""},
    // (Set once Picture shift has been put back to Off for an update to v1.3.0: see load().)
    {"pixel_shift_v130", nullptr, "Files", "", "", {}, ""},
    {"calibration_prompted", nullptr, "Files", "", "", {}, "0"},
    {"gunmarks_tried", nullptr, "Files", "", "", {}, "0"},  // 1: the gun marks were taken (or tried) from the Test Menu  // 1: the first-run gun calibration question was asked  // game data folder (empty: per-user data folder)
    // Netplay page (kept from one time to the next; not written to the log).
    {"netplay_name", nullptr, "Netplay", "", "", {}, ""},
    {"netplay_address", nullptr, "Netplay", "", "", {}, ""},
    {"netplay_port", nullptr, "Netplay", "", "", {}, ""},
    {"netplay_game_assign", nullptr, "Netplay", "", "", {}, ""},  // the host's game assignments
    {"netplay_lobby", nullptr, "Netplay", "", "", {}, ""},        // the host's other lobby settings
    {"launcher_language", "HOTD3_LAUNCHER_LANGUAGE", "Launcher", "Menu language",
     "The language of this launcher and the pause menu. \"From your system\" uses your computer's language if it is "
     "one of these, and English otherwise. The game's own language is set on the Game page.",
     {{"system", "From your system"}, {"english", "English"}, {"german", "Deutsch"}, {"french", "Fran\u00e7ais"},
      {"spanish", "Espa\u00f1ol"}, {"italian", "Italiano"}, {"japanese", "\u65e5\u672c\u8a9e"}}, "system"},
    {"skip_launcher", nullptr, "Launcher", "Show this launcher",
     "When skipped, start with --launcher to see it again.", {{"0", "At every start"}, {"1", "Skip it"}}, "0"},
    {"launcher_fullscreen", nullptr, "Launcher", "Launcher window",
     "Show this launcher in a window or on the whole screen. F11 switches between them.", {{"0", "Window"}, {"1", "Fullscreen"}}, "0"},
    {"launcher_ui_scale", nullptr, "Launcher", "Fullscreen UI Scale",
     "How big the launcher's text and buttons are while it is fullscreen. On a small screen it stops at the biggest size that still fits.",
     {{"1", "100%"}, {"1.25", "125%"}, {"1.5", "150%"}, {"1.75", "175%"}, {"2", "200%"}}, "1"},
};

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
const Option* find(const char* key) {
    for (const auto& o : kOptions)
        if (!std::strcmp(o.key, key)) return &o;
    return nullptr;
}
}  // namespace

const std::vector<Option>& options() { return kOptions; }

// Positioned sounds: fixed at "As in v3" for now (Harry's choice), the other levels kept for later.
bool hidden(const Option& o) { return !std::strcmp(o.key, "sfx_3d_level"); }
bool shown(const Option& o) {
    if (hidden(o)) return false;
    // (Set credits: free play off and 1 coin to 1 credit, so those two rows go while it's on.)
    if (!std::strcmp(o.key, "free_play")) return get("set_credits") == "off";
    if (!std::strcmp(o.key, "credit_sharing")) return get("set_credits") != "off" && get("coin_chute") == "individual";
    if (!std::strcmp(o.key, "coin_rate")) return get("set_credits") == "off" && get("free_play") == "off";
    if (!std::strcmp(o.key, "ai_dialogue")) return get("ai_partner") != "0";  // (hidden with the AI Partner off)
    // (The controller speaker's volume: only with the DualSense speaker on -- Harry: "when enabled, show it".)
    if (!std::strcmp(o.key, "ds_speaker_volume")) return get("ds_speaker") != "off";
    // Game language: the Export region's only (Japan plays in Japanese, the USA in English) -- Harry.
    if (!std::strcmp(o.key, "language")) {
        std::string r = get("region");
        static const std::string sys = io::baseboard::system_region();  // (once: the launcher asks every frame)
        if (r == "system") r = sys;
        return r != "japan" && r != "usa";
    }
    // Blood colour: not in the Japan region, which only has green (Harry: "it can only be set to green when set
    // to Japan due to censorship").
    if (!std::strcmp(o.key, "ga_blood")) {
        std::string r = get("region");
        static const std::string sys = io::baseboard::system_region();
        if (r == "system") r = sys;
        return r != "japan";
    }
    // The Japan warning: only shown in the Japan region (or a board dump's, which may be Japan's).
    if (!std::strcmp(o.key, "rating_screen")) {
        const std::string r = get("region");
        static const std::string sys = io::baseboard::system_region();
        return r == "usa" || r == "auto" || (r == "system" && sys == "usa");
    }
    if (!std::strcmp(o.key, "japan_warning")) {
        const std::string r = get("region");
        static const std::string sys = io::baseboard::system_region();
        return r == "japan" || r == "auto" || (r == "system" && sys == "japan");
    }
    if (!std::strcmp(o.key, "debug_stage") || !std::strcmp(o.key, "debug_start_as")) return get("debug_stage_select") == "on";  // (Cheats page)
    if (!std::strcmp(o.key, "debug_reversed")) {
        const std::string st = get("debug_stage");
        return get("debug_stage_select") == "on" && (st == "2" || st == "3" || st == "4");
    }
    if (!std::strcmp(o.section, "Debug")) {
        if (!game::debug_mode()) return false;
        if (!std::strcmp(o.key, "debug_ending") || !std::strcmp(o.key, "debug_stage_return"))
            return get("debug_stage_select") == "on";
    }
    return true;
}

// Where everything lives: the data folder is wherever settings.ini is. The default is the per-user
// data folder. A folder of the player's own ("Install to") holds everything instead -- the game
// files (work/), settings.ini and hotd3.log -- so it is portable. At startup it is found:
//   1. beside the program (installed into the program's own folder: the folder can be moved as is);
//   2. through location.txt in the per-user folder (one line, the folder's path), for a folder
//      anywhere else -- the only thing left in the per-user folder then;
//   3. otherwise the per-user folder.
namespace {
namespace fs = std::filesystem;
std::string g_file;  // the settings file in use (set by load())
fs::path pointer_file() { return platform::user_data_dir() / "location.txt"; }
fs::path default_file() { return platform::user_data_dir() / "settings.ini"; }
bool same_dir(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return fs::equivalent(a, b, ec) && !ec;
}
std::string locate() {
    std::error_code ec;
    // (Under RecompLauncher everything is in the folder it gives, whatever is beside the program or was chosen before.)
    if (!platform::launcher_data_dir().empty()) return default_file().string();
    const fs::path beside = platform::program_dir() / "settings.ini";
    if (fs::exists(beside, ec)) return beside.string();
    if (std::ifstream pf{pointer_file()}) {
        std::string dir;
        std::getline(pf, dir);
        dir = trim(dir);
        if (!dir.empty() && fs::exists(fs::path(dir) / "settings.ini", ec)) return (fs::path(dir) / "settings.ini").string();
    }
    return default_file().string();
}
}  // namespace

std::string file_path() {
    if (g_file.empty()) g_file = locate();
    return g_file;
}

void load() {
    for (const auto& o : kOptions) g_values[o.key] = o.def;
    g_file = locate();
    std::ifstream f(g_file);
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == '[') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
        const Option* o = find(k.c_str());
        if (!o) continue;
        if (hidden(*o)) continue;  // (a hidden choice stays at its default: an older visible value is not kept)
        if (o->choices.empty()) g_values[k] = v;  // free-form (control bindings)
        for (const auto& c : o->choices)  // only values the option offers
            if (v == c.value) g_values[k] = v;
    }
    f.close();
    // Updating to v1.3.0: Picture shift starts Off for everyone, whatever a test build left it at (Harry: "make it
    // so that anyone who updates to version v1.3.0 has theirs set to Off"). Once only: it can be turned on after.
    if (g_values["pixel_shift_v130"] != "1") g_values["pixel_shift"] = "0", g_values["pixel_shift_v130"] = "1";
    if (!same_dir(fs::path(g_file).parent_path(), platform::user_data_dir())) {
        // A folder of the player's own: it is where settings.ini is (also after the folder was moved).
        g_values["install_dir"] = fs::path(g_file).parent_path().string();
    } else if (!g_values["install_dir"].empty() && platform::launcher_data_dir().empty()) {
        // Settings from before (v0.1.6 and older) with an install folder chosen: everything moves there.
        relocate(g_values["install_dir"]);
    }
}

void tidy_default_folder() {
    std::error_code ec;
    fs::remove(platform::user_data_dir(), ec);  // (only if empty)
    fs::remove(platform::user_data_dir().parent_path(), ec);
}

bool relocate(const std::string& dir_in) {
    std::error_code ec;
    if (!platform::launcher_data_dir().empty()) return false;  // (RecompLauncher keeps the game's files in its own folder)
    const std::string old_file = file_path();
    const std::string old_dir_setting = g_values["install_dir"];
    fs::path dir = dir_in.empty() ? platform::user_data_dir() : fs::absolute(fs::path(dir_in), ec);
    const bool custom = !dir_in.empty() && !same_dir(dir, platform::user_data_dir());
    fs::create_directories(dir, ec);
    g_file = (dir / "settings.ini").string();
    g_values["install_dir"] = custom ? dir.string() : "";
    if (!save()) {  // (a folder that can't be written: stay where we were)
        g_file = old_file;
        g_values["install_dir"] = old_dir_setting;
        return false;
    }
    // The pointer in the per-user folder: only for a folder of the player's own that isn't the
    // program's folder (that one is found by itself).
    if (custom && !same_dir(dir, platform::program_dir())) {
        fs::create_directories(platform::user_data_dir(), ec);
        std::ofstream(pointer_file()) << dir.string() << "\n";
    } else {
        fs::remove(pointer_file(), ec);
    }
    if (old_file != g_file) fs::remove(old_file, ec);  // the old settings file (game files stay where they are)
    return true;
}

bool save() {
    const std::string p = file_path();
    std::ofstream f(p);
    if (!f) return false;
    f << "# The House of the Dead III (recomp) settings - edited by the launcher\n";
    for (const auto& o : kOptions) f << o.key << " = " << g_values[o.key] << "\n";
    return bool(f);
}

std::string get(const char* key) {
    const Option* o = find(key);
    if (o && o->env && overridden(key)) return std::getenv(o->env);
    auto it = g_values.find(key);
    return it != g_values.end() ? it->second : (o ? o->def : "");
}

void set(const char* key, const std::string& value) { g_values[key] = value; }

// Options the environment set before apply() exported the rest (apply's own exports aren't "set by the
// environment": the pause menu greyed every option out after it).
std::set<std::string> g_external;
bool g_applied = false;

bool overridden(const char* key) {
    const Option* o = find(key);
    if (!o || !o->env) return false;
    const char* v = std::getenv(o->env);
    return g_applied ? g_external.count(key) != 0 : v && *v;  // (empty: as good as unset)
}

// HOTD3_SETTINGS_ENV: the variables this program set from the settings, passed on when the game restarts itself
// (a reboot from the Test Menu, say). Without it the restarted game took them all for the player's own, so
// "Exit to launcher" showed every setting greyed out as set by the environment (Harry).
void apply() {
    if (!g_applied) {
        std::set<std::string> ours;
        if (const char* l = std::getenv("HOTD3_SETTINGS_ENV")) {
            std::string all = l, cur;
            for (char ch : all + ",") {
                if (ch == ',') { if (!cur.empty()) ours.insert(cur); cur.clear(); }
                else cur += ch;
            }
        }
        for (const auto& o : kOptions)
            if (const char* v = o.env ? std::getenv(o.env) : nullptr; v && *v && !ours.count(o.env)) g_external.insert(o.key);
    }
    g_applied = true;
    std::string ours;
    for (const auto& o : kOptions)
        if (o.env && !overridden(o.key)) {
            platform::set_env(o.env, get(o.key).c_str());
            if (!ours.empty()) ours += ',';
            ours += o.env;
        }
    platform::set_env("HOTD3_SETTINGS_ENV", ours.c_str());
    // Shader cache off: ask the drivers not to keep one either (read when the GPU device is
    // created). Values the user set themselves are left alone.
    if (const char* sc = std::getenv("HOTD3_SHADER_CACHE"); sc && !std::strcmp(sc, "0"))
    {
        static const char* const kDriver[][2] = {{"MESA_SHADER_CACHE_DISABLE", "true"}, {"__GL_SHADER_DISK_CACHE", "0"}};
        for (const auto& kv : kDriver)
            if (!std::getenv(kv[0])) platform::set_env(kv[0], kv[1]);
    }
}

// Before the process starts itself again (back to the lobby after a netplay game): the values apply() put in the
// environment go, so the new process reads settings.ini again instead of taking them as the player's own
// overrides -- with the netplay game's values in them, single player afterwards ran with netplay's cheats, free
// play and save folder. Values the player set outside stay.
void forget_applied_env() {
    for (const auto& o : kOptions)
        if (o.env && !g_external.count(o.key)) platform::unset_env(o.env);
    platform::unset_env("HOTD3_SETTINGS_ENV");
}

}  // namespace hotd3::settings
