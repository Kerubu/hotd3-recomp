// Launcher: a settings window shown before the game starts (Dear ImGui on SDL's 2D
// renderer, so it works whichever graphics API the game will use). Keyboard, mouse and
// gamepad all work.
#pragma once

struct SDL_Window;

namespace hotd3::launcher {

// Shows the launcher (SDL video must be initialised). Returns true to start the game,
// false to quit. Settings are saved when the player starts the game.
bool run();

// Sets the window and taskbar icon: the red III from the installed game files (if there).
void set_window_icon(SDL_Window* win);

}  // namespace hotd3::launcher
