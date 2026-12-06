// The pause menu's freeze: while paused the game stands still -- its threads park (never inside
// a critical section), its clocks and timers stop, no vblank ticks, no sound is made -- and the
// window keeps showing the last picture with the menu over it (pause_menu.h).
#pragma once

namespace hotd3::pause {

bool active();
void set(bool paused);
unsigned resumes();
void freeze_now();  // stop the game outright, netplay or not (the netplay session ended)  // times the game was resumed (frame timing skips the paused gap)

}  // namespace hotd3::pause
