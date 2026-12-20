// AI Partner (Cheats page, HOTD3_AI_PARTNER=1): a computer player on the other side. A start press on either side
// also starts the other one, and the AI plays it until the person's game ends (continuing while they play on).
// HOTD3_AI_PLAYER=1 or 2 (testing): the AI always plays that side, attract demo included. Work in progress.
// HOTD3_AI_BOTH=1 (Debug page: "AI plays both sides"): the AI plays both sides, starts the game by itself (free play,
// on a copy of the saves: main.cpp), continues, and once the game is over (the ending, or both out for good) the
// run goes back to the launcher as the SEGA logo comes up after the rankings -- as a netplay session ends.
//
// What it sees (found from RAM snapshots of chapter 1, Dec 2026):
//  - the live enemies are the users of the model lists' entries: 78 slots of 32 bytes from 0x27AAD0 (+0x18 the
//    entry count, +0x1C the entries, 0x18 bytes each; an entry's +0 is the object using it, 0 when free);
//  - an enemy object's position relative to the camera is at +0x16C/+0x170/+0x174 (x right, y up, z negative
//    ahead): its hips. On the screen: x = 320 + f*x/(-z), y = 240 - f*y/(-z), f the float at 0x27A148 (the
//    camera's focal length in 640x480 pixels, the one the game's own shot ray divides by).
// What it does: the gun it plays (io::set_ai_gun) aims and pulls the trigger like a person -- a reaction time
// before it takes on a new target, a random gap between shots, torso or head, a hand that isn't perfectly
// steady, now and then a clean miss, and a pump of the shotgun when the shells run out (sometimes early).
#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "hotd3/helpers.h"
#include "hotd3/memory.h"
#include "det.h"
#include "gpu/gl_backend.h"
#include "io/jvs.h"

namespace hotd3 {
bool player_in_game(int p);
extern std::atomic<unsigned long> g_vblanks;
}

namespace hotd3::ai {
namespace {
constexpr uint32_t kModelSlots = 0x0027AAD0u, kModelSlotCount = 78, kFocal = 0x0027A148u;
// The sloth boss's fight, for the partner's lines (hooks.cpp extra_lines): the vblank its parts were last seen with
// its BOSS bar up, and the last one it idled before a lunge (its last part: the hands back after the second fall
// of corpses, no mark, the orange meter empty -- Harry: "when its goes to its idle animation before it prepares to
// lunge at the player (before it fills the orange meter)").
std::atomic<unsigned long> g_sloth_vb{0}, g_sloth_idle_vb{0}, g_sloth_lunge_vb{0};  // (and the last one it lunged: its mark up)
// The tree boss (The Sun, the Bio Lab's boss), for G's lines (hooks.cpp): the last vblank its head or skulls were
// drawn (from the way into its room on), its fight was on, a claw of its came at the player in the fight, and its
// head was out (down from the top of the tree, at half health).
std::atomic<unsigned long> g_tree_drawn_vb{0}, g_tree_fight_vb{0}, g_tree_claw_vb{0}, g_tree_head_vb{0};
// (The knife-carrying guard zombies -- Chapter 4's, in their uniforms and caps: model list slot 10, by Harry's F9 captures
// -- last seen in front of the players, for G's line on them in hooks.cpp.)
std::atomic<unsigned long> g_knife_guard_vb{0};
// (Zombies hanging on: health 10000 and up, as Chapter 0's elevator's are (Harry's F9 capture: both at 10000) and
// Chapter 3's climbers -- when one was last seen.)
std::atomic<unsigned long> g_hanging_vb{0};
std::atomic<unsigned long> g_tree_spit_vb{0};  // (and what it spits or drops from above, a target)
constexpr uint32_t kLives = 0x00276714, kAmmo = 0x00276760, kPlayerStride = 0x22C;
// Above the hips (view-space units): the chest and the head (from the chapter 1 zombies' size on screen).
constexpr float kChest = 1.6f, kHead = 3.4f;
// Closer than this (view-space units, about two zombies' height) an enemy is about to attack.
constexpr float kClose = 8.0f;
// An enemy's health (s16 at +0x140: 540-640 for the chapter 1 zombies, each hit takes some off, and at 0 or
// below its death animation starts, which can run for 5 seconds before the object goes).
constexpr uint32_t kHealth = 0x140;

// kApproach: shot only while it comes at the player (it grows on the screen, or is already close). kOnce: one of
// several parts that each take one hit and then are no use for a while (the tree boss's skulls: shooting one
// again while it pukes does nothing), so after a shot both sides leave it and take the next.
enum Kind { kZombie, kFlyer, kBoss, kApproach, kOnce, kTreeHead, kSpit, kSurvivor, kCoin, kMark, kCorpse, kHand, kCore, kBolt, kBall, kShield, kStar };
// (The Wheel of Fate's parts, Chapter 5's last boss.)
constexpr bool wheel_part(Kind k) { return k == kCore || k == kBolt || k == kBall || k == kShield || k == kStar; }
bool g_wheel_final = false;
unsigned long g_wheel_parts_vb = 0;
bool g_wheel_flying = false;
bool g_wheel_late = false;  // (his 5th and 6th phases)  // (his flying phase, by his object: enemies())
unsigned long g_wheel_obj_vb = 0;  // (the last vblank anything of his but his chest was drawn: his lightning, orbs...)  // (its last phase: the starbursts seen of late)
bool tree_fight = false;  // the tree boss's fight: its head or skulls drawn since its BOSS bar came up
struct Enemy {
    uint32_t obj;
    float x, y, z;  // camera space (a zombie's hips; a flyer's or a boss part's own point)
    int hp;
    Kind kind = kZombie;
    bool coming = true;  // (kApproach: growing on the screen)
    bool fallen = false;  // (a zombie down, before it fades)
    bool shoot = false;   // (and this side goes for it)
    bool going = false;   // (kApproach: shrinking on the screen -- the tree boss's arms pulling back)
    bool orb = false;     // (kApproach: the tree boss's glowing orb under the ground, or the part hanging above it)
    bool ground = false;  // (kApproach: the glowing orb on the ground itself, which a tentacle comes out of)
    float w = 0;          // (found by its draws: its nearest depth, in depth buffer units)
    float size = 0;       // (and its size on the screen, pixels)
    float bottom = 0;     // (and the bottom of its box on the screen)
    bool hidden = false;  // (behind a wall, a mesh, a window...: not shot until it comes into view)
    int part = 0;         // (a zombie: 1 only its chest is in view, 2 only its head, 3 only its hips -- one crawling)
    bool nofire = false;  // (aimed at, not shot: Yukio down and getting up)
};

// Other things to shoot, which keep their camera-space point elsewhere (found from recordings of every model-list
// object with HOTD3_AI_DUMPALL, checked by drawing the points on pictures of the same frames):
struct Other {
    uint32_t vtable, pos;
    Kind kind;
};
// What each texture gl_backend.cpp measures for the AI is (by its full hash or its top-level hash, whichever
// matched there); one not listed is a flyer. Death's head is a boss weak point.
struct Role {
    uint64_t tex;
    Kind kind;
};
constexpr Role kRoles[] = {
    {0x0b83bbbd11f04deeull, kBoss}, {0x85661de2fee7083dull, kBoss}, {0x4fb329dddc9e532aull, kBoss},
    // The claws of the tentacle plant and of the tree boss's arms (Harry: "only attack them when theyre coming
    // for you"), and the tree boss's glowing orb that comes at the player under the ground.
    {0x68d742ab5b5352d4ull, kApproach}, {0xd69b95b504f3ca33ull, kApproach}, {0x67f4744cd882de39ull, kApproach},
    // The tree boss's skulls on its middle part: each takes one shot, then pukes and can't be hurt for a while.
    {0xff3b799542ed9914ull, kOnce},
    // The tree boss's head (its mouth): up at the top of the tree until the boss is down to half health, then it
    // comes down and spits; shot before the skulls then (Harry: "when the head of the boss appears, it keeps
    // targetting the skulls").
    {0x72ec68152e238004ull, kTreeHead},
    // What the head spits (the white bits): shot down before the head (Harry: "when it shoots the white stuff,
    // the ai doesnt shoot it"). (Seen with the spit stream in a trace of the head's phase; the same texture
    // turns up later in the game, so it only counts while the head is out.)
    {0xe6721d9a2c3d1034ull, kSpit},
    // (The spiky seeds it drops from above in its last part: Harry's F9 capture of them.)
    {0x6918f17272c644f1ull, kSpit}, {0xb2078ea5b70a5d1dull, kSpit},
    // The bats in Chapter 2's corridors (Harry: "it doesnt go after the bats in chapter 2"): one draw each, by its
    // texture's top level (from a trace of the corridor at the start of Chapter 2, beside pictures of it).
    {0xc50c83ee2a739b23ull, kFlyer}, {0x9fb8a7ef64e23760ull, kFlyer},
    // The gold coin out of a broken jar (Harry's F9 capture of one; by its full hash and top level): shot once it's
    // been out 0.6 s and nothing else is there to shoot (Harry's two rules).
    {0x6054b5a9dbfde8bfull, kCoin}, {0x9081d3344401c0f4ull, kCoin},
    // (And the other bonus things, shot the same way: the LIFE boxes, the zombie doll and the gold frog -- Harry's
    // F9 capture of the secret bonus room before the last boss.)
    {0xb80f1eae7ac29f06ull, kCoin}, {0xec5c57fd5879781cull, kCoin},
    {0x6d044513dc96c0c3ull, kCoin}, {0xa547e5b643e5ce81ull, kCoin}, {0x2fe6e80cfd676768ull, kCoin}, {0x3dad3d4cbb9b3227ull, kCoin},
    // (And Time Attack's secret TIME BONUS stopwatch -- Harry: "make the AI target the secret TIME BONUS items when
    // shown"; his F9 capture of one.)
    {0x38f5160ee0553baaull, kCoin}, {0x0927dd055e6b47d4ull, kCoin}, {0xe32f24263fb05c19ull, kCoin},
    // The sloth boss (Chapter 4; Harry's account of its fight and his F9 captures): the green ring the game puts on
    // the hand to shoot (gl_backend.h kAiMark: no texture, known by its model), and the corpses it shakes down from
    // above, which hit the players unless shot (one of each corpse's textures, by full hash and top level).
    {gpu::pgraph::glb::kAiMark, kMark}, {0x7873ad05dc1036b0ull, kCorpse}, {0xdbfa653d0fdc62dcull, kCorpse},
    // (Its four hands: one is shot with no mark on it while the boss idles before a lunge, at the end of the fight.)
    {0xaf6dadfdfbd74cf8ull, kHand}, {0xbd8746d6aa8820f7ull, kHand},
    // The Wheel of Fate (Chapter 5's last boss): the white disc on his chest, his weak point (Harry's F9 capture).
    {0x18798c30a1387dbfull, kCore},
    // (His lightning: thrown at the player in a random phase, also drawn round his ring all the time -- only shot
    // when big, coming at the player; Harry: "switch to shooting the lightning when it gets too close".)
    {0xc522ac574fd06b1full, kBolt},
    // (His shield orb in the lunge: "keep shooting the moment he starts moving towards the player".)
    {0x5e6539dc4886c80aull, kShield},
    // (The charged lightning orbs after the four random phases: a 20-frame sprite, by each frame's full hash;
    // "shoot orbs when they start flying towards the player".)
    {0xb70efbb86e5096dbull, kBall}, {0x5db853c93f573b09ull, kBall}, {0x9c13e13b07fb81adull, kBall}, {0x83a1564451ff899aull, kBall},
    {0x76c8e66fd9df4733ull, kBall}, {0x81e40c59a0d39658ull, kBall}, {0x0cf39c7489449290ull, kBall}, {0xaf990f0d0dd1eb57ull, kBall},
    {0xc5579314a4d17d86ull, kBall}, {0x02b28ae4428979cbull, kBall}, {0xa66c3343391913d7ull, kBall}, {0xffc2a2a1a02ed17bull, kBall},
    {0x298047995d3a602bull, kBall}, {0xad73b4b3ca206fbeull, kBall}, {0xd8c08b881d510345ull, kBall}, {0x653df61a46d8c55dull, kBall},
    {0x9b770fb548329bd2ull, kBall}, {0xecec42133f5591fcull, kBall}, {0xb0bd43ba0a858e7cull, kBall}, {0x68b1468c9e75663aull, kBall},
    // (The lightning starbursts of his last phase: "go slow at this part, almost as if its trying to see which one
    // is closest".)
    {0x196a445fb0ff632cull, kStar},
    // The survivor in a RESCUE! event (not a target: where they are, so the zombie nearest them is shot first --
    // Harry: "make it target the nearest zombie to the character that needs saving"). The man's draws (from a
    // trace of Chapter 2's reverse way's rescue, beside pictures of it).
    {0xfe8296f75480e978ull, kSurvivor}, {0xa72855a3c136905full, kSurvivor}, {0x27210b311196d490ull, kSurvivor},
    {0xb40c3fdc6b30858aull, kSurvivor}, {0x1a049710be4f7c5cull, kSurvivor}, {0x14ae21b304410457ull, kSurvivor},
    {0xabcdcc37485accd1ull, kSurvivor},
    // Lisa's (from a trace of Chapter 1's rescue).
    {0xa0168c0202b7b4b8ull, kSurvivor}, {0x6ffa181b8092dcc0ull, kSurvivor}, {0x04a3d4e7c0589e8bull, kSurvivor},
    {0x4716f2ede5909212ull, kSurvivor}, {0x40e65400662002aeull, kSurvivor}, {0x020de4ab09325cc9ull, kSurvivor},
    {0x4dd520e7e84f0f17ull, kSurvivor},
};
// Where the survivor of a RESCUE! event was last seen on the screen, and when (vblank).
float g_surv_x = 0, g_surv_y = 0, g_surv_box[4] = {0, 0, 0, 0};
unsigned long g_surv_vb = 0;
bool bat(uint64_t t) { return t == 0xc50c83ee2a739b23ull || t == 0x9fb8a7ef64e23760ull; }  // (each its own: not put together)
Kind texture_kind(uint64_t t) {
    for (const Role& r : kRoles)
        if (r.tex == t) return r.kind;
    return kFlyer;
}
bool boss_texture(uint64_t t) { return texture_kind(t) == kBoss; }
// The kOnce parts shot lately (by either side), with the vblank of the shot.
// The tree boss's skulls shot lately, by where they sit among the others (offset from the middle of them all, in
// pixels): they overlap, so a skull's name from frame to frame was swapped with its neighbours' and the same
// middle ones were shot again and again (Harry: "it mostly shoots in the middle of the skulls").
struct Spent { float dx, dy; unsigned long vb; };
std::vector<Spent> g_spent;
// Things in a zombie's slot that shots don't hurt (one hanging near the camera before the tree boss's room drew
// every shot up there, all through the fight), and zombies behind a wall (Harry: "will shoot at enemies that are
// hidden behind walls"): left alone for 8 s once 3 shots in a row haven't changed its health.
std::vector<std::pair<uint32_t, unsigned long>> g_unhurt;
// A standing enemy that shots don't hurt for a while -- Yukio, Chapter 5's mini boss, as he falls and gets back up
// (Harry: "you cant damage it. The ai needs to wait for it to begin moving again"): after 3 shots in a row that
// left its health as it was, it's left alone until it walks again (its point moves on the floor) or 5 s pass.
struct Proof { uint32_t obj; int hp; unsigned long vb; };
std::vector<Proof> g_proof_shots;  // (shots to check, 20 vblanks on)
struct Proofed { uint32_t obj; int n; unsigned long until; float x, y, z; bool resting; };
std::vector<Proofed> g_proofed;
constexpr Other kOthers[] = {
    {0x001BCBCCu, 0x180, kBoss},  // Chapter 2's boss: its worms (the point is on the body, behind the mouth)
};

bool in_ram(uint32_t a, uint32_t n) { return a >= 0x10000 && a + n < mem::kRamSize; }
// The attract loop's recorded demo is playing (its players have lives too): the word at 0x2D9064 is 1 (the aim
// copy's "a recorded demo's aim", hooks.cpp wide_aim).
bool attract_demo() { return rd<uint32_t>(0x002D9064) == 1; }
// In a real game: lives, and not the attract demo.
// (And taking part: the player's state word, 0x276708 and 0x22C on, is 9 for a side that isn't in the game -- the
// name entry leaves those out by it, fn 0x8DC00. After a cleared game the lives stay set, so in the next game the
// AI's side read as playing while it had never joined, and its start was never pressed -- Harry: "after completing
// the game, the ai completely shuts off on the next playthrough ... it wont press start".)
bool in_game(int p) { return player_in_game(p) && !attract_demo() && rd<uint32_t>(0x00276708u + uint32_t(p & 1) * 0x22Cu) != 9; }

// HOTD3_AI_DUMPALL=file (development): every 4th vblank, every object using a model list entry (enemy or not):
// {vblank, object, slot} and its first 0x240 bytes.
void dump_all() {
    static FILE* const f = [] { const char* e = std::getenv("HOTD3_AI_DUMPALL"); return e ? std::fopen(e, "wb") : nullptr; }();
    static uint32_t n = 0;
    static const unsigned long from = [] { const char* e = std::getenv("HOTD3_AI_DUMPALL_FROM"); return e ? std::strtoul(e, nullptr, 10) : 0ul; }();
    if (!f || (++n & 3) || g_vblanks.load(std::memory_order_relaxed) < from) return;
    std::vector<uint32_t> seen;
    for (uint32_t s = 0; s < kModelSlotCount; ++s) {
        const uint32_t b = kModelSlots + 32 * s;
        const uint32_t cnt = rd<uint32_t>(b + 0x18), ents = rd<uint32_t>(b + 0x1C);
        if (!cnt || cnt > 64 || !in_ram(ents, cnt * 0x18)) continue;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t o = rd<uint32_t>(ents + 0x18 * i);
            if (!in_ram(o, 0x240) || std::find(seen.begin(), seen.end(), o) != seen.end()) continue;
            seen.push_back(o);
            const uint32_t head[3] = {uint32_t(g_vblanks.load(std::memory_order_relaxed)), o, s};
            std::fwrite(head, 4, 3, f);
            std::fwrite(host_ptr(o), 1, 0x240, f);
        }
    }
    // HOTD3_AI_RAMSNAP=v1,v2,..: the first 8 MB of RAM at those vblanks (file.snap.<vblank>), with the objects above.
    static std::vector<unsigned long> snaps = [] {
        std::vector<unsigned long> v;
        if (const char* e = std::getenv("HOTD3_AI_RAMSNAP"))
            for (const char* q = e; *q;) {
                v.push_back(std::strtoul(q, const_cast<char**>(&q), 10));
                if (*q == ',') ++q; else break;
            }
        return v;
    }();
    if (!snaps.empty() && g_vblanks.load() >= snaps.front()) {
        const unsigned long at = g_vblanks.load();
        snaps.erase(snaps.begin());
        if (FILE* sf = std::fopen((std::string(std::getenv("HOTD3_AI_DUMPALL")) + ".snap." + std::to_string(at)).c_str(), "wb")) {
            std::fwrite(host_ptr(0), 1, 0x800000, sf);
            std::fclose(sf);
        }
    }
    // And the game's globals around the camera's focal length (0x279000-0x27B000), to find the camera.
    static FILE* const g = [] { const char* e = std::getenv("HOTD3_AI_DUMPALL"); return e ? std::fopen((std::string(e) + ".ram").c_str(), "wb") : nullptr; }();
    if (g) {
        const uint32_t v = uint32_t(g_vblanks.load(std::memory_order_relaxed));
        std::fwrite(&v, 4, 1, g);
        std::fwrite(host_ptr(0x00279000u), 1, 0x2000, g);
        std::fflush(g);
    }
    std::fflush(f);
}

std::vector<Enemy> enemies() {
    dump_all();
    std::vector<Enemy> v;
    // HOTD3_TRACE_AI_OBJS=1 (development): once a second, every model-list object's class, point and health.
    static const bool trace_objs = std::getenv("HOTD3_TRACE_AI_OBJS") != nullptr;
    if (trace_objs && g_vblanks.load(std::memory_order_relaxed) % 60 == 0) {
        std::vector<uint32_t> seen;
        for (uint32_t s = 0; s < kModelSlotCount; ++s) {
            const uint32_t b = kModelSlots + 32 * s;
            const uint32_t n = rd<uint32_t>(b + 0x18), ents = rd<uint32_t>(b + 0x1C);
            if (!n || n > 64 || !in_ram(ents, n * 0x18)) continue;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t o = rd<uint32_t>(ents + 0x18 * i);
                if (!in_ram(o, 0x240) || std::find(seen.begin(), seen.end(), o) != seen.end()) continue;
                seen.push_back(o);
                std::fprintf(stderr, "[aiobj] vb %lu slot %u obj %08x vt %08x pt %.2f,%.2f,%.2f hp %d\n", g_vblanks.load(), s, o, rd<uint32_t>(o),
                             rdf32(o + 0x16C), rdf32(o + 0x170), rdf32(o + 0x174), int(rd<int16_t>(o + kHealth)));
            }
        }
    }
    for (uint32_t s = 0; s < kModelSlotCount; ++s) {
        const uint32_t b = kModelSlots + 32 * s;
        const uint32_t n = rd<uint32_t>(b + 0x18), ents = rd<uint32_t>(b + 0x1C);
        if (!n || n > 64 || !in_ram(ents, n * 0x18)) continue;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t o = rd<uint32_t>(ents + 0x18 * i);
            if (!in_ram(o, 0x200)) continue;
            // (The Wheel of Fate's own object: in his flying phase its floats at 0x190 and 0x198 are 100 and 4; 150
            // and 0 in his lightning and shield phases, 349.8 and 0 in his orbs' -- Harry's F9 captures of each.)
            if (rd<uint32_t>(o) == 0x0016EA40u) {
                const bool fly = rdf32(o + 0x190) == 100.0f && rdf32(o + 0x198) == 4.0f;
                if (fly != g_wheel_flying) std::fprintf(stderr, "[wheel] flying %d at vb %lu\n", int(fly), g_vblanks.load());
                g_wheel_flying = fly, g_wheel_obj_vb = g_vblanks.load(std::memory_order_relaxed);
            }
            const float x = rdf32(o + 0x16C), y = rdf32(o + 0x170), z = rdf32(o + 0x174);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z > -0.6f || z < -200.0f) continue;
            bool dup = false;
            for (const Enemy& e : v) dup |= e.obj == o;
            // (A boss's body sits in a zombie slot too, with a point that isn't a weak point and a "health" in the
            // thousands -- the tree boss's: its parts are found by their draws below.)
            // (Zombies climbing up from below -- Chapter 3's reversed way, the wooden platforms -- have 10000 added
            // to their health while they climb: 10640 for 640. They were left out with the bosses -- Harry: "it
            // still ignores these zombies".)
            int hp = rd<int16_t>(o + kHealth);
            if (hp >= 10000 && hp < 11000) hp -= 10000, g_hanging_vb = g_vblanks.load(std::memory_order_relaxed);
            // (A strong one that has no BOSS bar -- Chapter 5's swordsman, a big zombie with a girder -- has thousands
            // too, and was left out till the other player had shot it down below 4000; Harry: "it would only start
            // shooting it when there was blood visible". So: up to 4000 in a boss's fight, any health outside one.)
            const bool boss_fight = gpu::pgraph::glb::boss_bar_shown() || tree_fight;
            // (Yukio, Chapter 5's mini boss: while he's down and getting back up shots don't hurt him -- Harry: "The ai
            // needs to wait for it to begin moving again", "only shoot when its moving towards the player and side to
            // side". Then the low half of his flag word at 0x130 is set (0x10, 0xA00, 0x16, 0x1000...) for 134
            // vblanks; walking, it's clear -- Harry's log of the fight, beside his health: every fall came right after
            // a run of hits, and no hit landed till the flags cleared.)
            bool nofire = false;
            if (rd<uint32_t>(o) == 0x00176AB8u) {
                const uint32_t fl = rd<uint32_t>(o + 0x130), st = rd<uint32_t>(o + 0x28);
                static uint32_t was_fl = ~0u, was_st = ~0u;
                if (fl != was_fl)  // (development: each change, to check the flag)
                    std::fprintf(stderr, "[yukio] vb %lu flags %x state %x hp %d\n", g_vblanks.load(), fl, st, hp), was_fl = fl, was_st = st, (void)was_st;
                // (Still aimed at, not shot -- Harry: "when it goes down, can you make the AI still aim at it?")
                nofire = (fl & 0xFFFFu) != 0;
            }
            if (s == 10 && hp > 0) g_knife_guard_vb = g_vblanks.load(std::memory_order_relaxed);
            if (!dup && hp < (boss_fight ? 4000 : 10000)) {
                v.push_back({o, x, y, z, hp});
                v.back().nofire = nofire;
            }
        }
    }
    // The others (birds, bats, bosses), by their class.
    for (uint32_t s = 0; s < kModelSlotCount; ++s) {
        const uint32_t b = kModelSlots + 32 * s;
        const uint32_t n = rd<uint32_t>(b + 0x18), ents = rd<uint32_t>(b + 0x1C);
        if (!n || n > 64 || !in_ram(ents, n * 0x18)) continue;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t o = rd<uint32_t>(ents + 0x18 * i);
            if (!in_ram(o, 0x240)) continue;
            const uint32_t vt = rd<uint32_t>(o);
            for (const Other& k : kOthers) {
                if (vt != k.vtable) continue;
                const float x = rdf32(o + k.pos), y = rdf32(o + k.pos + 4), z = rdf32(o + k.pos + 8);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z > -1.0f || z < -200.0f) break;
                bool dup = false;
                for (Enemy& e : v)
                    if (e.obj == o) dup = true, e = {o, x, y, z, 1, k.kind};  // (its own point, not the zombie one)
                if (!dup) v.push_back({o, x, y, z, 1, k.kind});
                break;
            }
        }
    }
    // And the ones found by their draws (gl_backend.cpp ai_targets: the vultures...): each is drawn in several
    // pieces, so the frame's boxes that touch are put together as one, aimed at the middle of its smaller pieces
    // (the body and head; a wing's box is big and off to the side). Each keeps its name from one frame to the next
    // by the nearest one of the frame before; its distance is told by its size (taken as 3 units across), so a big
    // one counts as close (about to attack).
    {
        struct Seen { uint32_t id; float cx, cy, size, slow; unsigned long coming_until, going_until, born; float vy; int fall; bool spark = false; };
        // (Either player's shots of late, by the shell count going down and the game's own aim (kLives + 0x40): the
        // white stuff's picture is also the burst where a shot lands, and the aim went from a claw to the bursts of
        // the shots at it and back -- Harry: "the crosshair keeps jittering around".)
        struct Shot { float x, y; unsigned long vb; };
        static std::vector<Shot> shots;
        static int ammo_was[2] = {0, 0};
        {
            const unsigned long vbn = g_vblanks.load(std::memory_order_relaxed);
            for (int q = 0; q < 2; ++q) {
                const int a = rd<uint8_t>(kAmmo + uint32_t(q) * kPlayerStride);
                if (a < ammo_was[q]) shots.push_back({320.0f + rdf32(0x00276754 + uint32_t(q) * kPlayerStride), 240.0f - rdf32(0x00276758 + uint32_t(q) * kPlayerStride), vbn});
                ammo_was[q] = a;
            }
            std::erase_if(shots, [&](const Shot& sh) { return vbn > sh.vb + 30; });
        }
        static std::vector<Seen> before;
        static uint32_t next_id = 0;
        static unsigned long head_until = 0;  // (the tree boss's head or skulls last drawn, +10 s)
        // (The tree boss's fight lasts while its BOSS bar is up -- and through the bar's short breaks between the
        // fight's parts: in the last part neither its head nor its skulls are drawn, only what it spits from above;
        // Harry: "it doesnt target the white stuff".)
        static unsigned long bar_vb = 0;
        if (gpu::pgraph::glb::boss_bar_shown()) bar_vb = g_vblanks.load(std::memory_order_relaxed);
        if (g_vblanks.load(std::memory_order_relaxed) > bar_vb + 1800) tree_fight = false;
        std::vector<Seen> now;
        std::vector<char> before_used(before.size(), 0);  // (last frame's, each taken by one of this frame's at most)
        const float f = rdf32(kFocal);
        const std::vector<gpu::pgraph::glb::AiBox> boxes = gpu::pgraph::glb::ai_targets();
        // (Each box's kind once, up front: the pairs below looked it up in kRoles for every pair -- in the Wheel of
        // Fate's last phase, with some 150 lightning pieces on the screen, that and the matching to last frame's
        // were enough work to make the game stutter; Harry: "it especially happens at the final bosses phase".)
        std::vector<Kind> kinds(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i) kinds[i] = texture_kind(boxes[i].tex);
        std::vector<int> group(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i) group[i] = int(i);
        const auto root = [&](int i) { while (group[size_t(i)] != i) i = group[size_t(i)] = group[size_t(group[size_t(i)])]; return i; };
        for (size_t i = 0; i < boxes.size(); ++i)
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                const auto &a = boxes[i], &b = boxes[j];
                const Kind ka = kinds[i];
                if (ka == kinds[j] && ka != kOnce && ka != kSpit && ka != kCorpse && ka != kHand && ka != kCore && ka != kBolt && ka != kShield && ka != kStar && ka != kMark && !bat(a.tex) && a.x0 - 4 <= b.x1 && b.x0 - 4 <= a.x1 && a.y0 - 4 <= b.y1 && b.y0 - 4 <= a.y1)
                    group[size_t(root(int(i)))] = root(int(j));
            }
        {  // The survivor of a RESCUE! event: the middle of all their draws.
            float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
            for (const auto& b : boxes)
                if (texture_kind(b.tex) == kSurvivor && b.x1 - b.x0 < 400 && b.y1 - b.y0 < 480) x0 = std::min(x0, b.x0), y0 = std::min(y0, b.y0), x1 = std::max(x1, b.x1), y1 = std::max(y1, b.y1);
            if (x1 > x0) {
                g_surv_x = (x0 + x1) * 0.5f, g_surv_y = (y0 + y1) * 0.5f, g_surv_vb = g_vblanks.load(std::memory_order_relaxed);
                g_surv_box[0] = x0, g_surv_box[1] = y0, g_surv_box[2] = x1, g_surv_box[3] = y1;
            }
        }
        // (The sloth boss's mark is drawn more than once at a time -- a ring closing in on the one that's settled on
        // the hand: the smallest is the one, under one name, or the aim hopped between them and every hop began a
        // new look at it -- Harry: "start shooting one bullet slowly at a time".)
        int the_mark = -1;
        for (size_t i = 0; i < boxes.size(); ++i)
            if (texture_kind(boxes[i].tex) == kMark &&
                (the_mark < 0 || (boxes[i].x1 - boxes[i].x0) * (boxes[i].y1 - boxes[i].y0) <
                                     (boxes[size_t(the_mark)].x1 - boxes[size_t(the_mark)].x0) * (boxes[size_t(the_mark)].y1 - boxes[size_t(the_mark)].y0)))
                the_mark = int(i);
        for (size_t g = 0; g < boxes.size(); ++g) {
            if (root(int(g)) != int(g)) continue;
            if (kinds[g] == kMark && int(g) != the_mark) continue;
            float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
            for (size_t i = 0; i < boxes.size(); ++i)
                if (group[i] == int(g) || root(int(i)) == int(g)) x0 = std::min(x0, boxes[i].x0), y0 = std::min(y0, boxes[i].y0), x1 = std::max(x1, boxes[i].x1), y1 = std::max(y1, boxes[i].y1);
            float gw = 1e30f;
            for (size_t i = 0; i < boxes.size(); ++i)
                if (root(int(i)) == int(g) && boxes[i].w0 > 0) gw = std::min(gw, boxes[i].w0);
            const float area = std::max(1.0f, (x1 - x0) * (y1 - y0));
            float sx = 0, sy = 0, n = 0;
            for (size_t i = 0; i < boxes.size(); ++i)
                if (root(int(i)) == int(g) && (boxes[i].x1 - boxes[i].x0) * (boxes[i].y1 - boxes[i].y0) <= area * 0.35f)
                    sx += (boxes[i].x0 + boxes[i].x1) * 0.5f, sy += (boxes[i].y0 + boxes[i].y1) * 0.5f, n += 1;
            float cx = n > 0 ? sx / n : (x0 + x1) * 0.5f, cy = n > 0 ? sy / n : (y0 + y1) * 0.5f;
            // (A claw: the middle of the hand itself, its biggest piece -- the middle of the smaller pieces hopped
            // about as they came and went; Harry: "the crosshair keeps jittering around".)
            if (texture_kind(boxes[g].tex) == kApproach) {
                float best = 0;
                for (size_t i = 0; i < boxes.size(); ++i)
                    if (root(int(i)) == int(g) && boxes[i].tex == 0xd69b95b504f3ca33ull)
                        if (const float a = (boxes[i].x1 - boxes[i].x0) * (boxes[i].y1 - boxes[i].y0); a > best)
                            best = a, cx = (boxes[i].x0 + boxes[i].x1) * 0.5f, cy = (boxes[i].y0 + boxes[i].y1) * 0.5f;
            }
            if (const Kind k = texture_kind(boxes[g].tex); k == kTreeHead || k == kOnce)  // (its head even off the top, or its skulls)
                head_until = g_vblanks.load(std::memory_order_relaxed) + 600, tree_fight = tree_fight || gpu::pgraph::glb::boss_bar_shown();
            if (cx < -60 || cx > 700 || cy < -20 || cy > 500) continue;
            const float size = std::max({x1 - x0, y1 - y0, 4.0f});
            // (For G's line on the way into its room: its skulls or head well on the screen -- they're drawn, off it,
            // from the chapter's start; Harry: "it showed the dialogue ... the moment the stage started".)
            if ((kinds[g] == kOnce || kinds[g] == kTreeHead) && cx >= 40 && cx <= 600 && cy >= 40 && cy <= 440 && size >= 24.0f)
                g_tree_drawn_vb = g_vblanks.load(std::memory_order_relaxed);
            const Kind kind = kinds[g];
            if (kind == kSurvivor) continue;  // (not a target: below)
            // (The tree boss's parts only once its fight is on -- its BOSS bar has come up: they're drawn before
            // that, as the players come to its room; Harry: "the AI shoots at the boss from behind the wall. it should
            // only start shooting it after the cutscene has played".)
            // (Not its claws: the tentacle plant on the way there has the same ones, and went unanswered.)
            if ((kind == kOnce || kind == kTreeHead || kind == kSpit) && !tree_fight) continue;
            // (The white bits count during the tree boss's fight: its head is drawn all through it, up at the top
            // or out. It also spits them from up there -- Harry: "the ai still doesnt target the white stuff".)
            if (kind == kTreeHead && cy < 170.0f) continue;  // (still up at the top of the tree: not out yet)
            // (Only the head's: within 10 s of the head or skulls being drawn, or since then while the BOSS bar is
            // up -- at the end it pulls its head up out of the picture and spits from there.)
            if (kind == kSpit && g_vblanks.load(std::memory_order_relaxed) >= head_until && !(tree_fight && gpu::pgraph::glb::boss_bar_shown())) continue;
            uint32_t id = 0;
            const float reach = kind == kOnce || kind == kSpit ? 20.0f : kind == kApproach ? std::max(60.0f, size * 0.8f) : 60.0f;  // (a claw up close moves far in a frame)
            float bestd = reach * reach, slow = size;
            unsigned long coming_until = 0, going_until = 0, born = g_vblanks.load(std::memory_order_relaxed);
            float vy = 0, pcy = cy;
            int fall = 0;
            bool spark = false, matched = false;
            size_t took = before.size();
            for (size_t bi = 0; bi < before.size(); ++bi)
                if (const Seen& o = before[bi]; !before_used[bi])
                if (const float dd = (o.cx - cx) * (o.cx - cx) + (o.cy - cy) * (o.cy - cy); dd < bestd && o.id != 0xFFFFFFF1u)
                    took = bi, bestd = dd, id = o.id, slow = o.slow, coming_until = o.coming_until, going_until = o.going_until, born = o.born, vy = o.vy, pcy = o.cy, fall = o.fall, spark = o.spark, matched = true;
            if (took < before.size()) before_used[took] = 1;
            // (A bird that's been shot drops out of the sky, still drawn: one going steadily down without growing
            // isn't a target any more -- Harry: "it keeps trying to shoot it as it is falling down".)
            vy += ((cy - pcy) - vy) * 0.15f;
            fall = vy > 1.2f && size <= slow * 1.06f ? fall + 1 : std::max(0, fall - 3);
            const bool falling = fall > 20;
            if (kind == kSpit && !matched && boxes[g].tex == 0xe6721d9a2c3d1034ull)
                spark = std::any_of(shots.begin(), shots.end(), [&](const Shot& sh) { return std::hypot(sh.x - cx, sh.y - cy) < 70.0f; });
            if (kind == kMark) id = 0xFFFFFFF1u;  // (the one mark)
            if (!id) id = 0xF0000000u | (++next_id & 0x0FFFFFFFu);
            // Coming at the player: clearly bigger than it was about half a second ago (its size of late, eased in
            // by the vblank, so the same at any frame rate), or big already; it then counts as coming for a
            // second, so the aim doesn't flick between parts.
            const unsigned long vb = g_vblanks.load(std::memory_order_relaxed);
            slow += (size - slow) * 0.04f;
            // (Not a claw-shaped part up at the top of the picture: the tree boss's one hanging above it, which
            // only drew the shots up there -- Harry: "it just likes to keep shooting up". A claw that comes at
            // the player comes down into the picture.)
            const bool up_top = cy < 110.0f && size < 150.0f;
            // (A claw at rest sways, 30 to 90 pixels across: not coming until it's bigger than that -- Harry: "when
            // shooting the skulls, itll then target one of the claws for no reason".)
            const bool claw = kind == kApproach && boxes[g].tex != 0x67f4744cd882de39ull;
            if (!up_top && ((size > slow * 1.08f && (!claw || size > 95.0f)) || size > 150.0f)) coming_until = vb + 60;
            if (up_top) coming_until = 0;
            // Going back: clearly smaller than of late (the tree boss's arms pulling back to its middle).
            if (size < slow * 0.94f) going_until = vb + 30;
            now.push_back({id, cx, cy, size, slow, coming_until, going_until, born, vy, fall, spark});
            // (The white stuff's picture is also the guns' flashes and the shots' sparks, which come and go in a few
            // frames -- the aim went off to them at the bottom of the screen; Harry: "glitches out by aiming at the
            // bottom". Only what stays a sixth of a second, and not down by the guns.)
            if (kind == kSpit && (spark || vb - born < 10 || cy > 380.0f)) continue;
            if (kind == kCoin && vb - born < 36) continue;  // (out for 0.6 s)
            if ((kind == kMark || kind == kCorpse || kind == kHand || wheel_part(kind)) && !gpu::pgraph::glb::boss_bar_shown()) continue;  // (only in the fight)
            const float dist = std::clamp(f * 3.0f / size, 1.5f, 199.0f);
            Enemy e{id, (cx - 320.0f) * dist / f, -(cy - 240.0f) * dist / f, -dist, 1, kind, vb < coming_until};
            e.going = vb < going_until && !(vb < coming_until);
            e.orb = boxes[g].tex == 0x67f4744cd882de39ull || up_top;  // (or the part hanging above the tree: never its claw)
            e.ground = boxes[g].tex == 0x67f4744cd882de39ull && !up_top;
            e.w = gw < 1e29f ? gw : 0.0f;
            e.size = size;
            e.bottom = y1;
            if (kind == kFlyer && falling) continue;  // (shot down)
            v.push_back(e);
        }
        before = std::move(now);
    }
    return v;
}

struct State {
    uint32_t target = 0;
    int react = 0;         // vblanks before the first shot at a new target
    int last_kind = -1;    // the kind of the target last aimed at
    uint32_t shot_obj = 0; int shot_hp = 0, unhurt = 0;  // (shots at one target that haven't changed its health)
    float ptx = 0, pty = 0, tvx = 0, tvy = 0;  // the aim point last vblank, and how fast it moves (per vblank)
    int gap = 0;           // vblanks until the next shot may go
    int hold = 0;          // vblanks the trigger stays down
    int reload = 0;        // vblanks of the reload (the pump pressed in the middle)
    bool head = false;     // this shot's aim point
    float jx = 0, jy = 0;  // this shot's hand error (pixels)
    float ax = 320, ay = 240;  // where the gun points now (moves towards the aim point)
    float vx = 0, vy = 0;      // and how fast it moves (pixels a vblank)
    float drift = 0;           // the hand's slow sway (phase)
};
State g_st[2];

// Each side's own way of aiming (Harry: "make sure the crosshair movement is different for both sides too"): how
// quickly the hand pulls towards the target (a spring) and how much it overshoots (damping), how steady it is,
// its sway, how often it goes for the head and how often it misses outright. Drawn once per run, around each
// side's own base, so the two sides look like two different people.
struct Style {
    float pull, damp, steady, sway, head, miss;
};
Style g_style[2];
std::mt19937 g_rng{std::random_device{}()};
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g_rng); }
float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(g_rng); }

const Style& style(int p) {
    static bool made = false;
    if (!made) {
        made = true;
        // Player 1: smooth and steady, eases in with little overshoot, more head shots.
        // Player 2: quicker and jumpier, swings past the target and back, more body shots and misses.
        static const Style base[2] = {{0.16f, 0.70f, 5.5f, 1.5f, 0.50f, 0.09f}, {0.30f, 0.50f, 8.0f, 3.0f, 0.30f, 0.14f}};
        for (int i = 0; i < 2; ++i) {
            const Style& b = base[i];
            g_style[i] = {b.pull * uni(0.85f, 1.15f), std::clamp(b.damp * uni(0.92f, 1.08f), 0.3f, 0.8f), b.steady * uni(0.85f, 1.15f),
                          b.sway * uni(0.7f, 1.3f), b.head * uni(0.85f, 1.15f), b.miss * uni(0.8f, 1.2f)};
        }
    }
    return g_style[p & 1];
}

// The AI's level, 1-5 (Harry): by chapter -- the prologue 4, chapters 1-5 levels 1-5 -- and one higher while it
// has to save the other player in a RESCUE! event. A higher level reacts sooner and fires faster.
int level(int p);
unsigned long g_boss_until = 0;  // a boss on the screen until this vblank (note_boss)
float level_t(int p) { return float(std::clamp(level(p), 1, 5) - 1) / 4.0f; }  // 0 (level 1) .. 1 (level 5)
// Each level's reaction to a new target and its shots a second (Harry, from a clicks-per-second test: level 1
// 4.6-5.0, 2 5.0-5.8, 3 6.2-6.8, 4 6.5-7.2, 5 7.0-7.8; and "can the reaction time be changed for the higher
// difficulty to match the same skill as the shots per second?"). Reaction in ms, from a slow one to a sharp gamer's.
struct LevelPace { float sps_lo, sps_hi, react_lo_ms, react_hi_ms; };
constexpr LevelPace kPace[5] = {{4.6f, 5.0f, 320, 460}, {5.0f, 5.8f, 280, 400}, {6.2f, 6.8f, 230, 330},
                                {6.5f, 7.2f, 200, 290}, {7.0f, 7.8f, 170, 250}};
const LevelPace& pace(int p) { return kPace[std::clamp(level(p), 1, 5) - 1]; }
int react_frames(int p) {  // a person's reaction to a new target (vblanks, 60 a second)
    const LevelPace& lp = pace(p);
    return int(uni(lp.react_lo_ms, lp.react_hi_ms) * 0.06f + 0.5f);
}
int gap_frames(int p) {  // the gap between shots: a shot is the trigger pressed 4 vblanks, then the gap, so a
                         // shot every 4 + gap vblanks; rounded at random so the rate comes out right on average
    const LevelPace& lp = pace(p);
    const float g = 60.0f / uni(lp.sps_lo, lp.sps_hi) - 4.0f;
    const int n = int(g);
    return std::max(0, n + (uni(0, 1) < g - float(n) ? 1 : 0));
}

void new_shot(int p, State& g, int kind = 0) {
    const Style& st = style(p);
    // Torso or head, as a person mixes them: more heads at higher levels, up to 8 in 10 at level 5 (Harry: "at
    // higher levels, can you make lean more to headshots than torso shots?").
    g.head = uni(0, 1) < st.head + (0.8f - st.head) * level_t(p);
    // Now and then a clean miss -- more often at a boss's weak point, a small target that moves about (Harry:
    // "with some random inaccurate shots in there too"), and a less steady hand there.
    const bool boss = kind == kBoss || kind == kApproach || kind == kOnce || kind == kTreeHead || kind == kSpit || kind == kMark || kind == kCorpse || kind == kHand || wheel_part(Kind(kind));
    // (Boss parts: a steadier hand and fewer clean misses than it used to have -- Harry: "its really inaccurate
    // on the boss fight". Steadier at higher levels.)
    // (A claw coming at the player is big and close: no clean misses, and a steady hand -- the aim hopped about it.)
    // (The sloth boss's mark is small and there's little time to hit it: dead on -- Harry: "can that be improved to
    // be dead on the Green mark?")
    const bool mark = kind == kMark || kind == kHand;
    // (The Wheel of Fate flying about: a clean miss now and then, 1 in 4 -- Harry: "it would be nice if it could miss
    // its shot sometimes during the flying around phase", "makes it more accurate towards looking like a real player".)
    const bool flying = kind == kCore && g_wheel_flying && g_vblanks.load(std::memory_order_relaxed) < g_wheel_obj_vb + 30 &&
                        gpu::pgraph::glb::boss_red() > 0.01f;
    const bool miss = kind != kApproach && !mark && uni(0, 1) < (flying ? 0.25f : st.miss * (boss ? 0.5f : 1.0f));
    const float steady = st.steady * (mark ? 0.2f : kind == kApproach ? 0.35f : kind == kCore ? (g_wheel_final ? 0.3f : 0.6f) : boss ? 0.7f : 1.0f) * (1.15f - 0.3f * level_t(p));
    g.jx = miss ? (uni(0, 1) < 0.5f ? -1 : 1) * uni(30, 70) : gauss(steady);
    g.jy = miss ? uni(-50, 50) : gauss(steady);
    g.gap = gap_frames(p);                             // a random gap between shots (shorter at higher levels)
}
}  // namespace

namespace {
int g_side = -1;  // the side the AI plays (-1: none yet)
std::atomic<bool> g_both_over{false};
bool both_mode() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_AI_BOTH"); return e && std::atoi(e) != 0; }();
    // (HOTD3_AI_IN_DET, development: with deterministic mode's virtual clock, for a test on a slow machine -- the
    // vblanks then follow the game's own frames, so the AI's timing is as on a fast one.)
    static const bool in_det = std::getenv("HOTD3_AI_IN_DET") != nullptr;
    return on && (!det::g_on || in_det);
}
int forced_side() {
    static const int p = [] {
        const char* e = std::getenv("HOTD3_AI_PLAYER");
        const int v = e ? std::atoi(e) : 0;
        return v == 1 || v == 2 ? v - 1 : -1;
    }();
    return p;
}
bool enabled() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_AI_PARTNER"); return e && std::atoi(e) != 0; }();
    return on;
}
}  // namespace

// The side the AI plays now (-1: none; with both sides, 0).
int player() { return both_mode() ? 0 : forced_side() >= 0 ? forced_side() : g_side; }
// The side the AI Partner last played in a game (-1: none, or it plays both): the name entry leaves that side out.
std::atomic<int> g_last_side{-1};
int last_side() { return both_mode() ? -1 : g_last_side.load(std::memory_order_relaxed); }
bool plays_both() { return both_mode(); }
// Whether the AI plays side p now.
bool plays(int p) { return (both_mode() && !attract_demo()) || player() == (p & 1); }
// (The sloth boss's fight: its parts seen in the last 10 s with its BOSS bar up; and its idle before a lunge.)
bool sloth_fight() {
    const unsigned long v = g_sloth_vb.load(std::memory_order_relaxed);
    return v && gpu::pgraph::glb::boss_bar_shown() && g_vblanks.load(std::memory_order_relaxed) < v + 600;
}
// (Within the last 10 vblanks: the tree boss's parts drawn, its fight on, a claw coming, its head out.)
static bool lately(const std::atomic<unsigned long>& a) {
    const unsigned long v = a.load(std::memory_order_relaxed);
    return v && g_vblanks.load(std::memory_order_relaxed) < v + 10;
}
bool tree_drawn() { return lately(g_tree_drawn_vb); }
bool tree_fight_on() { return lately(g_tree_fight_vb); }
bool tree_claw() { return lately(g_tree_claw_vb); }
bool tree_head() { return lately(g_tree_head_vb); }
bool tree_spit() { return lately(g_tree_spit_vb); }
bool knife_guards() { return lately(g_knife_guard_vb); }
bool zombies_hanging() { return lately(g_hanging_vb); }
bool sloth_lunge() {
    const unsigned long v = g_sloth_lunge_vb.load(std::memory_order_relaxed);
    return v && g_vblanks.load(std::memory_order_relaxed) < v + 10;
}
bool sloth_idle() {
    const unsigned long v = g_sloth_idle_vb.load(std::memory_order_relaxed);
    return v && g_vblanks.load(std::memory_order_relaxed) < v + 10;
}
// AI plays both sides: the game is over and the SEGA logo is back: the run goes back to the launcher (main.cpp).
bool both_over() { return g_both_over.load(); }


namespace {
// Which side the AI takes: the other one from a person's start press. Returns the side (or -1), and whether the
// AI presses its start button this vblank (when the person starts or continues and the AI is out of the game).
int choose_side(bool& start) {
    start = false;
    if (forced_side() >= 0) return forced_side();
    if (!enabled() || det::g_on) {  // (netplay and deterministic mode: two people play)
        if (g_side >= 0) io::set_ai_gun(g_side, false, 0, 0, false, false), g_side = -1;
        return -1;
    }
    static bool was_down[2] = {false, false};
    static int press_left = 0, out_for = 0;
    const io::CabinetState st = io::state();
    for (int p = 0; p < 2; ++p) {
        const bool down = st.gun[p].start;
        const bool pressed = down && !was_down[p];
        was_down[p] = down;
        if (!pressed || p == g_side) continue;
        // A person's start: the AI takes (or keeps) the other side and presses its start with them.
        if (g_side < 0) {
            g_side = 1 - p;
            std::fprintf(stderr, "[ai] player %d started: the AI plays player %d\n", p + 1, g_side + 1);
        }
        if (!in_game(g_side)) press_left = 60;
    }
    if (g_side < 0) return -1;
    const int person = 1 - g_side;
    // The person's game is over (out of the game for 20 s: past the continue screen): the AI leaves too.
    out_for = in_game(person) ? 0 : out_for + 1;
    if (out_for > 20 * 60) {
        std::fprintf(stderr, "[ai] the game is over: player %d free again\n", g_side + 1);
        io::set_ai_gun(g_side, false, 0, 0, false, false);
        g_side = -1;
        out_for = 0;
        return -1;
    }
    // The AI out of lives while the person plays on: it continues (a start press every 2 s until it's back).
    static int retry = 0;
    if (!in_game(g_side) && in_game(person) && ++retry >= 120) retry = 0, press_left = 60;
    if (press_left > 0) --press_left, start = press_left >= 40;  // (held for 20 vblanks: shorter presses can go unseen)
    return g_side;
}
}  // namespace

namespace {
// AI plays both sides: which sides press START this vblank (bits), and the end of the game.
int both_starts() {
    static bool played = false, finished = false;
    static int out_for = 0, retry = 0, quiet = 0;
    static uint64_t last_draws = gpu::pgraph::glb::board_id_draws();
    const bool in0 = in_game(0), in1 = in_game(1);
    static const bool trace = std::getenv("HOTD3_TRACE_AI") != nullptr;
    if (trace && g_vblanks.load() % 300 == 0)
        std::fprintf(stderr, "[ai] vblank %lu: lives %u %u, demo word %u, in %d %d, played %d finished %d\n", g_vblanks.load(),
                     rd<uint8_t>(kLives), rd<uint8_t>(kLives + kPlayerStride), rd<uint32_t>(0x002D9064), in0, in1, played, finished);
    if (in0 || in1) played = true;
    // Finished: the ending began (stage 7), or both out of the game for 15 s (no continue came: Time Attack's end).
    out_for = played && !in0 && !in1 ? out_for + 1 : 0;
    if (!finished && played && (rd<int16_t>(0x0027A118) == 7 || out_for > 15 * 60)) {
        finished = true;
        std::fprintf(stderr, "[ai] both sides: the game is over\n");
    }
    // Back at the SEGA / WOW logos (their board ID lines drawn again after 5 s without), as netplay decides it.
    const uint64_t d = gpu::pgraph::glb::board_id_draws();
    if (d != last_draws) {
        last_draws = d;
        if (finished && quiet >= 300 && !g_both_over.load()) {
            std::fprintf(stderr, "[ai] both sides: logo screen after the game: back to the launcher\n");
            g_both_over = true;
        }
        quiet = 0;
    } else if (quiet < 1000000) {
        ++quiet;
    }
    if (finished) return 0;
    // Out of the game: START, held for 20 vblanks once a second (shorter presses can go unseen) -- the first
    // start, and each continue.
    retry = (retry + 1) % 60;
    return retry < 20 ? (in0 ? 0 : 1) | (in1 ? 0 : 2) : 0;
}

void side_tick(int p, bool start, std::vector<Enemy> es, uint32_t other_target);

bool rescuing(int p);
}  // namespace

namespace {
// A boss on the screen: one of its parts was seen in the last half second (so a frame without it doesn't count).
void note_boss(const std::vector<Enemy>& es) {
    if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kBoss || e.kind == kApproach || e.kind == kOnce || e.kind == kTreeHead || e.kind == kSpit || e.kind == kMark || e.kind == kCorpse || e.kind == kHand || wheel_part(e.kind); }))
        g_boss_until = g_vblanks.load(std::memory_order_relaxed) + 30;
}
int level(int p) {
    static const int kByChapter[6] = {3, 1, 2, 3, 4, 5};
    const int ch = std::clamp<int>(rd<int16_t>(0x002CB5AC), 0, 5);  // the chapter (0 the prologue)
    // +1 while a boss is on the screen, back to the chapter's level once it's gone (Harry).
    // (Or while the BOSS bar is up: the whole fight, even when the boss is off the screen -- Harry.)
    const bool boss = g_vblanks.load(std::memory_order_relaxed) < g_boss_until || gpu::pgraph::glb::boss_bar_shown();
    // (Debug page: a fixed level for the run -- Harry: "a way to manually override the AI difficulty".)
    static const int fixed = [] { const char* e = std::getenv("HOTD3_DEBUG_AI_LEVEL"); const int v = e ? std::atoi(e) : 0; return v >= 1 && v <= 5 ? v : 0; }();
    const int l = fixed ? fixed : std::min(5, kByChapter[ch] + (rescuing(p) ? 2 : 0) + (boss ? 1 : 0));
    static int said[2] = {0, 0};
    if (l != said[p & 1]) said[p & 1] = l, std::fprintf(stderr, "[ai] player %d: level %d (chapter %d)\n", (p & 1) + 1, l, ch);
    return l;
}
// A RESCUE! event where the other player is the one to be saved: RESCUE! and the DANGER box after it are up, and
// the game has hidden the other player's shells (the one being rescued) while this player's are still up -- as
// the crosshair code tells them apart (nv2a.cpp).
// It holds after the popup goes, for the whole event: until the other player's shells come back (the survivor
// saved or lost), or a minute at most -- Harry: it went back to the normal level once RESCUE! had gone.
bool rescuing(int p) {
    namespace glb = gpu::pgraph::glb;
    static unsigned long until[2] = {0, 0};
    const unsigned long vb = g_vblanks.load(std::memory_order_relaxed);
    if (glb::rescue_shown() && glb::shells_shown(p) && in_game(1 - p) && !glb::shells_shown(1 - p)) until[p & 1] = vb + 3600;
    else if (!in_game(1 - p) || glb::shells_shown(1 - p)) until[p & 1] = 0;
    return vb < until[p & 1];
}
}  // namespace
// (For the partner's lines, hooks.cpp: a RESCUE! event of either player's going on.)
bool rescue_on() { return rescuing(0) || rescuing(1); }

namespace {
// What's drawn in front of each zombie (gl_backend.cpp ai_depth_probe): its chest's point is looked up in the
// depth buffer each frame; the answer comes a frame or two later.
// What's in view (Harry: "we need to do a proper check for the zombies that are hidden behind walls"; "I want it to
// wait for the zombie to appear on the screen before shooting"): the picture's depth buffer is read at a few points
// over each target (gl_backend.cpp ai_depth_probe; the answer comes a frame or two later), and compared with the
// target's own depth. The game's depth buffer holds each pixel's distance, in units that go by the stage's far clip
// distance (depth_per_unit below).
// A point is covered when something clearly nearer is drawn there (a wall, a mesh's wires, a window, a pillar,
// the survivor of a rescue), and shows the target when what's drawn there is at the target's own distance. A
// zombie is looked at over its chest and its head: one covered at both, or drawn at neither (some stand ready out of
// sight, not drawn at all), is left until it comes into view; with only one of the two in view, that's where the
// aim goes.
// The small ones that stay where they fall (Harry: "add a check to not shoot the zombie on the floor that is either
// the slug looking thing, bats, those insect things"): one that's been shot at and then lies still on the screen
// for three quarters of a second is dead, and left alone for as long as it's there.
struct Small { uint32_t obj; float ax, ay; int still, shots; bool dead; unsigned long vb; float py = 0, size0 = 0, dy = 0; int fall = 0; unsigned long shot_vb = 0; float dsize = 0; };
std::vector<Small> g_small;
bool small_kind(const Enemy& e) { return e.kind == kFlyer || (e.kind == kBoss && (e.obj & 0xF0000000u) != 0xF0000000u); }
void note_small_shot(uint32_t obj) {
    for (Small& s : g_small)
        if (s.obj == obj) {
            if (!s.shots++) s.size0 = 0;  // (its size as first shot at: set below)
            s.shot_vb = g_vblanks.load(std::memory_order_relaxed);
        }
}
// A bat, insect or slug that's been killed is dropped the moment it shows (Harry: "the moment it has killed its
// target, move onto the next target, and do not continue shooting it"): just after a shot at it, it either lies
// still, or (one in the air) drops without coming nearer. It counts again only if it gets up and moves off.
void drop_dead_small(std::vector<Enemy>& es) {
    const float f = rdf32(kFocal);
    const unsigned long vb = g_vblanks.load(std::memory_order_relaxed);
    for (const Enemy& e : es) {
        if (!small_kind(e)) continue;
        const float sx = 320 + f * e.x / -e.z, sy = 240 - f * e.y / -e.z;
        auto it = std::find_if(g_small.begin(), g_small.end(), [&](const Small& s) { return s.obj == e.obj; });
        if (it == g_small.end()) g_small.push_back({e.obj, sx, sy, 0, 0, false, vb}), it = g_small.end() - 1, it->py = sy;
        if (it->vb == vb) continue;
        it->vb = vb;
        const float size = e.size > 0 ? e.size : f * 3.0f / -e.z;
        if (it->shots && it->size0 <= 0) it->size0 = size;
        const bool fresh = it->shots >= 1 && vb < it->shot_vb + 90;
        if (it->dead) {
            // (Up and about again: well away from where it lay -- for one that fell, back up above it.)
            if (e.kind == kFlyer ? sy < it->dy - 30.0f || (it->dsize > 0 && size > it->dsize * 1.2f) : std::fabs(sx - it->ax) > 14.0f || std::fabs(sy - it->ay) > 14.0f)
                it->dead = false, it->shots = 0, it->still = 0, it->fall = 0, it->ax = sx, it->ay = sy;
            else if (e.kind == kFlyer) it->dy = std::max(it->dy, sy);
            it->py = sy;
            continue;
        }
        if (std::fabs(sx - it->ax) > 4.0f || std::fabs(sy - it->ay) > 4.0f) it->ax = sx, it->ay = sy, it->still = 0;
        else ++it->still;
        it->fall = sy - it->py > 0.8f && size <= it->size0 * 1.05f ? it->fall + 1 : std::max(0, it->fall - 2);
        it->py = sy;
        // (A flyer that's been shot at and isn't coming nearer a sixth of a second later counts as dead, wherever the
        // view moves it on the screen -- lying still was never seen while the view moved; Harry: "the ai keeps
        // shooting the dead bats on the floor". One that was missed counts again as soon as it comes at the player.)
        const bool shot_flat = e.kind == kFlyer && it->shots >= 1 && vb >= it->shot_vb + 10 && it->size0 > 0 && size <= it->size0 * 1.1f;
        if ((fresh && it->still >= 12) || (it->still >= 45 && it->shots >= 2) || (fresh && e.kind == kFlyer && it->fall >= 8) || shot_flat)
            it->dead = true, it->ax = sx, it->ay = sy, it->dy = sy, it->dsize = size;
    }
    std::erase_if(g_small, [&](const Small& s) { return vb > s.vb + 30; });
    std::erase_if(es, [&](const Enemy& e) {
        return small_kind(e) && std::any_of(g_small.begin(), g_small.end(), [&](const Small& s) { return s.obj == e.obj && s.dead; });
    });
}
// The depth buffer's units for one of camera space: its whole range (24 bits of w) over the far clip distance, which
// the game sets for each stage -- the float at 0x27B490 (fn 0x3B7F0 from the table at 0x16EB54: 3000 for most
// stages, 20000 for stages 1 and 4, the ones out in the open; a stage's script can change it, fn 0x3B810), read by
// the projection's set-up (fn 0x3B840, which also sets the focal length at 0x27A148).
// (It was one number, 5335, measured in a stage with 3000 -- 5592 less the few percent a zombie's front is nearer
// than its hips. In Chapter 1's open ground and the other 20000 stage a unit is 839: every zombie there read as six
// times nearer than it is, "covered", and was left alone until it came within 24 units, where its points fell
// under the overlay cutoff below and nothing was known of it -- Harry: "it wont shoot them until they get close",
// of the axe, fat and heavyweight zombies and the ones climbing out of Chapter 1's window; his F9 captures of each
// have the AI's first aim at a zombie 22 to 23 units away, and its draws at 800-odd depth units a unit.)
float depth_per_unit() {
    const float far = rdf32(0x0027B490);
    return far >= 500.0f && far <= 200000.0f ? 16777215.0f / far : 5592.4f;
}
struct Sight { float covered[3] = {0, 0, 0}, shown[3] = {0, 0, 0}; int n[3] = {0, 0, 0}; float lo = 1e30f, hi = 0, ref = 0, clo = 1e30f, chi = 0, hlo = 1e30f; unsigned long vb = 0, seen_vb = 0; };
std::vector<std::pair<uint32_t, Sight>> g_sight;
// (A zombie whose health has just gone down is being hit, so it can be hit: in view for the next 5 s whatever the
// depths say -- one coming out of a doorway read as hidden for 20 s while the other player shot it; Harry: "the AI
// does not recognise this enemy".)
struct Hurt { uint32_t obj; int hp; unsigned long until, vb; };
std::vector<Hurt> g_hurt;
int g_hidden_n = 0;  // (for the debug readout)
void probe_depths(std::vector<Enemy>& es) {
    namespace glb = gpu::pgraph::glb;
    const float f = rdf32(kFocal), per_unit = depth_per_unit();
    const unsigned long vb = g_vblanks.load(std::memory_order_relaxed);
    // The answers to an earlier vblank's points.
    {
        std::vector<std::pair<uint32_t, Sight>> got;
        for (const glb::DepthProbe& r : glb::ai_depth_results()) {
            if (r.depth < 0) continue;
            auto it = std::find_if(got.begin(), got.end(), [&](const auto& x) { return x.first == r.key; });
            if (it == got.end()) got.push_back({r.key, Sight{}}), it = got.end() - 1;
            const float w = r.depth * 16777215.0f;
            const int k = r.patch & 4 ? 2 : r.patch & 1;  // (chest, head, hips)
            // (A zombie's own front is up to a few units nearer than its hips: 4 units either way. With the one
            // number for a unit, 3 of those came to 3.8 to 4.7 real ones at the distances zombies are shot from.)
            const float margin = (r.patch & 2 ? 1.5f : 4.0f) * per_unit;
            // (Nearer than 3.75 units: the shells, lives and other panels and overlays, drawn into the same buffer --
            // nothing is known of what's behind them. In Harry's capture of a 20000 stage theirs are 84 to 504, so
            // the cutoff goes by the unit there too: 20000 would be 24 units.)
            if (w < std::min(20000.0f, 3.75f * per_unit)) continue;
            // (The answer is to a picture drawn a few vblanks after the points were asked for, and a zombie running
            // in has come nearer by then: its own body read as cover, up to 7 units in front of where it had been.
            // So what's drawn anywhere between where it was and where it is now is the zombie itself. From a run of
            // Chapter 1's five that rush in after "Let's keep going!": one 58.0 away, asked for at 62.0, drawn at
            // 55.0 to 56.1 -- "hidden", as were two more of them, till they stood in front of the player.)
            float near_ref = r.ref, far_ref = r.ref;
            if (!(r.patch & 2))
                if (const auto e = std::find_if(es.begin(), es.end(), [&](const Enemy& x) { return x.obj == r.key && x.kind == kZombie; }); e != es.end())
                    near_ref = std::min(r.ref, -e->z * per_unit), far_ref = std::max(r.ref, -e->z * per_unit);
            ++it->second.n[k];
            it->second.lo = std::min(it->second.lo, w), it->second.hi = std::max(it->second.hi, w), it->second.ref = near_ref;
            if (w < near_ref - margin) {
                it->second.covered[k] += 1;
                if (k == 0) it->second.clo = std::min(it->second.clo, w), it->second.chi = std::max(it->second.chi, w);
                if (k == 2) it->second.hlo = std::min(it->second.hlo, w);
            }
            else if (w <= far_ref + margin) it->second.shown[k] += 1;
        }
        for (auto& gt : got) {
            gt.second.vb = vb;
            auto it = std::find_if(g_sight.begin(), g_sight.end(), [&](const auto& x) { return x.first == gt.first; });
            if (it == g_sight.end()) gt.second.seen_vb = vb, g_sight.push_back(gt);
            else gt.second.seen_vb = it->second.seen_vb, it->second = gt.second;
        }
        std::erase_if(g_sight, [&](const auto& x) { return vb > x.second.vb + 20; });
    }
    static const bool trace = std::getenv("HOTD3_TRACE_AI_DEPTH") != nullptr;  // (development)
    std::vector<glb::DepthProbe> want;
    for (Enemy& e : es) {
        const auto it = std::find_if(g_sight.begin(), g_sight.end(), [&](const auto& x) { return x.first == e.obj; });
        if (e.kind == kZombie) {
            if (it != g_sight.end() && it->second.n[0] >= 6 && it->second.n[1] >= 3) {
                const Sight& s = it->second;
                const float c0 = s.covered[0] / float(s.n[0]), c1 = s.covered[1] / float(s.n[1]);
                const float s0 = s.shown[0] / float(s.n[0]), s1 = s.shown[1] / float(s.n[1]);
                // (A mesh's wires cover a third or more of what's behind it; a fallen zombie lies low, its
                // "head" point above it, so only the first patch counts.)
                // (A zombie climbing up at a camera looking down on it -- Chapter 3's scaffold -- has its body well
                // in front of its point, so its own chest reads as cover: some 7 units nearer, at depths that vary
                // over the patch as a body's do; a beam or wall in front is flat, one depth over the patch. Harry's
                // trace: covered at 14.7..21 for 21.7, against a beam at 12.0..12.2 for 38.7.)
                const bool own_body = !e.fallen && c0 >= 0.3f && s.chi > s.clo && s.ref - s.clo <= 9.0f * per_unit &&
                                      s.chi - s.clo >= 1.5f * per_unit;
                const bool chest = (c0 < 0.3f && s0 >= 0.2f) || own_body, head = !e.fallen && c1 < 0.3f && s1 >= 0.2f;
                // (One crawling along the floor is all below its chest and head points: those look past it at the
                // floor and wall behind, neither covered nor there, and it was left as hidden -- Chapter 2's dark
                // room, three crawlers 37 to 43 away in the torch's light, one of them left for 2 s with the floor
                // 45 to 51 away at its points. Its hips point is on it: in view by that, and aimed at there.)
                // (Coming head first its shoulders are in front of its hips, up to 7 units nearer -- 31.8 to 35.4 for
                // one 39 to 42 away, the floor behind at 51.7. So with nothing over its chest and head points, what's
                // at its hips or up to 9 units in front of them is the crawler.)
                const float c2 = s.n[2] ? s.covered[2] / float(s.n[2]) : 1.0f, s2 = s.n[2] ? s.shown[2] / float(s.n[2]) : 0.0f;
                const bool low = !e.fallen && !chest && !head && s.n[2] >= 5 && c0 < 0.3f && c1 < 0.3f &&
                                 ((c2 < 0.3f && s2 >= 0.5f) || (c2 + s2 >= 0.5f && s.ref - s.hlo <= 9.0f * per_unit));
                // (Out of sight for a fifth of a second before it's left: a flash or a hit's blood over it for a
                // frame isn't a wall.)
                if (chest || head || low) it->second.seen_vb = vb;
                e.hidden = !chest && !head && !low && vb > it->second.seen_vb + 12;
                {
                    auto h = std::find_if(g_hurt.begin(), g_hurt.end(), [&](const Hurt& x) { return x.obj == e.obj; });
                    if (h == g_hurt.end()) g_hurt.push_back({e.obj, int(e.hp), 0, vb}), h = g_hurt.end() - 1;
                    if (int(e.hp) < h->hp) h->until = vb + 300;
                    h->hp = int(e.hp), h->vb = vb;
                    if (vb < h->until) e.hidden = false;
                }
                e.part = low ? 3 : chest && !head && !e.fallen && c1 >= 0.3f ? 1 : head && !chest ? 2 : 0;
                // (A RESCUE! event's zombies hold the survivor, who is drawn in front of them: what covers them is
                // the survivor, not a wall -- Chapter 1's Lisa hid all three, "ZOMBIES: 0 (+3 hidden)". One over the
                // survivor's drawing is in view; aimed at whichever of its chest and head is less covered.)
                // (And while a rescue is being made, none is hidden at all: the event's zombies stand in the open by
                // the survivor, and in Chapter 2's factory rescue both read as covered though nothing was in front of
                // them, and the AI never fired -- Harry: "in the RESCUE! event, G does not shoot here".)
                // (And with the other player out too: Chapter 4's scientist on the floor, the two zombies standing
                // over him with their chests above his drawing, both read as covered and the AI waited till it was
                // hit -- Harry: "the AI didnt attack here". So none is hidden while the survivor is in view.)
                if (e.hidden && g_surv_vb && vb < g_surv_vb + 30) e.hidden = false, e.part = e.fallen ? 0 : c1 < c0 ? 2 : 1;
                if (trace && vb % 20 == 0)
                    std::fprintf(stderr, "[aidepth] vb %lu obj %08x at %.0f,%.0f z %.2f hp %d chest covered %.2f shown %.2f head covered %.2f shown %.2f depth %.1f..%.1f for %.1f -> %s hips %.2f %.2f from %.1f\n", vb,
                                 e.obj, 320 + f * e.x / -e.z, 240 - f * (e.y + kChest) / -e.z, e.z, e.hp, c0, s0, c1, s1, s.lo / per_unit, s.hi / per_unit, s.ref / per_unit, e.hidden ? "hidden" : e.part == 3 ? "hips only" : e.part == 2 ? "head only" : e.part == 1 ? "chest only" : "in view", c2, s2, s.hlo / per_unit);
            }
            else if (trace && vb % 20 == 0)
                std::fprintf(stderr, "[aidepth] vb %lu obj %08x at %.0f,%.0f z %.2f hp %d: no depth answer yet (%d/%d points)\n", vb, e.obj,
                             320 + f * e.x / -e.z, 240 - f * (e.y + kChest) / -e.z, e.z, int(e.hp),
                             it != g_sight.end() ? it->second.n[0] : -1, it != g_sight.end() ? it->second.n[1] : -1);
            if (want.size() + 34 > 250) continue;
            const float sx = 320 + f * e.x / -e.z, cp = std::max(8.0f, f * kChest / -e.z), ref = -e.z * per_unit;
            const float cy = 240 - f * (e.y + (e.fallen ? 0.0f : kChest)) / -e.z, hy = 240 - f * (e.y + kHead) / -e.z;
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i)
                    want.push_back({e.obj, sx + (float(i) - 1.5f) * 0.2f * cp, cy + (float(j) - 1.5f) * 0.2f * cp, -1.0f, 0, ref});
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) want.push_back({e.obj, sx + float(i) * 0.12f * cp, hy + float(j) * 0.12f * cp, -1.0f, 1, ref});
            if (!e.fallen) {
                const float py = 240 - f * e.y / -e.z;
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) want.push_back({e.obj, sx + float(i) * 0.12f * cp, py + float(j) * 0.12f * cp, -1.0f, 4, ref});
            }
        } else if (e.w > 0 && e.kind != kOnce && e.kind != kSpit && e.kind != kMark && e.kind != kCorpse && e.kind != kHand && !wheel_part(e.kind)) {
            // Found by its draws (a boss's weak point, a claw, a bird...): covered at most of the points round its
            // middle (Harry: it "tried to shoot the boss's weakpoint thru the wall").
            if (it != g_sight.end() && it->second.n[0] >= 4) {
                if (it->second.covered[0] / float(it->second.n[0]) < 0.6f) it->second.seen_vb = vb;
                e.hidden = vb > it->second.seen_vb + 12;
                if (trace && vb % 20 == 0)
                    std::fprintf(stderr, "[aidepth] vb %lu part %08x kind %d covered %.2f -> %s\n", vb, e.obj, int(e.kind),
                                 it->second.covered[0] / float(it->second.n[0]), e.hidden ? "hidden" : "in view");
            }
            if (want.size() + 9 > 250) continue;
            const float sx = 320 + f * e.x / -e.z, sy = 240 - f * e.y / -e.z, sp = std::clamp(f * 3.0f / -e.z * 0.12f, 2.0f, 14.0f);
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) want.push_back({e.obj, sx + float(i) * sp, sy + float(j) * sp, -1.0f, 2, e.w});
        }
    }
    std::erase_if(g_hurt, [&](const Hurt& x) { return vb > x.vb + 60; });
    g_hidden_n = int(std::count_if(es.begin(), es.end(), [](const Enemy& e) { return e.hidden; }));
    glb::ai_depth_probe(std::move(want));
}
}  // namespace

// Once per vblank (hooks.cpp per_vblank).
void tick() {
    gpu::pgraph::glb::set_ai_active(both_mode() || player() >= 0);
    if (both_mode()) {
        const int starts = both_starts();
        std::vector<Enemy> es = enemies();
        note_boss(es);
        drop_dead_small(es);
        probe_depths(es);
        side_tick(0, starts & 1, es, g_st[1].target);
        side_tick(1, starts & 2, es, g_st[0].target);
        return;
    }
    bool start = false;
    const int p = choose_side(start);
    if (p < 0) return;
    if (in_game(p)) g_last_side.store(p, std::memory_order_relaxed);
    std::vector<Enemy> es = enemies();
    note_boss(es);
    drop_dead_small(es);
    probe_depths(es);
    side_tick(p, start, es, 0);
}

namespace {
// The Debug page's "AI readout" (Harry: "add ai information to the debug mode settings, that displays on the screen
// when playing"): each side's state as of its last vblank, for the overlay in the top left corner.
struct DebugInfo {
    bool on = false, boss = false;
    int level = 0;
    const char* what = "";  // what it's doing
    int kind = -1;          // its target's kind (-1 none)
    uint32_t target = 0;
    int enemies = 0, shells = 0;
    float ax = 0, ay = 0, tx = 0, ty = 0;
    std::deque<unsigned long> shots;  // vblanks of its shots in the last 2 s
};
std::mutex g_dbg_m;
DebugInfo g_dbg[2];
void note_debug(int p, const char* what, int kind, uint32_t target, int enemies, int shells, float ax, float ay, float tx, float ty, bool shot) {
    std::lock_guard lk(g_dbg_m);
    DebugInfo& d = g_dbg[p & 1];
    d.on = true, d.what = what, d.kind = kind, d.target = target, d.enemies = enemies, d.shells = shells;
    d.ax = ax, d.ay = ay, d.tx = tx, d.ty = ty;
    const unsigned long vb = g_vblanks.load(std::memory_order_relaxed);
    d.level = level(p), d.boss = vb < g_boss_until;
    if (shot) d.shots.push_back(vb);
    while (!d.shots.empty() && d.shots.front() + 120 < vb) d.shots.pop_front();
}

void side_tick(int p, bool start, std::vector<Enemy> es, uint32_t other_target) {
    State& g = g_st[p];
    if (!(forced_side() >= 0 ? player_in_game(p) : in_game(p))) {
        io::set_ai_gun(p, true, 320, 240, false, false, start);
        g = State{};
        note_debug(p, "not playing", -1, 0, 0, 0, 320, 240, 0, 0, false);
        return;
    }
    const int shells = rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride);
    // Reload: the pump, when empty (or now and then with 1-2 left between targets).
    if (g.reload > 0) {
        --g.reload;
        io::set_ai_gun(p, true, g.ax, g.ay, false, g.reload > 4 && g.reload < 10);  // (a pump of the shotgun)
        note_debug(p, "reloading", -1, 0, int(es.size()), shells, g.ax, g.ay, 0, 0, false);
        return;
    }
    const float f = rdf32(kFocal);
    // HOTD3_AI_DUMP=file (development): every 2nd vblank, each enemy object's first 0x240 bytes.
    static FILE* const dump = [] { const char* e = std::getenv("HOTD3_AI_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
    if (dump) {
        static uint32_t n = 0;
        if (!(++n & 1))
            for (const Enemy& e : es) {
                if (!in_ram(e.obj, 0x240)) continue;
                const uint32_t head[2] = {n | (e.obj == g.target ? 0x80000000u : 0), e.obj};
                std::fwrite(head, 4, 2, dump);
                std::fwrite(host_ptr(e.obj), 1, 0x240, dump);
            }
    }
    // The dead aren't targets: an enemy whose health was seen above 0 and is now at 0 or below is only playing
    // its death animation. (One never seen above 0 may be something whose +0x140 isn't health: left alone.)
    std::erase_if(g_spent, [](const Spent& x) { return g_vblanks.load() - x.vb > 420; });  // (7 s: it can be hurt again)
    // What's out of sight waits (probe_depths), and nothing is shot while this side's shells are off the screen:
    // a cutscene, HOLD YOUR FIRE (Harry: "it starts trying to shoot it in the cutscene").
    // (Kept from the whole list, before anything is left out of it: the side being rescued has its list emptied
    // every frame, which forgot them all, and the rescuer then took each zombie that fell for a new target, never
    // seen alive -- Harry: "the ai still tries to shoot the fallen zombie ... it should be changing target the
    // moment the zombie is no longer in its active state".)
    static std::vector<uint32_t> had_health;
    std::erase_if(had_health, [&](uint32_t o) {
        return std::none_of(es.begin(), es.end(), [&](const Enemy& e) { return e.obj == o; });
    });
    for (const Enemy& e : es)
        if (e.kind == kZombie && e.hp > 0 && std::find(had_health.begin(), had_health.end(), e.obj) == had_health.end()) had_health.push_back(e.obj);
    std::erase_if(es, [](const Enemy& e) { return e.hidden; });
    if (shells > 0 && !gpu::pgraph::glb::shells_shown(p)) es.clear();
    bool rescue_wait = false;
    // (A RESCUE! event's zombies can't be hurt till its word has come and gone: nothing is shot from the survivor's
    // first showing till then, or 5 s at most -- Harry: "the AI always shoots one shot at the zombie before the
    // RESCUE! text even appears, but the zombies are invincible until the RESCUE! text appears and disappears".)
    {
        static unsigned long scene_vb[2] = {0, 0}, seen_vb[2] = {0, 0};
        static bool word[2] = {false, false}, open[2] = {true, true};
        const unsigned long vbn = g_vblanks.load(std::memory_order_relaxed);
        const bool surv = g_surv_vb && vbn < g_surv_vb + 30, text = gpu::pgraph::glb::rescue_text_shown();
        if (surv && vbn > seen_vb[p] + 300) scene_vb[p] = vbn, word[p] = false, open[p] = false;  // (a new event)
        if (surv) seen_vb[p] = vbn;
        if (text) word[p] = true;
        if ((word[p] && !text) || vbn > scene_vb[p] + 300 || !surv) open[p] = true;
        static bool was[2] = {false, false};  // (development)
        if (const bool h = !open[p] || (text && surv); h != was[p]) was[p] = h, std::fprintf(stderr, "[ai] p%d rescue hold %d at vb %lu (word %d, %zu enemies)\n", p + 1, int(h), vbn, int(word[p]), es.size());
        rescue_wait = !open[p] || (text && surv);
        if (rescue_wait) es.clear();
        if (rescuing(p) && vbn % 60 == 0)  // (development: what it sees through a rescue)
            std::fprintf(stderr, "[ai] p%d rescue: %zu targets, %d hidden, survivor seen %lu vblanks ago\n", p + 1, es.size(), g_hidden_n, g_surv_vb ? vbn - g_surv_vb : 0ul);
    }
    // Fallen ones (Harry: shooting a zombie that has fallen, before it fades, speeds the game up for a better
    // chapter rank): the AI goes for some of them -- 25% of the fallen at level 1, 50% at level 2, 75% at level 3,
    // all from level 4 (Harry) -- decided once for each, and only when nothing standing is left to shoot.
    static const bool shoot_dead = std::getenv("HOTD3_AI_SHOOT_DEAD") != nullptr;  // (development: all of them)
    static std::vector<std::pair<uint32_t, bool>> fallen[2];
    std::erase_if(fallen[p], [&](const auto& x) { return std::none_of(es.begin(), es.end(), [&](const Enemy& e) { return e.obj == x.first; }); });
    for (Enemy& e : es) {
        if (e.kind != kZombie || e.hp > 0 || std::find(had_health.begin(), had_health.end(), e.obj) == had_health.end()) continue;
        e.fallen = true;
        auto it = std::find_if(fallen[p].begin(), fallen[p].end(), [&](const auto& x) { return x.first == e.obj; });
        if (it == fallen[p].end()) {
            const int lv = level(p);
            // (None while it makes a rescue: every shot is for the ones still standing by the other player -- Harry:
            // "in the rescue event ... make the chance of the AI clearing fallen zombies to 0".)
            const float chance = shoot_dead ? 1.0f : rescuing(p) ? 0.0f : lv <= 1 ? 0.25f : lv == 2 ? 0.5f : lv == 3 ? 0.75f : 1.0f;
            fallen[p].push_back({e.obj, uni(0, 1) < chance});
            it = fallen[p].end() - 1;
        }
        e.shoot = it->second && (shoot_dead || !rescuing(p));
    }
    std::erase_if(es, [&](const Enemy& e) { return e.fallen && !e.shoot; });
    {  // (Shots that didn't hurt: see g_proofed.)
        const unsigned long vbp = g_vblanks.load(std::memory_order_relaxed);
        for (auto it = g_proof_shots.begin(); it != g_proof_shots.end();) {
            if (vbp < it->vb + 20) { ++it; continue; }
            const auto e = std::find_if(es.begin(), es.end(), [&](const Enemy& x) { return x.obj == it->obj; });
            if (static const bool tr = std::getenv("HOTD3_TRACE_AI_DEPTH") != nullptr; tr && e != es.end())
                std::fprintf(stderr, "[aidepth] vb %lu p%d shot at %08x: hp %d -> %d\n", vbp, p + 1, it->obj, int(it->hp), int(e->hp));
            if (e != es.end() && e->hp > 0) {
                auto q = std::find_if(g_proofed.begin(), g_proofed.end(), [&](const Proofed& x) { return x.obj == it->obj; });
                if (q == g_proofed.end()) g_proofed.push_back({it->obj, 0, 0, 0, 0, 0, false}), q = g_proofed.end() - 1;
                if (e->hp < it->hp) q->n = 0, q->resting = false;
                // (Not in a rescue: there a miss or two at the zombie by the survivor must not put it off limits
                // for 5 s -- Harry: "now it wont attack the zombie closest to the player sometimes"; his log had
                // "holds fire ... (hp 640)" in the middle of one.)
                else if (rescuing(p)) q->n = 0, q->resting = false;
                else if (!q->resting && ++q->n >= 3) q->resting = true, q->until = vbp + 300, q->x = e->x, q->y = e->y, q->z = e->z, q->n = 0,
                    std::fprintf(stderr, "[ai] p%d holds fire at %08x: 3 shots didn't hurt it (hp %d)\n", p + 1, e->obj, e->hp);
            }
            it = g_proof_shots.erase(it);
        }
        if (!es.empty())  // (not by a side whose list is emptied: the one being rescued)
            std::erase_if(g_proofed, [&](const Proofed& q) { return std::none_of(es.begin(), es.end(), [&](const Enemy& e) { return e.obj == q.obj; }); });
        for (Proofed& q : g_proofed)
            if (q.resting) {
                const auto e = std::find_if(es.begin(), es.end(), [&](const Enemy& x) { return x.obj == q.obj; });
                // (Walking again: its point gone 0.4 across the floor from where it lay -- a camera turn moves it too,
                // which only ends the wait early.) Or up or down: a zombie climbing over a rock (Chapter 1's way out,
                // the ONE WAY sign) took 3 shots that didn't hurt it (most likely the rock took them), then kept still across the floor as it climbed,
                // and was left alone until it attacked -- Harry: "it only starts shooting them up close".
                if (vbp >= q.until || (e != es.end() && std::hypot(e->x - q.x, e->y - q.y, e->z - q.z) > 0.4f)) q.resting = false;
            }
        if (!rescuing(p))
            std::erase_if(es, [&](const Enemy& e) { return std::any_of(g_proofed.begin(), g_proofed.end(), [&](const Proofed& q) { return q.obj == e.obj && q.resting; }); });
    }
    // The target (Harry): first the enemies about to attack -- the ones close up -- then the ones on this
    // player's own side of the screen (Player 1 the left, Player 2 the right), the nearest first. With the AI on
    // both sides, each would rather take one the other isn't shooting at. The target is kept while it's there,
    // unless something about to attack turns up while it isn't.
    // The tree boss's fight (its skulls drawn), and whether all its arms' claws are pulling back (or none is up).
    // (All through the fight, its skulls on the screen or not -- Harry: keep shooting the claws "until the skulls
    // are shown on screen again".)
    // (Its skulls are open to a shot unless a claw is out coming at the player: telling "pulling back" from the
    // claws' size alone held the skulls back nearly all the time -- Harry: "it barely targets the skull in the
    // middle".)
    const bool arms_back = std::none_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kApproach && !e.orb && e.coming; });
    // (And a skull still to shoot: then not the claws resting in their place -- Harry: "instead of targetting the
    // skulls when the boss is resting, itll randomly start targetting the claws when its in their idle position".)
    float skx = 0, sky = 0, skn = 0;  // the middle of the skulls on the screen
    for (const Enemy& e : es)
        if (e.kind == kOnce) skx += 320 + f * e.x / -e.z, sky += 240 - f * e.y / -e.z, skn += 1;
    if (skn > 0) skx /= skn, sky /= skn;
    // (A skull that's shot pukes, and takes no more hits till it's done -- Harry: "thats why it needs to shoot the
    // other skulls". They overlap, so the ones right around it are left too, or the next shot hit the same one.
    // When all have been shot of late, the ones shot longest ago come round again.)
    const auto spent_at = [&](const Enemy& e, unsigned long newer) {
        const float dx = 320 + f * e.x / -e.z - skx, dy = 240 - f * e.y / -e.z - sky;
        return std::any_of(g_spent.begin(), g_spent.end(), [&](const Spent& x) {
            return x.vb >= newer && std::fabs(x.dx - dx) < 18.0f && std::fabs(x.dy - dy) < 18.0f;
        });
    };
    unsigned long newer = 0;
    {
        const unsigned long now = g_vblanks.load(std::memory_order_relaxed);
        for (unsigned long back : {420ul, 180ul, 90ul}) {
            newer = now > back ? now - back : 0;
            if (std::any_of(es.begin(), es.end(), [&](const Enemy& e) { return e.kind == kOnce && !spent_at(e, newer); })) break;
        }
    }
    const auto spent = [&](const Enemy& e) { return spent_at(e, newer); };
    const float red0 = gpu::pgraph::glb::boss_red();
    const bool called_off = red0 >= 0.0f && red0 < 0.03f;
    // (For the sloth boss an empty meter may not be drawn at all: none read while the bar is up is an empty one, or
    // its first step up wasn't seen as a rise and a shot went -- Harry: "it still shoots one bullet the moment the
    // orange bar starts filling after the boss comes out of its stunned animation".)
    const float red = red0 < 0.0f && gpu::pgraph::glb::boss_bar_shown() ? 0.0f : red0;
    // (The Wheel of Fate from his 5th phase on: his green health bar at 43% or less -- Harry: "You can tell if its in
    // the 5th phase if it is below 43% health". Or his orbs or starbursts seen.)
    const float green = gpu::pgraph::glb::boss_green();
    const bool late_green = (green >= 0.0f && green <= 0.44f) || g_wheel_late;
    // (Empty, for the sloth boss: nothing left of it at all. A sliver is not empty -- each hit takes 0.12 of it, so a
    // full one is left at 0.02 to 0.03 after eight, and one more hit is needed for the stun: taken for empty, the AI
    // stopped there and aimed at the mark for 6 s without a shot, till the boss struck -- Harry: "the ai will stop
    // shooting chapter 2's boss's weakpoint when the orange BOSS meter gets to a low amount"; in his log the meter
    // sat at 0.029 for 600 vblanks, and at 0.025 another time; in runs here it was left at 0.024, 0.010 and 0.009
    // too. A stunned boss's reads 0.000, and its first step back up is 0.020.)
    const bool red_empty = red >= 0.0f && red < 0.001f;  // (Harry: "make it stop shooting at something like 0.1%?")
    static unsigned long red_empty_vb = 0;  // (and it counts as just up from empty for a third of a second)
    if (red_empty) red_empty_vb = g_vblanks.load(std::memory_order_relaxed);
    // (Not at nine tenths: till it has stopped rising, a tenth of a second since its last step up -- Harry: "sometimes
    // it still shoots 1 bullet on the weakpoint before the orange bar fills up".)
    static float red_prev = -1.0f;
    static unsigned long red_step_vb = 0;
    if (red >= 0.0f && red_prev >= 0.0f && red > red_prev + 0.0005f) red_step_vb = g_vblanks.load(std::memory_order_relaxed);
    red_prev = red;
    const bool red_climbing = g_vblanks.load(std::memory_order_relaxed) < red_step_vb + 6;
    const bool red_fresh = g_vblanks.load(std::memory_order_relaxed) < red_empty_vb + 20;
    // (The sloth boss can't be hurt while the meter fills: no shots at its mark till it has stopped rising -- Harry:
    // "As it is filling up you CANNOT deal damage to it. When it fills up, then you can start attacking it".)
    static float red_was = -1.0f;
    static unsigned long red_rise_vb = 0;
    {
        const unsigned long vbn = g_vblanks.load(std::memory_order_relaxed);
        if (red >= 0.0f && red_was >= 0.0f && red > red_was + 0.0005f) red_rise_vb = vbn;
        red_was = red;
    }
    // (Any rise at all, and for a third of a second after: it starts slowly -- Harry: "it kept shooting one bullet
    // the moment the Orange BOSS bar started to fill up".)
    const bool red_rising = g_vblanks.load(std::memory_order_relaxed) < red_rise_vb + 20;
    // (Nor while it's empty after a stun -- "after stunning it you must wait for the orange bar to fill back up".
    // Except from the start of the fight and from each fall of corpses, till the next stun: no waiting at all then
    // -- "at the start of the boss fight, you can start shooting the weak point right away ... same goes for after
    // the first wave of falling corpses"; "it should instantly start attacking it at the beginning".)
    // (After the second fall of corpses the boss idles and then lunges, over and over: Harry's account.)
    static bool mark_free = false, mark_armed = false;
    static unsigned long mark_bar_vb = 0, corpse_vb = 0;
    static int corpse_waves = 0;
    {
        const unsigned long vbn = g_vblanks.load(std::memory_order_relaxed);
        const bool bar = gpu::pgraph::glb::boss_bar_shown();
        if (bar && vbn > mark_bar_vb + 300) mark_free = true, mark_armed = false, corpse_waves = 0;  // (the bar has just come up)
        if (bar) mark_bar_vb = vbn;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kCorpse; })) {
            if (vbn > corpse_vb + 600) ++corpse_waves;
            corpse_vb = vbn, mark_free = true, mark_armed = false;
        }
        if (mark_free && red > 0.3f) mark_armed = true;
        if (mark_free && mark_armed && red_empty) mark_free = false;  // (the first stun since)
    }
    const bool lunging = corpse_waves >= 2;
    const bool mark_seen = std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kMark; });
    // (The hand to shoot while it idles: "always the top left of its arm from the players perspective".)
    uint32_t idle_hand = 0;
    // (Not while it's still shaking the room, as the view comes back down from the corpses: from 2 s after its hands
    // are back in the picture -- Harry: "it attacks the boss whilst its shaking the room"; "it should start shooting
    // the boss after it stops shaking the room". After the first fall it's the mark that's waited for, as he does.)
    static unsigned long hands_since = 0;
    {
        const unsigned long vbn = g_vblanks.load(std::memory_order_relaxed);
        if (vbn < corpse_vb + 30) hands_since = 0;
        else if (!hands_since && std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kHand; })) hands_since = vbn;
    }
    const bool settled = hands_since && g_vblanks.load(std::memory_order_relaxed) > hands_since + 120;
    if (lunging && hands_since && !mark_seen && !red_rising && red >= 0.0f && red < 0.03f && gpu::pgraph::glb::boss_bar_shown())
        g_sloth_idle_vb = g_vblanks.load(std::memory_order_relaxed);
    if (lunging && settled && !mark_seen && !red_rising && red >= 0.0f && red < 0.03f) {
        float bestk = 1e9f;
        for (const Enemy& e : es)
            if (e.kind == kHand)
                if (const float k = (320 + f * e.x / -e.z) + (240 - f * e.y / -e.z); k < bestk) bestk = k, idle_hand = e.obj;
    }
    // (In the last part, as it lunges: 0.4 s from its mark showing to the first shot -- Harry: "the moment it lunges
    // and shows the weak point, make it have a delay of 0.4 seconds before shooting its weakpoint".)
    static unsigned long mark_since = 0;
    if (!mark_seen) mark_since = 0;
    else if (!mark_since) mark_since = g_vblanks.load(std::memory_order_relaxed);
    const bool lunge_wait = lunging && mark_seen && g_vblanks.load(std::memory_order_relaxed) < mark_since + 24;
    if (lunging && mark_seen && gpu::pgraph::glb::boss_bar_shown()) g_sloth_lunge_vb = g_vblanks.load(std::memory_order_relaxed);
    // (A mark that has just come up waits for the bar whatever the meter reads at that moment: till the meter has
    // been seen to rise and stop, or 1.5 s -- in Harry's video the shot went on the very frame the mark showed, the
    // bar a few hundredths full; "still shoots 1 bullet for whatever reason".)
    static bool mark_ready = false, climb_seen = false;
    if (!mark_seen) mark_ready = climb_seen = false;
    else {
        if (red_climbing) climb_seen = true;
        // (Or the meter already full and still as the mark comes up -- the lunges of the last part, where it filled
        // while the boss idled and the mark shows for little over a second: in Harry's log the mark was up for 88
        // and 69 frames with the meter at 1.0 and no shot went; "just stopped shooting ... when it lunges".)
        if ((climb_seen && !red_climbing) || (red >= 0.9f && !red_climbing) || g_vblanks.load(std::memory_order_relaxed) > mark_since + 90) mark_ready = true;
    }
    // (And a meter that reads empty with the mark still up three quarters of a second on is no stun -- a stunned
    // boss's mark goes on the very frame the meter empties -- but a remainder too thin to read: shot as well.)
    static unsigned long empty_mark_since = 0;
    if (!(red_empty && mark_seen)) empty_mark_since = 0;
    else if (!empty_mark_since) empty_mark_since = g_vblanks.load(std::memory_order_relaxed);
    const bool sliver = empty_mark_since && g_vblanks.load(std::memory_order_relaxed) > empty_mark_since + 45;
    const bool mark_held = lunge_wait || (!mark_free && !mark_ready) || (!mark_free && !sliver && (red_climbing || (red_fresh && red < 0.9f) || red_empty));
    const bool claw_up = std::any_of(es.begin(), es.end(), [&](const Enemy& e) {
        if (e.kind != kApproach || !(e.coming || e.ground) || (!e.orb && called_off)) return false;
        const float sx = 320 + f * e.x / -e.z, sy = 240 - f * e.y / -e.z;
        return sx >= 0 && sx <= 640 && sy >= 0 && sy <= 480;
    });
    const bool only_coins = std::all_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kCoin; });
    const bool core_seen = std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kCore; });
    const auto cost = [&](const Enemy& e) {
        // (A zombie by its chest: up close, its hips are below the bottom of the screen.)
        const float sx = 320 + f * e.x / -e.z, sy = 240 - f * (e.y + (e.kind == kZombie && !e.fallen ? kChest : 0.0f)) / -e.z;
        if (sx < -40 || sx > 680 || sy < -60 || sy > 540) return 1e9f;  // (off the screen)
        // The tree boss (Harry): its skulls only while all its arms are pulling back; otherwise its claws, even
        // when not coming at the player ("if it isnt visible, just keep shooting the claw").
        // (The orbs on the ground, which the tentacles come out of: shot while they're there, coming or not -- it
        // flicked from one to the other as each stopped growing; Harry's video of the fight.)
        if (e.kind == kApproach && !e.coming && !e.ground) return 1e9f;  // (only while it comes at the player)
        // (Called off: the BOSS bar's red meter is empty, and the claws pull back -- Harry: "it keeps going for the
        // claws as they are retracting (only retracts when the BOSS meter goes to 0%)".)
        if (e.kind == kApproach && !e.orb && called_off) return 1e9f;
        if (e.kind == kApproach && (sx < 0 || sx > 640 || sy < 0 || sy > 480)) return 1e9f;
        // (Not the white stuff while a claw or a ground orb is there to shoot: small white bits fly about them, and
        // the aim went from the claw to those and back -- Harry: "the crosshair keeps jittering around".)
        if (e.kind == kSpit && claw_up) return 1e9f;
        if (e.kind == kOnce && !arms_back) return 1e9f;
        if (e.kind == kHand && e.obj != idle_hand) return 1e9f;
        if (e.kind == kCoin && !only_coins) return 1e9f;  // (a coin: only with nothing else on the screen)
        // The Wheel of Fate (Harry's notes on each phase): his lightning only once it's big, close to the player;
        // his shield orb, the charged orbs and the starbursts only while they come at the player. Else his chest.
        // (The lightning that runs round his ring is up to 210 px across, the one he throws 256 and more: Harry's
        // log and F9 captures -- "the AI sees the wheels lightning effect as a lightning attack".)
        if (e.kind == kBolt && e.size < 230.0f) return 1e9f;
        // (His charged orbs: while he charges them up they're small, 4 to 60 px; once he launches them they come at
        // the player 100 px and more -- Harry's log; "it tries to attack the lightning orbs before he launches them".)
        // (The ones hanging far back, 25 to 60 px, only when his chest isn't in view -- Harry: "only shoot the far
        // behind orbs if the bosses weak point is not shown".)
        const bool ball_rushing = e.kind == kBall && e.coming && e.size >= 90.0f;
        if (e.kind == kBall && !ball_rushing && (core_seen || e.size < 25.0f)) return 1e9f;
        if (e.kind == kStar && !e.coming && e.size < 110.0f) return 1e9f;
        // (While he charges them his chest is drawn, with up to 144 of them round his ring; once he lets them go he's
        // out of the picture behind them -- Harry's log and F9 capture: "it tries to attack" them while he charges.)
        if (e.kind == kStar && core_seen) return 1e9f;
        if (e.fallen) return 5000.0f - e.z;                           // (fallen: once nothing standing is left)
        if (e.kind == kOnce && spent(e))
            return 1e9f;  // (shot already: the next one)
        float c = -e.z;
        if (-e.z < kClose) c -= 1000.0f;                       // about to attack
        // In a RESCUE! event this player must save: the zombie nearest the survivor first.
        if (e.kind == kZombie && rescuing(p) && g_vblanks.load(std::memory_order_relaxed) < g_surv_vb + 30)
        {
            // (How near: from the survivor to the zombie's whole height on the screen, feet to head -- one
            // standing over a survivor on the floor has its feet by them, its chest well above.)
            const float fy = 240 - f * (e.y - 3.2f) / -e.z, hy = 240 - f * (e.y + kHead) / -e.z;
            const float ny = std::clamp(g_surv_y, std::min(fy, hy), std::max(fy, hy));
            c = std::hypot(sx - g_surv_x, ny - g_surv_y) - 3000.0f;
        }
        if (e.kind == kApproach && !e.coming) c += 200.0f;         // (a tree boss claw not coming: after the rest)
        if (e.kind == kOnce) c += 0.5f * std::hypot(sx - g.ax, sy - g.ay);  // (the skull next to the last: a sweep)
        if (e.kind == kTreeHead) c -= 400.0f;                      // the tree boss's head, once out: before the skulls
        if (e.kind == kCorpse) c -= 800.0f;                        // the sloth boss's falling corpses: before its mark
        if (e.kind == kSpit) c -= 600.0f;                          // what it spits: before the head
        if (e.kind == kBolt) c -= 2500.0f;                         // the Wheel of Fate's lightning, close: first
        if (ball_rushing || e.kind == kStar) c -= 2000.0f;         // (his orbs and starbursts: the nearest first)
        else if (e.kind == kBall) c -= 1000.0f;                    // (his orbs hanging back: after those rushing in)
        if (e.kind == kShield) c -= 1500.0f;                       // (his shield orb as he lunges)
        if ((p == 0) == (sx < 320)) c -= 25.0f;                 // on this player's side
        if (other_target && e.obj == other_target) c += 40.0f;  // the other AI's
        return c;
    };
    const Enemy* t = nullptr;
    // (A tree boss claw stays the target till it pulls back, not just while it grows: it used to drop it and
    // flick from claw to claw -- Harry: "very inaccurate and moves around a lot".)
    const auto keep_claw = [&](const Enemy& e) {
        const float sx = 320 + f * e.x / -e.z, sy = 240 - f * e.y / -e.z;
        return e.kind == kApproach && (e.ground || (!e.orb && !called_off && e.size > 95.0f)) && !e.going && sx > -40 && sx < 680 && sy > -60 && sy < 540;
    };
    for (const Enemy& e : es)
        if (e.obj == g.target && (cost(e) < 1e8f || keep_claw(e))) t = &e;
    const Enemy* best = nullptr;
    for (const Enemy& e : es)
        if (cost(e) < 1e8f && (!best || cost(e) < cost(*best))) best = &e;
    if (!t || (best && -best->z < kClose && -t->z >= kClose) || (t->fallen && best && !best->fallen) ||
        (best && best->kind == kTreeHead && t->kind != kTreeHead && t->kind != kSpit) || (best && best->kind == kSpit && t->kind != kSpit) ||
        // (In a rescue: over to a zombie clearly nearer the survivor.)
        (best && best != t && cost(*best) < -2000.0f && cost(*best) < cost(*t) - 40.0f) ||
        // (Off the Wheel of Fate's chest to what he throws, the moment it comes.)
        (best && t->kind == kCore && best->kind != kCore && wheel_part(best->kind)))
        t = best;
    // The Wheel of Fate's shield orb (Harry): while he charges it up, no shots and a reload; then shoot it as he
    // comes at the player with it ("stop shooting and reload the moment the boss charges up its defensive shield
    // before charging towards the player", "then begin shooting when it makes its way towards the player"). Coming:
    // the orb clearly bigger than its size once charged (its first half second over, eased in slowly).
    bool shield_wait = false;
    {
        // (Charging it up, the orb grows from nothing to its full size, then holds there; coming at the player, it
        // grows again -- Harry's log: 16 to 189 px, a still 189, then 199, 219, 233...; "the ai starts shooting at it
        // before it starts moving towards the player". So: a go once it's held still a third of a second, then
        // grows past that size by 8%.)
        static unsigned long shield_last[2] = {0, 0}, shield_go[2] = {0, 0}, shield_grew[2] = {0, 0};
        static float shield_base[2] = {0, 0}, shield_was[2] = {0, 0};
        static bool shield_settled[2] = {false, false};
        const unsigned long vbs = g_vblanks.load(std::memory_order_relaxed);
        const Enemy* sh = nullptr;
        for (const Enemy& e : es)
            if (e.kind == kShield && (!sh || e.size > sh->size)) sh = &e;
        if (sh) {
            if (vbs > shield_last[p] + 30)  // (a new one)
                shield_go[p] = 0, shield_settled[p] = false, shield_grew[p] = vbs, shield_was[p] = sh->size;
            shield_last[p] = vbs;
            if (sh->size > shield_was[p] * 1.015f) shield_grew[p] = vbs;
            shield_was[p] = sh->size;
            if (!shield_settled[p] && vbs >= shield_grew[p] + 20) shield_settled[p] = true, shield_base[p] = sh->size;
            if (!shield_go[p] && shield_settled[p] && sh->size > shield_base[p] * 1.08f) shield_go[p] = vbs;
            // (A small one, held at about 50 px, isn't his shield but the ball he charges his thrown lightning in,
            // in front of him: no wait then, his chest and the lightning as it comes -- Harry's log; "in this phase,
            // the ai should attack the weak spot, and only shoot the lightning when its close to the players".)
            const bool ball = shield_settled[p] && shield_base[p] < 110.0f;
            shield_wait = !shield_go[p] && !ball;
            if (ball) shield_go[p] = 0;
        }
        if (shield_wait) t = nullptr;
        else if (t && t->kind == kShield && !(sh && shield_go[p])) {
            t = nullptr;  // (not his shield yet: the next best)
            for (const Enemy& e : es)
                if (e.kind != kShield && cost(e) < 1e8f && (!t || cost(e) < cost(*t))) t = &e;
        }
    }
    {  // (Development: the Wheel of Fate's fight, a line every 6 vblanks in hotd3.log.)
        const unsigned long vbw = g_vblanks.load(std::memory_order_relaxed);
        static unsigned long star_vb = 0;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kStar; })) star_vb = vbw;
        g_wheel_final = star_vb && vbw < star_vb + 900;
        // (His last two phases -- the charged orbs, then the starbursts -- once either has been seen, till the
        // fight is over.)
        static unsigned long late_vb = 0;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kBall || e.kind == kStar; })) late_vb = vbw;
        if (gpu::pgraph::glb::boss_bar_shown() && late_vb) late_vb = std::max(late_vb, vbw > 300 ? vbw - 300 : 0ul);
        g_wheel_late = late_vb && vbw < late_vb + 600;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return wheel_part(e.kind) && e.kind != kCore; })) g_wheel_parts_vb = vbw;
        if (vbw % 6 == 0 && std::any_of(es.begin(), es.end(), [](const Enemy& e) { return wheel_part(e.kind); })) {
            std::string parts;
            for (const Enemy& e : es)
                if (wheel_part(e.kind)) {
                    static const char* const kW[] = {"core", "bolt", "orb", "shield", "star"};
                    const float sx = 320 + f * e.x / -e.z, sy = 240 - f * e.y / -e.z;
                    char b[96];
                    std::snprintf(b, sizeof b, " %s@%.0f,%.0f/%.0f%s%s", kW[e.kind - kCore], sx, sy, e.size, e.coming ? "c" : "", cost(e) < 1e8f ? "*" : "");
                    parts += b;
                }
            std::fprintf(stderr, "[wheel] vb %lu p%d final %d red %.2f green %.2f bar %d shieldwait %d tgt %s%s\n", vbw, p + 1, int(g_wheel_final), red, green, int(gpu::pgraph::glb::boss_bar_shown()), int(shield_wait), t ? (wheel_part(t->kind) ? "wheel" : "other") : "none", parts.c_str());
        }
    }
    // (Waiting on the sloth boss's bar: the time to reload -- Harry: "the moment the orange boss bar fills it should
    // reload", "reload when its preparing to lunge (when the orange bar is filling up)".)
    const bool sloth = std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kHand || e.kind == kMark; });
    if (sloth && gpu::pgraph::glb::boss_bar_shown()) g_sloth_vb = g_vblanks.load(std::memory_order_relaxed);
    if (tree_fight) {
        const unsigned long v = g_vblanks.load(std::memory_order_relaxed);
        g_tree_fight_vb = v;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kApproach && !e.orb && e.coming; })) g_tree_claw_vb = v;
        // (Its head out: seen for a second on end with its health under half (Harry: "do less than 50%") -- a frame of it lower down, while
        // the claws came, set G's head lines off; Harry: "it played when it shouldnt have, when the claws were coming".)
        static unsigned long head_from = 0, head_last = 0;
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kTreeHead; })) {
            if (!head_last || v > head_last + 15) head_from = v;
            head_last = v;
            const float green = gpu::pgraph::glb::boss_green();
            if (v >= head_from + 60 && green >= 0.0f && green < 0.5f) g_tree_head_vb = v;
        }
        if (std::any_of(es.begin(), es.end(), [](const Enemy& e) { return e.kind == kSpit; })) g_tree_spit_vb = v;
    }
    // (And whenever the boss is there with nothing to shoot: as it starts to shake the room, and as the view comes back
    // to it from the corpses -- Harry: "when the boss starts to shake the room the ai should reload", "and after the
    // camera returns back to the boss after clearing the falling corpses".)
    const bool wait_reload = sloth && shells < 6 && (!t || (t->kind == kMark && mark_held));
    // (Development: the sloth boss's fight, a line a vblank in hotd3.log.)
    const auto slog = [&](const char* what, bool trig) {
        if (!sloth || !gpu::pgraph::glb::boss_bar_shown()) return;
        std::fprintf(stderr, "[sloth] vb %lu p%d %s trig %d shells %d red0 %.3f red %.3f rise %d climb %d fresh %d free %d armed %d waves %d markseen %d ready %d held %d lw %d settled %d tk %d tgt %08x hold %d react %d gap %d n %zu\n",
                     g_vblanks.load(), p + 1, what, int(trig), shells, red0, red, int(red_rising), int(red_climbing), int(red_fresh), int(mark_free), int(mark_armed),
                     corpse_waves, int(mark_seen), int(mark_ready), int(mark_held), int(lunge_wait), int(settled), t ? int(t->kind) : -1, t ? t->obj : 0u, g.hold, g.react, g.gap, es.size());
    };
    // (And as a RESCUE! event begins, while nothing can be shot: a full gun for it -- Harry: "make the AI reload the
    // moment before the RESCUE! event, where the player that needs rescuing has the text HOLD YOUR FIRE!".)
    // (And with nothing to shoot for a third of a second, while its shells are on the screen: a full gun for what
    // comes next -- Harry: "a check to reload when there are no zombies on screen".)
    static int idle[2] = {0, 0};
    idle[p & 1] = !t && gpu::pgraph::glb::shells_shown(p) ? idle[p & 1] + 1 : 0;
    const bool idle_reload = idle[p & 1] >= 20 && shells < 6;
    // (Yukio, Chapter 5's mini boss, down and getting up, when no shot hurts him: a second after the AI stops shooting
    // at him, a reload -- Harry: "as soon as the AI stops shooting, after 1 second please make the AI reload".)
    static int down_for[2] = {0, 0};
    down_for[p & 1] = t && t->nofire ? down_for[p & 1] + 1 : 0;
    const bool yukio_reload = down_for[p & 1] >= 60 && shells < 6;
    if (shells == 0 || wait_reload || yukio_reload || (rescue_wait && shells < 6) || (shield_wait && shells < 6) || idle_reload || (!t && shells <= 2 && uni(0, 1) < 0.02f)) {
        g.reload = int(uni(16, 26));
        g.target = 0;
        g.hold = 0;
        slog("reload", false);
        return;
    }
    if (!t) slog("none", false);
    // (A trigger pull cut short by its target going is over: what was left of it went off at the next target the
    // moment it showed -- the sloth boss's mark coming back after a stun, from the log of Harry's run; "still shoots
    // 1 bullet for whatever reason".)
    if (!t) g.hold = 0;
    if (!t) {
        // Nothing to shoot: the hand drifts back to where a player rests the gun (Harry: "when there are no
        // enemies on the screen, make the crosshair return the the default area"), each side a little off the
        // middle towards its own half, gently and with the same sway.
        g.target = 0;
        // (HOTD3_AI_APPROACH=entrance or parking, development: Chapter 1's approach choice shot by the AI, for a test
        // run with it on both sides -- left alone, the choice times out on PARKING.)
        if (static const char* const ap = std::getenv("HOTD3_AI_APPROACH"); ap && p == 0 && gpu::pgraph::glb::choice_screen_up(1)) {
            g.ax = *ap == 'e' ? 123.0f : 513.0f, g.ay = 270.0f, g.vx = g.vy = 0;
            io::set_ai_gun(p, true, g.ax, g.ay, g_vblanks.load(std::memory_order_relaxed) % 30 < 4, false);
            return;
        }
        const Style& rs = style(p);
        g.drift += 0.045f + 0.02f * float(p);
        const float hx = (p == 0 ? 290.0f : 350.0f) + rs.sway * std::sin(g.drift), hy = 250.0f + rs.sway * std::sin(g.drift * 1.37f + 1.0f);
        g.vx = g.vx * rs.damp + (hx - g.ax) * rs.pull * 0.35f;
        g.vy = g.vy * rs.damp + (hy - g.ay) * rs.pull * 0.35f;
        g.ax += g.vx;
        g.ay += g.vy;
        io::set_ai_gun(p, true, g.ax, g.ay, false, false);
        note_debug(p, "resting", -1, 0, int(es.size()), shells, g.ax, g.ay, hx, hy, false);
        return;
    }
    const bool same = t->obj == g.target;
    if (t->obj != g.target) {
        // From one of the tree boss's skulls to the next: a quick sweep along them, not a fresh look at each
        // (Harry: "wouldnt it be better if it just rapid fired on it? ... shooting fast like a human").
        const bool sweep = t->kind == kOnce && g.last_kind == kOnce;
        if (static const bool tr = std::getenv("HOTD3_TRACE_AI_AIM") != nullptr; tr)  // (development)
            std::fprintf(stderr, "[ai] p%d vb %lu target %08x -> %08x (react was %d, gap %d)\n", p + 1, g_vblanks.load(), g.target, t->obj, g.react, g.gap);
        g.target = t->obj;
        g.react = sweep ? 0 : react_frames(p);  // a person's reaction time to a new target (shorter at higher levels)
        new_shot(p, g, t->kind);
    }
    g.last_kind = t->kind;
    const float up = t->kind != kZombie || t->fallen || t->part == 3 ? 0.0f : t->part == 2 || (g.head && t->part != 1) ? kHead : kChest;  // (others, and the fallen: their own point)
    float rx = 320 + f * t->x / -t->z, ry = 240 - f * (t->y + up) / -t->z;
    // (A claw's point, eased: its box changes shape from frame to frame as it turns.)
    if (same && t->kind == kApproach) rx = g.ptx + (rx - g.ptx) * 0.4f, ry = g.pty + (ry - g.pty) * 0.4f;
    float tx = rx + g.jx, ty = ry + g.jy;
    // A moving target (the tree boss's claws, mostly): the hand follows its motion, as a player tracks
    // something, instead of only chasing where it was.
    if (same) g.tvx += (rx - g.ptx - g.tvx) * 0.3f, g.tvy += (ry - g.pty - g.tvy) * 0.3f;
    else g.tvx = g.tvy = 0;
    g.tvx = std::clamp(g.tvx, -12.0f, 12.0f), g.tvy = std::clamp(g.tvy, -12.0f, 12.0f);
    g.ptx = rx, g.pty = ry;
    static const bool trace_aim = std::getenv("HOTD3_TRACE_AI_AIM") != nullptr;  // (development)
    if (trace_aim && g_vblanks.load() % 12 == 0)
        std::fprintf(stderr, "[ai] p%d: %zu enemies, target %08x kind %d at %.0f,%.0f z %.1f hp %d red %.2f size %.0f coming %d gun %.0f,%.0f react %d gap %d hold %d%s\n", p + 1, es.size(), t->obj,
                     int(t->kind), tx, ty, t->z, int(t->hp), red, t->size, int(t->coming), g.ax, g.ay, g.react, g.gap, g.hold,
                     rescuing(p) && g_vblanks.load() < g_surv_vb + 30 ? (" survivor " + std::to_string(int(g_surv_x)) + "," + std::to_string(int(g_surv_y))).c_str() : "");
    // The hand: pulled towards the aim point like a spring (this side's pull and damping: one eases in, the other
    // swings past and back), quicker at higher levels, with a slow sway of its own.
    const Style& sty = style(p);
    const float pull = sty.pull * (0.85f + 0.3f * level_t(p));
    g.drift += 0.045f + 0.02f * float(p);
    // (The Wheel of Fate flying across the screen: a looser hand that sways a lot more -- Harry: "make the AI less
    // accurate when hes moving around in this phase", "make his gun sway more in this phase". Moving: his chest's
    // point going over 2.5 px a vblank, and for 0.75 s after.)
    static unsigned long wheel_moving_until[2] = {0, 0};
    // (His flying phase is the one with nothing of his but his chest drawn for 2 s -- he hovers still at times in
    // it, from Harry's log -- and not his last phase: "it should start swaying the crosshair more when it starts
    // flying around the screen".)
    // (By his own object now: going by what's drawn, it swayed as he came into a new phase on his wheel too --
    // Harry: "it makes the aiming sway more before it even gets to that phase".)
    const unsigned long vbm = g_vblanks.load(std::memory_order_relaxed);
    (void)wheel_moving_until;
    // (And only while his BOSS meter has something in it: once it's empty he stops to ready his next phase, his
    // object still as it was in flight -- Harry's log; "the AIs crosshair kept swinging around like it was still in
    // that phase", "there is a phase of the boss where it prepares the next phase".)
    const bool wheel_moving = t->kind == kCore && g_wheel_flying && vbm < g_wheel_obj_vb + 30 && red > 0.01f;
    if (wheel_moving) g.drift += 0.03f;  // (a quicker sway too)
    // (A little more at the low levels -- Harry: "make the weapon sway more in Level 1 and 2? just a tiny bit".)
    const int lvs = std::clamp(level(p), 1, 5);
    const float sway = sty.sway + (lvs == 1 ? 3.0f : lvs == 2 ? 1.5f : 0.0f) + (wheel_moving ? 34.0f : 0.0f);
    const float sx = sway * std::sin(g.drift), sy = sway * std::sin(g.drift * 1.37f + 1.0f);
    g.vx = g.vx * sty.damp + (tx + sx - g.ax) * pull;
    g.vy = g.vy * sty.damp + (ty + sy - g.ay) * pull;
    const float ax0 = g.ax, ay0 = g.ay;
    g.ax += g.vx + g.tvx;
    g.ay += g.vy + g.tvy;
    if (t->kind == kMark || t->kind == kHand || (t->kind == kCore && !wheel_moving)) {
        // (Straight onto it and a little ahead of where it's going: the sprung hand trailed behind the mark.)
        g.ax = ax0 + (tx + 2.0f * g.tvx - ax0) * 0.6f, g.ay = ay0 + (ty + 2.0f * g.tvy - ay0) * 0.6f;
        g.vx = g.vy = 0;
        g.react = 0;
    }
    // The trigger goes once the gun is near enough the aim point (Harry: "start shooting the gun quickly when it
    // is in close approximation"): sooner for one close up, which is big on the screen and about to attack.
    const bool close = -t->z < kClose;
    // Boss parts (claws, skulls, the tree head and what it spits) come and go and move about: a short look and
    // a looser aim, or it hardly fired in the tree boss's fight (Harry: "its shooting way too slow").
    const bool part = t->kind == kApproach || t->kind == kOnce || t->kind == kTreeHead || t->kind == kSpit || t->kind == kBoss || t->kind == kMark || t->kind == kCorpse || t->kind == kHand || wheel_part(t->kind);
    // (A big moving part -- a claw -- is hit anywhere on it: the trigger goes within a third of its size, or the
    // hand chasing it held its fire and the rate went uneven -- Harry: "the firerate for the AI is not correct".)
    float near = part ? std::clamp(0.33f * f * 3.0f / std::max(1.5f, -t->z), 16.0f, 48.0f) : close ? 28.0f : 18.0f;
    // (The Wheel of Fate flying about: the trigger goes with the gun anywhere on his body, not only on his chest --
    // Harry: "make it shoot when it has an aim on the bosses body instead. makes it look like the ai is trying to hit
    // the weak point". His body is some 60 px round his chest at that distance.)
    if (t->kind == kCore && wheel_moving) near = 60.0f;
    if (close && g.react > 6) g.react = 6;  // (no long look at one about to attack)
    if (part && g.react > 4) g.react = 4;
    // (The Wheel of Fate's starbursts: a slow look at each, "as if its trying to see which one is closest".)
    if (!same && t->kind == kStar) g.react = int(uni(8.0f, 14.0f));
    bool trigger = false;
    // (The Wheel's meter empty, not a last sliver of it: shot down to 0.01 and held there, the attack was never called
    // off and both AIs waited on it for over half a minute -- Harry: "here it stopped shooting the boss".)
    if ((t->kind == kMark && mark_held) || t->nofire || (t->kind == kCore && red >= 0.0f && red < 0.005f && late_green)) g.hold = 0;
    if (g.hold > 0) {
        --g.hold;
        trigger = true;
    } else if (g.react > 0) {
        --g.react;
    } else if (g.gap > 0) {
        --g.gap;
    } else if ((t->kind == kMark && mark_held) || t->nofire || (t->kind == kCore && red >= 0.0f && red < 0.005f && late_green)) {
        // (His BOSS meter empty from his 5th phase on (his green health bar at 43% or less -- Harry): he's on his
        // wheel readying the next part, and the AI only
        // aims -- Harry: "stop shooting the weak point during its wheel phase where it is preparing the next phase".)
        // (on it, waiting for the bar; on Yukio, waiting for him to get up)
    } else if (std::fabs(tx - g.ax) < near && std::fabs(ty - g.ay) < near) {
        g.hold = 3;
        trigger = true;
        if (t->kind == kOnce) g_spent.push_back({rx - skx, ry - sky, g_vblanks.load()});
        note_small_shot(t->obj);
        if (t->kind == kZombie && !t->fallen && t->hp > 0) g_proof_shots.push_back({t->obj, t->hp, g_vblanks.load(std::memory_order_relaxed)});
        if (static const bool tr = std::getenv("HOTD3_TRACE_AI_DEPTH") != nullptr; tr && t->kind == kZombie && in_ram(t->obj, 0x240)) {  // (development)
            std::fprintf(stderr, "[aishot] vb %lu p%d fires at %08x vt %08x hp %d z %.1f point %.0f,%.0f gun %.0f,%.0f part %d head %d shells %d words",
                         g_vblanks.load(), p + 1, t->obj, rd<uint32_t>(t->obj), int(t->hp), t->z, tx, ty, g.ax, g.ay, t->part, int(g.head),
                         int(rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride)));
            for (uint32_t a = 0x20; a < 0x40; a += 4) std::fprintf(stderr, " %x", rd<uint32_t>(t->obj + a));
            std::fprintf(stderr, " |");
            for (uint32_t a = 0x120; a < 0x16C; a += 4) std::fprintf(stderr, " %x", rd<uint32_t>(t->obj + a));
            std::fprintf(stderr, "\n");
        }
        new_shot(p, g, t->kind);
        // (One about to attack, or the skulls: shots in quick succession. Not a boss's claw up close: it fired
        // far too fast then -- Harry: "the firerate goes way too fast as soon as the claw is up close".)
        if ((close && !part) || t->kind == kOnce) g.gap = g.gap / 2;
        // (His chest in his last phase: rapid fire, "make the ai at this phase rapid fire on the bosses weak point";
        // the starbursts: slow.)
        if (t->kind == kCore && g_wheel_final) g.gap = g.gap / 2;
        if (t->kind == kStar) g.gap = g.gap * 3 / 2;
    }
    static const bool trace_blk = std::getenv("HOTD3_TRACE_AI_BLOCK") != nullptr;  // (development)
    if (trace_blk && g_vblanks.load() % 30 == 0) {
        const uint32_t blk = p == 0 ? 0x002CB5E0u : 0x002CB614u;
        std::fprintf(stderr, "[ai] p%d aim %.0f,%.0f block", p + 1, g.ax, g.ay);
        for (int i = 0; i < 0x34; i += 2) std::fprintf(stderr, " %d", int(rd<int16_t>(blk + i)));
        std::fprintf(stderr, "\n");
    }
    slog("aim", trigger);
    io::set_ai_gun(p, true, g.ax, g.ay, trigger, false);
    note_debug(p, g.hold > 0 ? "firing" : g.react > 0 ? "reacting" : g.gap > 0 ? "between shots" : "aiming", int(t->kind), t->obj,
               int(es.size()), shells, g.ax, g.ay, tx, ty, trigger && g.hold == 3);
}
}  // namespace

// The AI readout's lines (pause_menu.cpp debug_frame): per side, its level, what it's doing, its target and the
// shots of the last 2 seconds.
std::vector<std::string> debug_lines() {
    static const char* const kKind[] = {"zombie", "flyer", "boss part", "claw/orb", "skull", "tree head", "spit", "survivor", "coin/bonus", "weak point", "corpse", "hand", "core", "bolt", "orb", "shield", "starburst"};
    std::vector<std::string> out;
    std::lock_guard lk(g_dbg_m);
    for (int p = 0; p < 2; ++p) {
        const DebugInfo& d = g_dbg[p];
        if (!d.on) continue;
        char buf[200];
        std::snprintf(buf, sizeof buf, "AI P%d  level %d%s  %-13s  %s %08X  aim %3.0f,%3.0f -> %3.0f,%3.0f  enemies %d%s  shells %d  %.1f shots/s", p + 1,
                      d.level, d.boss ? " (boss)" : "", d.what, d.kind >= 0 && d.kind < 17 ? kKind[d.kind] : "-", unsigned(d.target), d.ax, d.ay,
                      d.tx, d.ty, d.enemies, g_hidden_n > 0 ? (" (+" + std::to_string(g_hidden_n) + " hidden)").c_str() : "", d.shells, double(d.shots.size()) / 2.0);
        out.push_back(buf);
    }
    return out;
}

}  // namespace hotd3::ai
