#pragma once
#include <set>
#include <map>
#include <string>

#include "analysis.h"

namespace hotd3 {

// Function entries whose generated code first calls hotd3::guest_hook(c, entry) (--hooks-file).
extern std::set<uint32_t> g_hook_entries;
extern std::set<uint32_t> g_replace_entries;
// setjmp / longjmp (--setjmp, --longjmp-jump): calls to a setjmp function catch a
// hotd3::GuestLongjmp for their return address; the longjmp's final `jmp [buf.eip]`
// instruction throws one, unwinding the host stack to the setjmp caller (the guest registers
// and stack are already restored by the guest's own longjmp code by then).
extern std::set<uint32_t> g_setjmp_funcs;
extern std::set<uint32_t> g_longjmp_jumps;

struct LiftStats {
    size_t total = 0, lifted = 0;
    std::map<std::string, size_t> unlifted;  // mnemonic -> count
};

std::string fn_name(uint32_t va);

// Lift one function to a C++ function definition.
std::string lift_function(const Analyzer& an, const Function& f, LiftStats& stats);

}  // namespace hotd3
