// XPS360 Direct translator - post passes and the assembler.
#pragma once
#include <cstdint>
#include <vector>

#include "xenia/gpu/xps360_dt/dt/ir.h"

namespace dt {

struct PassOptions {
  bool wave64 = true;
  // ACO's GFX10_3 hazard set is the default (what ACO does for the console's
  // gfx10.3 identity). The GFX10.1 bug workarounds (VMEMtoScalarWrite,
  // VcmpxExecWAR, SMEMtoVectorWrite, LdsBranchVmemWAR, NSAtoVMEM) can be
  // switched on if the console's GC 10.1.3 traits ever need them.
  bool gfx101_hazards = false;
};

// Register access of one instruction: registers are numbered in one space,
// 0..127 SGPR/specials, 256..511 VGPRs; scc = 253.
struct RegAccess {
  uint16_t reg;
  uint8_t count;
  bool write;
};
// Fills up to `max` entries, returns the count.
int GetRegAccess(const Inst& in, bool wave64, RegAccess* out, int max);

// s_waitcnt insertion (scoreboard per register, in-order vmcnt/expcnt,
// SMEM makes lgkmcnt out of order -> 0) and gfx10.3 hazard NOPs.
// Rewrites p in place (labels are remapped).
void InsertWaitsAndHazards(Program& p, const PassOptions& o,
                           std::vector<Inst>& scratch);

struct AsmStats {
  uint32_t instrs = 0, valu = 0, salu = 0, smem = 0, vmem = 0, exp = 0,
           branch = 0, waits = 0, nops = 0;
};
// Encodes the program into dwords (branches resolved). Returns false on an
// unencodable instruction (out-of-range branch etc.).
bool Assemble(const Program& p, std::vector<uint32_t>& out, AsmStats* stats,
              std::vector<uint32_t>& scratch_offsets);

// Size in dwords of one encoded instruction.
uint32_t EncodedSize(const Inst& in);

}  // namespace dt
