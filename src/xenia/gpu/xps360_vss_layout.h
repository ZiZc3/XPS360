// XPS360 vss (SpeedShader v1.1, vertex stand-in): what the translator's
// "layout as data" fetch mode, the GPU-side body table
// (gpu/vulkan/xps360_vss.inc) and the PC check tool share. Header only, no
// state.
//
// The game's disc holds every vertex shader with its vertex-fetch
// instructions blank; D3D fills them in at run time (format, stride, offset,
// stream, swizzle, order - SPEEDSHADER-VS-STUDY.md). "Body" = the microcode
// with the vertex-fetch instructions zeroed: the same for the disc copy and
// the run-time shader. A stand-in is the disc body translated with every
// vertex fetch reading its layout from a small uniform block (set 4, binding
// 0) instead of baked constants; BuildBlock makes that block from the
// run-time shader on the CPU, or says why the stand-in would not be exact.

#ifndef XENIA_GPU_XPS360_VSS_LAYOUT_H_
#define XENIA_GPU_XPS360_VSS_LAYOUT_H_

#include <cstdint>
#include <cstring>
#include <vector>

#include "xenia/base/xxhash.h"
#include "xenia/gpu/ucode.h"
#include "xenia/gpu/xenos.h"

namespace xe {
namespace gpu {
namespace xps360_vss {

// Vertex fetches a stand-in can have (24 is the most seen in 749 shaders).
constexpr uint32_t kMaxFetches = 32;
// uvec4 per fetch in the block.
constexpr uint32_t kEntryVectors = 3;
constexpr uint32_t kBlockVectors = kMaxFetches * kEntryVectors;
constexpr uint32_t kBlockBytes = kBlockVectors * 16;
// After Edge's four sets.
constexpr uint32_t kDescriptorSet = 4;
constexpr uint32_t kBinding = 0;

// Entry layout (12 dwords):
//  [0] fetch constant index (0-95)   [1] stride, dwords   [2] offset, dwords
//  [3] flags: bit 0 signed, bit 1 clamp to -1 (signed normalized packed),
//      bits 2-3 kind (0 integer, 1 half float, 2 float), bits 8-19 the
//      source of each destination component, 3 bits each (0-3 = format
//      component, 4 = 0.0, 5 = 1.0)
//  [4-7] per format component: bits 0-1 the word it is in, bits 8-12 its
//      first bit, bits 16-21 its width, bit 24 = the whole word (32 bits)
//  [8-11] per format component: the scale as float bits (1.0 = integer)
constexpr uint32_t kFlagSigned = 1u << 0;
constexpr uint32_t kFlagClamp = 1u << 1;
constexpr uint32_t kFlagKindShift = 2;
constexpr uint32_t kKindInteger = 0, kKindHalf = 1, kKindFloat = 2;
constexpr uint32_t kFlagSwizzleShift = 8;
constexpr uint32_t kSourceZero = 4, kSourceOne = 5;
constexpr uint32_t kComponentWholeWord = 1u << 24;

// One vertex-fetch instruction: its instruction index and the straight-line
// stretch of the program it belongs to. A stretch = exec blocks that always
// run one after the other: unconditional execs with nothing but nops /
// allocs between them and no jump, call or loop target in between (an exec
// block holds 6 instructions at most, so one vertex declaration's fetches
// usually span two or three).
struct Site {
  uint16_t address;
  uint16_t exec;
};

// The vertex-fetch instructions of a program, in the order the translator
// walks them (Shader::AnalyzeUcode's walk). False: not a program this code
// understands (no stand-in then).
inline bool FindSites(const uint32_t* dwords, size_t dword_count,
                      std::vector<Site>& sites) {
  sites.clear();
  const uint32_t instruction_count = uint32_t(dword_count / 3);
  uint32_t bound = instruction_count;
  // Control-flow instructions something may jump to.
  std::vector<uint8_t> label(size_t(instruction_count) * 2 + 2, 0);
  auto mark = [&label](uint32_t cf_index) {
    if (cf_index < label.size()) {
      label[cf_index] = 1;
    }
  };
  for (uint32_t i = 0; i < bound; ++i) {
    ucode::ControlFlowInstruction cf_ab[2];
    ucode::UnpackControlFlowInstructions(dwords + i * 3, cf_ab);
    for (uint32_t j = 0; j < 2; ++j) {
      const ucode::ControlFlowInstruction& cf = cf_ab[j];
      if (ucode::IsControlFlowOpcodeExec(cf.opcode())) {
        const uint32_t address = cf.exec.address();
        bound = bound < address ? bound : address;
        continue;
      }
      switch (cf.opcode()) {
        case ucode::ControlFlowOpcode::kCondCall:
          mark(cf.cond_call.address());
          break;
        case ucode::ControlFlowOpcode::kCondJmp:
          mark(cf.cond_jmp.address());
          break;
        case ucode::ControlFlowOpcode::kLoopStart:
          mark(cf.loop_start.address());
          break;
        case ucode::ControlFlowOpcode::kLoopEnd:
          mark(cf.loop_end.address());
          break;
        default:
          break;
      }
    }
  }
  uint32_t stretch = 0;
  bool chained = false;
  for (uint32_t i = 0; i < bound; ++i) {
    ucode::ControlFlowInstruction cf_ab[2];
    ucode::UnpackControlFlowInstructions(dwords + i * 3, cf_ab);
    for (uint32_t j = 0; j < 2; ++j) {
      const ucode::ControlFlowInstruction& cf = cf_ab[j];
      if (label[i * 2 + j]) {
        chained = false;
      }
      if (cf.opcode() == ucode::ControlFlowOpcode::kNop ||
          cf.opcode() == ucode::ControlFlowOpcode::kAlloc) {
        continue;
      }
      if (!ucode::IsControlFlowOpcodeExec(cf.opcode())) {
        chained = false;
        continue;
      }
      const bool unconditional =
          cf.opcode() == ucode::ControlFlowOpcode::kExec ||
          cf.opcode() == ucode::ControlFlowOpcode::kExecEnd;
      if (!(chained && unconditional)) {
        ++stretch;
      }
      chained = cf.opcode() == ucode::ControlFlowOpcode::kExec;
      const uint32_t address = cf.exec.address();
      const uint32_t count = cf.exec.count();
      uint32_t sequence = cf.exec.sequence();
      for (uint32_t k = 0; k < count; ++k, sequence >>= 2) {
        const uint32_t at = address + k;
        if (!(sequence & 1)) {
          continue;
        }
        if (at >= instruction_count) {
          return false;
        }
        const auto& op =
            *reinterpret_cast<const ucode::FetchInstruction*>(dwords + at * 3);
        if (op.opcode() != ucode::FetchOpcode::kVertexFetch) {
          continue;
        }
        if (sites.size() >= 1024) {
          return false;
        }
        sites.push_back(Site{uint16_t(at), uint16_t(stretch)});
      }
    }
  }
  // Each instruction once, in rising order (what every compiled shader has).
  for (size_t i = 1; i < sites.size(); ++i) {
    if (sites[i].address <= sites[i - 1].address) {
      return false;
    }
  }
  return true;
}

// Whether the program allocates a memory export ("alloc export"): the quick
// test for microcode without a vertex fetch, whose kind (vertex or pixel) the
// file does not always say.
inline bool HasMemoryExportAlloc(const uint32_t* dwords, size_t dword_count) {
  uint32_t bound = uint32_t(dword_count / 3);
  bool found = false;
  for (uint32_t i = 0; i < bound; ++i) {
    ucode::ControlFlowInstruction cf_ab[2];
    ucode::UnpackControlFlowInstructions(dwords + i * 3, cf_ab);
    for (uint32_t j = 0; j < 2; ++j) {
      const ucode::ControlFlowInstruction& cf = cf_ab[j];
      if (ucode::IsControlFlowOpcodeExec(cf.opcode())) {
        const uint32_t address = cf.exec.address();
        bound = bound < address ? bound : address;
      } else if (cf.opcode() == ucode::ControlFlowOpcode::kAlloc &&
                 cf.alloc.alloc_type() == ucode::AllocType::kMemory) {
        found = true;
      }
    }
  }
  return found;
}

// XXH3-64 of the host-endian dwords with the vertex-fetch instructions
// zeroed (a program without a vertex fetch is its own body: the disc copy is
// the run-time shader).
inline uint64_t BodyHash(const uint32_t* dwords, size_t dword_count,
                         const std::vector<Site>& sites) {
  std::vector<uint32_t> body(dwords, dwords + dword_count);
  for (const Site& site : sites) {
    std::memset(&body[size_t(site.address) * 3], 0, sizeof(uint32_t) * 3);
  }
  return XXH3_64bits(body.data(), body.size() * sizeof(uint32_t));
}

enum Refusal : uint32_t {
  kExact,
  kSites,          // the two programs' fetch instructions are not at the same
                   // places
  kTooMany,        // more than kMaxFetches
  kMiniRunStart,   // a run starts with a mini fetch (address from before it)
  kNoMatch,        // a fetch has no disc fetch with its register + components
  kDuplicate,      // two fetches of a run write the same register component
  kIndex,          // index register / the value it holds differ in disc order
  kRelative,       // loop-relative register
  kRareFlag,       // index rounding, "no zero" mode, exponent adjust
  kFormat,         // a format the stand-in has no decoder for
  kPredicate,      // predication differs from the disc
  kConstant,       // a written component is a constant (0 / 1, or one the
                   // format lacks) - see BuildBlock
  kRefusalCount,
};

inline const char* RefusalName(uint32_t refusal) {
  static const char* const kNames[kRefusalCount] = {
      "exact",
      "fetch places differ",
      "too many fetches",
      "run starts with a mini fetch",
      "no disc fetch for a register",
      "register component written twice",
      "index differs in disc order",
      "relative register",
      "rare flag",
      "format",
      "predicate",
      "constant component"};
  return refusal < kRefusalCount ? kNames[refusal] : "?";
}

struct FormatInfo {
  uint8_t kind;
  uint8_t components;  // 0 = not a format the stand-in decodes
  uint8_t width[4];
  uint8_t offset[4];
  uint8_t word[4];
};

// The same tables as SpirvShaderTranslator::ProcessVertexFetchInstruction.
inline FormatInfo GetFormatInfo(xenos::VertexFormat format) {
  switch (format) {
    case xenos::VertexFormat::k_8_8_8_8:
      return {uint8_t(kKindInteger), 4, {8, 8, 8, 8}, {0, 8, 16, 24}, {}};
    case xenos::VertexFormat::k_2_10_10_10:
      return {uint8_t(kKindInteger), 4, {10, 10, 10, 2}, {0, 10, 20, 30}, {}};
    case xenos::VertexFormat::k_10_11_11:
      return {uint8_t(kKindInteger), 3, {11, 11, 10, 0}, {0, 11, 22, 0}, {}};
    case xenos::VertexFormat::k_11_11_10:
      return {uint8_t(kKindInteger), 3, {10, 11, 11, 0}, {0, 10, 21, 0}, {}};
    case xenos::VertexFormat::k_16_16:
      return {uint8_t(kKindInteger), 2, {16, 16, 0, 0}, {0, 16, 0, 0}, {}};
    case xenos::VertexFormat::k_16_16_16_16:
      return {uint8_t(kKindInteger),
              4,
              {16, 16, 16, 16},
              {0, 16, 0, 16},
              {0, 0, 1, 1}};
    case xenos::VertexFormat::k_16_16_FLOAT:
      return {uint8_t(kKindHalf), 2, {}, {}, {0, 0, 0, 0}};
    case xenos::VertexFormat::k_16_16_16_16_FLOAT:
      return {uint8_t(kKindHalf), 4, {}, {}, {0, 0, 1, 1}};
    case xenos::VertexFormat::k_32:
      return {uint8_t(kKindInteger), 1, {32, 0, 0, 0}, {}, {0, 0, 0, 0}};
    case xenos::VertexFormat::k_32_32:
      return {uint8_t(kKindInteger), 2, {32, 32, 0, 0}, {}, {0, 1, 0, 0}};
    case xenos::VertexFormat::k_32_32_32_32:
      return {uint8_t(kKindInteger), 4, {32, 32, 32, 32}, {}, {0, 1, 2, 3}};
    case xenos::VertexFormat::k_32_FLOAT:
      return {uint8_t(kKindFloat), 1, {}, {}, {0, 0, 0, 0}};
    case xenos::VertexFormat::k_32_32_FLOAT:
      return {uint8_t(kKindFloat), 2, {}, {}, {0, 1, 0, 0}};
    case xenos::VertexFormat::k_32_32_32_FLOAT:
      return {uint8_t(kKindFloat), 3, {}, {}, {0, 1, 2, 0}};
    case xenos::VertexFormat::k_32_32_32_32_FLOAT:
      return {uint8_t(kKindFloat), 4, {}, {}, {0, 1, 2, 3}};
    default:
      return {};
  }
}

inline uint32_t FloatBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// The block entry of one run-time fetch (|op| with the stream, stride and
// index of |full|, the full fetch it takes its address from).
inline Refusal FillEntry(const ucode::VertexFetchInstruction& op,
                         const ucode::VertexFetchInstruction& full,
                         uint32_t* entry, bool allow_constants) {
  std::memset(entry, 0, sizeof(uint32_t) * kEntryVectors * 4);
  if (full.is_index_rounded() || op.exp_adjust() ||
      op.signed_rf_mode() !=
          xenos::SignedRepeatingFractionMode::kZeroClampMinusOne) {
    return kRareFlag;
  }
  const FormatInfo info = GetFormatInfo(op.data_format());
  const bool is_signed = op.is_signed();
  const bool is_integer = !op.is_normalized();
  uint32_t flags = 0;
  bool format_needed = false;
  bool constant_written = false;
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t source = kSourceZero;
    const ucode::FetchDestinationSwizzle swizzle =
        ucode::GetFetchDestinationComponentSwizzle(op.dest_swizzle(), i);
    switch (swizzle) {
      case ucode::FetchDestinationSwizzle::kX:
        source = 0;
        break;
      case ucode::FetchDestinationSwizzle::kY:
        source = 1;
        break;
      case ucode::FetchDestinationSwizzle::kZ:
        source = 2;
        break;
      case ucode::FetchDestinationSwizzle::kW:
        source = 3;
        break;
      case ucode::FetchDestinationSwizzle::k1:
        source = kSourceOne;
        break;
      default:
        // 0, the invalid 6 (the translator writes 0), keep (not written).
        break;
    }
    if (source < 4) {
      if (source < info.components) {
        format_needed = true;
      } else {
        // A component the format does not have reads 0.
        source = kSourceZero;
      }
    }
    if (source >= 4 && swizzle != ucode::FetchDestinationSwizzle::kKeep) {
      constant_written = true;
    }
    flags |= source << (kFlagSwizzleShift + 3 * i);
  }
  if (format_needed && !info.components) {
    return kFormat;
  }
  if (constant_written && !allow_constants) {
    return kConstant;
  }
  bool clamp = false;
  for (uint32_t i = 0; i < 4; ++i) {
    // Valid bit-field values for the components nothing reads too.
    uint32_t word = 0, offset = 0, width = 16;
    float scale = 1.0f;
    if (i < info.components) {
      word = info.word[i];
      if (info.kind == kKindInteger) {
        width = info.width[i];
        offset = info.offset[i];
        if (!is_integer) {
          if (width == 32) {
            scale = is_signed ? 1.0f / 2147483647.0f : 1.0f / 4294967295.0f;
          } else if (is_signed) {
            scale = 1.0f / float((uint32_t(1) << (width - 1)) - 1);
            clamp = true;
          } else {
            scale = 1.0f / float((uint32_t(1) << width) - 1);
          }
        }
      }
    }
    entry[4 + i] = word | (offset << 8) |
                   ((width == 32 ? 16u : width) << 16) |
                   (width == 32 ? kComponentWholeWord : 0);
    entry[8 + i] = FloatBits(scale);
  }
  if (is_signed) {
    flags |= kFlagSigned;
  }
  if (clamp) {
    flags |= kFlagClamp;
  }
  flags |= uint32_t(info.kind) << kFlagKindShift;
  entry[0] = full.fetch_constant_index();
  entry[1] = full.stride();
  entry[2] = uint32_t(op.offset());
  entry[3] = flags;
  return kExact;
}

inline uint32_t WriteMask(const ucode::VertexFetchInstruction& op) {
  uint32_t mask = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    if (ucode::GetFetchDestinationComponentSwizzle(op.dest_swizzle(), i) !=
        ucode::FetchDestinationSwizzle::kKeep) {
      mask |= 1u << i;
    }
  }
  return mask;
}

// |real| and |disc|: two programs with the same body (same size, same
// |sites|). Fills |block| (kBlockVectors * 4 dwords) so that the disc body's
// stand-in fetches what |real| fetches, or returns why it would not be exact:
//  - a run = fetches at adjacent instructions of one straight-line stretch;
//    D3D only re-orders inside a run;
//  - every run-time fetch of a run maps to the one disc fetch of that run
//    with the same destination register, written components and predicate;
//  - the stand-in reads the index at each disc fetch: it must be the index
//    register the run-time fetch's address came from, holding the same value
//    (nothing of the run written into it in between, in either order);
//  - no register component written twice in a run, no relative registers,
//    none of the three flags no shader was seen with;
//  - unless |allow_constants|: no written component is a constant. The exact
//    shader holds such a 0 / 1 at compile time and the driver folds the
//    arithmetic that follows it (exactly), while the stand-in's GPU computes
//    it at run time (reciprocals, square roots: within an ULP) - the same
//    value, but not always the same bits (seen on the PC check: an exact
//    shader with a constant-only fetch differs from ITSELF fed the same
//    values as data).
inline Refusal BuildBlock(const uint32_t* real, const uint32_t* disc,
                          const std::vector<Site>& sites, uint32_t* block,
                          bool allow_constants = false) {
  const size_t count = sites.size();
  if (count > kMaxFetches) {
    return kTooMany;
  }
  std::memset(block, 0, sizeof(uint32_t) * kBlockVectors * 4);
  auto fetch_at = [](const uint32_t* dwords, const Site& site)
      -> const ucode::VertexFetchInstruction& {
    return reinterpret_cast<const ucode::FetchInstruction*>(
               dwords + size_t(site.address) * 3)
        ->vertex_fetch();
  };
  size_t run_start = 0;
  while (run_start < count) {
    size_t run_end = run_start + 1;
    while (run_end < count &&
           sites[run_end].address == sites[run_end - 1].address + 1 &&
           sites[run_end].exec == sites[run_start].exec) {
      ++run_end;
    }
    const size_t n = run_end - run_start;
    // Run-time order: the full fetch each one takes its address from, and
    // which fetch of the run (as its disc partner, -1 = none) last wrote the
    // index component before that full fetch read it.
    int32_t partner[kMaxFetches];
    int32_t index_writer_real[kMaxFetches];
    size_t full_of[kMaxFetches];
    // Per register component: the disc fetch that wrote it in this run.
    int8_t writer[64][4];
    std::memset(writer, -1, sizeof(writer));
    size_t current_full = SIZE_MAX;
    int32_t current_index_writer = -1;
    for (size_t i = 0; i < n; ++i) {
      const ucode::VertexFetchInstruction& op =
          fetch_at(real, sites[run_start + i]);
      if (op.is_dest_relative()) {
        return kRelative;
      }
      const uint32_t mask = WriteMask(op);
      // Its disc partner.
      partner[i] = -1;
      for (size_t j = 0; j < n; ++j) {
        const ucode::VertexFetchInstruction& disc_op =
            fetch_at(disc, sites[run_start + j]);
        if (disc_op.dest() == op.dest() && WriteMask(disc_op) == mask) {
          if (partner[i] >= 0) {
            return kDuplicate;
          }
          partner[i] = int32_t(j);
        }
      }
      if (partner[i] < 0) {
        return kNoMatch;
      }
      for (size_t k = 0; k < i; ++k) {
        if (partner[k] == partner[i]) {
          return kDuplicate;
        }
      }
      const ucode::VertexFetchInstruction& disc_op =
          fetch_at(disc, sites[run_start + size_t(partner[i])]);
      if (disc_op.is_dest_relative() || disc_op.is_src_relative()) {
        return kRelative;
      }
      if (disc_op.is_predicated() != op.is_predicated() ||
          (op.is_predicated() &&
           disc_op.predicate_condition() != op.predicate_condition())) {
        return kPredicate;
      }
      if (!op.is_mini_fetch()) {
        if (op.is_src_relative()) {
          return kRelative;
        }
        current_full = i;
        current_index_writer = writer[op.src()][op.src_swizzle() & 3];
      } else if (current_full == SIZE_MAX) {
        return kMiniRunStart;
      }
      full_of[i] = current_full;
      index_writer_real[i] = current_index_writer;
      for (uint32_t c = 0; c < 4; ++c) {
        if (!(mask & (1u << c))) {
          continue;
        }
        if (writer[op.dest()][c] >= 0) {
          return kDuplicate;
        }
        writer[op.dest()][c] = int8_t(partner[i]);
      }
    }
    // Disc order: what each stand-in fetch reads as its index.
    int32_t index_writer_disc[kMaxFetches];
    std::memset(writer, -1, sizeof(writer));
    for (size_t j = 0; j < n; ++j) {
      const ucode::VertexFetchInstruction& disc_op =
          fetch_at(disc, sites[run_start + j]);
      index_writer_disc[j] = writer[disc_op.src()][disc_op.src_swizzle() & 3];
      const uint32_t mask = WriteMask(disc_op);
      for (uint32_t c = 0; c < 4; ++c) {
        if (mask & (1u << c)) {
          writer[disc_op.dest()][c] = int8_t(j);
        }
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const ucode::VertexFetchInstruction& op =
          fetch_at(real, sites[run_start + i]);
      const ucode::VertexFetchInstruction& full =
          fetch_at(real, sites[run_start + full_of[i]]);
      const size_t j = size_t(partner[i]);
      const ucode::VertexFetchInstruction& disc_op =
          fetch_at(disc, sites[run_start + j]);
      if (disc_op.src() != full.src() ||
          (disc_op.src_swizzle() & 3) != (full.src_swizzle() & 3) ||
          index_writer_disc[j] != index_writer_real[i]) {
        return kIndex;
      }
      const Refusal refusal =
          FillEntry(op, full, block + (run_start + j) * kEntryVectors * 4,
                    allow_constants);
      if (refusal != kExact) {
        return refusal;
      }
    }
    run_start = run_end;
  }
  return kExact;
}

}  // namespace xps360_vss
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_XPS360_VSS_LAYOUT_H_
