/**
 * XPS360 dt-k: wide lines without the geometry shader (ps5_lines_in_vs).
 *
 * At draw resolution scale > 1 Edge widens lines (list / strip / loop) to
 * one guest pixel with its line geometry shader (spirv_builtin_geometry_
 * shader.cc kLineList): a segment becomes a two-triangle strip, both sides of
 * the first end, then of the second. On the PS5 driver a geometry shader is
 * only usable inside a full pipeline, so such a draw waits for its pipeline
 * (the direct translator and the stage objects have no GS stage). With
 * ps5_lines_in_vs the primitive processor draws the segment as Edge's builtin
 * two-triangle strip (4 host vertices + restart, Edge's GS output order) and
 * the vertex shader does the GS: host vertex 4 * segment + corner runs the
 * guest body for both ends of its segment and computes the GS's corner
 * (HostVertexShaderType::kLineListAsTriangleStrip, spirv_shader_translator.cc
 * + xps360_dtk_lines_spirv.inc; the direct translator's line head copies it).
 *
 * Kept on the geometry shader (the primitive processor's per-draw switch):
 * memory-export vertex shaders, user clip planes (Edge's GS reads / writes 6
 * clip or cull distances whatever the VS wrote), strips / loops with
 * primitive reset, more than 65535 segments (the builtin index buffer).
 */
#pragma once
#include <cstdint>

#include "xenia/gpu/shader.h"
#include "xenia/gpu/xenos.h"

namespace xe {
namespace gpu {
namespace xps360_dtk {

// System-constant flag bits of a wide-line draw (the free bits 29 / 30 of
// SpirvShaderTranslator::SystemConstants::flags): line strip (segment i =
// guest vertices i, i + 1), line loop (as a strip, the last segment back to
// vertex 0); neither = line list (vertices 2i, 2i + 1). The direct
// translator's dt::kLineFlag*Shift are the same bits.
constexpr uint32_t kLineFlagStripShift = 29;
constexpr uint32_t kLineFlagLoopShift = 30;
constexpr uint32_t kLineFlagStrip = 1u << kLineFlagStripShift;
constexpr uint32_t kLineFlagLoop = 1u << kLineFlagLoopShift;

inline bool IsLineVs(Shader::HostVertexShaderType t) {
  return t == Shader::HostVertexShaderType::kLineListAsTriangleStrip;
}

// Segments of a guest line draw of |count| vertices (Edge's host line count:
// list count / 2, strip count - 1, loop count when it draws anything).
inline uint32_t LineSegments(xenos::PrimitiveType guest, uint32_t count) {
  switch (guest) {
    case xenos::PrimitiveType::kLineList:
      return count / 2;
    case xenos::PrimitiveType::kLineStrip:
      return count >= 2 ? count - 1 : 0;
    case xenos::PrimitiveType::kLineLoop:
      return count >= 2 ? count : 0;
    default:
      return 0;
  }
}

// The flag bits for the draw's guest primitive type.
inline uint32_t LineFlags(xenos::PrimitiveType guest) {
  return guest == xenos::PrimitiveType::kLineStrip  ? kLineFlagStrip
         : guest == xenos::PrimitiveType::kLineLoop ? kLineFlagLoop
                                                    : 0u;
}

}  // namespace xps360_dtk
}  // namespace gpu
}  // namespace xe
