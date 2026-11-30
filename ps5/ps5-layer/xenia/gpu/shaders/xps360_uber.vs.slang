// XE_NO_MSL
// XPS360 uber vertex shader (ubershader plan P2): runs ANY guest vertex shader
// by interpreting its ucode (xps360_uber_core.hlsli), for draws whose
// translated VS is not compiled yet. Built once (a shader object, no pipeline
// per state). Pairs with the real translated pixel shader or the uber PS.
//
// Bindings + push constants: xps360_uber_common.hlsli (5u: the uber draw's
// own set 1 with FULL float constants and the ucode arena; vertex data from
// shared memory at set 0; vertex textures through 5t's bindless fetch).
//
// Outputs match SpirvShaderTranslator's VS interface for any modification:
// the interpolators the draw uses are packed to locations 0.. in mask order
// (xe_out_interpolator_N), the point size (when the draw has point
// parameters) goes to the next location's .x, then gl_Position and
// gl_ClipDistance[6] / gl_CullDistance[2] (unused planes write +1).

#include "xps360_uber_interface.hlsli"
#include "xps360_uber_common.hlsli"
// Vertex data and memory export (written by memexport shaders).
[[vk::binding(0, 0)]] RWByteAddressBuffer xe_shared_memory;
// Memory export (eA / eM#), flushed by the core at alloc and at the end.
#define XE_UBER_MEMEXPORT 1
#include "xps360_uber_memexport.hlsli"

uint XeFlags() { return XeSysDword(XE_UBER_SYS_FLAGS); }
uint XeVertexIndexEndian() { return XeSysDword(XE_UBER_SYS_VERTEX_INDEX_ENDIAN); }
int XeVertexBaseIndex() { return asint(XeSysDword(XE_UBER_SYS_VERTEX_BASE_INDEX)); }
float3 XeNdcScale() {
  return float3(XeSysFloat(XE_UBER_SYS_NDC_SCALE), XeSysFloat(XE_UBER_SYS_NDC_SCALE + 1u),
                XeSysFloat(XE_UBER_SYS_NDC_SCALE + 2u));
}
float3 XeNdcOffset() {
  return float3(XeSysFloat(XE_UBER_SYS_NDC_OFFSET), XeSysFloat(XE_UBER_SYS_NDC_OFFSET + 1u),
                XeSysFloat(XE_UBER_SYS_NDC_OFFSET + 2u));
}

uint XeBswap32(uint v) {
  return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
}
uint XeEndianSwap(uint v, uint e) {  // 1 = 8in16, 2 = 8in32, 3 = 16in32
  if (e == 1u) return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
  if (e == 2u) return XeBswap32(v);
  if (e == 3u) return (v >> 16) | (v << 16);
  return v;
}

// Hooks of xps360_uber_interface.hlsli.
uint XeUberUcodeLoad(uint dword_index) {
  return xe_uber_ucode.Load((xe_uber_draw.vs_ucode + dword_index) << 2u);
}
float4 XeUberFloatConst(uint index) {
  return index < 256u ? xe_float_vs[index] : float4(0.0, 0.0, 0.0, 0.0);
}
uint4 XeUberGatherVertex(uint fetch_const_index, uint index,
                         uint stride_dwords, int offset_dwords) {
  uint fc = fetch_const_index * 2u;
  uint fc0 = xe_fetch[fc >> 2][fc & 3u];
  uint fc1 = xe_fetch[(fc + 1u) >> 2][(fc + 1u) & 3u];
  uint base = fc0 >> 2;               // dword address (type:2 address:30)
  uint size = (fc1 >> 2) & 0xFFFFFFu;  // dwords
  uint endian = fc1 & 3u;
  uint first = uint(int(base + index * stride_dwords) + offset_dwords);
  uint4 d = uint4(0u, 0u, 0u, 0u);
  XE_UNROLL for (uint i = 0u; i < 4u; ++i) {
    uint a = first + i;
    if (a >= base && a < base + size) {
      // Physical (512 MiB) like the translator's shared memory view.
      uint v = XeEndianSwap(xe_shared_memory.Load((a & 0x7FFFFFFu) * 4u),
                            endian);
      if (i == 0u) d.x = v;
      if (i == 1u) d.y = v;
      if (i == 2u) d.z = v;
      if (i == 3u) d.w = v;
    }
  }
  return d;
}

static float4 xe_out_pos;
static float4 xe_out_interp[16];
static float4 xe_out_pts;  // x point size, z vertex kill
void XeUberExport(uint reg, float4 v, uint mask) {
  float4 old = reg == 62u ? xe_out_pos
             : (reg == 63u ? xe_out_pts
                           : (reg < 16u ? xe_out_interp[reg]
                                        : float4(0.0, 0.0, 0.0, 0.0)));
  float4 n = float4((mask & 1u) != 0u ? v.x : old.x,
                    (mask & 2u) != 0u ? v.y : old.y,
                    (mask & 4u) != 0u ? v.z : old.z,
                    (mask & 8u) != 0u ? v.w : old.w);
  if (reg == 62u) {
    xe_out_pos = n;
  } else if (reg == 63u) {
    // XPS360 6e: the point size as the translator stores it - clamped to the
    // vertex diameter bounds like a signed integer (non-negative; negative =
    // "not written", the built-in GS then takes the constant size).
    if ((mask & 1u) != 0u) {
      n.x = asfloat(min(max(asint(v.x), asint(XeSysFloat(
                                XE_UBER_SYS_POINT_VERTEX_DIAMETER_MIN))),
                        asint(XeSysFloat(XE_UBER_SYS_POINT_VERTEX_DIAMETER_MAX))));
    }
    xe_out_pts = n;
  } else if (reg < 16u) {
    xe_out_interp[reg] = n;
  } else if (reg >= 32u && reg <= 37u) {
    XeUberMemExportStore(reg, v, mask);  // eA, eM0-eM4
  }
}
void XeUberKill() {}
bool XeUberAnyLane(bool v) { return v; }
uint XeUberLaneMin(uint v) { return v; }  // XPS360 5z
// Vertex textures through 5t's fetch (LOD 0 / explicit LOD outside a PS).
#define XE_UBER_TFETCH_PIXEL 0
#include "xps360_uber_tfetch_vk.hlsli"
#include "xps360_uber_tfetch.hlsli"

#include "xps360_uber_core.hlsli"

#define XE_SYS_FLAG_XY_DIVIDED_BY_W XE_UBER_SYSF_XY_DIVIDED_BY_W
#define XE_SYS_FLAG_Z_DIVIDED_BY_W XE_UBER_SYSF_Z_DIVIDED_BY_W
#define XE_SYS_FLAG_W_NOT_RECIPROCAL XE_UBER_SYSF_W_NOT_RECIPROCAL

struct VSOut {
  float4 interp[16] : TEXCOORD0;  // locations 0-15, packed by the mask
  // Location 16: the point size (.x) for the built-in point sprite geometry
  // shader (BuildGuestPrimitiveGeometryShaderSpirv with 16 interpolators).
  float4 point_param : TEXCOORD16;
  float4 pos : SV_Position;
  float clip[6] : SV_ClipDistance;
  // [0] vertex kill (AND mode) - what the built-in geometry shaders read as
  // their one cull distance; [1] user planes in cull mode.
  float cull[2] : SV_CullDistance;
  // PS-less point lists (memexport) are drawn as plain points (5u).
  float point_size : SV_PointSize;
};

// XPS360 6s: one guest vertex through the interpreter (raw = the index as
// the host index buffer would give it, before the endian swap).
void XeUberRunVertex(uint raw) {
  XE_UNROLL for (uint i = 0u; i < XE_UBER_REG_COUNT; ++i) {
    xe_r[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  XE_UNROLL for (uint i = 0u; i < 16u; ++i) {
    xe_out_interp[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  xe_out_pos = float4(0.0, 0.0, 0.0, 1.0);
  // XPS360 6e: -1 = point size not written (the translator's header value).
  xe_out_pts = float4(-1.0, 0.0, 0.0, 0.0);
  // r0.x = the guest vertex index (as the translated VS).
  int index = int(XeEndianSwap(raw, XeVertexIndexEndian())) + XeVertexBaseIndex();
  xe_r[0].x = float(index);
  XeUberRun(XE_UBER_STAGE_VERTEX);
}

// XPS360 6s: the guest index at list position p (VS expansion draws are not
// indexed; the guest index buffer is read from shared memory as the host
// index fetch would: little-endian 16/32-bit, the endian swap follows).
uint XeUberGuestIndexRaw(uint p) {
  uint src = (xe_uber_draw.expand >> 2u) & 3u;
  if (src == 0u) {
    return p;
  }
  if (src == 1u) {
    uint a = xe_uber_draw.index_base + p * 2u;
    uint d = xe_shared_memory.Load(a & 0x1FFFFFFCu);
    return (a & 2u) != 0u ? (d >> 16u) : (d & 0xFFFFu);
  }
  return xe_shared_memory.Load((xe_uber_draw.index_base + p * 4u) & 0x1FFFFFFCu);
}

// XPS360 6s: the host position and clip distances of the last run vertex.
void XeUberVertexHost(out float4 hpos, out float clip[6], out float cull_min,
                      out bool killed) {
  uint vs_flags = xe_uber_draw.vs_flags;
  // Guest clip space to host (as SpirvShaderTranslator's position output).
  uint flags = XeFlags();
  float4 p = xe_out_pos;
  float w = p.w;
  if ((flags & XE_SYS_FLAG_W_NOT_RECIPROCAL) == 0u) w = 1.0 / w;
  float2 xy = p.xy;
  if ((flags & XE_SYS_FLAG_XY_DIVIDED_BY_W) != 0u) xy = xy * w;
  float z = p.z;
  if ((flags & XE_SYS_FLAG_Z_DIVIDED_BY_W) != 0u) z = z * w;
  // User clip planes on the clip-space position before the NDC transform
  // (packed: plane i of the enabled ones); unused distances pass.
  float4 clip_position = float4(xy, z, w);
  uint plane_count = (vs_flags >> XE_UBER_VS_CLIP_COUNT_SHIFT) & 7u;
  bool clip_cull = (vs_flags & XE_UBER_VS_CLIP_CULL) != 0u;
  cull_min = 1.0;
  XE_UNROLL for (uint i = 0u; i < 6u; ++i) {
    float d = 1.0;
    if (i < plane_count) {
      uint b = XE_UBER_SYS_USER_CLIP_PLANES + i * 4u;
      d = dot(clip_position, float4(XeSysFloat(b), XeSysFloat(b + 1u),
                                    XeSysFloat(b + 2u), XeSysFloat(b + 3u)));
    }
    clip[i] = clip_cull ? 1.0 : d;
    if (clip_cull) cull_min = min(cull_min, d);
  }
  precise float3 xyz = float3(xy, z) * XeNdcScale() + XeNdcOffset() * w;
  bool kill_and = (vs_flags & XE_UBER_VS_KILL_AND) != 0u;
  bool kill = (asuint(xe_out_pts.z) & 0x7FFFFFFFu) != 0u;
  // Vertex kill, OR mode: the vertex becomes NaN.
  if (!kill_and && kill) {
    w = asfloat(0x7FC00000u);
  }
  killed = kill_and && kill;
  hpos = float4(xyz, w);
}

VSOut main(uint vid : SV_VertexID) {
  // XPS360 6s: rectangle and quad lists are expanded here (6 host vertices a
  // primitive, a plain triangle list) instead of in a geometry shader - the
  // PS5 RADV's NGG geometry path drew the uber rectangles/quads wrong (white
  // sheet, Halo 3). Same construction as Edge's built-in geometry shaders:
  // quads as the strip 0,1,3,2; rectangles as the original triangle plus
  // (b, d, c) with d = b - a + c, a = the vertex opposite the longest edge
  // (host clip-space xy). A primitive with a NaN position is dropped whole,
  // one whose vertices are all killed (AND mode) is culled whole.
  uint expand = xe_uber_draw.expand & 3u;
  uint corner = 0u, first = 0u, nruns = 1u;
  bool rect2 = false;
  if (expand != 0u) {
    uint prim = vid / 6u;
    corner = vid - prim * 6u;
    if (expand == XE_UBER_EXPAND_QUAD) {
      first = prim * 4u;
    } else {
      first = prim * 3u;
      rect2 = corner >= 3u;
      if (rect2) nruns = corner == 4u ? 6u : 4u;
    }
  }
  float4 acc_interp[16];
  XE_UNROLL for (uint i = 0u; i < 16u; ++i) {
    acc_interp[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  float4 acc_pos = float4(0.0, 0.0, 0.0, 0.0);
  float acc_clip[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  float last_cull_min = 1.0;
  bool last_killed = false;
  float last_point = -1.0;
  float4 p0 = float4(0.0, 0.0, 0.0, 0.0), p1 = p0, p2 = p0;
  bool any_nan = false;
  uint killed_count = 0u;
  uint a = 0u;
  for (uint k = 0u; k < nruns; ++k) {
    uint raw;
    float coef = 1.0;
    if (expand == 0u) {
      raw = vid;
    } else if (expand == XE_UBER_EXPAND_QUAD) {
      // Strip 0,1,3,2 -> triangles (0,1,3), (1,2,3).
      uint q = corner == 0u ? 0u : (corner == 1u || corner == 3u ? 1u
                                   : (corner == 4u ? 2u : 3u));
      raw = XeUberGuestIndexRaw(first + q);
    } else if (!rect2) {
      raw = XeUberGuestIndexRaw(first + corner);
    } else if (k < 3u) {
      raw = XeUberGuestIndexRaw(first + k);
    } else {
      uint b = a == 2u ? 0u : a + 1u;
      uint c = a == 0u ? 2u : a - 1u;
      uint j;
      if (corner == 3u) {
        j = b;
      } else if (corner == 5u) {
        j = c;
      } else {
        j = k == 3u ? a : (k == 4u ? b : c);
        if (k == 3u) coef = -1.0;
      }
      raw = XeUberGuestIndexRaw(first + j);
    }
    XeUberRunVertex(raw);
    float4 hpos;
    float clip[6];
    float cull_min;
    bool killed;
    XeUberVertexHost(hpos, clip, cull_min, killed);
    if (rect2 && k < 3u) {
      if (k == 0u) p0 = hpos;
      if (k == 1u) p1 = hpos;
      if (k == 2u) p2 = hpos;
      any_nan = any_nan || any(isnan(hpos));
      if (killed) ++killed_count;
      if (k == 2u) {
        // Squared edge lengths: [0] 12, [1] 20, [2] 01 (Edge's GS order).
        float2 e12 = p2.xy - p1.xy, e20 = p0.xy - p2.xy, e01 = p1.xy - p0.xy;
        float l0 = dot(e12, e12), l1 = dot(e20, e20), l2 = dot(e01, e01);
        a = (l0 > l1 && l0 > l2) ? 0u : (l1 > l2 ? 1u : 2u);
      }
      continue;
    }
    XE_UNROLL for (uint i = 0u; i < 16u; ++i) {
      acc_interp[i] += coef * xe_out_interp[i];
    }
    acc_pos += coef * hpos;
    XE_UNROLL for (uint i = 0u; i < 6u; ++i) {
      acc_clip[i] += coef * clip[i];
    }
    last_cull_min = cull_min;
    last_killed = killed;
    last_point = xe_out_pts.x;
  }

  VSOut o;
  o.pos = acc_pos;
  o.clip = acc_clip;
  o.point_size = 1.0;
  // Interpolators packed in mask order; the point size after them.
  uint mask = xe_uber_draw.interpolator_mask;
  uint packed = 0u;
  XE_UNROLL for (uint i = 0u; i < 16u; ++i) {
    o.interp[i] = float4(0.0, 0.0, 0.0, 0.0);
  }
  XE_UNROLL for (uint i = 0u; i < 16u; ++i) {
    if ((mask & (1u << i)) != 0u) {
      o.interp[packed] = acc_interp[i];
      ++packed;
    }
  }
  o.point_param = float4(last_point, 0.0, 0.0, 0.0);
  // Vertex kill, AND mode (negative = killed).
  bool culled = rect2 ? killed_count == 3u : last_killed;
  o.cull[0] = culled ? -1.0 : 1.0;
  // Cull-mode planes: culled when all vertices are behind one plane - with
  // one distance this is the min over planes (conservative only when the
  // vertices are behind different planes).
  o.cull[1] = last_cull_min;
  if (rect2 && any_nan) {
    o.pos = asfloat(uint4(0x7FC00000u, 0x7FC00000u, 0x7FC00000u, 0x7FC00000u));
  }
  return o;
}
