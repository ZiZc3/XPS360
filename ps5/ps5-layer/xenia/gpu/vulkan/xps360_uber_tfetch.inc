// XPS360 5t (ubershader plan P3b): ubershader texture fetch, CPU side.
// Included by vulkan_command_processor.cc (patch section 5t) at global scope.
//   - Xps360UberTfetchGather: what an analyzed shader can fetch (no SPIR-V).
//   - VulkanCommandProcessor::Xps360UberTfetchFillTable: the per-draw slot
//     table (bindless image / sampler slots of XPS360 3g, flags).
//   - Xps360UberTfetchSelfTest (ps5_uber_tfetch_selftest): every case is a
//     tiny guest pixel shader (setTexLOD r1.x, setGradientH r2,
//     setGradientV r3, <texture instruction> r4 <- r0, oC0 = r4) drawn twice
//     over a 32x32 tile with the same textures, samplers and constants: once
//     translated by SpirvShaderTranslator (bindless), once through
//     xps360_uber_tfetch.hlsli (xps360_uber_tfetch_test.ps.slang). The two
//     RGBA32F tiles are compared bit by bit; "XPS360 5t selftest" log lines
//     give the match per fetch kind, the worst cases and the GPU cost.
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_5t_shaders {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_tfetch_test_ps.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/xps360_uber_tfetch_test_vs.h"
}  // namespace xps360_5t_shaders

// The HLSL side reads these system constant dwords (XE_UBER_SYS_*).
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       texture_swizzled_signs) == 20 * 4,
              "XE_UBER_SYS_TEXTURE_SWIZZLED_SIGNS");
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       texture_swizzles) == 28 * 4,
              "XE_UBER_SYS_TEXTURE_SWIZZLES");
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       textures_resolved) == 44 * 4,
              "XE_UBER_SYS_TEXTURES_RESOLVED");
static_assert(offsetof(SpirvShaderTranslator::SystemConstants,
                       texture_integer_scale_bits) == 140 * 4,
              "XE_UBER_SYS_TEXTURE_INTEGER_SCALE_BITS");

void Xps360UberTfetchGather(const Shader& shader,
                            Xps360UberTfetchRequest& request) {
  const bool is_pixel = shader.type() == xenos::ShaderType::kPixel;
  for (const Shader::TextureBinding& binding : shader.texture_bindings()) {
    const ParsedTextureFetchInstruction& instr = binding.fetch_instr;
    if (instr.opcode != ucode::FetchOpcode::kTextureFetch &&
        instr.opcode != ucode::FetchOpcode::kGetTextureComputedLod) {
      continue;  // getGradients / getWeights / getBCF: no texture
    }
    // TextureFetchUsesComputedLod.
    const bool use_computed_lod =
        instr.attributes.use_computed_lod &&
        (is_pixel || instr.attributes.use_register_gradients);
    if (instr.opcode == ucode::FetchOpcode::kGetTextureComputedLod &&
        (!use_computed_lod || instr.attributes.use_register_gradients)) {
      continue;  // the translator stores 0
    }
    const uint32_t fetch_constant = instr.operands[1].storage_index & 31;
    request.used_texture_mask |= UINT32_C(1) << fetch_constant;
    const uint32_t kind =
        instr.dimension == xenos::FetchOpDimension::kCube ? 1 : 0;
    request.image_needs[fetch_constant] |= uint8_t(3u << (kind * 2));
    if (instr.dimension == xenos::FetchOpDimension::k3DOrStacked) {
      request.image_needs[fetch_constant] |= uint8_t(3u << 4);
    }
    SpirvShader::SamplerBinding sampler = {};
    sampler.fetch_constant = fetch_constant;
    sampler.mag_filter = instr.attributes.mag_filter;
    sampler.min_filter = instr.attributes.min_filter;
    sampler.mip_filter =
        instr.opcode == ucode::FetchOpcode::kGetTextureComputedLod
            ? xenos::TextureFilter::kLinear
            : instr.attributes.mip_filter;
    xenos::AnisoFilter aniso = use_computed_lod
                                   ? instr.attributes.aniso_filter
                                   : xenos::AnisoFilter::kDisabled;
    if (aniso != xenos::AnisoFilter::kUseFetchConst) {
      aniso = std::min(aniso, xenos::AnisoFilter::kMax_16_1);
    }
    sampler.aniso_filter = aniso;
    const uint32_t key = Xps360UberTfetchSamplerKey(sampler);
    bool found = false;
    for (const SpirvShader::SamplerBinding& existing : request.samplers) {
      if (Xps360UberTfetchSamplerKey(existing) == key) {
        found = true;
        break;
      }
    }
    if (!found) {
      if (request.samplers.size() >= kXps360UberTftSamplerMax) {
        request.sampler_overflow = true;
      } else {
        request.samplers.push_back(sampler);
      }
    }
  }
}

static uint32_t Xps360UberTfetchFlags(const ui::vulkan::VulkanDevice* vd,
                                      uint32_t scale_x, uint32_t scale_y) {
  uint32_t flags = 0;
  if (cvars::texture_point_snap) flags |= kXps360UberTftFlagPointSnap;
  if (cvars::texture_border_color_frac) {
    flags |= kXps360UberTftFlagBorderColorFrac;
  }
  if (cvars::draw_resolution_scaled_texture_offsets) {
    flags |= kXps360UberTftFlagResScaledOffsets;
  }
  if (!vd->properties().imageViewFormatSwizzle) {
    flags |= kXps360UberTftFlagShaderSwizzle;
  }
  if (cvars::spirv_fine_derivatives) {
    flags |= kXps360UberTftFlagFineDerivatives;
  }
  flags |= (std::min(scale_x, 15u) << 8) | (std::min(scale_y, 15u) << 12);
  return flags;
}

bool VulkanCommandProcessor::Xps360UberTfetchFillTable(
    const Xps360UberTfetchRequest& request, uint32_t* table) {
  if (!xps360_bindless_) {
    return false;
  }
  static const xenos::FetchOpDimension kKindDimensions[kXps360UberTexKindCount] =
      {xenos::FetchOpDimension::k2D, xenos::FetchOpDimension::kCube,
       xenos::FetchOpDimension::k3DOrStacked};
  std::memset(table, 0, sizeof(uint32_t) * kXps360UberTftSize);
  uint32_t null_slots[kXps360UberTexKindCount];
  for (uint32_t kind = 0; kind < kXps360UberTexKindCount; ++kind) {
    null_slots[kind] =
        Xps360BindlessViewSlot(VK_NULL_HANDLE, kKindDimensions[kind]);
  }
  for (uint32_t fc = 0; fc < 32; ++fc) {
    const uint8_t needs = request.image_needs[fc];
    for (uint32_t kind = 0; kind < kXps360UberTexKindCount; ++kind) {
      for (uint32_t is_signed = 0; is_signed < 2; ++is_signed) {
        uint32_t& entry = table[kXps360UberTftImageBase + fc * 6 + kind * 2 +
                                is_signed];
        entry = null_slots[kind];
        if (needs & (1u << (kind * 2 + is_signed))) {
          entry = Xps360BindlessViewSlot(
              texture_cache_->GetActiveBindingOrNullImageView(
                  fc, kKindDimensions[kind], is_signed != 0),
              kKindDimensions[kind]);
        }
      }
    }
  }
  uint32_t sampler_count = 0;
  for (const SpirvShader::SamplerBinding& binding : request.samplers) {
    bool overflowed = false;
    VkSampler sampler = texture_cache_->UseSampler(
        texture_cache_->GetSamplerParameters(binding), overflowed);
    if (sampler == VK_NULL_HANDLE) {
      // Sampler overflow within this submission: the caller falls back to
      // the non-uber path for this draw.
      return false;
    }
    table[kXps360UberTftSamplerBase + sampler_count++] =
        (Xps360UberTfetchSamplerKey(binding) << 16) |
        (Xps360BindlessSamplerSlot(sampler) & 0xFFFF);
  }
  table[kXps360UberTftSamplerCount] = sampler_count;
  table[kXps360UberTftFlags] = Xps360UberTfetchFlags(
      GetVulkanDevice(), texture_cache_->draw_resolution_scale_x(),
      texture_cache_->draw_resolution_scale_y());
  Xps360BindlessFlushWrites();
  return true;
}

// ---------------------------------------------------------------------------
// Self-test.
// ---------------------------------------------------------------------------
namespace xps360_5t {

struct Case {
  std::string name;
  const char* kind;
  uint32_t words[3];
  uint32_t fetch[6];
  uint32_t fc;
  uint8_t signs;          // 4 x 2 bits, post-swizzle TextureSign
  uint32_t integer_scale;  // texture_integer_scale_bits[fc]
  uint32_t sampler;       // self-test sampler index
  float base[4], du[4], dv[4], r1[4], r2[4], r3[4];
};

// Texture-unit instruction words.
inline uint32_t W0(uint32_t opcode, uint32_t fc, bool denorm,
                   uint32_t src_swizzle) {
  return opcode | (0u << 5) /* src r0 */ | (4u << 12) /* dst r4 */ |
         (1u << 19) | ((fc & 31) << 20) | (uint32_t(denorm) << 25) |
         ((src_swizzle & 63) << 26);
}
inline uint32_t W1(uint32_t dst_swizzle, uint32_t mag, uint32_t min,
                   uint32_t mip, uint32_t aniso, uint32_t vol_mag,
                   uint32_t vol_min, bool comp_lod, bool reg_lod) {
  return (dst_swizzle & 0xFFF) | (mag << 12) | (min << 14) | (mip << 16) |
         (aniso << 18) | (vol_mag << 24) | (vol_min << 26) |
         (uint32_t(comp_lod) << 28) | (uint32_t(reg_lod) << 29);
}
inline uint32_t W2(bool reg_gradients, int lod_bias_16ths, uint32_t dimension,
                   int offset_x2, int offset_y2, int offset_z2) {
  return uint32_t(reg_gradients) | ((uint32_t(lod_bias_16ths) & 0x7F) << 2) |
         (dimension << 14) | ((uint32_t(offset_x2) & 31) << 16) |
         ((uint32_t(offset_y2) & 31) << 21) | ((uint32_t(offset_z2) & 31) << 26);
}
constexpr uint32_t kSwzXYZW = 0 | (1 << 3) | (2 << 6) | (3 << 9);
constexpr uint32_t kSwzWZYX = 3 | (2 << 3) | (1 << 6) | (0 << 9);
constexpr uint32_t kSwzX01Y = 0 | (4 << 3) | (5 << 6) | (1 << 9);
constexpr uint32_t kSrcXYZ = 0 | (1 << 2) | (2 << 4);
constexpr uint32_t kSrcYXZ = 1 | (0 << 2) | (2 << 4);
constexpr uint32_t kSrcXXX = 0;

struct Fetch {
  uint32_t data_dimension = 1;  // 0 1D, 1 2D/stacked, 2 3D, 3 cube
  uint32_t width = 64, height = 64, depth = 1;
  uint32_t clamp_x = 0, clamp_y = 0, clamp_z = 0;
  uint32_t mag = 1, min = 1, mip = 1, aniso = 0;
  int exp_adjust = 0;
  uint32_t vol_mag = 1, vol_min = 1;
  uint32_t mip_min = 0, mip_max = 6;
  int lod_bias_32ths = 0, grad_h = 0, grad_v = 0;
  void Encode(uint32_t* w) const {
    w[0] = 2 | (clamp_x << 10) | (clamp_y << 13) | (clamp_z << 16);
    w[1] = 6;  // k_8_8_8_8
    if (data_dimension == 0) {
      w[2] = (width - 1) & 0xFFFFFF;
    } else if (data_dimension == 2) {
      w[2] = (width - 1) | ((height - 1) << 11) | ((depth - 1) << 22);
    } else {
      w[2] = (width - 1) | ((height - 1) << 13) | ((depth - 1) << 26);
    }
    w[3] = ((uint32_t(exp_adjust) & 63) << 13) | (mag << 19) | (min << 21) |
           (mip << 23) | (aniso << 25);
    w[4] = vol_mag | (vol_min << 1) | (mip_min << 2) | (mip_max << 6) |
           ((uint32_t(lod_bias_32ths) & 0x3FF) << 12) |
           ((uint32_t(grad_h) & 31) << 22) | ((uint32_t(grad_v) & 31) << 27);
    w[5] = data_dimension << 9;
  }
};

inline void Set4(float* d, float x, float y, float z, float w) {
  d[0] = x; d[1] = y; d[2] = z; d[3] = w;
}

static std::vector<Case> MakeCases() {
  std::vector<Case> cases;
  uint32_t serial = 0;
  auto add = [&](const char* kind, std::string name, uint32_t w0, uint32_t w1,
                 uint32_t w2, const Fetch& f, uint8_t signs,
                 uint32_t integer_scale, uint32_t sampler, const float* base,
                 const float* du, const float* dv) {
    Case c;
    c.kind = kind;
    c.name = std::move(name);
    c.words[0] = w0;
    c.words[1] = w1;
    c.words[2] = w2;
    f.Encode(c.fetch);
    c.fc = (w0 >> 20) & 31;
    c.signs = signs;
    c.integer_scale = integer_scale;
    c.sampler = sampler;
    std::memcpy(c.base, base, 16);
    std::memcpy(c.du, du, 16);
    std::memcpy(c.dv, dv, 16);
    Set4(c.r1, 1.35f, 0, 0, 0);                         // setTexLOD
    Set4(c.r2, 0.031f, 0.004f, 0.02f, 0);               // setGradientH
    Set4(c.r3, -0.003f, 0.047f, 0.011f, 0);             // setGradientV
    cases.push_back(std::move(c));
    ++serial;
  };
  auto fc_of = [&]() { return (serial * 7 + 3) & 31; };
  float b2[4], u2[4], v2[4];
  // 2D: coordinates over -0.3 ... 1.4 (minifying x ~3 texels/pixel).
  Set4(b2, -0.3f, -0.2f, 0.0f, 0.0f);
  Set4(u2, 1.7f, 0.13f, 0.0f, 0.0f);
  Set4(v2, 0.07f, 1.25f, 0.0f, 0.0f);
  float b2m[4], u2m[4], v2m[4];  // magnifying
  Set4(b2m, 0.11f, 0.23f, 0.0f, 0.0f);
  Set4(u2m, 0.21f, 0.01f, 0.0f, 0.0f);
  Set4(v2m, 0.02f, 0.17f, 0.0f, 0.0f);

  const uint8_t kSigns[] = {0x00, 0x55, 0xAA, 0xFF, 0xE4, 0x1B};
  const char* kSignNames[] = {"u", "s", "biased", "gamma", "mixed", "mixed2"};

  // --- tfetch2D: LOD modes x filters x signs.
  struct LodMode {
    const char* name;
    bool comp, reg_lod, reg_grad;
    int bias;
  } lod_modes[] = {{"implicit", true, false, false, 0},
                   {"implicit_bias", true, false, false, 13},
                   {"reg_lod", false, true, false, 0},
                   {"lod0", false, false, false, 0},
                   {"reg_lod_bias", false, true, false, -9},
                   {"reg_grad", true, false, true, 0}};
  struct Filter {
    const char* name;
    uint32_t mag, min, mip, sampler;
  } filters[] = {{"fc_lin", 3, 3, 3, 0},
                 {"point", 0, 0, 0, 1},
                 {"lin", 1, 1, 1, 0},
                 {"basemap", 3, 3, 2, 0}};
  for (const LodMode& lm : lod_modes) {
    for (const Filter& flt : filters) {
      for (uint32_t s = 0; s < 6; s += (lm.reg_grad ? 1 : 2)) {
        Fetch f;
        f.lod_bias_32ths = (s & 1) ? -21 : 9;
        f.grad_h = (s == 4) ? 1 : 0;
        f.grad_v = (s == 4) ? -2 : 0;
        f.exp_adjust = (s == 2) ? -2 : ((s == 3) ? 1 : 0);
        uint32_t fc = fc_of();
        add("tfetch2D",
            std::string("2D ") + lm.name + " " + flt.name + " " + kSignNames[s],
            W0(1, fc, false, kSrcXYZ),
            W1(s == 5 ? kSwzWZYX : kSwzXYZW, flt.mag, flt.min, flt.mip, 7, 3,
               3, lm.comp, lm.reg_lod),
            W2(lm.reg_grad, lm.bias, 1, 0, 0, 0), f, kSigns[s], 0, flt.sampler,
            (s & 1) ? b2m : b2, (s & 1) ? u2m : u2, (s & 1) ? v2m : v2);
      }
    }
  }
  // tfetch2D: offsets, unnormalized, swizzles, mip lock (HZB), aniso.
  for (int i = 0; i < 6; ++i) {
    const int ox[] = {1, -3, 2, 0, -1, 5};
    const int oy[] = {-1, 2, 0, 3, -4, -5};
    Fetch f;
    uint32_t fc = fc_of();
    add("tfetch2D", "2D offset " + std::to_string(i),
        W0(1, fc, false, i & 1 ? kSrcYXZ : kSrcXYZ),
        W1(i == 3 ? kSwzX01Y : kSwzXYZW, 3, 3, 3, 7, 3, 3, true, false),
        W2(false, 0, 1, ox[i], oy[i], 0), f, kSigns[i % 6], 0, i & 1,
        b2, u2, v2);
  }
  {
    float bu[4], uu[4], vu[4];
    Set4(bu, -3.0f, 5.5f, 0, 0);
    Set4(uu, 70.0f, 4.0f, 0, 0);
    Set4(vu, 2.0f, 40.0f, 0, 0);
    for (int i = 0; i < 6; ++i) {
      Fetch f;
      if (i >= 4) {
        f.mip_min = 2;
        f.mip_max = 2;  // locked mip (HZB reducers)
      }
      uint32_t fc = fc_of();
      add("tfetch2D", "2D unnormalized " + std::to_string(i),
          W0(1, fc, true, kSrcXYZ),
          W1(kSwzXYZW, i & 1 ? 0 : 3, i & 1 ? 0 : 3, 3, 7, 3, 3, i != 2,
             i == 2),
          W2(i == 3, 0, 1, i == 1 ? 1 : 0, i == 1 ? -1 : 0, 0), f,
          kSigns[i % 6], 0, i & 1, bu, uu, vu);
    }
  }
  for (int i = 0; i < 2; ++i) {
    Fetch f;
    f.aniso = 3;
    uint32_t fc = fc_of();
    add("tfetch2D", "2D aniso " + std::to_string(i), W0(1, fc, false, kSrcXYZ),
        W1(kSwzXYZW, 3, 3, 3, i ? 3 : 7, 3, 3, true, false),
        W2(false, 0, 1, 0, 0, 0), f, 0, 0, 0, b2, u2, v2);
  }
  // num_format conversions (GetIntegerScaleBits): unnormalized integers and a
  // normalized 5-bit grid, point and linear.
  {
    const uint32_t kScales[] = {
        // 8-bit unsigned x4, integer
        (7u) | (7u << 6) | (7u << 12) | (7u << 18),
        // 8-bit signed / biased mix, integer
        (7u | (1u << 4)) | ((7u | (2u << 4)) << 6) | (7u << 12) | (7u << 18),
        // normalized grid 5 bits unsigned + point flag
        (4u) | (4u << 6) | (4u << 12) | (4u << 18) | (1u << 24) | (1u << 26),
        // normalized, 8 bits, biased lane
        (7u) | ((7u | (2u << 4)) << 6) | (7u << 12) | (7u << 18) | (1u << 24),
        // integer, point sampled
        (7u) | (3u << 6) | (7u << 12) | (0u << 18) | (1u << 26)};
    for (int i = 0; i < 5; ++i) {
      for (int filt = 0; filt < 2; ++filt) {
        Fetch f;
        uint32_t fc = fc_of();
        uint8_t signs = (i == 1) ? 0x99 : ((i == 3) ? 0x08 : 0);
        add("tfetch2D", "2D num_format " + std::to_string(i) +
                            (filt ? " point" : " fc"),
            W0(1, fc, false, kSrcXYZ),
            W1(kSwzXYZW, filt ? 0 : 3, filt ? 0 : 3, filt ? 0 : 3, 7, 3, 3,
               true, false),
            W2(false, 0, 1, 0, 0, 0), f, signs, kScales[i], filt, b2, u2, v2);
      }
    }
  }
  // --- tfetch1D (incl. promoted with XY and wide 1D).
  {
    float b1[4], u1[4], v1[4];
    Set4(b1, -0.1f, 0.3f, 0.6f, 0);
    Set4(u1, 1.3f, 0.2f, 0.0f, 0);
    Set4(v1, 0.05f, 0.5f, 0.0f, 0);
    for (int i = 0; i < 8; ++i) {
      Fetch f;
      f.data_dimension = (i == 6) ? 1 : 0;
      f.width = (i >= 4 && i != 6) ? 20000 : 64;
      f.height = (i == 6) ? 64 : 1;
      uint32_t fc = fc_of();
      bool promoted = (i & 1) != 0;
      add("tfetch1D", "1D " + std::to_string(i) +
                          (promoted ? " promoted" : "") +
                          (f.width > 8192 ? " wide" : ""),
          W0(1, fc, i == 7, promoted ? kSrcXYZ : kSrcXXX),
          W1(kSwzXYZW, 3, 3, 3, 7, 3, 3, i != 2, i == 2),
          W2(false, 0, 0, i == 5 ? 3 : 0, 0, 0), f, kSigns[i % 6], 0, 0, b1,
          u1, v1);
    }
  }
  // --- tfetch3D on 3D and stacked data.
  {
    float b3[4], u3[4], v3[4];
    Set4(b3, -0.2f, 0.1f, 0.05f, 0);
    Set4(u3, 1.3f, 0.2f, 0.3f, 0);
    Set4(v3, 0.1f, 1.1f, 0.6f, 0);
    float b3u[4], u3u[4], v3u[4];
    Set4(b3u, -2.0f, 1.0f, 0.3f, 0);
    Set4(u3u, 20.0f, 3.0f, 2.0f, 0);
    Set4(v3u, 1.0f, 18.0f, 3.5f, 0);
    struct Mode {
      bool comp, reg_lod, reg_grad;
    } modes[] = {{true, false, false},
                 {false, true, false},
                 {true, false, true},
                 {false, false, false}};
    for (uint32_t stacked = 0; stacked < 2; ++stacked) {
      for (uint32_t m = 0; m < 4; ++m) {
        for (uint32_t v = 0; v < 6; ++v) {
          Fetch f;
          f.data_dimension = stacked ? 1 : 2;
          f.width = stacked ? 64 : 16;
          f.height = stacked ? 64 : 16;
          f.depth = stacked ? 4 : 8;
          f.mip_max = stacked ? 6 : 4;
          f.vol_mag = v & 1;
          f.vol_min = (v >> 1) & 1;
          bool unnorm = v == 5;
          uint32_t vol_mag_i = (v == 2) ? 1 : ((v == 3) ? 0 : 3);
          uint32_t vol_min_i = (v == 2) ? 0 : ((v == 4) ? 1 : 3);
          uint32_t fc = fc_of();
          add("tfetch3D",
              std::string(stacked ? "stacked" : "3D") + " mode " +
                  std::to_string(m) + " v" + std::to_string(v),
              W0(1, fc, unnorm, kSrcXYZ),
              W1(kSwzXYZW, 3, 3, 3, 7, vol_mag_i, vol_min_i, modes[m].comp,
                 modes[m].reg_lod),
              W2(modes[m].reg_grad, (v == 4) ? 6 : 0, 2, v == 1 ? 1 : 0, 0,
                 (v == 1 || v == 5) ? -1 : 0),
              f, kSigns[v % 6], 0, v & 1, unnorm ? b3u : b3, unnorm ? u3u : u3,
              unnorm ? v3u : v3);
        }
      }
    }
  }
  // --- tfetchCube: faces 0-5, implicit (bias path), reg grads, reg LOD.
  for (uint32_t face = 0; face < 6; ++face) {
    for (uint32_t m = 0; m < 3; ++m) {
      Fetch f;
      f.data_dimension = 3;
      f.width = 32;
      f.height = 32;
      f.depth = 6;
      f.mip_max = 5;
      float bc[4], uc[4], vc[4];
      Set4(bc, 0.95f, 1.05f, float(face) + 0.3f, 0);
      Set4(uc, 1.1f, 0.02f, 0.0f, 0);
      Set4(vc, 0.03f, 0.9f, 0.0f, 0);
      uint32_t fc = fc_of();
      add("tfetchCube",
          "cube face " + std::to_string(face) + " mode " + std::to_string(m),
          W0(1, fc, false, kSrcXYZ),
          W1(kSwzXYZW, 3, 3, 3, 7, 3, 3, m != 1, m == 1),
          W2(m == 2, face == 2 ? 5 : 0, 3, face == 4 ? 1 : 0,
             face == 4 ? -1 : 0, 0),
          f, kSigns[face % 6], 0, face & 1, bc, uc, vc);
    }
  }
  // --- getCompTexLOD (2D, 3D, stacked, cube).
  for (uint32_t d = 0; d < 4; ++d) {
    Fetch f;
    uint32_t dim = 1;
    float* bb = b2;
    float* uu = u2;
    float* vv = v2;
    float bc[4], uc[4], vc[4];
    if (d == 1 || d == 2) {
      f.data_dimension = d == 1 ? 2 : 1;
      f.width = d == 1 ? 16 : 64;
      f.height = f.width;
      f.depth = d == 1 ? 8 : 4;
      dim = 2;
    } else if (d == 3) {
      f.data_dimension = 3;
      f.width = f.height = 32;
      f.depth = 6;
      dim = 3;
      Set4(bc, 1.0f, 1.0f, 2.2f, 0);
      Set4(uc, 0.9f, 0.0f, 0.0f, 0);
      Set4(vc, 0.0f, 0.95f, 0.0f, 0);
      bb = bc;
      uu = uc;
      vv = vc;
    }
    uint32_t fc = fc_of();
    add("getCompTexLOD", "getCompTexLOD dim " + std::to_string(dim),
        W0(17, fc, false, kSrcXYZ),
        W1(kSwzXYZW, 3, 3, 3, 7, 3, 3, true, false), W2(false, 0, dim, 0, 0, 0),
        f, d == 2 ? 0x55 : 0, 0, 0, bb, uu, vv);
  }
  // --- getGradients.
  {
    Fetch f;
    uint32_t fc = fc_of();
    add("getGradients", "getGradients", W0(18, fc, false, kSrcYXZ),
        W1(kSwzXYZW, 3, 3, 3, 7, 3, 3, true, false), W2(false, 0, 1, 0, 0, 0),
        f, 0, 0, 0, b2, u2, v2);
  }
  // --- getWeights (1D, 2D, 3D, cube, unnormalized, offsets).
  for (uint32_t d = 0; d < 6; ++d) {
    Fetch f;
    uint32_t dim = d < 4 ? d : 1;
    f.data_dimension = dim == 3 ? 3 : (dim == 2 ? 2 : (dim == 0 ? 0 : 1));
    f.width = dim == 2 ? 16 : 64;
    f.height = dim == 0 ? 1 : f.width;
    f.depth = dim == 2 ? 8 : 1;
    uint32_t fc = fc_of();
    add("getWeights", "getWeights " + std::to_string(d),
        W0(19, fc, d == 4, kSrcXYZ),
        W1(kSwzXYZW, 3, 3, d == 5 ? 1 : 3, 7, 3, 3, true, false),
        W2(false, 0, dim, d == 5 ? 1 : 0, d == 5 ? -1 : 0, 0), f, 0, 0, 0,
        d == 4 ? b2m : b2, d == 4 ? u2m : u2, d == 4 ? v2m : v2);
  }
  // --- getBCF (1D, 2D, 3D) with border clamp modes and filters.
  for (uint32_t d = 0; d < 3; ++d) {
    for (uint32_t c = 0; c < 6; ++c) {
      Fetch f;
      uint32_t dim = d;
      f.data_dimension = dim == 2 ? 2 : (dim == 0 ? 0 : 1);
      f.width = dim == 2 ? 16 : 64;
      f.height = dim == 0 ? 1 : f.width;
      f.depth = dim == 2 ? 8 : 1;
      const uint32_t kClamps[] = {6, 7, 4, 5, 3, 2};
      f.clamp_x = kClamps[c];
      f.clamp_y = kClamps[(c + 1) % 6];
      f.clamp_z = kClamps[(c + 2) % 6];
      f.mip = (c & 1) ? 1 : 0;
      f.mip_max = 4;
      uint32_t fc = fc_of();
      float bb[4], uu[4], vv[4];
      Set4(bb, -0.4f, -0.35f, -0.3f, 0);
      Set4(uu, 1.8f, 0.1f, 0.4f, 0);
      Set4(vv, 0.1f, 1.7f, 1.2f, 0);
      add("getBCF",
          "getBCF dim " + std::to_string(dim) + " clamp " + std::to_string(c),
          W0(16, fc, c == 5, dim == 0 ? kSrcXXX : kSrcXYZ),
          W1(kSwzXYZW, c & 2 ? 1 : 3, c & 2 ? 0 : 3, 3, 7, 3, 3, c != 4,
             c == 4),
          W2(false, 0, dim, c == 3 ? 1 : 0, 0, 0), f, 0, 0, 0, bb, uu, vv);
    }
  }
  return cases;
}

// Texel bytes of the self-test textures (noise, so any coordinate or weight
// difference shows).
inline uint8_t TexelByte(uint32_t seed) {
  seed ^= seed >> 16;
  seed *= 0x7FEB352Du;
  seed ^= seed >> 15;
  seed *= 0x846CA68Bu;
  seed ^= seed >> 16;
  return uint8_t(seed);
}

struct Push {
  uint32_t words[4];
  float base[4], du[4], dv[4], r1[4], r2[4], r3[4];
};

}  // namespace xps360_5t

static void Xps360UberTfetchSelfTest(const ui::vulkan::VulkanDevice* vd) {
  using namespace xe::ui::vulkan;
  using namespace xps360_5t;
  using clk = std::chrono::steady_clock;
  const VulkanDevice::Functions& dfn = vd->functions();
  const VkDevice dev = vd->device();
  const auto& props = vd->properties();
  const auto gpa = vd->vulkan_instance()->functions().vkGetDeviceProcAddr;
  auto vkCmdBeginRenderingP =
      PFN_vkCmdBeginRendering(gpa(dev, "vkCmdBeginRendering"));
  auto vkCmdEndRenderingP = PFN_vkCmdEndRendering(gpa(dev, "vkCmdEndRendering"));
  if (!vkCmdBeginRenderingP || !vkCmdEndRenderingP) {
    XELOGW("XPS360 5t selftest: SKIP - no dynamic rendering");
    return;
  }
  if (!props.shaderSampledImageArrayDynamicIndexing ||
      !props.descriptorBindingPartiallyBound ||
      !props.descriptorBindingSampledImageUpdateAfterBind) {
    XELOGW("XPS360 5t selftest: SKIP - no descriptor indexing");
    return;
  }
  const auto t_start = clk::now();
  std::vector<Case> cases = MakeCases();
  const uint32_t kTile = 32;
  const uint32_t case_count = uint32_t(cases.size());
  if (case_count * kTile > 16384) {
    XELOGW("XPS360 5t selftest: too many cases ({})", case_count);
    return;
  }

  // Everything created here is destroyed at the end (cleanup list).
  std::vector<VkImage> images;
  std::vector<VkImageView> views;
  std::vector<VkDeviceMemory> memories;
  std::vector<VkBuffer> buffers;
  std::vector<VkSampler> samplers;
  std::vector<VkPipeline> pipelines;
  VkDescriptorSetLayout set_layouts[4] = {};
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkQueryPool query_pool = VK_NULL_HANDLE;
  VkShaderModule vs_module = VK_NULL_HANDLE, ps_module = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<VulkanShader>> guest_shaders;
  std::string failure;

  do {
    // --- Textures: 2D array (64x64, 4 layers, 7 mips), cube (32, 6 mips),
    // 3D (16x16x8, 5 mips), RGBA8 with UNORM + SNORM views.
    struct TexDesc {
      VkImageType type;
      VkImageViewType view_type;
      uint32_t w, h, d, layers, mips;
      VkImageCreateFlags flags;
    } tex_desc[3] = {
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 64, 64, 1, 4, 7, 0},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, 32, 32, 1, 6, 6,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
        {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 16, 16, 8, 1, 5, 0}};
    VkImage tex_images[3] = {};
    VkImageView tex_views[6] = {};  // kind * 2 + signed
    size_t staging_size = 0;
    std::vector<VkBufferImageCopy> copies[3];
    for (uint32_t k = 0; k < 3; ++k) {
      const TexDesc& t = tex_desc[k];
      for (uint32_t m = 0; m < t.mips; ++m) {
        uint32_t mw = std::max(t.w >> m, 1u), mh = std::max(t.h >> m, 1u),
                 md = std::max(t.d >> m, 1u);
        VkBufferImageCopy c = {};
        c.bufferOffset = staging_size;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, t.layers};
        c.imageExtent = {mw, mh, md};
        copies[k].push_back(c);
        staging_size += size_t(mw) * mh * md * t.layers * 4;
      }
    }
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    if (!util::CreateDedicatedAllocationBuffer(
            vd, staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            util::MemoryPurpose::kUpload, staging, staging_mem)) {
      failure = "staging buffer";
      break;
    }
    buffers.push_back(staging);
    memories.push_back(staging_mem);
    {
      void* mapped = nullptr;
      dfn.vkMapMemory(dev, staging_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
      uint8_t* bytes = static_cast<uint8_t*>(mapped);
      for (size_t i = 0; i < staging_size; ++i) {
        bytes[i] = TexelByte(uint32_t(i) * 0x9E3779B9u + 0x1234567u);
      }
      VkMappedMemoryRange range = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = staging_mem;
      range.size = VK_WHOLE_SIZE;
      dfn.vkFlushMappedMemoryRanges(dev, 1, &range);
      dfn.vkUnmapMemory(dev, staging_mem);
    }
    bool ok = true;
    for (uint32_t k = 0; k < 3 && ok; ++k) {
      const TexDesc& t = tex_desc[k];
      VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.flags = t.flags | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      ic.imageType = t.type;
      ic.format = VK_FORMAT_R8G8B8A8_UNORM;
      ic.extent = {t.w, t.h, t.d};
      ic.mipLevels = t.mips;
      ic.arrayLayers = t.layers;
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkDeviceMemory mem = VK_NULL_HANDLE;
      if (!util::CreateDedicatedAllocationImage(
              vd, ic, util::MemoryPurpose::kDeviceLocal, tex_images[k], mem)) {
        ok = false;
        break;
      }
      images.push_back(tex_images[k]);
      memories.push_back(mem);
      for (uint32_t s = 0; s < 2; ++s) {
        VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = tex_images[k];
        vci.viewType = t.view_type;
        vci.format = s ? VK_FORMAT_R8G8B8A8_SNORM : VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.mips, 0,
                                t.layers};
        if (dfn.vkCreateImageView(dev, &vci, nullptr, &tex_views[k * 2 + s]) !=
            VK_SUCCESS) {
          ok = false;
          break;
        }
        views.push_back(tex_views[k * 2 + s]);
      }
    }
    if (!ok) {
      failure = "textures";
      break;
    }
    // --- Samplers: 0 linear, 1 point, 2 linear clamp.
    for (uint32_t s = 0; s < 3; ++s) {
      VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      sci.magFilter = s == 1 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
      sci.minFilter = sci.magFilter;
      sci.mipmapMode = s == 1 ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                              : VK_SAMPLER_MIPMAP_MODE_LINEAR;
      VkSamplerAddressMode am = s == 2 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
                                       : VK_SAMPLER_ADDRESS_MODE_REPEAT;
      sci.addressModeU = sci.addressModeV = sci.addressModeW = am;
      sci.maxLod = 16.0f;
      VkSampler sampler;
      if (dfn.vkCreateSampler(dev, &sci, nullptr, &sampler) != VK_SUCCESS) {
        ok = false;
        break;
      }
      samplers.push_back(sampler);
    }
    if (!ok) {
      failure = "samplers";
      break;
    }

    // --- Descriptor set layouts: set 1 = 6 dynamic uniform buffers, set 3 =
    // the 3g bindless layout (with the vertex stage), sets 0 / 2 empty.
    const VkShaderStageFlags stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    {
      VkDescriptorSetLayoutCreateInfo lci = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      dfn.vkCreateDescriptorSetLayout(dev, &lci, nullptr, &set_layouts[0]);
      dfn.vkCreateDescriptorSetLayout(dev, &lci, nullptr, &set_layouts[2]);
      VkDescriptorSetLayoutBinding ub[6] = {};
      for (uint32_t b = 0; b < 6; ++b) {
        ub[b].binding = b;
        ub[b].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        ub[b].descriptorCount = 1;
        ub[b].stageFlags = stages;
      }
      lci.bindingCount = 6;
      lci.pBindings = ub;
      dfn.vkCreateDescriptorSetLayout(dev, &lci, nullptr, &set_layouts[1]);
      VkDescriptorSetLayoutBinding bl[2] = {};
      bl[0].binding = 0;
      bl[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      bl[0].descriptorCount = SpirvShaderTranslator::kBindlessImageCount;
      bl[0].stageFlags = stages;
      bl[1].binding = 1;
      bl[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
      bl[1].descriptorCount = SpirvShaderTranslator::kBindlessSamplerCount;
      bl[1].stageFlags = stages;
      VkDescriptorBindingFlags bf[2] = {
          VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
              VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
          VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
              VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT};
      VkDescriptorSetLayoutBindingFlagsCreateInfo bfi = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
      bfi.bindingCount = 2;
      bfi.pBindingFlags = bf;
      VkDescriptorSetLayoutCreateInfo bci = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      bci.pNext = &bfi;
      bci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      bci.bindingCount = 2;
      bci.pBindings = bl;
      if (dfn.vkCreateDescriptorSetLayout(dev, &bci, nullptr,
                                          &set_layouts[3]) != VK_SUCCESS) {
        failure = "bindless set layout (vertex + fragment)";
        break;
      }
    }
    {
      VkPushConstantRange pcr = {stages, 0, sizeof(Push)};
      VkPipelineLayoutCreateInfo plci = {
          VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      plci.setLayoutCount = 4;
      plci.pSetLayouts = set_layouts;
      plci.pushConstantRangeCount = 1;
      plci.pPushConstantRanges = &pcr;
      if (dfn.vkCreatePipelineLayout(dev, &plci, nullptr, &layout) !=
          VK_SUCCESS) {
        failure = "pipeline layout";
        break;
      }
    }
    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 12},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         SpirvShaderTranslator::kBindlessImageCount},
        {VK_DESCRIPTOR_TYPE_SAMPLER,
         SpirvShaderTranslator::kBindlessSamplerCount}};
    VkDescriptorPoolCreateInfo dpci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    dpci.maxSets = 3;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) != VK_SUCCESS) {
      failure = "descriptor pool";
      break;
    }
    VkDescriptorSet set_translated = VK_NULL_HANDLE, set_uber = VK_NULL_HANDLE,
                    set_bindless = VK_NULL_HANDLE;
    {
      VkDescriptorSetLayout alloc_layouts[3] = {set_layouts[1], set_layouts[1],
                                                set_layouts[3]};
      VkDescriptorSet sets[3];
      VkDescriptorSetAllocateInfo dsai = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      dsai.descriptorPool = pool;
      dsai.descriptorSetCount = 3;
      dsai.pSetLayouts = alloc_layouts;
      if (dfn.vkAllocateDescriptorSets(dev, &dsai, sets) != VK_SUCCESS) {
        failure = "descriptor sets";
        break;
      }
      set_translated = sets[0];
      set_uber = sets[1];
      set_bindless = sets[2];
    }

    // --- Per-case constants: 4 KB a case (system 1 KB, fetch 1 KB,
    // translator index buffer 512 B at +2 KB, uber table 1 KB at +3 KB), then
    // float / bool-loop dummies.
    const VkDeviceSize kCaseStride = 4096;
    const VkDeviceSize shared_offset = kCaseStride * case_count;
    const VkDeviceSize constants_size = shared_offset + 8192 + 512;
    VkBuffer constants = VK_NULL_HANDLE;
    VkDeviceMemory constants_mem = VK_NULL_HANDLE;
    if (!util::CreateDedicatedAllocationBuffer(
            vd, constants_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            util::MemoryPurpose::kUpload, constants, constants_mem)) {
      failure = "constants buffer";
      break;
    }
    buffers.push_back(constants);
    memories.push_back(constants_mem);
    uint8_t* cmap = nullptr;
    dfn.vkMapMemory(dev, constants_mem, 0, VK_WHOLE_SIZE, 0,
                    reinterpret_cast<void**>(&cmap));
    std::memset(cmap, 0, size_t(constants_size));

    // --- Translate every case.
    SpirvShaderTranslator::Features features(vd);
    features.bindless_pixel_textures = true;
    features.fragment_shader_barycentric = false;
    SpirvShaderTranslator translator(features, false, false, false, false, 1,
                                     1);
    SpirvShaderTranslator::Modification modification(
        translator.GetDefaultPixelShaderModification(8));
    modification.pixel.interpolator_mask = 0xF;
    modification.pixel.color_targets_used = 0x1;  // host RT 0 bound
    // No MIN/MAX blend premultiply (0 = kZero would zero the color).
    modification.pixel.rt0_blend_rgb_factor_for_premult =
        xenos::BlendFactor::kOne;
    modification.pixel.rt0_blend_a_factor_for_premult = xenos::BlendFactor::kOne;
    std::vector<VkShaderModule> case_modules(case_count, VK_NULL_HANDLE);
    std::vector<uint8_t> case_ok(case_count, 0);
    StringBuffer disasm;
    uint32_t translate_failures = 0;
    const uint32_t uber_flags = Xps360UberTfetchFlags(vd, 1, 1);
    for (uint32_t i = 0; i < case_count; ++i) {
      const Case& c = cases[i];
      // CF: alloc colors, exec_end of 5 (4 fetch + 1 ALU) at address 1.
      uint32_t ucode[18] = {};
      const uint32_t cf0_d0 = 0, cf0_d1 = (2u << 9) | (12u << 12);
      const uint32_t cf1_d0 = 1u | (5u << 12) | (0x55u << 16);
      const uint32_t cf1_d1 = (1u << 9) | (2u << 12);
      ucode[0] = cf0_d0;
      ucode[1] = (cf0_d1 & 0xFFFF) | (cf1_d0 << 16);
      ucode[2] = (cf1_d0 >> 16) | (cf1_d1 << 16);
      ucode[3] = 24u | (1u << 5);                       // setTexLOD r1.x
      ucode[6] = 25u | (2u << 5) | (uint32_t(kSrcXYZ) << 26);  // setGradientH r2
      ucode[9] = 26u | (3u << 5) | (uint32_t(kSrcXYZ) << 26);  // setGradientV r3
      ucode[12] = c.words[0];
      ucode[13] = c.words[1];
      ucode[14] = c.words[2];
      // oC0 = max(r4, r4).
      ucode[15] = 0u | (1u << 15) | (0xFu << 16) | (50u << 26);
      ucode[16] = 0;
      ucode[17] = 4u | (4u << 8) | (4u << 16) | (2u << 24) | (7u << 29);
      auto shader = std::make_unique<VulkanShader>(
          vd, xenos::ShaderType::kPixel, 0x5770000000000000ull + i, ucode, 18,
          std::endian::little);
      shader->AnalyzeUcode(disasm);
      auto* translation = static_cast<VulkanShader::VulkanTranslation*>(
          shader->GetOrCreateTranslation(modification.value));
      if (translator.TranslateAnalyzedShader(*translation)) {
        case_modules[i] = translation->GetOrCreateShaderModule();
      }
      if (case_modules[i] == VK_NULL_HANDLE) {
        ++translate_failures;
        guest_shaders.push_back(std::move(shader));
        continue;
      }
      case_ok[i] = 1;
      // Constants.
      uint8_t* base = cmap + kCaseStride * i;
      SpirvShaderTranslator::SystemConstants sys = {};
      sys.flags = SpirvShaderTranslator::kSysFlag_AlphaPassIfLess |
                  SpirvShaderTranslator::kSysFlag_AlphaPassIfEqual |
                  SpirvShaderTranslator::kSysFlag_AlphaPassIfGreater;
      for (float& bias : sys.color_exp_bias) bias = 1.0f;
      sys.texture_swizzled_signs[c.fc >> 2] = uint32_t(c.signs)
                                              << (8 * (c.fc & 3));
      sys.texture_integer_scale_bits[c.fc] = c.integer_scale;
      std::memcpy(base, &sys, std::min(sizeof(sys), size_t(1024)));
      uint32_t* fetch_words = reinterpret_cast<uint32_t*>(base + 1024);
      std::memcpy(fetch_words + c.fc * 6, c.fetch, sizeof(c.fetch));
      // Translator index buffer: its bindings in translation order.
      uint32_t* indices = reinterpret_cast<uint32_t*>(base + 2048);
      const auto& tb = shader->GetTextureBindingsAfterTranslation();
      for (size_t b = 0; b < tb.size() && b < 96; ++b) {
        uint32_t kind =
            tb[b].dimension == xenos::FetchOpDimension::k3DOrStacked ? 2
            : tb[b].dimension == xenos::FetchOpDimension::kCube      ? 1
                                                                     : 0;
        indices[b] = kind * 2 + tb[b].is_signed;
      }
      const auto& sb = shader->GetSamplerBindingsAfterTranslation();
      for (size_t b = 0; b < sb.size() && b < 32; ++b) {
        indices[96 + b] = c.sampler;
      }
      // Uber table from the CPU gather of the same analyzed ucode.
      Xps360UberTfetchRequest request;
      Xps360UberTfetchGather(*shader, request);
      uint32_t* table = reinterpret_cast<uint32_t*>(base + 3072);
      for (uint32_t fc = 0; fc < 32; ++fc) {
        for (uint32_t e = 0; e < 6; ++e) {
          table[fc * 6 + e] = e;  // kind * 2 + signed = the view's slot
        }
      }
      uint32_t sampler_count = 0;
      for (const auto& s : request.samplers) {
        table[kXps360UberTftSamplerBase + sampler_count++] =
            (Xps360UberTfetchSamplerKey(s) << 16) | c.sampler;
      }
      table[kXps360UberTftSamplerCount] = sampler_count;
      table[kXps360UberTftFlags] = uber_flags;
      guest_shaders.push_back(std::move(shader));
    }
    {
      VkMappedMemoryRange range = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = constants_mem;
      range.size = VK_WHOLE_SIZE;
      dfn.vkFlushMappedMemoryRanges(dev, 1, &range);
    }

    // --- Descriptor writes.
    {
      VkDescriptorBufferInfo bi[12];
      VkWriteDescriptorSet w[14] = {};
      const VkDeviceSize ranges[6] = {1024, 4096, 4096, 256, 1024, 0};
      const VkDeviceSize offsets[6] = {0, shared_offset, shared_offset + 4096,
                                       shared_offset + 8192, 1024, 0};
      for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t b = 0; b < 6; ++b) {
          VkDescriptorBufferInfo& info = bi[s * 6 + b];
          info.buffer = constants;
          info.offset = b == 5 ? (s ? 3072 : 2048) : offsets[b];
          info.range = b == 5 ? (s ? 1024 : 512) : ranges[b];
          VkWriteDescriptorSet& wr = w[s * 6 + b];
          wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          wr.dstSet = s ? set_uber : set_translated;
          wr.dstBinding = b;
          wr.descriptorCount = 1;
          wr.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
          wr.pBufferInfo = &info;
        }
      }
      VkDescriptorImageInfo ii[6] = {};
      for (uint32_t v = 0; v < 6; ++v) {
        ii[v].imageView = tex_views[v];
        ii[v].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      }
      VkDescriptorImageInfo si[3] = {};
      for (uint32_t s = 0; s < 3; ++s) si[s].sampler = samplers[s];
      VkWriteDescriptorSet& wi = w[12];
      wi.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      wi.dstSet = set_bindless;
      wi.dstBinding = 0;
      wi.descriptorCount = 6;
      wi.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      wi.pImageInfo = ii;
      VkWriteDescriptorSet& ws = w[13];
      ws.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      ws.dstSet = set_bindless;
      ws.dstBinding = 1;
      ws.descriptorCount = 3;
      ws.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
      ws.pImageInfo = si;
      dfn.vkUpdateDescriptorSets(dev, 14, w, 0, nullptr);
    }

    // --- Pipelines: shared VS; translated PS per case; one uber PS.
    vs_module = util::CreateShaderModule(
        vd, xps360_5t_shaders::xps360_uber_tfetch_test_vs,
        sizeof(xps360_5t_shaders::xps360_uber_tfetch_test_vs));
    ps_module = util::CreateShaderModule(
        vd, xps360_5t_shaders::xps360_uber_tfetch_test_ps,
        sizeof(xps360_5t_shaders::xps360_uber_tfetch_test_ps));
    if (!vs_module || !ps_module) {
      failure = "test shader modules";
      break;
    }
    const VkFormat target_format = VK_FORMAT_R32G32B32A32_SFLOAT;
    auto make_pipeline = [&](VkShaderModule fs) -> VkPipeline {
      VkPipelineShaderStageCreateInfo st[2] = {};
      st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      st[0].module = vs_module;
      st[0].pName = "main";
      st[1] = st[0];
      st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      st[1].module = fs;
      VkPipelineVertexInputStateCreateInfo vi = {
          VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
      VkPipelineInputAssemblyStateCreateInfo ia = {
          VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
      ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      VkPipelineViewportStateCreateInfo vp = {
          VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
      vp.viewportCount = 1;
      vp.scissorCount = 1;
      VkPipelineRasterizationStateCreateInfo rs = {
          VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
      rs.polygonMode = VK_POLYGON_MODE_FILL;
      rs.cullMode = VK_CULL_MODE_NONE;
      rs.lineWidth = 1.0f;
      VkPipelineMultisampleStateCreateInfo ms = {
          VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
      ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
      VkPipelineColorBlendAttachmentState cba = {};
      cba.colorWriteMask = 0xF;
      VkPipelineColorBlendStateCreateInfo cb = {
          VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
      cb.attachmentCount = 1;
      cb.pAttachments = &cba;
      VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                               VK_DYNAMIC_STATE_SCISSOR};
      VkPipelineDynamicStateCreateInfo ds = {
          VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
      ds.dynamicStateCount = 2;
      ds.pDynamicStates = dyn;
      VkPipelineRenderingCreateInfo rci = {
          VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
      rci.colorAttachmentCount = 1;
      rci.pColorAttachmentFormats = &target_format;
      VkGraphicsPipelineCreateInfo gp = {
          VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
      gp.pNext = &rci;
      gp.stageCount = 2;
      gp.pStages = st;
      gp.pVertexInputState = &vi;
      gp.pInputAssemblyState = &ia;
      gp.pViewportState = &vp;
      gp.pRasterizationState = &rs;
      gp.pMultisampleState = &ms;
      gp.pColorBlendState = &cb;
      gp.pDynamicState = &ds;
      gp.layout = layout;
      VkPipeline pipeline = VK_NULL_HANDLE;
      if (dfn.vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr,
                                        &pipeline) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
      }
      pipelines.push_back(pipeline);
      return pipeline;
    };
    VkPipeline uber_pipeline = make_pipeline(ps_module);
    if (!uber_pipeline) {
      failure = "uber test pipeline";
      break;
    }
    std::vector<VkPipeline> case_pipelines(case_count, VK_NULL_HANDLE);
    uint32_t pipeline_failures = 0;
    for (uint32_t i = 0; i < case_count; ++i) {
      if (!case_ok[i]) continue;
      case_pipelines[i] = make_pipeline(case_modules[i]);
      if (!case_pipelines[i]) {
        case_ok[i] = 0;
        ++pipeline_failures;
      }
    }
    const auto t_built = clk::now();

    // --- Targets: the atlas (64 x 32 per case) and the 1024x1024 perf target.
    const uint32_t atlas_w = kTile * 2, atlas_h = kTile * case_count;
    const uint32_t perf_size = 1024;
    VkImage atlas = VK_NULL_HANDLE, perf_target = VK_NULL_HANDLE;
    VkImageView atlas_view = VK_NULL_HANDLE, perf_view = VK_NULL_HANDLE;
    for (uint32_t t = 0; t < 2 && ok; ++t) {
      VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = target_format;
      ic.extent = {t ? perf_size : atlas_w, t ? perf_size : atlas_h, 1};
      ic.mipLevels = 1;
      ic.arrayLayers = 1;
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      VkImage& img = t ? perf_target : atlas;
      VkDeviceMemory mem = VK_NULL_HANDLE;
      if (!util::CreateDedicatedAllocationImage(
              vd, ic, util::MemoryPurpose::kDeviceLocal, img, mem)) {
        ok = false;
        break;
      }
      images.push_back(img);
      memories.push_back(mem);
      VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = img;
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = target_format;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      VkImageView& view = t ? perf_view : atlas_view;
      if (dfn.vkCreateImageView(dev, &vci, nullptr, &view) != VK_SUCCESS) {
        ok = false;
        break;
      }
      views.push_back(view);
    }
    if (!ok) {
      failure = "targets";
      break;
    }
    const VkDeviceSize readback_size = VkDeviceSize(atlas_w) * atlas_h * 16;
    VkBuffer readback = VK_NULL_HANDLE;
    VkDeviceMemory readback_mem = VK_NULL_HANDLE;
    if (!util::CreateDedicatedAllocationBuffer(
            vd, readback_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            util::MemoryPurpose::kReadback, readback, readback_mem)) {
      failure = "readback buffer";
      break;
    }
    buffers.push_back(readback);
    memories.push_back(readback_mem);
    VkQueryPoolCreateInfo qpci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 32;
    dfn.vkCreateQueryPool(dev, &qpci, nullptr, &query_pool);

    // --- Record.
    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = vd->queue_family_graphics_compute();
    if (dfn.vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool) !=
        VK_SUCCESS) {
      failure = "command pool";
      break;
    }
    VkCommandBufferAllocateInfo cbai = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    dfn.vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkCommandBufferBeginInfo cbbi = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dfn.vkBeginCommandBuffer(cmd, &cbbi);
    dfn.vkCmdResetQueryPool(cmd, query_pool, 0, 32);
    {
      // Upload the textures.
      std::vector<VkImageMemoryBarrier> barriers;
      for (uint32_t k = 0; k < 3; ++k) {
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = tex_images[k];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, tex_desc[k].mips,
                              0, tex_desc[k].layers};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers.push_back(b);
      }
      for (uint32_t t = 0; t < 2; ++t) {
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = t ? perf_target : atlas;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barriers.push_back(b);
      }
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                               0, 0, nullptr, 0, nullptr,
                               uint32_t(barriers.size()), barriers.data());
      for (uint32_t k = 0; k < 3; ++k) {
        dfn.vkCmdCopyBufferToImage(cmd, staging, tex_images[k],
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   uint32_t(copies[k].size()),
                                   copies[k].data());
      }
      for (uint32_t k = 0; k < 3; ++k) {
        barriers[k].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[k].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[k].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers[k].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      }
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                               nullptr, 0, nullptr, 3, barriers.data());
    }
    auto bind_case = [&](uint32_t i, bool uber) {
      uint32_t dyn[6];
      const uint32_t case_base = uint32_t(kCaseStride * i);
      dyn[0] = case_base;  // system
      dyn[1] = 0;
      dyn[2] = 0;
      dyn[3] = 0;
      dyn[4] = case_base;  // fetch (1024 inside)
      dyn[5] = case_base;  // index buffer / table
      VkDescriptorSet s1 = uber ? set_uber : set_translated;
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  1, 1, &s1, 6, dyn);
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  3, 1, &set_bindless, 0, nullptr);
      const Case& c = cases[i];
      Push push;
      push.words[0] = c.words[0];
      push.words[1] = c.words[1];
      push.words[2] = c.words[2];
      push.words[3] = c.fc;
      std::memcpy(push.base, c.base, 16);
      std::memcpy(push.du, c.du, 16);
      std::memcpy(push.dv, c.dv, 16);
      std::memcpy(push.r1, c.r1, 16);
      std::memcpy(push.r2, c.r2, 16);
      std::memcpy(push.r3, c.r3, 16);
      dfn.vkCmdPushConstants(cmd, layout,
                             VK_SHADER_STAGE_VERTEX_BIT |
                                 VK_SHADER_STAGE_FRAGMENT_BIT,
                             0, sizeof(push), &push);
    };
    {
      VkRenderingAttachmentInfo att = {
          VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      att.imageView = atlas_view;
      att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
      ri.renderArea = {{0, 0}, {atlas_w, atlas_h}};
      ri.layerCount = 1;
      ri.colorAttachmentCount = 1;
      ri.pColorAttachments = &att;
      vkCmdBeginRenderingP(cmd, &ri);
      for (uint32_t i = 0; i < case_count; ++i) {
        if (!case_ok[i]) continue;
        for (uint32_t side = 0; side < 2; ++side) {
          VkViewport vpt = {float(side * kTile), float(i * kTile),
                            float(kTile), float(kTile), 0.0f, 1.0f};
          VkRect2D sc = {{int32_t(side * kTile), int32_t(i * kTile)},
                         {kTile, kTile}};
          dfn.vkCmdSetViewport(cmd, 0, 1, &vpt);
          dfn.vkCmdSetScissor(cmd, 0, 1, &sc);
          dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                side ? uber_pipeline : case_pipelines[i]);
          bind_case(i, side != 0);
          dfn.vkCmdDraw(cmd, 6, 1, 0, 0);
        }
      }
      vkCmdEndRenderingP(cmd);
    }
    // Perf: 3 representative cases, 1024x1024 x 4 draws each, both paths.
    uint32_t perf_cases[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    const char* perf_names[3] = {"2D implicit fc_lin u", "stacked mode 2 v0",
                                 "cube face 1 mode 0"};
    for (uint32_t p = 0; p < 3; ++p) {
      for (uint32_t i = 0; i < case_count; ++i) {
        if (case_ok[i] && cases[i].name.find(perf_names[p]) != std::string::npos) {
          perf_cases[p] = i;
          break;
        }
      }
    }
    {
      VkRenderingAttachmentInfo att = {
          VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      att.imageView = perf_view;
      att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
      ri.renderArea = {{0, 0}, {perf_size, perf_size}};
      ri.layerCount = 1;
      ri.colorAttachmentCount = 1;
      ri.pColorAttachments = &att;
      vkCmdBeginRenderingP(cmd, &ri);
      VkViewport vpt = {0.0f, 0.0f, float(perf_size), float(perf_size), 0.0f,
                        1.0f};
      VkRect2D sc = {{0, 0}, {perf_size, perf_size}};
      dfn.vkCmdSetViewport(cmd, 0, 1, &vpt);
      dfn.vkCmdSetScissor(cmd, 0, 1, &sc);
      for (uint32_t p = 0; p < 3; ++p) {
        if (perf_cases[p] == UINT32_MAX) continue;
        for (uint32_t side = 0; side < 2; ++side) {
          dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                side ? uber_pipeline
                                     : case_pipelines[perf_cases[p]]);
          bind_case(perf_cases[p], side != 0);
          dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  query_pool, p * 4 + side * 2);
          for (uint32_t r = 0; r < 4; ++r) {
            dfn.vkCmdDraw(cmd, 6, 1, 0, 0);
          }
          dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  query_pool, p * 4 + side * 2 + 1);
        }
      }
      vkCmdEndRenderingP(cmd);
    }
    {
      VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = atlas;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      dfn.vkCmdPipelineBarrier(cmd,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                               0, nullptr, 1, &b);
      VkBufferImageCopy cp = {};
      cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      cp.imageExtent = {atlas_w, atlas_h, 1};
      dfn.vkCmdCopyImageToBuffer(cmd, atlas,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 readback, 1, &cp);
      VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      dfn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                               nullptr, 0, nullptr);
    }
    dfn.vkEndCommandBuffer(cmd);
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    dfn.vkCreateFence(dev, &fci, nullptr, &fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r;
    {
      VulkanDevice::Queue::Acquisition qa =
          vd->AcquireQueue(vd->queue_family_graphics_compute(), 0);
      r = dfn.vkQueueSubmit(qa.queue(), 1, &si, fence);
    }
    if (r != VK_SUCCESS) {
      failure = fmt::format("submit {}", int(r));
      break;
    }
    r = dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull);
    if (r != VK_SUCCESS) {
      failure = fmt::format("fence {}", int(r));
      break;
    }

    // --- Compare.
    void* mapped = nullptr;
    dfn.vkMapMemory(dev, readback_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    {
      VkMappedMemoryRange mr = {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      mr.memory = readback_mem;
      mr.size = VK_WHOLE_SIZE;
      dfn.vkInvalidateMappedMemoryRanges(dev, 1, &mr);
    }
    const float* px = static_cast<const float*>(mapped);
    struct KindStats {
      std::string kind;
      uint64_t values = 0, exact = 0, close = 0;
      uint32_t cases = 0, cases_exact = 0;
    };
    std::vector<KindStats> kinds;
    uint64_t total_values = 0, total_exact = 0, total_close = 0;
    uint32_t total_cases_exact = 0, tested_cases = 0, logged = 0;
    uint64_t nonzero_values = 0;
    for (uint32_t i = 0; i < case_count; ++i) {
      if (!case_ok[i]) continue;
      ++tested_cases;
      const Case& c = cases[i];
      KindStats* ks = nullptr;
      for (KindStats& k : kinds) {
        if (k.kind == c.kind) ks = &k;
      }
      if (!ks) {
        kinds.push_back(KindStats());
        ks = &kinds.back();
        ks->kind = c.kind;
      }
      uint64_t exact = 0, close = 0, values = 0;
      float worst_t = 0, worst_u = 0, worst_diff = -1;
      uint32_t worst_x = 0, worst_y = 0, worst_ch = 0;
      for (uint32_t y = 0; y < kTile; ++y) {
        for (uint32_t x = 0; x < kTile; ++x) {
          const float* t = px + (size_t(i * kTile + y) * atlas_w + x) * 4;
          const float* u = t + kTile * 4;
          for (uint32_t ch = 0; ch < 4; ++ch) {
            ++values;
            uint32_t tb, ub;
            std::memcpy(&tb, &t[ch], 4);
            std::memcpy(&ub, &u[ch], 4);
            bool both_nan = std::isnan(t[ch]) && std::isnan(u[ch]);
            if (t[ch] != 0.0f) ++nonzero_values;
            if (tb == ub || both_nan) {
              ++exact;
              ++close;
              continue;
            }
            float diff = std::fabs(t[ch] - u[ch]);
            if (diff <= 1e-5f * std::max(1.0f, std::fabs(t[ch]))) {
              ++close;
            }
            if (!(diff <= worst_diff)) {
              worst_diff = diff;
              worst_t = t[ch];
              worst_u = u[ch];
              worst_x = x;
              worst_y = y;
              worst_ch = ch;
            }
          }
        }
      }
      ks->values += values;
      ks->exact += exact;
      ks->close += close;
      ++ks->cases;
      total_values += values;
      total_exact += exact;
      total_close += close;
      if (exact == values) {
        ++ks->cases_exact;
        ++total_cases_exact;
      } else if (logged < 60) {
        ++logged;
        XELOGI(
            "XPS360 5t selftest: case {} \"{}\": {}/{} exact, {} close; worst "
            "at ({},{}).{} translator {} uber {} (words {:08X} {:08X} "
            "{:08X})",
            i, c.name, exact, values, close, worst_x, worst_y, "xyzw"[worst_ch],
            worst_t, worst_u, c.words[0], c.words[1], c.words[2]);
      }
    }
    dfn.vkUnmapMemory(dev, readback_mem);
    for (const KindStats& k : kinds) {
      XELOGI(
          "XPS360 5t selftest: {:<14} {:3} cases, {:3} fully exact, values "
          "{:.3f}% exact, {:.3f}% within 1e-5",
          k.kind, k.cases, k.cases_exact, 100.0 * double(k.exact) / k.values,
          100.0 * double(k.close) / k.values);
    }
    // Timestamps.
    std::string perf;
    {
      uint64_t ts[12] = {};
      dfn.vkGetQueryPoolResults(dev, query_pool, 0, 12, sizeof(ts), ts,
                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
      const double pixels = double(perf_size) * perf_size * 4;
      for (uint32_t p = 0; p < 3; ++p) {
        if (perf_cases[p] == UINT32_MAX) continue;
        double t_ns = double(ts[p * 4 + 1] - ts[p * 4]) * props.timestampPeriod;
        double u_ns =
            double(ts[p * 4 + 3] - ts[p * 4 + 2]) * props.timestampPeriod;
        perf += fmt::format(
            " [{}: translated {:.3f} ns/px, uber tfetch {:.3f} ns/px, +{:.3f} "
            "ns per fetch]",
            perf_names[p], t_ns / pixels, u_ns / pixels,
            (u_ns - t_ns) / pixels);
      }
    }
    XELOGI(
        "XPS360 5t selftest: {} {} of {} cases fully exact, values {:.3f}% "
        "exact, {:.3f}% within 1e-5 ({} non-zero translator values); "
        "translate failures {}, pipeline failures {}; build {:.0f} ms, "
        "total {:.0f} ms",
        total_cases_exact == tested_cases ? "PASS" : "DIFF", total_cases_exact,
        tested_cases, 100.0 * double(total_exact) / std::max<uint64_t>(total_values, 1),
        100.0 * double(total_close) / std::max<uint64_t>(total_values, 1),
        nonzero_values, translate_failures, pipeline_failures,
        std::chrono::duration<double, std::milli>(t_built - t_start).count(),
        std::chrono::duration<double, std::milli>(clk::now() - t_start)
            .count());
    XELOGI("XPS360 5t selftest: cost (RADV, 1024x1024 x4 per path):{}", perf);
    dfn.vkUnmapMemory(dev, constants_mem);
  } while (false);
  if (!failure.empty()) {
    XELOGW("XPS360 5t selftest: FAIL - {}", failure);
  }
  if (fence) dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull);
  for (VkPipeline p : pipelines) dfn.vkDestroyPipeline(dev, p, nullptr);
  if (vs_module) dfn.vkDestroyShaderModule(dev, vs_module, nullptr);
  if (ps_module) dfn.vkDestroyShaderModule(dev, ps_module, nullptr);
  guest_shaders.clear();  // destroys the translated modules
  if (fence) dfn.vkDestroyFence(dev, fence, nullptr);
  if (cmd_pool) dfn.vkDestroyCommandPool(dev, cmd_pool, nullptr);
  if (query_pool) dfn.vkDestroyQueryPool(dev, query_pool, nullptr);
  if (layout) dfn.vkDestroyPipelineLayout(dev, layout, nullptr);
  if (pool) dfn.vkDestroyDescriptorPool(dev, pool, nullptr);
  for (VkDescriptorSetLayout l : set_layouts) {
    if (l) dfn.vkDestroyDescriptorSetLayout(dev, l, nullptr);
  }
  for (VkSampler s : samplers) dfn.vkDestroySampler(dev, s, nullptr);
  for (VkImageView v : views) dfn.vkDestroyImageView(dev, v, nullptr);
  for (VkImage i : images) dfn.vkDestroyImage(dev, i, nullptr);
  for (VkBuffer b : buffers) dfn.vkDestroyBuffer(dev, b, nullptr);
  for (VkDeviceMemory m : memories) dfn.vkFreeMemory(dev, m, nullptr);
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
