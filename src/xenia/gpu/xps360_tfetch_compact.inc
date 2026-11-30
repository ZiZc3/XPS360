/**
 * XPS360 cc-b: smaller texture-fetch code (ps5_tfetch_compact, OFF by
 * default). Included at the end of spirv_shader_translator_fetch.cc.
 *
 * A texture fetch writes the per-component sign handling out once per
 * result component: a switch on the post-swizzle TextureSign (unsigned,
 * signed, unsigned biased, gamma) with its own biased and gamma blocks - about
 * 40 SPIR-V instructions and 4 blocks a component, 4 components a fetch,
 * the biggest single part of every pixel shader's fetch code (COMPILE-COST.md).
 *
 * The compact form does the same operations on all four components at once:
 * one "any component biased" block and one "any component gamma" block with
 * the vector form of the same arithmetic, then a select per component by its
 * sign. Every component gets the result of exactly the operations the switch
 * would have run for it (each vector lane is the scalar operation, every
 * float operation keeps its NoContraction), so the shader's results are
 * bit-identical; only the SPIR-V is smaller and has fewer blocks. Lanes of
 * components the fetch does not use are never read (they are dead after the
 * driver splits the vectors).
 *
 * Only the translator's member switch selects it; the switch is set from
 * cvars::ps5_tfetch_compact where the Vulkan backend makes its translators.
 * Every binary cache of the title (VkPipelineCache, the driver's disk cache,
 * the stage-object binaries of ss) is keyed by the SPIR-V itself, so a
 * compact and a full translation never share an entry.
 */

namespace xe {
namespace gpu {

// The vector form of PWLGammaToLinear (spirv_shader_translator.cc), same
// operations lane by lane, for a float4 (the shared helper is for up to 3).
spv::Id SpirvShaderTranslator::Xps360PwlGammaToLinear4(spv::Id gamma) {
  const spv::Id value_type = type_float4_;
  const spv::Id bool_type = type_bool4_;
  const spv::Id const_vector_0 = builder_->smearFloatConstant(0.0f, value_type);
  // Saturate, flushing NaN to 0.
  gamma = builder_->createTriBuiltinCall(
      value_type, ext_inst_glsl_std_450_, GLSLstd450NClamp, gamma,
      const_vector_0, builder_->smearFloatConstant(1.0f, value_type));
  spv::Id is_piece_at_least_3 = builder_->createBinOp(
      spv::OpFOrdGreaterThanEqual, bool_type, gamma,
      builder_->smearFloatConstant(192.0f / 255.0f, value_type));
  spv::Id scale_3_or_2 = builder_->createTriOp(
      spv::OpSelect, value_type, is_piece_at_least_3,
      builder_->smearFloatConstant(8.0f / 1024.0f, value_type),
      builder_->smearFloatConstant(4.0f / 1024.0f, value_type));
  spv::Id offset_3_or_2 =
      builder_->createTriOp(spv::OpSelect, value_type, is_piece_at_least_3,
                            builder_->smearFloatConstant(-1024.0f, value_type),
                            builder_->smearFloatConstant(-256.0f, value_type));
  spv::Id is_piece_at_least_1 = builder_->createBinOp(
      spv::OpFOrdGreaterThanEqual, bool_type, gamma,
      builder_->smearFloatConstant(64.0f / 255.0f, value_type));
  spv::Id scale_1_or_0 = builder_->createTriOp(
      spv::OpSelect, value_type, is_piece_at_least_1,
      builder_->smearFloatConstant(2.0f / 1024.0f, value_type),
      builder_->smearFloatConstant(1.0f / 1024.0f, value_type));
  spv::Id offset_1_or_0 = builder_->createTriOp(
      spv::OpSelect, value_type, is_piece_at_least_1,
      builder_->smearFloatConstant(-64.0f, value_type), const_vector_0);
  spv::Id is_piece_at_least_2 = builder_->createBinOp(
      spv::OpFOrdGreaterThanEqual, bool_type, gamma,
      builder_->smearFloatConstant(96.0f / 255.0f, value_type));
  spv::Id scale =
      builder_->createTriOp(spv::OpSelect, value_type, is_piece_at_least_2,
                            scale_3_or_2, scale_1_or_0);
  spv::Id offset =
      builder_->createTriOp(spv::OpSelect, value_type, is_piece_at_least_2,
                            offset_3_or_2, offset_1_or_0);
  // linear = gamma * (255.0f * 1024.0f) * scale + offset
  spv::Id linear = builder_->createNoContractionBinOp(
      spv::OpFAdd, value_type,
      builder_->createNoContractionBinOp(
          spv::OpFMul, value_type,
          builder_->createNoContractionBinOp(
              spv::OpVectorTimesScalar, value_type, gamma,
              builder_->makeFloatConstant(255.0f * 1024.0f)),
          scale),
      offset);
  // linear += trunc(linear * scale)
  linear = builder_->createNoContractionBinOp(
      spv::OpFAdd, value_type, linear,
      builder_->createUnaryBuiltinCall(
          value_type, ext_inst_glsl_std_450_, GLSLstd450Trunc,
          builder_->createNoContractionBinOp(spv::OpFMul, value_type, linear,
                                             scale)));
  // linear *= 1.0f / 1023.0f
  return builder_->createNoContractionBinOp(
      spv::OpVectorTimesScalar, value_type, linear,
      builder_->makeFloatConstant(1.0f / 1023.0f));
}

// The sign step of a kTextureFetch for 2 or more nonzero result components.
// In: the post-swizzle signs (swizzled_signs[i], uint, for the used
// components), the unsigned / signed samples (float4), the packed integer
// scale bits; with the shader-side swizzle (no image_view_format_swizzle),
// result[] already holds the swizzled, unsigned-or-signed components.
// Out: result[i] for every component in used_components.
void SpirvShaderTranslator::Xps360TfetchSignsCompact(
    uint32_t used_components, const spv::Id* swizzled_signs,
    spv::Id sample_result_unsigned, spv::Id sample_result_signed,
    spv::Id integer_scale_bits_packed, spv::Id* result) {
  const bool view_swizzle = features_.image_view_format_swizzle;
  // The four signs, 0 (unsigned, never read) for unused components.
  id_vector_temp_.clear();
  for (uint32_t i = 0; i < 4; ++i) {
    id_vector_temp_.push_back((used_components & (UINT32_C(1) << i))
                                  ? swizzled_signs[i]
                                  : const_uint_0_);
  }
  const spv::Id signs =
      builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
  // The unsigned value of each component: what the biased and gamma paths
  // start from, and the result of an unsigned component.
  spv::Id source_unsigned;
  if (view_swizzle) {
    source_unsigned = sample_result_unsigned;
  } else {
    id_vector_temp_.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp_.push_back((used_components & (UINT32_C(1) << i))
                                    ? result[i]
                                    : const_float_0_);
    }
    source_unsigned =
        builder_->createCompositeConstruct(type_float4_, id_vector_temp_);
  }
  const spv::Id const_float4_1 = builder_->smearFloatConstant(1.0f, type_float4_);
  const spv::Id const_float4_2 = builder_->smearFloatConstant(2.0f, type_float4_);
  const spv::Id const_float4_minus_1 =
      builder_->smearFloatConstant(-1.0f, type_float4_);

  // Unsigned biased: (n - 2^(w - 1)) / (2^(w - 1) - 1), or 2 * u - 1 when the
  // width is unknown or 1 bit (the switch's block, per lane).
  const spv::Id is_biased = builder_->createBinOp(
      spv::OpIEqual, type_bool4_, signs,
      builder_->smearScalar(spv::NoPrecision,
                            builder_->makeUintConstant(uint32_t(
                                xenos::TextureSign::kUnsignedBiased)),
                            type_uint4_));
  spv::Id biased_result;
  {
    SpirvBuilder::IfBuilder if_biased(
        builder_->createUnaryOp(spv::OpAny, type_bool_, is_biased),
        spv::SelectionControlDontFlattenMask, *builder_);
    id_vector_temp_.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp_.push_back(builder_->makeUintConstant(6 * i));
    }
    // OpBitFieldUExtract(bits, 6 * i, 4) per lane.
    const spv::Id width_minus_1 = builder_->createBinOp(
        spv::OpBitwiseAnd, type_uint4_,
        builder_->createBinOp(
            spv::OpShiftRightLogical, type_uint4_,
            builder_->smearScalar(spv::NoPrecision, integer_scale_bits_packed,
                                  type_uint4_),
            builder_->makeCompositeConstant(type_uint4_, id_vector_temp_)),
        builder_->smearScalar(spv::NoPrecision, builder_->makeUintConstant(0xF),
                              type_uint4_));
    const spv::Id half = builder_->createUnaryOp(
        spv::OpConvertUToF, type_float4_,
        builder_->createBinOp(
            spv::OpShiftLeftLogical, type_uint4_,
            builder_->smearScalar(spv::NoPrecision,
                                  builder_->makeUintConstant(1), type_uint4_),
            width_minus_1));
    spv::Id exact = builder_->createNoContractionBinOp(
        spv::OpFSub, type_float4_,
        builder_->createNoContractionBinOp(
            spv::OpFMul, type_float4_, source_unsigned,
            builder_->createNoContractionBinOp(
                spv::OpFSub, type_float4_,
                builder_->createNoContractionBinOp(spv::OpFMul, type_float4_,
                                                   half, const_float4_2),
                const_float4_1)),
        half);
    exact = builder_->createNoContractionBinOp(
        spv::OpFDiv, type_float4_, exact,
        builder_->createNoContractionBinOp(spv::OpFSub, type_float4_, half,
                                           const_float4_1));
    spv::Id plain = builder_->createNoContractionBinOp(
        spv::OpFMul, type_float4_, source_unsigned, const_float4_2);
    plain = builder_->createNoContractionBinOp(spv::OpFAdd, type_float4_, plain,
                                               const_float4_minus_1);
    const spv::Id biased = builder_->createTriOp(
        spv::OpSelect, type_float4_,
        builder_->createBinOp(spv::OpINotEqual, type_bool4_, width_minus_1,
                              const_uint4_0_),
        exact, plain);
    if_biased.makeEndIf();
    biased_result = if_biased.createMergePhi(biased, source_unsigned);
  }

  // Gamma.
  const spv::Id is_gamma = builder_->createBinOp(
      spv::OpIEqual, type_bool4_, signs,
      builder_->smearScalar(
          spv::NoPrecision,
          builder_->makeUintConstant(uint32_t(xenos::TextureSign::kGamma)),
          type_uint4_));
  spv::Id gamma_result;
  {
    SpirvBuilder::IfBuilder if_gamma(
        builder_->createUnaryOp(spv::OpAny, type_bool_, is_gamma),
        spv::SelectionControlDontFlattenMask, *builder_);
    const spv::Id gamma = Xps360PwlGammaToLinear4(source_unsigned);
    if_gamma.makeEndIf();
    gamma_result = if_gamma.createMergePhi(gamma, source_unsigned);
  }

  // Per component: signed (only when not swizzled in the shader, where it is
  // already in result[]), biased, gamma, else unsigned.
  spv::Id selected = source_unsigned;
  if (view_swizzle) {
    selected = builder_->createTriOp(
        spv::OpSelect, type_float4_,
        builder_->createBinOp(
            spv::OpIEqual, type_bool4_, signs,
            builder_->smearScalar(
                spv::NoPrecision,
                builder_->makeUintConstant(uint32_t(xenos::TextureSign::kSigned)),
                type_uint4_)),
        sample_result_signed, selected);
  }
  selected = builder_->createTriOp(spv::OpSelect, type_float4_, is_biased,
                                   biased_result, selected);
  selected = builder_->createTriOp(spv::OpSelect, type_float4_, is_gamma,
                                   gamma_result, selected);
  for (uint32_t i = 0; i < 4; ++i) {
    if (used_components & (UINT32_C(1) << i)) {
      result[i] = builder_->createCompositeExtract(selected, type_float_, i);
    }
  }
}

}  // namespace gpu
}  // namespace xe
