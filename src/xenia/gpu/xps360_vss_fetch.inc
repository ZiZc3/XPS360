// XPS360 vss (SpeedShader v1.1): the translator's "layout as data" vertex
// fetch. Included at the end of spirv_shader_translator_fetch.cc (patch
// section "vss"); only reached on a translator that was switched with
// Xps360SetVertexLayoutAsData (the stand-in compile thread's own one).
//
// Every vertex fetch reads format / stride / offset / stream / signedness /
// swizzle from its entry of the uniform block (xps360_vss_layout.h) instead
// of the instruction; destination register, written components, index
// register and predicate stay the instruction's. The decode is the exact
// path's, value for value:
//  - address = base + floor(index) * stride + offset + word, the same bound
//    check and endian swap per word;
//  - integers: bit field (or the whole word) -> ConvertSToF / ConvertUToF ->
//    one NoContraction multiply by the scale the CPU computed with the
//    translator's own expression (1.0 for "integer" formats: exact) -> FMax
//    with -1 for signed normalized packed components;
//  - half floats: UnpackHalf2x16 of the same word; floats: a bit cast;
//  - a component the format lacks reads +0.0, constants are 0.0 / 1.0.
// It is NOT the ubershader's decoder (that one divides and has its own
// half-float routine: not bit-equal).

#include <algorithm>

#include "xenia/gpu/xps360_vss_layout.h"

namespace xe {
namespace gpu {

void SpirvShaderTranslator::Xps360VssStart() {
  std::vector<xps360_vss::Site> sites;
  xps360_vss_addresses_.clear();
  if (!xps360_vss::FindSites(current_shader().ucode_data().data(),
                             current_shader().ucode_data().size(), sites) ||
      sites.size() > xps360_vss::kMaxFetches) {
    // No block: every fetch stores zeros and the translation is marked failed
    // (the caller checks the same two things first and never gets here).
    return;
  }
  for (const xps360_vss::Site& site : sites) {
    xps360_vss_addresses_.push_back(site.address);
  }
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeArrayType(
      type_uint4_, builder_->makeUintConstant(xps360_vss::kBlockVectors),
      sizeof(uint32_t) * 4));
  builder_->addDecoration(id_vector_temp_.back(), spv::DecorationArrayStride,
                          sizeof(uint32_t) * 4);
  spv::Id type_layout =
      builder_->makeStructType(id_vector_temp_, "XeVssFetchLayout");
  builder_->addMemberName(type_layout, 0, "fetches");
  builder_->addMemberDecoration(type_layout, 0, spv::DecorationOffset, 0);
  builder_->addDecoration(type_layout, spv::DecorationBlock);
  uniform_xps360_vss_ = builder_->createVariable(
      spv::NoPrecision, spv::StorageClassUniform, type_layout,
      "xe_uniform_vss_fetch_layout");
  builder_->addDecoration(uniform_xps360_vss_, spv::DecorationDescriptorSet,
                          int(xps360_vss::kDescriptorSet));
  builder_->addDecoration(uniform_xps360_vss_, spv::DecorationBinding,
                          int(xps360_vss::kBinding));
  if (features_.spirv_version >= spv::Spv_1_4) {
    main_interface_.push_back(uniform_xps360_vss_);
  }
}

void SpirvShaderTranslator::Xps360VssFetch(
    const ParsedVertexFetchInstruction& instr) {
  const uint32_t write_mask = instr.result.GetUsedWriteMask();
  auto found = std::lower_bound(xps360_vss_addresses_.begin(),
                                xps360_vss_addresses_.end(),
                                uint16_t(current_instruction_address()));
  if (uniform_xps360_vss_ == spv::NoResult ||
      found == xps360_vss_addresses_.end() ||
      *found != current_instruction_address()) {
    EmitTranslationError("XPS360 vss: vertex fetch without a layout entry");
    StoreResult(instr.result, spv::NoResult);
    return;
  }
  const uint32_t ordinal = uint32_t(found - xps360_vss_addresses_.begin());

  EnsureBuildPointAvailable();

  // The index first, exactly where the exact path reads it.
  spv::Id index = GetOperandComponents(LoadOperandStorage(instr.operands[0]),
                                       instr.operands[0], 0b0001);
  index = builder_->createUnaryOp(
      spv::OpConvertFToS, type_int_,
      builder_->createUnaryBuiltinCall(type_float_, ext_inst_glsl_std_450_,
                                       GLSLstd450Floor, index));

  // The three vectors of the entry.
  spv::Id entry[xps360_vss::kEntryVectors];
  for (uint32_t i = 0; i < xps360_vss::kEntryVectors; ++i) {
    id_vector_temp_.clear();
    id_vector_temp_.push_back(const_int_0_);
    id_vector_temp_.push_back(builder_->makeIntConstant(
        int(ordinal * xps360_vss::kEntryVectors + i)));
    entry[i] = builder_->createLoad(
        builder_->createAccessChain(spv::StorageClassUniform,
                                    uniform_xps360_vss_, id_vector_temp_),
        spv::NoPrecision);
  }
  const spv::Id slot = builder_->createCompositeExtract(entry[0], type_uint_, 0);
  const spv::Id stride = builder_->createUnaryOp(
      spv::OpBitcast, type_int_,
      builder_->createCompositeExtract(entry[0], type_uint_, 1));
  const spv::Id offset = builder_->createUnaryOp(
      spv::OpBitcast, type_int_,
      builder_->createCompositeExtract(entry[0], type_uint_, 2));
  const spv::Id flags = builder_->createCompositeExtract(entry[0], type_uint_, 3);

  // The two words of the fetch constant: a vertex fetch constant is one third
  // of a 6-dword fetch constant, so its words are .xy or .zw of one vector.
  id_vector_temp_.clear();
  id_vector_temp_.push_back(const_int_0_);
  id_vector_temp_.push_back(builder_->createBinOp(
      spv::OpShiftRightLogical, type_uint_, slot,
      builder_->makeUintConstant(1)));
  const spv::Id fetch_constant = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_fetch_constants_, id_vector_temp_),
      spv::NoPrecision);
  const spv::Id slot_odd = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, slot,
                            builder_->makeUintConstant(1)),
      const_uint_0_);
  const spv::Id fetch_constant_word_0 = builder_->createTriOp(
      spv::OpSelect, type_uint_, slot_odd,
      builder_->createCompositeExtract(fetch_constant, type_uint_, 2),
      builder_->createCompositeExtract(fetch_constant, type_uint_, 0));
  const spv::Id fetch_constant_word_1 = builder_->createTriOp(
      spv::OpSelect, type_uint_, slot_odd,
      builder_->createCompositeExtract(fetch_constant, type_uint_, 3),
      builder_->createCompositeExtract(fetch_constant, type_uint_, 1));

  // Base, end and element address - the exact path's operations.
  const spv::Id base = builder_->createUnaryOp(
      spv::OpBitcast, type_int_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_,
          builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                fetch_constant_word_0,
                                builder_->makeUintConstant(2)),
          builder_->makeUintConstant(0x1FFFFFFF >> 2)));
  const spv::Id fetch_end = builder_->createBinOp(
      spv::OpIAdd, type_int_, base,
      builder_->createUnaryOp(
          spv::OpBitcast, type_int_,
          builder_->createBinOp(
              spv::OpBitwiseAnd, type_uint_,
              builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                    fetch_constant_word_1,
                                    builder_->makeUintConstant(2)),
              builder_->makeUintConstant((uint32_t(1) << 24) - 1))));
  const spv::Id element = builder_->createBinOp(
      spv::OpIAdd, type_int_,
      builder_->createBinOp(
          spv::OpIAdd, type_int_, base,
          builder_->createBinOp(spv::OpIMul, type_int_, index, stride)),
      offset);
  const spv::Id endian = builder_->createBinOp(
      spv::OpBitwiseAnd, type_uint_, fetch_constant_word_1,
      builder_->makeUintConstant(0b11));

  const spv::Id is_signed = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, flags,
                            builder_->makeUintConstant(xps360_vss::kFlagSigned)),
      const_uint_0_);
  const spv::Id is_clamped = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, flags,
                            builder_->makeUintConstant(xps360_vss::kFlagClamp)),
      const_uint_0_);
  const spv::Id kind = builder_->createBinOp(
      spv::OpBitwiseAnd, type_uint_,
      builder_->createBinOp(
          spv::OpShiftRightLogical, type_uint_, flags,
          builder_->makeUintConstant(xps360_vss::kFlagKindShift)),
      builder_->makeUintConstant(3));
  const spv::Id is_half = builder_->createBinOp(
      spv::OpIEqual, type_bool_, kind,
      builder_->makeUintConstant(xps360_vss::kKindHalf));
  const spv::Id is_float = builder_->createBinOp(
      spv::OpIEqual, type_bool_, kind,
      builder_->makeUintConstant(xps360_vss::kKindFloat));
  const spv::Id const_float_minus_1 = builder_->makeFloatConstant(-1.0f);

  // The four format components.
  spv::Id components[4];
  for (uint32_t i = 0; i < 4; ++i) {
    const spv::Id packing =
        builder_->createCompositeExtract(entry[1], type_uint_, i);
    const spv::Id word_address = builder_->createBinOp(
        spv::OpIAdd, type_int_, element,
        builder_->createUnaryOp(
            spv::OpBitcast, type_int_,
            builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, packing,
                                  builder_->makeUintConstant(3))));
    // Words at or past the end of the fetch buffer read as 0 (exact path).
    const spv::Id loaded_word = LoadUint32FromSharedMemory(word_address);
    const spv::Id word_in_bounds = builder_->createBinOp(
        spv::OpULessThan, type_bool_, word_address, fetch_end);
    spv::Id word = builder_->createTriOp(spv::OpSelect, type_uint_,
                                         word_in_bounds, loaded_word,
                                         const_uint_0_);
    word = EndianSwap32Uint(word, endian);
    const spv::Id word_signed =
        builder_->createUnaryOp(spv::OpBitcast, type_int_, word);
    const spv::Id field_offset = builder_->createUnaryOp(
        spv::OpBitcast, type_int_,
        builder_->createBinOp(
            spv::OpBitwiseAnd, type_uint_,
            builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                  packing, builder_->makeUintConstant(8)),
            builder_->makeUintConstant(31)));
    const spv::Id field_width = builder_->createUnaryOp(
        spv::OpBitcast, type_int_,
        builder_->createBinOp(
            spv::OpBitwiseAnd, type_uint_,
            builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                  packing, builder_->makeUintConstant(16)),
            builder_->makeUintConstant(63)));
    const spv::Id whole_word = builder_->createBinOp(
        spv::OpINotEqual, type_bool_,
        builder_->createBinOp(
            spv::OpBitwiseAnd, type_uint_, packing,
            builder_->makeUintConstant(xps360_vss::kComponentWholeWord)),
        const_uint_0_);
    const spv::Id integer_unsigned = builder_->createTriOp(
        spv::OpSelect, type_uint_, whole_word, word,
        builder_->createTriOp(spv::OpBitFieldUExtract, type_uint_, word,
                              field_offset, field_width));
    const spv::Id integer_signed = builder_->createTriOp(
        spv::OpSelect, type_int_, whole_word, word_signed,
        builder_->createTriOp(spv::OpBitFieldSExtract, type_int_, word_signed,
                              field_offset, field_width));
    spv::Id from_integer = builder_->createTriOp(
        spv::OpSelect, type_float_, is_signed,
        builder_->createUnaryOp(spv::OpConvertSToF, type_float_,
                                integer_signed),
        builder_->createUnaryOp(spv::OpConvertUToF, type_float_,
                                integer_unsigned));
    from_integer = builder_->createNoContractionBinOp(
        spv::OpFMul, type_float_, from_integer,
        builder_->createUnaryOp(
            spv::OpBitcast, type_float_,
            builder_->createCompositeExtract(entry[2], type_uint_, i)));
    from_integer = builder_->createTriOp(
        spv::OpSelect, type_float_, is_clamped,
        builder_->createBinBuiltinCall(type_float_, ext_inst_glsl_std_450_,
                                       GLSLstd450FMax, from_integer,
                                       const_float_minus_1),
        from_integer);
    const spv::Id from_half = builder_->createCompositeExtract(
        builder_->createUnaryBuiltinCall(type_float2_, ext_inst_glsl_std_450_,
                                         GLSLstd450UnpackHalf2x16, word),
        type_float_, i & 1);
    const spv::Id from_float =
        builder_->createUnaryOp(spv::OpBitcast, type_float_, word);
    components[i] = builder_->createTriOp(
        spv::OpSelect, type_float_, is_half, from_half,
        builder_->createTriOp(spv::OpSelect, type_float_, is_float,
                              from_float, from_integer));
  }

  // The written destination components, each from its source.
  spv::Id written[4];
  uint32_t written_count = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    if (!(write_mask & (uint32_t(1) << i))) {
      continue;
    }
    const spv::Id source = builder_->createBinOp(
        spv::OpBitwiseAnd, type_uint_,
        builder_->createBinOp(
            spv::OpShiftRightLogical, type_uint_, flags,
            builder_->makeUintConstant(xps360_vss::kFlagSwizzleShift + 3 * i)),
        builder_->makeUintConstant(7));
    spv::Id value = builder_->createTriOp(
        spv::OpSelect, type_float_,
        builder_->createBinOp(
            spv::OpIEqual, type_bool_, source,
            builder_->makeUintConstant(xps360_vss::kSourceOne)),
        const_float_1_, const_float_0_);
    for (uint32_t j = 4; j-- > 0;) {
      value = builder_->createTriOp(
          spv::OpSelect, type_float_,
          builder_->createBinOp(spv::OpIEqual, type_bool_, source,
                                builder_->makeUintConstant(j)),
          components[j], value);
    }
    written[written_count++] = value;
  }
  if (!written_count) {
    StoreResult(instr.result, spv::NoResult);
    BisectSnapshotAfterInstruction();
    return;
  }
  spv::Id result;
  if (written_count > 1) {
    id_vector_temp_.clear();
    id_vector_temp_.insert(id_vector_temp_.cend(), written,
                           written + written_count);
    result = builder_->createCompositeConstruct(
        type_float_vectors_[written_count - 1], id_vector_temp_);
  } else {
    result = written[0];
  }
  // Stored with the identity swizzle over the instruction's own write mask:
  // the swizzle was applied above, from the block.
  InstructionResult store = instr.result;
  for (uint32_t i = 0; i < 4; ++i) {
    store.components[i] =
        SwizzleSource(uint32_t(SwizzleSource::kX) + i);
  }
  StoreResult(store, result);
  BisectSnapshotAfterInstruction();
}

}  // namespace gpu
}  // namespace xe
