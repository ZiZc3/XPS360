// XPS360 dt-k: Edge's line geometry shader in the vertex shader
// (HostVertexShaderType::kLineListAsTriangleStrip, ps5_lines_in_vs) -
// SpirvShaderTranslator members, included by spirv_shader_translator.cc.
// See xenia/gpu/xps360_dtk_lines.h.
//
// Host vertex = 4 * segment + corner (Edge's builtin two-triangle strip,
// the GS's output order): corners 0 / 1 = both sides of the segment's first
// end, 2 / 3 = of its second end. The translated guest body runs twice in the
// rectangle-list loop of StartTranslation / CompleteTranslation: run 0 for
// the end this host vertex does not belong to (Edge's tail transform applied
// to its position at the end of the run, kept with its kill), run 1 for its
// own end (the outputs stay; the position output carries over from run 0 as
// in the rectangle loop). CompleteVertexOrTessEvalShaderInMain then does the
// line GS on both host positions (Xps360LineExpand).
//
// Exactness: the GS (spirv_builtin_geometry_shader.cc kLineList) runs in
// round-to-nearest (ACO switches the mode for the GS part of a merged VS +
// GS), the VS in round-toward-zero (alu_round_toward_zero in hardware). Every
// product / sum / difference of the GS is computed here exactly as a
// round-to-nearest float op: in double (exact products; sums rounded to 53
// bits, harmless before the 24-bit rounding as 53 >= 2 * 24 + 2) and rounded
// to float with round-half-even in integer code (Xps360LineRne, with Edge's
// flush of denormal results). The reciprocals and the square root are the
// native ops the GS uses (ACO: v_rcp_f32 / v_sqrt_f32), here in the VS mode.
// The NaN-position, both-killed ("and" kill) and length > 0 drops of the GS
// become a NaN position on all 4 corners. The direct translator's line head
// (xps360_dt/src/xenos_stages.inc) computes the same values with the
// hardware mode switched instead (s_round_mode around the GS ops).

#include "xenia/gpu/xps360_dtk_lines.h"

namespace xe {
namespace gpu {

static_assert(SpirvShaderTranslator::kSysFlag_Count <=
                  xps360_dtk::kLineFlagStripShift,
              "XPS360 dt-k: line flag bits overlap Edge's flags");

bool SpirvShaderTranslator::IsXps360LineAsTriangleStrip() const {
  return IsSpirvVertexShader() &&
         xps360_dtk::IsLineVs(
             GetSpirvShaderModification().vertex.host_vertex_shader_type);
}

// The 2 guest vertex indices of this host vertex's segment, in run order
// (other end, own end), each with Edge's rect-path index load.
void SpirvShaderTranslator::Xps360LineIndexLoads() {
  builder_->addCapability(spv::Capability::Float64);  // Xps360LineRne
  spv::Id host_vertex_index = builder_->createUnaryOp(
      spv::OpBitcast, type_uint_,
      builder_->createLoad(input_vertex_index_, spv::NoPrecision));
  var_xps360_line_guest_indices_ = builder_->createVariable(
      spv::NoPrecision, spv::StorageClassFunction,
      builder_->makeArrayType(type_int_, builder_->makeUintConstant(2), -1),
      "xe_var_xps360_line_guest_indices");
  var_xps360_line_other_position_ = builder_->createVariable(
      spv::NoPrecision, spv::StorageClassFunction, type_float4_,
      "xe_var_xps360_line_other_position", const_float4_0_);
  var_xps360_line_other_killed_ = builder_->createVariable(
      spv::NoPrecision, spv::StorageClassFunction, type_bool_,
      "xe_var_xps360_line_other_killed", builder_->makeBoolConstant(false));
  xps360_line_own_killed_ = spv::NoResult;

  spv::Id const_uint_1 = builder_->makeUintConstant(1);
  spv::Id const_uint_2 = builder_->makeUintConstant(2);
  spv::Id segment = builder_->createBinOp(
      spv::OpShiftRightLogical, type_uint_, host_vertex_index, const_uint_2);
  spv::Id is_list = builder_->createBinOp(
      spv::OpIEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(xps360_dtk::kLineFlagStrip |
                                     xps360_dtk::kLineFlagLoop)),
      const_uint_0_);
  spv::Id is_loop = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_,
                            main_system_constant_flags_,
                            builder_->makeUintConstant(xps360_dtk::kLineFlagLoop)),
      const_uint_0_);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->makeIntConstant(kSystemConstantVertexIndexCount));
  spv::Id vertex_index_count = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  spv::Id end0 = builder_->createTriOp(
      spv::OpSelect, type_uint_, is_list,
      builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_, segment,
                            const_uint_1),
      segment);
  spv::Id end1 =
      builder_->createBinOp(spv::OpIAdd, type_uint_, end0, const_uint_1);
  end1 = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_, is_loop,
          builder_->createBinOp(spv::OpIEqual, type_bool_, end1,
                                vertex_index_count)),
      const_uint_0_, end1);
  spv::Id own_is_end1 = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, host_vertex_index,
                            const_uint_2),
      const_uint_0_);
  spv::Id run_index[2] = {
      builder_->createTriOp(spv::OpSelect, type_uint_, own_is_end1, end0, end1),
      builder_->createTriOp(spv::OpSelect, type_uint_, own_is_end1, end1, end0),
  };

  // Edge's index load (StartVertexOrTessEvalShaderInMain, rectangle part).
  spv::Id load_vertex_index = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(static_cast<unsigned int>(
              kSysFlag_ComputeOrPrimitiveVertexIndexLoad))),
      const_uint_0_);
  spv::Id vertex_index_is_32bit = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(static_cast<unsigned int>(
              kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit))),
      const_uint_0_);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->makeIntConstant(kSystemConstantVertexIndexLoadAddress));
  spv::Id vertex_index_load_address_base = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->makeIntConstant(kSystemConstantVertexIndexEndian));
  spv::Id vertex_index_endian = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->makeIntConstant(kSystemConstantVertexBaseIndex));
  spv::Id vertex_base_index = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  for (uint32_t i = 0; i < 2; ++i) {
    spv::Id vertex_index = run_index[i];
    spv::Id vertex_index_in_bounds = builder_->createBinOp(
        spv::OpULessThan, type_bool_, vertex_index, vertex_index_count);
    spv::Id load_vertex_index_safe =
        builder_->createBinOp(spv::OpLogicalAnd, type_bool_,
                              load_vertex_index, vertex_index_in_bounds);
    SpirvBuilder::IfBuilder load_vertex_index_if(
        load_vertex_index_safe, spv::SelectionControlDontFlattenMask,
        *builder_);
    spv::Id loaded_vertex_index = spv::NoResult;
    {
      spv::Id vertex_index_address = builder_->createBinOp(
          spv::OpIAdd, type_uint_, vertex_index_load_address_base,
          builder_->createBinOp(
              spv::OpShiftLeftLogical, type_uint_, vertex_index,
              builder_->createTriOp(spv::OpSelect, type_uint_,
                                    vertex_index_is_32bit, const_uint_2,
                                    const_uint_1)));
      loaded_vertex_index = LoadUint32FromSharedMemory(builder_->createUnaryOp(
          spv::OpBitcast, type_int_,
          builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                vertex_index_address, const_uint_2)));
      loaded_vertex_index = builder_->createTriOp(
          spv::OpSelect, type_uint_, vertex_index_is_32bit,
          loaded_vertex_index,
          builder_->createTriOp(
              spv::OpBitFieldUExtract, type_uint_, loaded_vertex_index,
              builder_->createBinOp(
                  spv::OpShiftLeftLogical, type_uint_,
                  builder_->createBinOp(spv::OpBitwiseAnd, type_uint_,
                                        vertex_index_address, const_uint_2),
                  builder_->makeUintConstant(4 - 1)),
              builder_->makeUintConstant(16)));
      loaded_vertex_index =
          EndianSwap32Uint(loaded_vertex_index, vertex_index_endian);
    }
    load_vertex_index_if.makeEndIf();
    vertex_index =
        load_vertex_index_if.createMergePhi(loaded_vertex_index, vertex_index);
    vertex_index = builder_->createTriOp(spv::OpSelect, type_uint_,
                                         vertex_index_in_bounds, vertex_index,
                                         const_uint_0_);
    spv::Id guest_vertex_index = builder_->createBinOp(
        spv::OpIAdd, type_int_,
        builder_->createUnaryOp(spv::OpBitcast, type_int_, vertex_index),
        vertex_base_index);
    id_vector_temp_.clear();
    id_vector_temp_.push_back(builder_->makeIntConstant(int(i)));
    builder_->createStore(
        guest_vertex_index,
        builder_->createAccessChain(spv::StorageClassFunction,
                                    var_xps360_line_guest_indices_,
                                    id_vector_temp_));
  }
}

// Edge's CompleteVertexOrTessEvalShaderInMain transform (W format, XY / Z
// divided by W, NDC scale / offset; no user clip planes on this path) and
// vertex kill of a guest position, with the same operations.
spv::Id SpirvShaderTranslator::Xps360LineHostPosition(spv::Id guest_position,
                                                      spv::Id kill_value,
                                                      spv::Id* killed_and) {
  Modification shader_modification = GetSpirvShaderModification();
  spv::Id position_w =
      builder_->createCompositeExtract(guest_position, type_float_, 3);
  spv::Id is_w_not_reciprocal = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(
              static_cast<unsigned int>(kSysFlag_WNotReciprocal))),
      const_uint_0_);
  spv::Id guest_position_w_inv = builder_->createNoContractionBinOp(
      spv::OpFDiv, type_float_, const_float_1_, position_w);
  position_w =
      builder_->createTriOp(spv::OpSelect, type_float_, is_w_not_reciprocal,
                            position_w, guest_position_w_inv);
  uint_vector_temp_.clear();
  uint_vector_temp_.push_back(0);
  uint_vector_temp_.push_back(1);
  spv::Id position_xy = builder_->createRvalueSwizzle(
      spv::NoPrecision, type_float2_, guest_position, uint_vector_temp_);
  spv::Id is_xy_divided_by_w = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(
              static_cast<unsigned int>(kSysFlag_XYDividedByW))),
      const_uint_0_);
  spv::Id guest_position_xy_mul_w = builder_->createNoContractionBinOp(
      spv::OpVectorTimesScalar, type_float2_, position_xy, position_w);
  position_xy = builder_->createTriOp(
      spv::OpSelect, type_float2_,
      builder_->smearScalar(spv::NoPrecision, is_xy_divided_by_w, type_bool2_),
      guest_position_xy_mul_w, position_xy);
  spv::Id position_z =
      builder_->createCompositeExtract(guest_position, type_float_, 2);
  spv::Id is_z_divided_by_w = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(
          spv::OpBitwiseAnd, type_uint_, main_system_constant_flags_,
          builder_->makeUintConstant(
              static_cast<unsigned int>(kSysFlag_ZDividedByW))),
      const_uint_0_);
  spv::Id guest_position_z_mul_w = builder_->createNoContractionBinOp(
      spv::OpFMul, type_float_, position_z, position_w);
  position_z =
      builder_->createTriOp(spv::OpSelect, type_float_, is_z_divided_by_w,
                            guest_position_z_mul_w, position_z);
  spv::Id position_xyz;
  {
    std::unique_ptr<spv::Instruction> composite_construct_op =
        std::make_unique<spv::Instruction>(
            builder_->getUniqueId(), type_float3_, spv::OpCompositeConstruct);
    composite_construct_op->addIdOperand(position_xy);
    composite_construct_op->addIdOperand(position_z);
    position_xyz = composite_construct_op->getResultId();
    builder_->getBuildPoint()->addInstruction(std::move(composite_construct_op));
  }
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeIntConstant(kSystemConstantNdcScale));
  spv::Id ndc_scale = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  position_xyz = builder_->createNoContractionBinOp(spv::OpFMul, type_float3_,
                                                    position_xyz, ndc_scale);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->makeIntConstant(kSystemConstantNdcOffset));
  spv::Id ndc_offset = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  spv::Id ndc_offset_mul_w = builder_->createNoContractionBinOp(
      spv::OpVectorTimesScalar, type_float3_, ndc_offset, position_w);
  position_xyz = builder_->createNoContractionBinOp(
      spv::OpFAdd, type_float3_, position_xyz, ndc_offset_mul_w);
  *killed_and = builder_->makeBoolConstant(false);
  if (kill_value != spv::NoResult) {
    spv::Id vertex_killed = builder_->createBinOp(
        spv::OpINotEqual, type_bool_,
        builder_->createBinOp(
            spv::OpBitwiseAnd, type_uint_,
            builder_->createUnaryOp(spv::OpBitcast, type_uint_, kill_value),
            builder_->makeUintConstant(UINT32_C(0x7FFFFFFF))),
        const_uint_0_);
    if (shader_modification.vertex.vertex_kill_and) {
      *killed_and = vertex_killed;
    } else {
      position_w = builder_->createTriOp(
          spv::OpSelect, type_float_, vertex_killed,
          builder_->createUnaryOp(
              spv::OpBitcast, type_float_,
              builder_->makeUintConstant(UINT32_C(0x7FC00000))),
          position_w);
    }
  }
  id_vector_temp_.clear();
  for (uint32_t i = 0; i < 3; ++i)
    id_vector_temp_.push_back(
        builder_->createCompositeExtract(position_xyz, type_float_, i));
  id_vector_temp_.push_back(position_w);
  return builder_->createCompositeConstruct(type_float4_, id_vector_temp_);
}

// End of a loop run (CompleteTranslation): run 0 keeps the other end.
void SpirvShaderTranslator::Xps360LineRunEnd() {
  SpirvBuilder::IfBuilder run0_if(
      builder_->createBinOp(spv::OpIEqual, type_bool_,
                            main_rect_list_loop_vertex_index_, const_int_0_),
      spv::SelectionControlDontFlattenMask, *builder_);
  {
    id_vector_temp_.clear();
    id_vector_temp_.push_back(
        builder_->makeIntConstant(kOutputPerVertexMemberPosition));
    spv::Id position = builder_->createLoad(
        builder_->createAccessChain(spv::StorageClassOutput,
                                    output_per_vertex_, id_vector_temp_),
        spv::NoPrecision);
    spv::Id kill_value = spv::NoResult;
    if (current_shader().writes_point_size_edge_flag_kill_vertex() & 0b100) {
      id_vector_temp_.clear();
      id_vector_temp_.push_back(builder_->makeIntConstant(2));
      kill_value = builder_->createLoad(
          builder_->createAccessChain(spv::StorageClassFunction,
                                      var_main_point_size_edge_flag_kill_vertex_,
                                      id_vector_temp_),
          spv::NoPrecision);
    }
    spv::Id killed_and;
    builder_->createStore(Xps360LineHostPosition(position, kill_value, &killed_and),
                          var_xps360_line_other_position_);
    builder_->createStore(killed_and, var_xps360_line_other_killed_);
  }
  run0_if.makeEndIf();
}

// The kill "and" of this end (the tail): no cull distance on the expanded
// vertices (the GS outputs none) - the segment is dropped when both ends are
// killed (Xps360LineExpand).
void SpirvShaderTranslator::Xps360LineKillAnd(spv::Id vertex_killed) {
  Modification shader_modification = GetSpirvShaderModification();
  uint32_t vertex_kill_cull_distance_index =
      shader_modification.vertex.user_clip_plane_cull
          ? shader_modification.vertex.user_clip_plane_count
          : 0;
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeIntConstant(
      int(output_per_vertex_cull_distance_member_index_)));
  id_vector_temp_.push_back(
      builder_->makeIntConstant(int(vertex_kill_cull_distance_index)));
  builder_->createStore(const_float_0_,
                        builder_->createAccessChain(spv::StorageClassOutput,
                                                    output_per_vertex_,
                                                    id_vector_temp_));
  xps360_line_own_killed_ = vertex_killed;
}

// A float32 op of the line GS (round to nearest even, denormal results
// flushed) in the round-toward-zero vertex shader: the exact (product) or
// 53-bit (sum) double result rounded to float in integer code.
spv::Id SpirvShaderTranslator::Xps360LineRne(spv::Op op, spv::Id a, spv::Id b) {
  spv::Id type_double = builder_->makeFloatType(64);
  spv::Id d = builder_->createNoContractionBinOp(
      op, type_double, builder_->createUnaryOp(spv::OpFConvert, type_double, a),
      builder_->createUnaryOp(spv::OpFConvert, type_double, b));
  spv::Id u = builder_->createUnaryOp(spv::OpBitcast, type_uint2_, d);
  spv::Id lo = builder_->createCompositeExtract(u, type_uint_, 0);
  spv::Id hi = builder_->createCompositeExtract(u, type_uint_, 1);
  spv::Id sign = builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, hi,
                                       builder_->makeUintConstant(0x80000000u));
  spv::Id e64 = builder_->createTriOp(spv::OpBitFieldUExtract, type_uint_, hi,
                                      builder_->makeUintConstant(20),
                                      builder_->makeUintConstant(11));
  spv::Id mant = builder_->createBinOp(
      spv::OpBitwiseOr, type_uint_,
      builder_->createBinOp(
          spv::OpShiftLeftLogical, type_uint_,
          builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, hi,
                                builder_->makeUintConstant(0xFFFFFu)),
          builder_->makeUintConstant(3)),
      builder_->createBinOp(spv::OpShiftRightLogical, type_uint_, lo,
                            builder_->makeUintConstant(29)));
  spv::Id rest = builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, lo,
                                       builder_->makeUintConstant(0x1FFFFFFFu));
  spv::Id half = builder_->makeUintConstant(0x10000000u);
  spv::Id up = builder_->createBinOp(
      spv::OpLogicalOr, type_bool_,
      builder_->createBinOp(spv::OpUGreaterThan, type_bool_, rest, half),
      builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_,
          builder_->createBinOp(spv::OpIEqual, type_bool_, rest, half),
          builder_->createBinOp(
              spv::OpINotEqual, type_bool_,
              builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, mant,
                                    builder_->makeUintConstant(1)),
              const_uint_0_)));
  spv::Id mant_up = builder_->createBinOp(
      spv::OpIAdd, type_uint_, mant,
      builder_->createTriOp(spv::OpSelect, type_uint_, up,
                            builder_->makeUintConstant(1), const_uint_0_));
  // Float exponent e32 = e64 - 896 (unsigned compares on e64).
  spv::Id normal = builder_->createBinOp(
      spv::OpIAdd, type_uint_,
      builder_->createBinOp(
          spv::OpShiftLeftLogical, type_uint_,
          builder_->createBinOp(spv::OpISub, type_uint_, e64,
                                builder_->makeUintConstant(896)),
          builder_->makeUintConstant(23)),
      mant_up);
  // e32 == 0: only a round-up to the smallest normal survives the flush.
  spv::Id tiny = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_,
          builder_->createBinOp(spv::OpIEqual, type_bool_, e64,
                                builder_->makeUintConstant(896)),
          builder_->createBinOp(spv::OpUGreaterThanEqual, type_bool_, mant_up,
                                builder_->makeUintConstant(0x800000u))),
      builder_->makeUintConstant(0x800000u), const_uint_0_);
  spv::Id nan_inf = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(
          spv::OpINotEqual, type_bool_,
          builder_->createBinOp(spv::OpBitwiseOr, type_uint_, mant, rest),
          const_uint_0_),
      builder_->makeUintConstant(0x7FC00000u),
      builder_->makeUintConstant(0x7F800000u));
  spv::Id bits = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(spv::OpULessThanEqual, type_bool_, e64,
                            builder_->makeUintConstant(896)),
      tiny, normal);
  bits = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(spv::OpUGreaterThanEqual, type_bool_, e64,
                            builder_->makeUintConstant(896 + 255)),
      builder_->makeUintConstant(0x7F800000u), bits);
  bits = builder_->createTriOp(
      spv::OpSelect, type_uint_,
      builder_->createBinOp(spv::OpIEqual, type_bool_, e64,
                            builder_->makeUintConstant(0x7FF)),
      nan_inf, bits);
  return builder_->createUnaryOp(
      spv::OpBitcast, type_float_,
      builder_->createBinOp(spv::OpBitwiseOr, type_uint_, sign, bits));
}

// Edge's line GS (spirv_builtin_geometry_shader.cc kLineList) for this host
// vertex on its end's host position (position_xyz, position_w after Edge's
// transform and kill) and the other end's (run 0).
void SpirvShaderTranslator::Xps360LineExpand(spv::Id* position_xyz,
                                             spv::Id* position_w) {
  Modification shader_modification = GetSpirvShaderModification();
  spv::Id host_vertex_index = builder_->createUnaryOp(
      spv::OpBitcast, type_uint_,
      builder_->createLoad(input_vertex_index_, spv::NoPrecision));
  spv::Id own_is_end1 = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, host_vertex_index,
                            builder_->makeUintConstant(2)),
      const_uint_0_);
  spv::Id side_add = builder_->createBinOp(
      spv::OpINotEqual, type_bool_,
      builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, host_vertex_index,
                            builder_->makeUintConstant(1)),
      const_uint_0_);
  spv::Id own[4], other[4], p0[4], p1[4];
  for (uint32_t c = 0; c < 3; ++c)
    own[c] = builder_->createCompositeExtract(*position_xyz, type_float_, c);
  own[3] = *position_w;
  spv::Id other_position =
      builder_->createLoad(var_xps360_line_other_position_, spv::NoPrecision);
  spv::Id drop = builder_->makeBoolConstant(false);
  for (uint32_t c = 0; c < 4; ++c) {
    other[c] = builder_->createCompositeExtract(other_position, type_float_, c);
    p0[c] = builder_->createTriOp(spv::OpSelect, type_float_, own_is_end1,
                                  other[c], own[c]);
    p1[c] = builder_->createTriOp(spv::OpSelect, type_float_, own_is_end1,
                                  own[c], other[c]);
  }
  // The GS's drops: a NaN position component of either end.
  for (uint32_t c = 0; c < 4; ++c) {
    drop = builder_->createBinOp(
        spv::OpLogicalOr, type_bool_, drop,
        builder_->createBinOp(
            spv::OpLogicalOr, type_bool_,
            builder_->createUnaryOp(spv::OpIsNan, type_bool_, p0[c]),
            builder_->createUnaryOp(spv::OpIsNan, type_bool_, p1[c])));
  }
  // The kill "and" cull distance of both ends < 0.
  if (shader_modification.vertex.vertex_kill_and &&
      xps360_line_own_killed_ != spv::NoResult) {
    drop = builder_->createBinOp(
        spv::OpLogicalOr, type_bool_, drop,
        builder_->createBinOp(
            spv::OpLogicalAnd, type_bool_, xps360_line_own_killed_,
            builder_->createLoad(var_xps360_line_other_killed_,
                                 spv::NoPrecision)));
  }
  // Half a guest pixel in the NDC.
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeIntConstant(
      kSystemConstantPointScreenDiameterToNdcRadius));
  spv::Id half_pixel_ndc = builder_->createLoad(
      builder_->createAccessChain(spv::StorageClassUniform,
                                  uniform_system_constants_, id_vector_temp_),
      spv::NoPrecision);
  spv::Id hx = builder_->createCompositeExtract(half_pixel_ndc, type_float_, 0);
  spv::Id hy = builder_->createCompositeExtract(half_pixel_ndc, type_float_, 1);
  auto rcp = [&](spv::Id v) {
    return builder_->createNoContractionBinOp(spv::OpFDiv, type_float_,
                                              const_float_1_, v);
  };
  auto mul = [&](spv::Id a, spv::Id b) { return Xps360LineRne(spv::OpFMul, a, b); };
  // ACO's GS: x * rcp(w), then * rcp(half pixel) for "/ half pixel".
  spv::Id rw0 = rcp(p0[3]), rw1 = rcp(p1[3]), rhx = rcp(hx), rhy = rcp(hy);
  spv::Id px0 = mul(mul(p0[0], rw0), rhx), py0 = mul(mul(p0[1], rw0), rhy);
  spv::Id px1 = mul(mul(p1[0], rw1), rhx), py1 = mul(mul(p1[1], rw1), rhy);
  spv::Id dx = Xps360LineRne(spv::OpFSub, px1, px0);
  spv::Id dy = Xps360LineRne(spv::OpFSub, py1, py0);
  spv::Id length = builder_->createUnaryBuiltinCall(
      type_float_, ext_inst_glsl_std_450_, GLSLstd450Sqrt,
      Xps360LineRne(spv::OpFAdd, mul(dx, dx), mul(dy, dy)));
  drop = builder_->createBinOp(
      spv::OpLogicalOr, type_bool_, drop,
      builder_->createUnaryOp(
          spv::OpLogicalNot, type_bool_,
          builder_->createBinOp(spv::OpFOrdGreaterThan, type_bool_, length,
                                const_float_0_)));
  spv::Id inv_length = rcp(length);
  // Edge: offset x = ((-dy) * (1 / len)) * hx, y = (dx * (1 / len)) * hy;
  // corner side 0 OpFSub, side 1 OpFAdd of offset * w.
  spv::Id offset_x = mul(mul(builder_->createUnaryOp(spv::OpFNegate, type_float_, dy),
                             inv_length),
                         hx);
  spv::Id offset_y = mul(mul(dx, inv_length), hy);
  spv::Id tx = mul(offset_x, own[3]), ty = mul(offset_y, own[3]);
  spv::Id x = builder_->createTriOp(spv::OpSelect, type_float_, side_add,
                                    Xps360LineRne(spv::OpFAdd, own[0], tx),
                                    Xps360LineRne(spv::OpFSub, own[0], tx));
  spv::Id y = builder_->createTriOp(spv::OpSelect, type_float_, side_add,
                                    Xps360LineRne(spv::OpFAdd, own[1], ty),
                                    Xps360LineRne(spv::OpFSub, own[1], ty));
  spv::Id nan = builder_->createUnaryOp(spv::OpBitcast, type_float_,
                                        builder_->makeUintConstant(0x7FC00000u));
  id_vector_temp_.clear();
  id_vector_temp_.push_back(
      builder_->createTriOp(spv::OpSelect, type_float_, drop, nan, x));
  id_vector_temp_.push_back(
      builder_->createTriOp(spv::OpSelect, type_float_, drop, nan, y));
  id_vector_temp_.push_back(
      builder_->createTriOp(spv::OpSelect, type_float_, drop, nan, own[2]));
  *position_xyz = builder_->createCompositeConstruct(type_float3_, id_vector_temp_);
  *position_w = builder_->createTriOp(spv::OpSelect, type_float_, drop, nan, own[3]);
}

}  // namespace gpu
}  // namespace xe
