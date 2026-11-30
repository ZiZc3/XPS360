// XPS360 5u (ubershader plan P4): the last configured pipeline's
// fixed-function state as dynamic state for an uber draw. Included at the
// end of vulkan_pipeline_cache.cc (namespace xe::gpu::vulkan). The mapping is
// CreateVulkanPipeline's, line for line, for the host render target path.

bool VulkanPipelineCache::Xps360UberFillState(Xps360UberState& s) const {
  if (!last_pipeline_ ||
      render_target_cache_.GetPath() !=
          RenderTargetCache::Path::kHostRenderTargets) {
    return false;
  }
  const PipelineDescription& d = last_pipeline_->first;
  // Points only without a pixel shader and with nothing written by the
  // rasterization (memexport particle updates): drawn as plain points, the
  // sprite geometry shader changes nothing there.
  bool plain_points =
      d.geometry_shader == PipelineGeometryShader::kPointList &&
      d.primitive_topology == PipelinePrimitiveTopology::kPointList &&
      !d.pixel_shader_hash && !d.depth_write_enable && !d.stencil_test_enable;
  // Otherwise points, rectangles and quads use the built-in expansion
  // geometry shaders (as shader objects, Xps360UberGeometrySpirv).
  s.geometry_type = 0;
  switch (d.geometry_shader) {
    case PipelineGeometryShader::kNone:
      break;
    case PipelineGeometryShader::kPointList:
      s.geometry_type = plain_points ? 0 : 1;
      break;
    case PipelineGeometryShader::kRectangleList:
      s.geometry_type = 2;
      break;
    case PipelineGeometryShader::kQuadList:
      s.geometry_type = 3;
      break;
    default:
      return false;
  }
  // XPS360 dt-j: a tessellated draw only when the caller asks for it
  // (ps5_direct_tess: fixed host VS + hull stage objects, a direct domain
  // shader); patch list topology then, the geometry shader never.
  if ((d.tessellation_mode != PipelineTessellationMode::kNone &&
       (!s.tess_allowed || s.geometry_type)) ||
      d.zpd_total || d.viz_survey) {
    return false;
  }
  if (d.tessellation_mode == PipelineTessellationMode::kNone) {
    s.tess_allowed = 0;
  }
  switch (d.primitive_topology) {
    case PipelinePrimitiveTopology::kPatchList:  // XPS360 dt-j
      if (d.tessellation_mode == PipelineTessellationMode::kNone) {
        return false;
      }
      s.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
      break;
    case PipelinePrimitiveTopology::kPointList:
      s.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      break;
    case PipelinePrimitiveTopology::kLineListWithAdjacency:
      if (s.geometry_type != 3) {
        return false;
      }
      s.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
      break;
    case PipelinePrimitiveTopology::kLineList:
      s.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      break;
    case PipelinePrimitiveTopology::kLineStrip:
      s.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleList:
      s.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      break;
    case PipelinePrimitiveTopology::kTriangleStrip:
      s.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      break;
    case PipelinePrimitiveTopology::kTriangleFan:
      s.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      break;
    default:
      return false;
  }
  s.primitive_restart = d.primitive_restart ? VK_TRUE : VK_FALSE;
  s.depth_clamp = d.depth_clamp_enable ? VK_TRUE : VK_FALSE;
  switch (d.polygon_mode) {
    case PipelinePolygonMode::kFill:
      s.polygon_mode = VK_POLYGON_MODE_FILL;
      break;
    case PipelinePolygonMode::kLine:
      s.polygon_mode = VK_POLYGON_MODE_LINE;
      break;
    case PipelinePolygonMode::kPoint:
      s.polygon_mode = VK_POLYGON_MODE_POINT;
      break;
    default:
      return false;
  }
  s.cull_mode = VK_CULL_MODE_NONE;
  if (d.cull_front) s.cull_mode |= VK_CULL_MODE_FRONT_BIT;
  if (d.cull_back) s.cull_mode |= VK_CULL_MODE_BACK_BIT;
  s.front_face = d.front_face_clockwise ? VK_FRONT_FACE_CLOCKWISE
                                        : VK_FRONT_FACE_COUNTER_CLOCKWISE;
  s.depth_bias =
      (d.render_pass_key.depth_and_color_used & 0b1) ? VK_TRUE : VK_FALSE;

  bool subpass_has_attachments = d.render_pass_key.depth_and_color_used != 0;
  s.sample_mask = UINT32_MAX;
  if (d.render_pass_key.msaa_samples == xenos::MsaaSamples::k2X &&
      !render_target_cache_.IsMsaa2xSupported(subpass_has_attachments)) {
    s.samples = VK_SAMPLE_COUNT_4_BIT;
    s.sample_mask = 0b1001;
  } else {
    s.samples = VkSampleCountFlagBits(
        uint32_t(1) << uint32_t(d.render_pass_key.msaa_samples));
  }
  s.sample_locations = VK_FALSE;
  s.sample_locations_per_pixel = s.samples;
  s.sample_location_grid = {1, 1};
  s.sample_location_count = 0;
  const VkSampleLocationsInfoEXT* sample_locations_info =
      render_target_cache_.GetSampleLocationsInfo(
          d.render_pass_key.msaa_samples, subpass_has_attachments);
  if (sample_locations_info) {
    if (sample_locations_info->sampleLocationsCount > 4) {
      return false;
    }
    s.sample_locations = VK_TRUE;
    s.sample_locations_per_pixel =
        sample_locations_info->sampleLocationsPerPixel;
    s.sample_location_grid = sample_locations_info->sampleLocationGridSize;
    s.sample_location_count = sample_locations_info->sampleLocationsCount;
    for (uint32_t i = 0; i < s.sample_location_count; ++i) {
      s.sample_location_values[i] = sample_locations_info->pSampleLocations[i];
    }
  }

  s.depth_test = VK_FALSE;
  s.depth_write = VK_FALSE;
  s.depth_compare = VK_COMPARE_OP_ALWAYS;
  if (d.depth_write_enable ||
      d.depth_compare_op != xenos::CompareFunction::kAlways) {
    s.depth_test = VK_TRUE;
    s.depth_write = d.depth_write_enable ? VK_TRUE : VK_FALSE;
    s.depth_compare = VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) +
                                  uint32_t(d.depth_compare_op));
  }
  // XPS360 5z: Edge's float24 substitute for a draw without a pixel shader
  // (CreateVulkanPipeline: depth matters and the host buffer is float24) -
  // the uber depth PS converts gl_FragCoord.z the same way.
  s.float24_substitute = 0;
  if (!d.pixel_shader_hash &&
      render_target_cache_.depth_float24_convert_in_pixel_shader() &&
      (d.depth_write_enable ||
       d.depth_compare_op != xenos::CompareFunction::kAlways) &&
      (d.render_pass_key.depth_and_color_used & 0b1) &&
      d.render_pass_key.depth_format ==
          xenos::DepthRenderTargetFormat::kD24FS8) {
    using DSMode = SpirvShaderTranslator::Modification::DepthStencilMode;
    s.float24_substitute =
        uint32_t(render_target_cache_.depth_float24_round()
                     ? DSMode::kFloat24Rounding
                     : DSMode::kFloat24Truncating);
  }
  s.stencil_test = d.stencil_test_enable ? VK_TRUE : VK_FALSE;
  auto op = [](xenos::StencilOp o) {
    return VkStencilOp(uint32_t(VK_STENCIL_OP_KEEP) + uint32_t(o));
  };
  auto cmp = [](xenos::CompareFunction f) {
    return VkCompareOp(uint32_t(VK_COMPARE_OP_NEVER) + uint32_t(f));
  };
  if (d.stencil_test_enable) {
    s.stencil_ops[0][0] = op(d.stencil_front_fail_op);
    s.stencil_ops[0][1] = op(d.stencil_front_pass_op);
    s.stencil_ops[0][2] = op(d.stencil_front_depth_fail_op);
    s.stencil_compare[0] = cmp(d.stencil_front_compare_op);
    s.stencil_ops[1][0] = op(d.stencil_back_fail_op);
    s.stencil_ops[1][1] = op(d.stencil_back_pass_op);
    s.stencil_ops[1][2] = op(d.stencil_back_depth_fail_op);
    s.stencil_compare[1] = cmp(d.stencil_back_compare_op);
  } else {
    for (uint32_t f = 0; f < 2; ++f) {
      s.stencil_ops[f][0] = s.stencil_ops[f][1] = s.stencil_ops[f][2] =
          VK_STENCIL_OP_KEEP;
      s.stencil_compare[f] = VK_COMPARE_OP_ALWAYS;
    }
  }

  static constexpr VkBlendFactor kBlendFactorMap[] = {
      VK_BLEND_FACTOR_ZERO,
      VK_BLEND_FACTOR_ONE,
      VK_BLEND_FACTOR_SRC_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
      VK_BLEND_FACTOR_DST_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
      VK_BLEND_FACTOR_SRC_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      VK_BLEND_FACTOR_DST_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
      VK_BLEND_FACTOR_CONSTANT_COLOR,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
      VK_BLEND_FACTOR_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
      VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
      VK_BLEND_FACTOR_ONE,
  };
  static constexpr VkBlendOp kBlendOpMap[] = {
      VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT,         VK_BLEND_OP_MIN,
      VK_BLEND_OP_MAX, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_ADD,
      VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};
  SpirvShaderTranslator::Modification pixel_modification(
      d.pixel_shader_modification);
  bool rt0_rgb_premult =
      pixel_modification.pixel.rt0_blend_rgb_factor_for_premult !=
      xenos::BlendFactor::kOne;
  bool rt0_a_premult = pixel_modification.pixel.rt0_blend_a_factor_for_premult !=
                       xenos::BlendFactor::kOne;
  uint32_t color_rts_used = d.render_pass_key.depth_and_color_used >> 1;
  s.color_attachment_count = 32 - xe::lzcnt(color_rts_used);
  for (uint32_t i = 0; i < 4; ++i) {
    s.blend_enable[i] = VK_FALSE;
    s.blend_equation[i] = {VK_BLEND_FACTOR_ONE,  VK_BLEND_FACTOR_ZERO,
                           VK_BLEND_OP_ADD,      VK_BLEND_FACTOR_ONE,
                           VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
    s.write_mask[i] = 0;
    if (!(color_rts_used & (uint32_t(1) << i))) {
      continue;
    }
    const PipelineRenderTarget& rt = d.render_targets[i];
    if (rt.src_color_blend_factor != PipelineBlendFactor::kOne ||
        rt.dst_color_blend_factor != PipelineBlendFactor::kZero ||
        rt.color_blend_op != xenos::BlendOp::kAdd ||
        rt.src_alpha_blend_factor != PipelineBlendFactor::kOne ||
        rt.dst_alpha_blend_factor != PipelineBlendFactor::kZero ||
        rt.alpha_blend_op != xenos::BlendOp::kAdd) {
      s.blend_enable[i] = VK_TRUE;
      VkColorBlendEquationEXT& e = s.blend_equation[i];
      e.srcColorBlendFactor = kBlendFactorMap[uint32_t(rt.src_color_blend_factor)];
      e.dstColorBlendFactor = kBlendFactorMap[uint32_t(rt.dst_color_blend_factor)];
      e.colorBlendOp = kBlendOpMap[uint32_t(rt.color_blend_op)];
      e.srcAlphaBlendFactor = kBlendFactorMap[uint32_t(rt.src_alpha_blend_factor)];
      e.dstAlphaBlendFactor = kBlendFactorMap[uint32_t(rt.dst_alpha_blend_factor)];
      e.alphaBlendOp = kBlendOpMap[uint32_t(rt.alpha_blend_op)];
      if (i == 0) {
        if (rt0_rgb_premult) e.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        if (rt0_a_premult) e.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      }
    }
    s.write_mask[i] = VkColorComponentFlags(rt.color_write_mask);
  }
  return true;
}

// The built-in expansion geometry shader for the uber VS's fixed outputs: 16
// interpolators, 6 clip distances, the vertex kill as the one cull distance,
// the point size at location 16 (point sprites), no point coordinates (the
// uber PS has no point PsParamGen).
std::vector<unsigned int> VulkanPipelineCache::Xps360UberGeometrySpirv(
    uint32_t geometry_type, bool point_size) const {
  BuiltinGeometryShaderType type =
      geometry_type == 1   ? BuiltinGeometryShaderType::kPointList
      : geometry_type == 2 ? BuiltinGeometryShaderType::kRectangleList
                           : BuiltinGeometryShaderType::kQuadList;
  return BuildGuestPrimitiveGeometryShaderSpirv(
      // No Z / guard band clip or discard band cull distances: the uber VS
      // writes none (edge 2026-11 clip fixes).
      type, xenos::kMaxInterpolators, 6, false, false, false, false, true,
      point_size, false,
      spirv_version_, denorm_flush_to_zero_float32_,
      signed_zero_inf_nan_preserve_float32_, rounding_mode_rte_float32_);
}
