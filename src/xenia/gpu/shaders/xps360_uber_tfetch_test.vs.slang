// XE_NO_MSL
// XPS360 5t self-test vertex shader: a quad over the viewport (6 vertices)
// with 4 interpolators, shared by the translated and the interpreted pixel
// shader of each case (gpu/vulkan/xps360_uber_tfetch_selftest.inc).
//   o0 = base + u * du + v * dv (coordinates), o1..o3 = constants (setTexLOD,
//   setGradientH, setGradientV sources).

struct XeUberTestPushVs {
  uint4 words_and_fetch_const;  // read by the pixel shader
  float4 base;
  float4 du;
  float4 dv;
  float4 r1;
  float4 r2;
  float4 r3;
};
[[vk::push_constant]] ConstantBuffer<XeUberTestPushVs> xe_test_push_vs;

struct VSOut {
  float4 position : SV_Position;
  float4 r0 : TEXCOORD0;
  float4 r1 : TEXCOORD1;
  float4 r2 : TEXCOORD2;
  float4 r3 : TEXCOORD3;
};

VSOut main(uint vertex_id : SV_VertexID) {
  // 0 1 2 / 2 1 3 corners of the quad.
  uint corner = vertex_id < 3u ? vertex_id : (vertex_id == 3u ? 2u : (vertex_id == 4u ? 1u : 3u));
  float u = float(corner & 1u);
  float v = float(corner >> 1u);
  VSOut o;
  o.position = float4(u * 2.0 - 1.0, v * 2.0 - 1.0, 0.0, 1.0);
  o.r0 = xe_test_push_vs.base + u * xe_test_push_vs.du + v * xe_test_push_vs.dv;
  o.r1 = xe_test_push_vs.r1;
  o.r2 = xe_test_push_vs.r2;
  o.r3 = xe_test_push_vs.r3;
  return o;
}
