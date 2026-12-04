// XPS360 nis: the compute entry for NVIDIA Image Scaling (NVScaler) on the
// presenter. NIS_Scaler.h / NIS_Config.h next to this file are NVIDIA's SDK
// v1.0.3 files, unchanged (MIT, see LICENSE.txt here).
//
// Differences from the SDK's NIS_Main.glsl: the NISConfig values come as push
// constants (128 bytes, no uniform buffer to manage), fp32 only (no 16-bit
// extensions), the output image has the guest output's format (rgb10_a2, so
// no shaderStorageImageWriteWithoutFormat is needed), and every store is
// bounds-checked (the last row / column of blocks spills past the image).
//
// Rebuild the SPIR-V header (xps360_nis_spv.h) after changing this file:
//   glslangValidator -V -S comp --target-env vulkan1.0 --vn kXps360NisSpv
//       -o xps360_nis_spv.h xps360_nis_main.glsl   (one command line; then
//   the two "GENERATED" comment lines on top of the header)
// and the sharpen-only pass (XPS360 nisfix):
//   glslangValidator -V -S comp --target-env vulkan1.0 -DNIS_SCALER=0
//       --vn kXps360NisSharpenSpv -o xps360_nis_sharpen_spv.h
//       xps360_nis_main.glsl

#version 450
#extension GL_GOOGLE_include_directive : enable

#define NIS_GLSL 1
// XPS360 nisfix: -DNIS_SCALER=0 builds NVSharpen (the sharpen-only pass at
// the TV's size, xps360_nis_sharpen_spv.h) from this same file.
#ifndef NIS_SCALER
#define NIS_SCALER 1
#endif
#define NIS_HDR_MODE 0
#define NIS_USE_HALF_PRECISION 0
// AMD_Generic in NIS_Config.h's NISOptimizer (NVScaler 32x24, NVSharpen
// 32x32).
#define NIS_BLOCK_WIDTH 32
#if NIS_SCALER
#define NIS_BLOCK_HEIGHT 24
#else
#define NIS_BLOCK_HEIGHT 32
#endif
#define NIS_THREAD_GROUP_SIZE 256

layout(push_constant) uniform const_buffer {
  float kDetectRatio;
  float kDetectThres;
  float kMinContrastRatio;
  float kRatioNorm;

  float kContrastBoost;
  float kEps;
  float kSharpStartY;
  float kSharpScaleY;

  float kSharpStrengthMin;
  float kSharpStrengthScale;
  float kSharpLimitMin;
  float kSharpLimitScale;

  float kScaleX;
  float kScaleY;

  float kDstNormX;
  float kDstNormY;
  float kSrcNormX;
  float kSrcNormY;

  uint kInputViewportOriginX;
  uint kInputViewportOriginY;
  uint kInputViewportWidth;
  uint kInputViewportHeight;

  uint kOutputViewportOriginX;
  uint kOutputViewportOriginY;
  uint kOutputViewportWidth;
  uint kOutputViewportHeight;

  float reserved0;
  float reserved1;
};

layout(set = 0, binding = 0) uniform sampler samplerLinearClamp;
layout(set = 0, binding = 1) uniform texture2D in_texture;
layout(set = 0, binding = 2, rgb10_a2) uniform writeonly image2D out_texture;
layout(set = 0, binding = 3) uniform texture2D coef_scaler;
layout(set = 0, binding = 4) uniform texture2D coef_usm;

void Xps360NisStore(ivec2 p, vec4 v) {
  if (all(lessThan(uvec2(p), uvec2(imageSize(out_texture))))) {
    imageStore(out_texture, p, v);
  }
}
// NIS_Scaler.h's NVTEX_STORE is imageStore(out_texture, ...): bounds-checked.
#define imageStore(image, p, v) Xps360NisStore(p, v)

#include "NIS_Scaler.h"

layout(local_size_x = NIS_THREAD_GROUP_SIZE) in;
void main() {
#if NIS_SCALER
  NVScaler(gl_WorkGroupID.xy, gl_LocalInvocationID.x);
#else
  NVSharpen(gl_WorkGroupID.xy, gl_LocalInvocationID.x);
#endif
}
