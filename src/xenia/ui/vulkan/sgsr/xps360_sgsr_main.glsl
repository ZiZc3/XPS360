// XPS360 sgsr: Snapdragon Game Super Resolution 1 (Qualcomm, BSD-3-Clause,
// see LICENSE.txt here) as a compute pass on the presenter, in the NIS slot:
// the game's frame -> the TV's size in one pass. The filter is Qualcomm's
// sgsr1_shader_mobile.frag (RGBA mode: green as the luma; EdgeThreshold
// 8/255), unchanged in its math; differences:
//  - compute (8x8 threads a group, one output pixel each) with the NIS
//    pass's bindings (0 sampler, 1 the game's frame, 2 the output), the
//    viewport + sharpness as push constants;
//  - the output is the guest output's format (rgb10_a2), stores
//    bounds-checked;
//  - EdgeSharpness from the push constants (Qualcomm's default 2.0).
// No pixels at 720p -> 4K: away from edges this is plain bilinear (the
// game's texels are never sharpened into blocks); on an edge the change is
// clamped between the 4 nearest texels and to +-23/255.
//
// Rebuild the SPIR-V header (xps360_sgsr_spv.h) after changing this file:
//   glslangValidator -V -S comp --target-env vulkan1.0 --vn kXps360SgsrSpv
//       -o xps360_sgsr_spv.h xps360_sgsr_main.glsl   (one command line; then
//   the two "GENERATED" comment lines on top of the header)

#version 450

layout(push_constant) uniform const_buffer {
  vec4 ViewportInfo;  // 1 / src w, 1 / src h, src w, src h
  vec2 DstSize;       // the output's size
  float EdgeSharpness;
  float EdgeThreshold;
};

layout(set = 0, binding = 0) uniform sampler samplerLinearClamp;
layout(set = 0, binding = 1) uniform texture2D in_texture;
layout(set = 0, binding = 2, rgb10_a2) uniform writeonly image2D out_texture;

layout(local_size_x = 8, local_size_y = 8) in;

#define ps0 sampler2D(in_texture, samplerLinearClamp)

float fastLanczos2(float x) {
  float wA = x - 4.0;
  float wB = x * wA - wA;
  wA *= wA;
  return wB * wA;
}
vec2 weightY(float dx, float dy, float c, float std) {
  float x = ((dx * dx) + (dy * dy)) * 0.55 + clamp(abs(c) * std, 0.0, 1.0);
  float w = fastLanczos2(x);
  return vec2(w, w * c);
}

void main() {
  const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(vec2(p), DstSize))) return;
  const vec2 uv = (vec2(p) + 0.5) / DstSize;
  const int mode = 1;  // RGBA: green as the luma
  const float edgeThreshold = EdgeThreshold;
  const float edgeSharpness = EdgeSharpness;

  vec4 color;
  color.xyz = textureLod(ps0, uv, 0.0).xyz;

  vec2 imgCoord = ((uv * ViewportInfo.zw) + vec2(-0.5, 0.5));
  vec2 imgCoordPixel = floor(imgCoord);
  vec2 coord = (imgCoordPixel * ViewportInfo.xy);
  vec2 pl = (imgCoord + (-imgCoordPixel));
  vec4 left = textureGather(ps0, coord, 1);

  float edgeVote = abs(left.z - left.y) + abs(color[mode] - left.y) +
                   abs(color[mode] - left.z);
  if (edgeVote > edgeThreshold) {
    coord.x += ViewportInfo.x;

    vec4 right = textureGather(ps0, coord + vec2(ViewportInfo.x, 0.0), 1);
    vec4 upDown;
    upDown.xy = textureGather(ps0, coord + vec2(0.0, -ViewportInfo.y), 1).wz;
    upDown.zw = textureGather(ps0, coord + vec2(0.0, ViewportInfo.y), 1).yx;

    float mean = (left.y + left.z + right.x + right.w) * 0.25;
    left = left - vec4(mean);
    right = right - vec4(mean);
    upDown = upDown - vec4(mean);
    color.w = color[mode] - mean;

    float sum = (((((abs(left.x) + abs(left.y)) + abs(left.z)) + abs(left.w)) +
                  (((abs(right.x) + abs(right.y)) + abs(right.z)) + abs(right.w))) +
                 (((abs(upDown.x) + abs(upDown.y)) + abs(upDown.z)) + abs(upDown.w)));
    float std = 2.181818 / sum;

    vec2 aWY = weightY(pl.x, pl.y + 1.0, upDown.x, std);
    aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, std);
    aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, std);
    aWY += weightY(pl.x, pl.y - 2.0, upDown.w, std);
    aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, std);
    aWY += weightY(pl.x, pl.y - 1.0, left.y, std);
    aWY += weightY(pl.x, pl.y, left.z, std);
    aWY += weightY(pl.x + 1.0, pl.y, left.w, std);
    aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, std);
    aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, std);
    aWY += weightY(pl.x - 2.0, pl.y, right.z, std);
    aWY += weightY(pl.x - 1.0, pl.y, right.w, std);

    float finalY = aWY.y / aWY.x;

    float maxY = max(max(left.y, left.z), max(right.x, right.w));
    float minY = min(min(left.y, left.z), min(right.x, right.w));
    finalY = clamp(edgeSharpness * finalY, minY, maxY);

    float deltaY = finalY - color.w;

    // smooth high contrast input
    deltaY = clamp(deltaY, -23.0 / 255.0, 23.0 / 255.0);

    color.x = clamp((color.x + deltaY), 0.0, 1.0);
    color.y = clamp((color.y + deltaY), 0.0, 1.0);
    color.z = clamp((color.z + deltaY), 0.0, 1.0);
  }

  color.w = 1.0;  // the alpha channel is not used
  imageStore(out_texture, p, color);
}
