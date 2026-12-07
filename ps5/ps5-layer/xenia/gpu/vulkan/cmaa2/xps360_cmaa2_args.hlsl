// XPS360 cmaa2: Intel CMAA 2 (Apache-2.0), see xps360_cmaa2.hlsli (glslang HLSL; build: xps360_cmaa2_build.sh).
// Passes 2 and 4: the item counts (capped) for the next pass; the second
// one clears the counters for the next frame. Dispatch (2,1,1) / (1,2,1).
#define XPS360_GAMMA_INPUT 1
#define CMAA2_STATIC_QUALITY_PRESET 2  // HIGH (Intel's default)
#define CMAA2_EXTRA_SHARPNESS 0
#define CMAA2_EDGE_DETECTION_LUMA_PATH 1
#define CMAA2_UAV_STORE_TYPED 1
#define CMAA2_UAV_STORE_CONVERT_TO_SRGB 0
#define CMAA2_UAV_STORE_TYPED_UNORM_FLOAT 1
#include "xps360_cmaa2.hlsli"

[numthreads(1, 1, 1)]
void main(uint3 g : SV_GroupID) {
  ComputeDispatchArgsCS(g);
}
