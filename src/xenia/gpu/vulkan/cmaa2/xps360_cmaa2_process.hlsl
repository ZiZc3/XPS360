// XPS360 cmaa2: Intel CMAA 2 (Apache-2.0), see xps360_cmaa2.hlsli (glslang HLSL; build: xps360_cmaa2_build.sh).
// Pass 3: the shape candidates (128 a group; groups past the count do nothing).
#define XPS360_GAMMA_INPUT 1
#define CMAA2_STATIC_QUALITY_PRESET 2  // HIGH (Intel's default)
#define CMAA2_EXTRA_SHARPNESS 0
#define CMAA2_EDGE_DETECTION_LUMA_PATH 1
#define CMAA2_UAV_STORE_TYPED 1
#define CMAA2_UAV_STORE_CONVERT_TO_SRGB 0
#define CMAA2_UAV_STORE_TYPED_UNORM_FLOAT 1
#include "xps360_cmaa2.hlsli"

[numthreads(CMAA2_PROCESS_CANDIDATES_NUM_THREADS, 1, 1)]
void main(uint3 d : SV_DispatchThreadID, uint3 t : SV_GroupThreadID) {
  ProcessCandidatesCS(d, t);
}
