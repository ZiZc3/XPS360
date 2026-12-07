// XPS360 cmaa2: Intel CMAA 2 (Apache-2.0), see xps360_cmaa2.hlsli (glslang HLSL; build: xps360_cmaa2_build.sh).
// Pass 5: the blended colours into the guest output (4x32 a group).
#define XPS360_GAMMA_INPUT 1
#define CMAA2_STATIC_QUALITY_PRESET 2  // HIGH (Intel's default)
#define CMAA2_EXTRA_SHARPNESS 0
#define CMAA2_EDGE_DETECTION_LUMA_PATH 1
#define CMAA2_UAV_STORE_TYPED 1
#define CMAA2_UAV_STORE_CONVERT_TO_SRGB 0
#define CMAA2_UAV_STORE_TYPED_UNORM_FLOAT 1
#include "xps360_cmaa2.hlsli"

[numthreads(4, CMAA2_DEFERRED_APPLY_NUM_THREADS, 1)]
void main(uint3 d : SV_DispatchThreadID, uint3 t : SV_GroupThreadID) {
  DeferredColorApply2x2CS(d, t);
}
