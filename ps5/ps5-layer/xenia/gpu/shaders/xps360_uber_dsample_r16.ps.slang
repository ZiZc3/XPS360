// XE_NO_MSL
// XPS360 uber pixel shader writing depth, per sample, 16 temporaries (5z:
// no scratch memory - the 32-register modules spill the register file to
// scratch, which draws garbage on the PS5). Body: xps360_uber_ps.hlsli.
#define XE_UBER_REG_COUNT 16u
#define XE_UBER_PS_DEPTH 1
#define XE_UBER_PS_SAMPLE 1
#include "xps360_uber_ps.hlsli"
