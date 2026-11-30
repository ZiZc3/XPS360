// XE_NO_MSL
// XPS360 uber vertex shader, 16 temporaries (5z: no scratch memory - the
// 32-register file spills to scratch, which draws garbage under load on the
// PS5). Body: xps360_uber.vs.slang.
#define XE_UBER_REG_COUNT 16u
#include "xps360_uber.vs.slang"
