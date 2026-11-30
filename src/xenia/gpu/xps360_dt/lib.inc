// XPS360 dt-c: the direct translator library (dtw W1-W3 + W6, dtf W4/W5,
// dtm W7 memexport, dt-b / dt-c integration changes), one translation unit:
// included once at global scope by vulkan_pipeline_cache.cc (PS5 only).
// Sources are .inc so the CMake glob never compiles them on their own. Host
// results: K:/hydroid-work/tmp/dtcb/hc.out.
#pragma float_control(push)
#pragma clang fp contract(off)
#include "xenia/gpu/xps360_dt/src/isa.inc"
#include "xenia/gpu/xps360_dt/src/assemble.inc"
#include "xenia/gpu/xps360_dt/src/passes.inc"
#include "xenia/gpu/xps360_dt/src/xenos_translator.inc"
#include "xenia/gpu/xps360_dt/src/xenos_stages.inc"
#include "xenia/gpu/xps360_dt/src/fetch_emit.inc"
#include "xenia/gpu/xps360_dt/src/mx_emit.inc"
#pragma float_control(pop)
