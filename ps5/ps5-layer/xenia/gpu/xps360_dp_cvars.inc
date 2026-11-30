// XPS360 dp cvars (xenia/gpu/xps360_dp.h). Included by command_processor.cc
// at global scope (patch section dp).

DEFINE_bool(ps5_draw_plan, false,
            "XPS360 dp: Draw Plan - each per-draw decision (front analysis + "
            "shader modifications, pipeline, render targets, viewport, "
            "dynamic state, system constants) is reused while no register it "
            "reads changed (per-block versions instead of one generation). "
            "Needs ps5_draw_memo for the DS memos.",
            "XPS360");
DEFINE_uint32(ps5_draw_plan_verify, 0,
              "XPS360 dp: 1 in N plan hits of each decision also run the full "
              "path and compare (mismatches logged, the full result used; 0 = "
              "off).",
              "XPS360");
DEFINE_bool(ps5_draw_plan_meter, false,
            "XPS360 dp: 'XPS360 dp:' line every 300 swaps (hits / misses per "
            "decision; also written while ps5_gpt_meter is on).",
            "XPS360");
DEFINE_bool(ps5_draw_plan_census, false,
            "XPS360 dp: count which render registers change between draws "
            "(top 24 in the dp line).",
            "XPS360");
