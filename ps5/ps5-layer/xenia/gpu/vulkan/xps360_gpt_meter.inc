// XPS360 gpt (2026-11-21) - cvars of the GPU-thread meter and the two
// speed-ups found with it (xenia/gpu/xps360_gpt_meter.h). ALL OFF by default
// (project rule: new features land off).
//
// - ps5_gpt_meter: per-frame wall-time breakdown of the GPU Commands thread
//   ("XPS360 gpt:" line every 60 guest swaps).
// - ps5_gpt_wrm_poll_us: a WAIT_REG_MEM that does not match yet sleeps this
//   many us between polls instead of Edge's whole milliseconds (guest wait
//   field / 0x100). Same loop, same checks - it only looks again sooner.
// - ps5_gpt_submit_us: the open GPU submission is ended once it has been
//   recorded for this long (and has >= ps5_gpt_submit_min_draws draws), at
//   the 3n mid-pass split point (after a recorded draw, same checks: open
//   submission and frame, no scratch buffer in use). The GPU then works on
//   the frame while the rest is still translated, instead of after it: the
//   guest's fences (7u holds them until the GPU finished) come back sooner.
//   Draw-count splits (3n / 8o) never fire in Forza (submissions already end
//   every ~300-500 draws at primary-buffer ends, but the frame is still
//   serial: frame = GPU-thread CPU + GPU work + ~4 ms).

#if XE_PLATFORM_PS5

DEFINE_bool(ps5_gpt_meter, false,  // XPS360 gpt cvars
            "XPS360 gpt: GPU Commands thread wall-time breakdown per frame "
            "(PM4, draw setup, shaders, textures, render targets, bindings, "
            "recording, submission, waits; WAIT_REG_MEM detail) every 60 "
            "guest swaps. Off by default.",
            "GPU");
DEFINE_uint32(ps5_gpt_wrm_poll_us, 0,
              "XPS360 gpt: WAIT_REG_MEM that is not matched yet polls again "
              "after this many microseconds instead of Edge's whole-"
              "millisecond sleep. 0 = Edge's sleep (default).",
              "GPU");
DEFINE_uint32(ps5_gpt_submit_us, 0,
              "XPS360 gpt: end the open GPU submission after it has been "
              "recorded for this many microseconds (mid-pass split point), so "
              "the GPU starts the frame while it is still translated. 0 = off "
              "(default).",
              "GPU");
DEFINE_uint32(ps5_gpt_submit_min_draws, 16,
              "XPS360 gpt: draws a submission needs before "
              "ps5_gpt_submit_us may end it.",
              "GPU");

#endif  // XE_PLATFORM_PS5
