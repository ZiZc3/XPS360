// XPS360 rp3 (2026-11-22): R1 v2 cross-frame IB replay - cvars + the glue to
// rpl (slots, blacklist, mismatch counter) and rp2 (records, allow_cross).
// Included by vulkan_command_processor.cc at global scope after
// xps360_rp2.inc (patch section rp3). Core: xenia/gpu/xps360_rp3.h.

#if XE_PLATFORM_PS5

DEFINE_bool(ps5_rpl_frame_full, false,  // XPS360 rp3 cvars
            "XPS360 rp3 R1 v2: a draw inside an indirect buffer proven "
            "replayable across frames (same bytes for ps5_rp3_proof_frames "
            "frames, same entry fetch / bool / loop registers + bin state + "
            "shaders, same IM_LOAD / LOAD_ALU inputs, no side-effect packet "
            "before it) takes the rp2 record of the same IB position from an "
            "earlier frame (shader modifications, sampler lists re-Used, "
            "pipeline); descriptor sets / uniform buffers are rebuilt. The PM4 "
            "stream always runs for real. Needs rpl slots (ps5_rpl_tile or "
            "ps5_rpl_frame) + ps5_draw_memo. Verify with ps5_rpl_verify N. "
            "Default off.",
            "XPS360");
DEFINE_uint32(ps5_rp3_proof_frames, 2,
              "XPS360 rp3: consecutive frames with the same IB bytes before "
              "its draws may be served (2 = the record frame + this one).",
              "XPS360");
DEFINE_uint32(ps5_rp3_verify, 0,
              "XPS360 rp3: one proven IB in N compares the whole fetch / bool "
              "/ loop block at its first draw with the record's (0 = use "
              "ps5_rpl_verify). A difference blacklists the IB (rpl).",
              "XPS360");
DEFINE_bool(ps5_rp3_gate, true,
            "XPS360 rp3: the IB proof gate. false = every draw inside an IB "
            "may take an older-frame record on rp2's per-draw proof alone "
            "(state hash + keys; A/B for games with few byte-identical IBs). "
            "Default true.",
            "XPS360");

namespace xe {
namespace gpu {
namespace vulkan {
namespace xps360_rp3_glue {
inline bool Blacklisted(uint32_t ptr) { return xps360_rpl::Blacklisted(ptr); }
inline void Bad(uint32_t ptr, uint32_t len, const char* what) {
  xps360_rpl::Slot s;
  std::memset(&s, 0, sizeof(s));
  s.ptr = ptr;
  s.len = len;
  xps360_rpl::Bad(&s, what);  // blacklist the IB; two = off for the launch
}

// Every guest swap, after xps360_rp2::OnSwap.
inline void OnSwap() {
  namespace r3 = ::xe::gpu::xps360_rp3;
  r3::OnSwap(xps360_rp2::g.c.hits_cross);
  const bool want = cvars::ps5_rpl_frame_full;
  // rp2 keeps its records with R2 off too (its SetOn reads this next swap)
  xps360_rp2::g.rp3_records = want;
  if (xps360_rpl::g.off_launch && !r3::g.off_launch && want) {
    r3::OffForLaunch();
    xps360_rp2::g.allow_cross = false;
    r3::Log("XPS360 rp3: rpl is off for this launch (two verify mismatches) - "
            "cross-frame replay OFF for the launch");
  }
  const char* refused = nullptr;
  if (want) {
    if (!cvars::ps5_draw_memo) refused = "needs ps5_draw_memo";
    else if (!cvars::ps5_rpl_tile && !cvars::ps5_rpl_frame)
      refused = "needs rpl slots (ps5_rpl_tile or ps5_rpl_frame)";
    else if (!xps360_rpl::g.rpl) refused = "rpl slots not running (refused)";
  }
  const bool before = r3::g.on;
  const uint32_t verify =
      cvars::ps5_rp3_verify ? cvars::ps5_rp3_verify : xps360_rpl::g.verify;
  r3::g.blacklisted = &Blacklisted;
  r3::g.bad = &Bad;
  r3::g.swaps_line = xps360_rpl::g.swaps_line;
  r3::SetFlags(want, cvars::ps5_rp3_gate, cvars::ps5_rp3_proof_frames, verify,
               refused);
  if (!r3::g.on) xps360_rp2::g.allow_cross = false;
  if (!r3::g.logged || before != r3::g.on) {
    r3::g.logged = true;
    char b[400];
    std::snprintf(b, sizeof(b),
                  "XPS360 rp3: cross-frame IB replay (R1 v2) %s, IB proof gate "
                  "%s, proof frames %u, verify 1 in %u%s%s",
                  r3::g.on ? "ON" : "off", cvars::ps5_rp3_gate ? "on" : "OFF",
                  r3::g.proof_frames, verify, refused ? " - REFUSED: " : "",
                  refused ? refused : "");
    r3::Log(b);
  }
}
}  // namespace xps360_rp3_glue
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XE_PLATFORM_PS5
