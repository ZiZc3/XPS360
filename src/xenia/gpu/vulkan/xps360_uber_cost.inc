// XPS360 7b: uber cost guard (included by xps360_uber_draw.inc).
//
// First-launch GPU-side stutters with "pipelines compiled N" were not the
// compiles (they run on the creation threads; 0 "6f sync" waits in the
// Asura / Halo 3 / GTA IV fresh logs): they were the uber stand-in draws for
// those pipelines. One uber draw interprets the guest ucode per pixel and
// costs 10x-1000x the compiled pipeline; at a scene start (Halo 3: 984 uber
// draws = 305 ms GPU) or for one heavy full-screen pass (Asura: 1-2 uber
// draws = ~250 ms GPU) the GPU falls behind and the GPU thread waits on its
// fences. The 6k budget only reacts a frame later and counts draws, not cost.
//
// 7b measures every uber draw on the GPU (two bottom-of-pipe timestamps,
// a 4096-slot ring, read back when the submission completed) and learns the
// cost per VS/PS pair. The guard is ON but engages only when the problem is
// seen: one uber draw >= ps5_uber_heavy_ms, or one frame's uber draws
// >= ps5_uber_engage_ms of GPU time (log "XPS360 7b uber cost guard engaged:
// reason ..."). Once engaged:
//  - a pair measured heavy is no longer drawn by uber: skipped like a draw
//    whose pipeline is not ready, its pipeline moved to the front of the
//    creation queue, the frame held (6j risky skip);
//  - a frame's uber draws stop at the predicted budget (known pair costs, a
//    learned prior for unknown pairs), before the GPU time is spent, not a
//    frame later.
// Only draws that the skip path will take are refused (never awaited on the
// GPU thread). Games whose uber draws stay cheap never engage it.

DEFINE_bool(ps5_uber_cost_guard, true,
            "XPS360 7b: measure every uber draw's GPU time and, once a heavy "
            "uber draw or an over-budget uber frame was seen, skip heavy "
            "pairs (frame held, pipeline first in the queue) and stop a "
            "frame's uber draws at the predicted GPU budget. Off: measure "
            "only (logs) - 6k's reactive cap as before.",
            "XPS360");
DEFINE_uint32(ps5_uber_heavy_ms, 12,
              "XPS360 7b: an uber draw of a VS/PS pair that took at least "
              "this many ms of GPU time makes the pair heavy (skipped until "
              "its pipeline is ready) and engages the cost guard.",
              "XPS360");
DEFINE_uint32(ps5_uber_engage_ms, 66,
              "XPS360 7b: an uber frame (all uber draws of one frame) that "
              "took at least this many ms of GPU time engages the cost guard "
              "(66 = two 30 fps frames: a real stutter; Asura's worst fresh "
              "uber frame was 46 ms and must not engage it, Halo 3's scene "
              "start 221 ms does).",
              "XPS360");
DEFINE_uint32(ps5_uber_cost_log_ms, 4,
              "XPS360 7b: log each measured uber draw of at least this many "
              "ms ('XPS360 7b uber draw', first 300); 0 = off.",
              "XPS360");

// XPS360 7b2: the uber cost cap from frame 1. Every uber draw gets a cost
// PREDICTION before it is recorded:
//   model = c0 + kv * host vertices + kp * pixels * max(PS dwords, 8)
//           (* 1.1 with blending, * samples with per-sample shading)
// pixels = scissor area for full-screen / rectangle shapes (<= 36 vertices),
// 0.2 x the scissor area for meshes (their coverage is unknown).
// Offline fit on the 106 measured 7b uber draws >= 4 ms (Asura + Halo 3
// fresh): kv 0.20 us per vertex, kp 0.040 ns per pixel-dword, c0 0.15 ms
// (Halo 3's scene start: 1156 small uber draws = 165 ms -> 0.14 ms each).
// Learned at run time from the 7b timestamps: c0 (small draws), a ratio per
// shape class (measured / model, draws with a model >= 1 ms) and a ratio per
// VS/PS pair (used once the pair was measured). A pair not measured yet
// counts ps5_uber_cap_unknown_pct of its prediction (errs low, so a game
// below the cap is never capped by a misprediction).
// Each frame sums the predictions of its uber draws; a draw that would take
// the sum over ps5_uber_cap_ms is refused (the skip path: pipeline first in
// the queue, frame held). Frames predicted below the cap are untouched.
// When the capped frame's drawn part is measured, the whole frame is
// re-estimated with the measured/predicted ratio; >= ps5_uber_engage_ms
// engages the 7b guard (its frame budget), as a measured 7b frame would.
//
// XPS360 7n: cheap rectangle draws. GTA IV's fresh boot frame 1 has 961
// uber draws of ONE pair (4 vertices, 921600 px scissor, PS 15 dwords):
// predicted 0.61 ms each (583.6 ms), measured 1.1 ms for 108 = 0.010 ms each.
// The scissor is full screen but the quads are sprites (a 15-dword shader
// over 921600 real pixels would cost ~0.25 ms by the full-screen fit:
// 111 dw 4.1 ms, 186 dw 8.3, 210 dw 6.2, 225 dw 9.9). So (1) c0 is learned
// per shape class (rectangles start at 0.02 ms, meshes 0.15 ms as before),
// and (2) the n-th rectangle draw of the same pair in one frame counts
// min(1, 3/n) of its scissor area (the first three in full; real full-screen
// pass chains change pair or scissor, sprites/text repeat one pair).
DEFINE_uint32(ps5_uber_cap_ms, 66,
              "XPS360 7b2: predicted uber GPU time per frame (all uber draws "
              "of one frame, predicted before they are drawn). A draw that "
              "would take the frame over this is skipped (pipeline first in "
              "the queue, frame held). 0 = off (7b only).",
              "XPS360");
DEFINE_uint32(ps5_uber_cap_unknown_pct, 80,
              "XPS360 7b2: weight (%) of the predicted cost of uber draws of "
              "VS/PS pairs not measured yet.",
              "XPS360");

// XPS360 7t: DOA5 Ultimate fresh (uber on): the 7b2 cap fired on frames whose
// drawn part then measured 0.31-0.71 of its prediction ("7b2 uber cap check:
// ... about 33-64 ms without the cap", all under the 66 ms cap); the class
// ratios sat at their 0.5 floor. Each misfire refused 20-124 uber draws and
// held the frame (one hold 15 frames = 500 ms; incomplete frames shown after
// it, one nearly black). 7t learns the cap's own error per launch: every
// measured frame whose drawn uber draws were predicted >= 10 ms corrects a
// frame factor (measured / predicted, damped), applied to every prediction,
// clamped to [0.35, 1.5] so one game's cheap menu frames can't hide a heavy
// scene start (Halo 3's 221-266 ms frames still pass the cap at 0.35).
DEFINE_bool(ps5_7t_cap_correction, true,
            "XPS360 7t: the 7b2 uber cost cap learns its own error from the "
            "measured frames (frame factor 0.35-1.5). Off: 7b2 as before.",
            "XPS360");
// XPS360 7t: an uber draw refused for COST (7b frame budget, 7b2 cap, 6k
// budget) is skipped while its pipeline still compiles = the frame misses an
// object. 7b only made heavy-pair refusals risky; the other refusals were
// quiet skips, so a frame with < 16 of them was SHOWN (DOA5: "6s shown
// incomplete ... 6-10 skipped draws (0 risky)" right after cap/budget
// frames; swap 4189 nearly black, swap 4827 the green colour burst).
// Now every cost refusal is risky: the frame is held (6j limits) and the
// pipeline goes to the front of the creation queue.
DEFINE_bool(ps5_7t_cost_refusal_hold, true,
            "XPS360 7t: uber draws refused for cost (7b budget, 7b2 cap, 6k "
            "budget) hold their frame like a risky skip (pipeline first in "
            "the queue). Off: quiet skips (shown when < 16 in a frame).",
            "XPS360");

// XPS360 8e (pixel model for unmeasured pairs in the engaged budget) was
// REMOVED by 8h (user decision): at 2x it refused far more (NG3 fresh: 1024
// model refusals at one cutscene start, black frames; Halo 3 fresh: more
// incomplete frames in the night intro).

// XPS360 8h: a cost refusal (7b heavy pair, 7b frame budget, 6k budget)
// skips a draw whose pipeline is still compiling; 7t makes it risky so the
// 6j lean hold keeps the frame off the screen. But the hold is bounded (2 or
// 16 frames), and once it is spent every following frame with a refusal was
// SHOWN with those draws missing until one frame came out clean. At 2x scale
// the engaged budget is tiny (33 ms minus a 15-20 ms base = 13 ms or the 8 ms
// floor) and every uber draw costs 4x the pixels, so at a cutscene start
// hundreds of draws a frame were refused for seconds: Halo 3 fresh night
// intro f1098-1122 = 25 frames shown with 86-132 risky skips each (opaque
// geometry missing -> the sky / sun / additive passes not covered = the old
// "sun at night" / white sheet), NG3 fresh cutscene start 16 held + shown
// incomplete (black). Rule now: a cost refusal is made only while the hold
// can still hide its frame. When it cannot (hold spent, or this frame is the
// last one it may hold), the draw is drawn by uber; only the 7b2 cap (66 ms
// of predicted uber GPU time a frame) still refuses, so a frame stays bounded.
// Default OFF since 2026-11-19 (NG3 cutscene white/black regression; new
// process). On: ps5_8h_refuse_only_held = true.
DEFINE_bool(ps5_8h_refuse_only_held, false,
            "XPS360 8h: uber draws are refused for cost (7b heavy pair, 7b "
            "frame budget, 6k budget) only while the 6j lean hold can "
            "still keep the frame off the screen; otherwise they are drawn "
            "(the 7b2 66 ms cap still applies). Default off: refusals as "
            "before (frames shown incomplete after the hold).",
            "XPS360");

// Set by IssueDraw right before Xps360UberPrepare (patch section 7b).
bool g_xps360_7b_can_skip = false;   // a refused uber draw is skipped
bool g_xps360_7b_refused = false;    // Prepare refused it as heavy (risky)
uint32_t g_xps360_7b_verts = 0;      // host draw vertex count

// XPS360 8h: can the 6j lean hold (vulkan_command_processor.cc, same
// translation unit, defined before this include) still keep the frame being
// recorded off the screen? Mirrors Xps360LeanHold's decision at the swap.
uint64_t g_xps360_8h_drawn = 0, g_xps360_8h_lines = 0;
static bool Xps360HoldCanHide() {
  if (!cvars::ps5_8h_refuse_only_held || cvars::ps5_frame_hold) {
    return true;
  }
  if (!cvars::ps5_lean_hold_frames) {
    return false;
  }
  const Xps360LeanHoldState& h = xps360_6j_hold;
  if (h.spent) {
    return false;  // frames are shown until a clean one
  }
  // A hold under way shows this frame when it already held its limit
  // (frames, or the 8h time limit ps5_8h_hold_max_ms - patch section 8h).
  if (h.streak && cvars::ps5_8h_hold_max_ms &&
      Xps360HoldNowNs() - h.start_ns >=
          uint64_t(cvars::ps5_8h_hold_max_ms) * 1000000ull) {
    return false;
  }
  return !h.streak || h.streak < h.limit;
}
// A cost refusal not made because its frame would be shown incomplete.
static void Xps360HoldDrawn(uint64_t frame, const char* what) {
  ++g_xps360_8h_drawn;
  if (++g_xps360_8h_lines <= 16 || !(g_xps360_8h_drawn & 4095)) {
    XELOGI("XPS360 8h: {} refusal not made in frame {} (the 6j hold is "
           "spent / at its limit, the frame would be shown incomplete) - "
           "drawn by uber; {} so far",
           what, frame, g_xps360_8h_drawn);
  }
}

constexpr uint32_t kXps360CostSlots = 4096;
struct Xps360CostEntry {
  uint64_t submission;
  uint64_t pair;
  uint64_t vs, ps;
  uint32_t frame;
  uint32_t verts;
  uint32_t area;  // scissor pixels
  uint32_t ps_dwords;
  uint8_t module;
  uint8_t used;
  uint8_t textures;
  uint8_t full;  // <= 6 host vertices or a rectangle / quad list
  uint8_t samples;
  uint8_t first;  // the pair's first uber draw
  uint8_t cat;    // XPS360 7b2: 1 = full-screen / rectangle shape, 0 = mesh
  float model_var;  // XPS360 7b2: model without c0 (ms)
  float pred;       // XPS360 7b2: the prediction the cap counted (ms)
};
struct Xps360PairCost {
  float ema_ms = 0.0f, max_ms = 0.0f;
  uint32_t n = 0;
  uint32_t refused = 0;
  bool heavy_logged = false;
  float ratio = 1.0f;  // XPS360 7b2: measured / model (EMA)
  uint32_t rn = 0;
};
// XPS360 7b2 model constants (offline fit, see above).
constexpr double kXps360CapKvMs = 0.20e-3;  // per host vertex
constexpr double kXps360CapKpMs = 0.040e-6;  // per pixel x PS dword
constexpr double kXps360CapMeshCoverage = 0.2;
struct Xps360UberCost {
  VkQueryPool pool = VK_NULL_HANDLE;
  double period_ns = 1.0;
  Xps360CostEntry slots[kXps360CostSlots] = {};
  uint64_t write = 0, read = 0;
  std::unordered_map<uint64_t, Xps360PairCost> pairs;
  bool engaged = false;
  // Prediction for the frame being recorded.
  uint64_t est_frame = UINT64_MAX;
  double frame_est_ms = 0.0;
  // Measured uber GPU time of one recorded frame (in completion order).
  uint32_t meas_frame = UINT32_MAX;
  double meas_frame_ms = 0.0;
  uint32_t meas_frame_draws = 0;
  uint64_t meas_frame_top_pair = 0;
  double meas_frame_top_ms = 0.0;
  // Learned cost of a pair's first draw: [not full-screen, full-screen].
  double prior_ms[2] = {0.3, 1.0};
  // The current draw (Prepare -> Bind -> AfterDraw).
  bool pending_valid = false;
  Xps360CostEntry pending = {};
  int32_t open_slot = -1;
  // Totals for the 10 s line.
  uint64_t measured = 0, unmeasured = 0, refused_heavy = 0,
           refused_frame = 0, refused_noskip = 0, heavy_pairs = 0;
  double worst_draw_ms = 0.0, worst_frame_ms = 0.0;
  uint32_t draw_lines = 0, frame_lines = 0;
  uint64_t last_line_ticks = 0;
  bool any = false;
  // XPS360 7b2 cap.
  double c0_ms = 0.15;       // XPS360 7n: meshes
  double c0_rect_ms = 0.02;  // XPS360 7n: rectangle / full-screen shapes
  // XPS360 7n: rectangle draws per pair in the frame being recorded.
  std::unordered_map<uint64_t, uint32_t> rect_repeats;
  double sum_meas[2] = {0.0, 0.0}, sum_model[2] = {0.0, 0.0};
  uint64_t cap_frame = UINT64_MAX;
  double cap_pred = 0.0;      // predicted, drawn uber draws of the frame
  double cap_pred_all = 0.0;  // predicted, all uber draws (refused too)
  uint32_t cap_frame_refused = 0;
  uint32_t cap_frame_draws = 0;
  bool cap_frame_fired = false;
  bool cap_logged = false;
  uint32_t cap_lines = 0, check_lines = 0;
  uint64_t cap_frames = 0, refused_cap = 0;
  // A capped frame waiting for its timestamps (re-estimate, maybe engage).
  uint32_t cap_check_frame = UINT32_MAX;
  double cap_check_pred_all = 0.0;
  double meas_frame_pred = 0.0;  // predictions of the measured draws
  // XPS360 7t: the cap's learned frame factor, all measured uber GPU time
  // (for the 6k budget), and counters for the 7t line.
  double frame_corr = 1.0;
  uint64_t corr_frames = 0;
  double uber_ms_total = 0.0;
  uint64_t refused_held = 0;
};

static double Xps360CapRatio(const Xps360UberCost& c, int cat) {
  if (c.sum_model[cat] < 3.0) {
    return 1.0;
  }
  return std::clamp(c.sum_meas[cat] / c.sum_model[cat], 0.5, 2.0);
}

static void Xps360CostEngage(Xps360UberCost& c, const std::string& why) {
  if (!c.engaged) {
    c.engaged = true;
    XELOGI("XPS360 7b uber cost guard engaged: reason {}{}", why,
           cvars::ps5_uber_cost_guard ? ""
                                      : " (ps5_uber_cost_guard off: measure "
                                        "only)");
  }
}

// One measured uber draw.
static void Xps360CostAccount(Xps360UberCost& c, const Xps360CostEntry& e,
                              double ms) {
  ++c.measured;
  c.any = true;
  c.uber_ms_total += ms;  // XPS360 7t
  c.worst_draw_ms = std::max(c.worst_draw_ms, ms);
  Xps360PairCost& pc = c.pairs[e.pair];
  ++pc.n;
  pc.ema_ms = pc.n == 1 ? float(ms) : pc.ema_ms * 0.7f + float(ms) * 0.3f;
  pc.max_ms = std::max(pc.max_ms, float(ms));
  {  // XPS360 7b2: learn the prediction's corrections.
    const double var = double(e.model_var);
    double& c0 = e.cat ? c.c0_rect_ms : c.c0_ms;  // XPS360 7n: per class
    if (var < 0.5) {
      c0 = std::clamp(c0 * 0.95 + ms * 0.05, e.cat ? 0.002 : 0.02, 0.4);
    }
    const double model = c0 + var;
    if (model >= 1.0) {
      const int cat = e.cat ? 1 : 0;
      c.sum_meas[cat] = c.sum_meas[cat] * 0.98 + ms;
      c.sum_model[cat] = c.sum_model[cat] * 0.98 + model;
    }
    const float r = float(std::clamp(ms / model, 0.1, 10.0));
    pc.ratio = pc.rn ? pc.ratio * 0.7f + r * 0.3f : r;
    ++pc.rn;
  }
  if (e.first) {
    double& p = c.prior_ms[e.full ? 1 : 0];
    p = std::min(50.0, p * 0.9 + ms * 0.1);
  }
  // Frame sums (entries complete in recording order).
  if (e.frame != c.meas_frame) {
    if (c.meas_frame != UINT32_MAX) {
      c.worst_frame_ms = std::max(c.worst_frame_ms, c.meas_frame_ms);
      // XPS360 7t: the cap's frame factor (its predictions already carry the
      // factor, so the correction multiplies; damped, log-space EMA).
      if (cvars::ps5_7t_cap_correction && c.meas_frame_pred >= 10.0) {
        const double r =
            std::clamp(c.meas_frame_ms / c.meas_frame_pred, 0.25, 4.0);
        c.frame_corr =
            std::clamp(c.frame_corr * std::pow(r, 0.3), 0.35, 1.5);
        ++c.corr_frames;
      }
      if (cvars::ps5_uber_engage_ms &&
          c.meas_frame_ms >= double(cvars::ps5_uber_engage_ms)) {
        Xps360CostEngage(
            c, fmt::format("frame {}: {} uber draws took {:.1f} ms of GPU "
                           "time (engage at {} ms, then budget {} ms)",
                           c.meas_frame, c.meas_frame_draws, c.meas_frame_ms,
                           cvars::ps5_uber_engage_ms,
                           cvars::ps5_uber_budget_ms));
      }
      if (c.meas_frame_ms >= 20.0 && c.frame_lines < 200) {
        ++c.frame_lines;
        XELOGI("XPS360 7b uber frame {}: {} uber draws, {:.1f} ms GPU; "
               "costliest pair {:016X} {:.1f} ms",
               c.meas_frame, c.meas_frame_draws, c.meas_frame_ms,
               c.meas_frame_top_pair, c.meas_frame_top_ms);
      }
      if (c.meas_frame == c.cap_check_frame) {
        // XPS360 7b2: the capped frame, re-estimated with what its drawn
        // uber draws really cost.
        // XPS360 7l: no lower clamp. GTA IV fresh boot frame 1: 108 drawn
        // full-screen uber draws predicted 65.6 ms, measured 1.1 ms; the old
        // 0.25 floor made the frame "145.9 ms without the cap" (real ~10 ms)
        // and engaged the 7b guard for the whole launch.
        c.cap_check_frame = UINT32_MAX;
        const double ratio =
            c.meas_frame_pred > 0.05
                ? std::clamp(c.meas_frame_ms / c.meas_frame_pred, 0.0, 4.0)
                : 1.0;
        const double would = c.cap_check_pred_all * ratio;
        const bool engage = cvars::ps5_uber_engage_ms &&
                            would >= double(cvars::ps5_uber_engage_ms);
        if (c.check_lines < 50) {
          ++c.check_lines;
          XELOGI("XPS360 7b2 uber cap check: frame {}: drawn uber draws "
                 "predicted {:.1f} ms, measured {:.1f} ms -> the whole frame "
                 "(predicted {:.1f} ms) about {:.1f} ms without the cap{}",
                 c.meas_frame, c.meas_frame_pred, c.meas_frame_ms,
                 c.cap_check_pred_all, would,
                 engage ? "; engages the 7b guard" : "");
        }
        if (engage) {
          Xps360CostEngage(
              c, fmt::format("7b2 cap frame {}: about {:.1f} ms of uber GPU "
                             "time without the cap (engage at {} ms, then "
                             "budget {} ms)",
                             c.meas_frame, would, cvars::ps5_uber_engage_ms,
                             cvars::ps5_uber_budget_ms));
        }
      }
    }
    c.meas_frame = e.frame;
    c.meas_frame_pred = 0.0;
    c.meas_frame_ms = 0.0;
    c.meas_frame_draws = 0;
    c.meas_frame_top_ms = 0.0;
    c.meas_frame_top_pair = 0;
  }
  c.meas_frame_ms += ms;
  c.meas_frame_pred += double(e.pred);
  ++c.meas_frame_draws;
  if (ms > c.meas_frame_top_ms) {
    c.meas_frame_top_ms = ms;
    c.meas_frame_top_pair = e.pair;
  }
  if (cvars::ps5_uber_heavy_ms && ms >= double(cvars::ps5_uber_heavy_ms)) {
    if (!pc.heavy_logged) {
      pc.heavy_logged = true;
      ++c.heavy_pairs;
    }
    Xps360CostEngage(c, fmt::format("one uber draw took {:.1f} ms of GPU "
                                    "time (VS {:016X} PS {:016X}, {} "
                                    "vertices, {} pixels)",
                                    ms, e.vs, e.ps, e.verts, e.area));
  }
  if (cvars::ps5_uber_cost_log_ms && ms >= double(cvars::ps5_uber_cost_log_ms) &&
      c.draw_lines < 300) {
    ++c.draw_lines;
    XELOGI("XPS360 7b uber draw: {:.2f} ms GPU, frame {}, VS {:016X} PS "
           "{:016X}, module {}, {} vertices{}, scissor {} px, {}x MSAA, PS "
           "{} dwords, {} textures, {} draw of the pair",
           ms, e.frame, e.vs, e.ps, uint32_t(e.module), e.verts,
           e.full ? " (full-screen shape)" : "", e.area, uint32_t(e.samples),
           e.ps_dwords, uint32_t(e.textures), e.first ? "first" : "a later");
  }
}

// Reads the timestamps of uber draws whose submission completed.
static void Xps360CostCollect(Xps360UberCost& c,
                              const xe::ui::vulkan::VulkanDevice* vd,
                              uint64_t completed) {
  if (c.pool == VK_NULL_HANDLE) {
    return;
  }
  const xe::ui::vulkan::VulkanDevice::Functions& dfn = vd->functions();
  const VkDevice dev = vd->device();
  while (c.read != c.write) {
    const uint32_t idx = uint32_t(c.read % kXps360CostSlots);
    Xps360CostEntry& e = c.slots[idx];
    if (!e.used) {
      ++c.read;
      continue;
    }
    if (e.submission > completed) {
      break;
    }
    uint64_t ts[2] = {};
    const VkResult r = dfn.vkGetQueryPoolResults(
        dev, c.pool, idx * 2, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);
    // Not written (a draw that never reached the GPU): give up after a while.
    if (r == VK_NOT_READY && e.submission + 16 > completed) {
      break;
    }
    dfn.vkResetQueryPool(dev, c.pool, idx * 2, 2);
    e.used = 0;
    ++c.read;
    if (r == VK_SUCCESS && ts[1] >= ts[0]) {
      Xps360CostAccount(c, e, double(ts[1] - ts[0]) * c.period_ns / 1e6);
    } else {
      ++c.unmeasured;
    }
  }
}

// At Xps360UberPrepare: refuse (skip) or take an uber draw; remembers the
// draw for its timestamps. area = the draw's scissor pixels (render target
// scale applied), blend = any colour attachment blends.
static bool Xps360CostGate(Xps360UberCost& c, uint64_t frame,
                           double base_gpu_ms, uint64_t pair,
                           uint64_t vs_hash, uint64_t ps_hash,
                           uint32_t ps_dwords, uint32_t module,
                           uint32_t samples, uint32_t textures, bool expanded,
                           bool forced, uint32_t area, bool blend) {
  c.pending_valid = false;
  if (c.pool == VK_NULL_HANDLE) {
    return true;
  }
  if (frame != c.est_frame) {
    c.est_frame = frame;
    c.frame_est_ms = 0.0;
  }
  if (frame != c.cap_frame) {  // XPS360 7b2: frame boundary
    if (c.cap_frame_fired && c.cap_lines < 100) {
      ++c.cap_lines;
      XELOGI("XPS360 7b2 uber cap frame {}: {} uber draws predicted {:.1f} "
             "ms, {} refused (drawn part predicted {:.1f} ms)",
             c.cap_frame, c.cap_frame_draws, c.cap_pred_all,
             c.cap_frame_refused, c.cap_pred);
    }
    c.cap_frame = frame;
    c.cap_pred = 0.0;
    c.cap_pred_all = 0.0;
    c.cap_frame_refused = 0;
    c.cap_frame_draws = 0;
    c.cap_frame_fired = false;
    c.rect_repeats.clear();
  }
  const uint32_t verts = g_xps360_7b_verts;
  const bool full = verts <= 6 || (expanded && verts <= 8);
  auto it = c.pairs.find(pair);
  const bool known = it != c.pairs.end() && it->second.n;
  const double est =
      known ? std::max<double>(it->second.ema_ms, 0.5 * it->second.max_ms)
            : c.prior_ms[full ? 1 : 0];
  // XPS360 7b2: the cost prediction (see the top of this file).
  const bool rect = verts <= 36 || (expanded && verts <= 8);
  const int cat = rect ? 1 : 0;
  // XPS360 7n: the n-th rectangle draw of a pair in this frame covers
  // min(1, 3/n) of its scissor (sprites / text repeat one pair).
  double coverage = kXps360CapMeshCoverage;
  if (rect) {
    const uint32_t n = ++c.rect_repeats[pair];
    coverage = n <= 3 ? 1.0 : 3.0 / double(n);
  }
  double pixel_ms = kXps360CapKpMs * double(area) * coverage *
                    double(std::max(ps_dwords, 8u));
  if (blend) {
    pixel_ms *= 1.1;
  }
  if (cvars::ps5_uber_per_sample && samples > 1) {
    pixel_ms *= double(samples);
  }
  const double model_var = kXps360CapKvMs * double(verts) + pixel_ms;
  const double model = (rect ? c.c0_rect_ms : c.c0_ms) + model_var;
  const bool measured = it != c.pairs.end() && it->second.rn;
  const double pred =
      (measured ? model * double(it->second.ratio)
                : model * Xps360CapRatio(c, cat) *
                      double(cvars::ps5_uber_cap_unknown_pct) / 100.0) *
      (cvars::ps5_7t_cap_correction ? c.frame_corr : 1.0);  // XPS360 7t
  ++c.cap_frame_draws;
  c.cap_pred_all += pred;
  if (c.cap_check_frame == uint32_t(frame)) {
    c.cap_check_pred_all = c.cap_pred_all;
  }
  // XPS360 8h: the engaged guard refuses only while the hold can hide it.
  const bool xps360_8h_hide = Xps360HoldCanHide();
  if (c.engaged && cvars::ps5_uber_cost_guard && !forced) {
    int why = 0;
    if (known && cvars::ps5_uber_heavy_ms &&
        est >= double(cvars::ps5_uber_heavy_ms)) {
      why = 1;
    } else if (cvars::ps5_uber_budget_ms && c.frame_est_ms > 0.0 &&
               c.frame_est_ms + est >
                   std::max(8.0, double(cvars::ps5_uber_budget_ms) -
                                     base_gpu_ms)) {
      why = 2;
    }
    if (why && g_xps360_7b_can_skip && !xps360_8h_hide) {
      Xps360HoldDrawn(frame, why == 1 ? "7b heavy pair" : "7b frame budget");
      why = 0;  // drawn; the 7b2 cap below still bounds the frame
    }
    if (why) {
      c.any = true;
      if (!g_xps360_7b_can_skip) {
        // The skip path would not take it (it would be awaited): draw it.
        ++c.refused_noskip;
      } else {
        if (why == 1) {
          ++c.refused_heavy;
          ++it->second.refused;
          g_xps360_7b_refused = true;
        } else {
          ++c.refused_frame;
          if (cvars::ps5_7t_cost_refusal_hold) {  // XPS360 7t risky
            g_xps360_7b_refused = true;
            ++c.refused_held;
          }
        }
        ++c.cap_frame_refused;
        return false;
      }
    }
  }
  // XPS360 7b2 cap: the frame's predicted uber GPU time would pass the cap.
  // Below it nothing changes.
  if (cvars::ps5_uber_cap_ms && cvars::ps5_uber_cost_guard && !forced &&
      c.cap_pred + pred > double(cvars::ps5_uber_cap_ms)) {
    c.any = true;
    if (!g_xps360_7b_can_skip) {
      ++c.refused_noskip;
    } else {
      if (!c.cap_logged) {
        c.cap_logged = true;
        XELOGI("XPS360 7b2 uber cap engaged: frame {} predicted {:.1f} ms "
               "(cap {} ms; {} uber draws so far, this one {:.2f} ms: {} "
               "vertices, {} px, PS {} dwords)",
               frame, c.cap_pred + pred, cvars::ps5_uber_cap_ms,
               c.cap_frame_draws, pred, verts, area, ps_dwords);
      }
      if (!c.cap_frame_fired) {
        c.cap_frame_fired = true;
        ++c.cap_frames;
        if (!c.engaged) {
          c.cap_check_frame = uint32_t(frame);
          c.cap_check_pred_all = c.cap_pred_all;
        }
      }
      ++c.refused_cap;
      ++c.cap_frame_refused;
      if (cvars::ps5_7t_cost_refusal_hold) {  // XPS360 7t risky
        g_xps360_7b_refused = true;
        ++c.refused_held;
      }
      return false;
    }
  }
  c.cap_pred += pred;
  c.frame_est_ms += est;
  Xps360CostEntry& e = c.pending;
  e = {};
  e.pair = pair;
  e.vs = vs_hash;
  e.ps = ps_hash;
  e.frame = uint32_t(frame);
  e.verts = verts;
  e.ps_dwords = ps_dwords;
  e.module = uint8_t(module);
  e.textures = uint8_t(std::min(textures, 255u));
  e.full = full ? 1 : 0;
  e.samples = uint8_t(samples);
  e.cat = uint8_t(cat);
  e.model_var = float(model_var);
  e.pred = float(pred);
  e.first = known || (it != c.pairs.end()) ? 0 : 1;
  if (e.first) {
    // Count the pair as seen (cost unknown until its timestamps are read).
    c.pairs.emplace(pair, Xps360PairCost());
  }
  c.pending_valid = true;
  return true;
}
