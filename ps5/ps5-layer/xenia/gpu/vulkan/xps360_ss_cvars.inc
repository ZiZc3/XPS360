// XPS360 ss (SpeedShader v1): the switches. Included at file scope near the
// top of vulkan_pipeline_cache.cc (patch section "ss"). Everything is inert
// unless ps5_speedshader is on.

#include <sys/stat.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xenia/base/string_buffer.h"
#include "xenia/base/threading.h"
#include "xenia/base/xps360_ss.h"
#include "xenia/gpu/vulkan/xps360_ss.h"

DEFINE_bool(ps5_speedshader, false,
            "XPS360 ss: master switch of SpeedShader v1. Off: nothing below "
            "does anything (no threads, no extra objects, draws as before).",
            "XPS360");
DEFINE_bool(ps5_ss_draws, true,
            "XPS360 ss (needs ps5_speedshader): a draw whose pipeline is still "
            "compiling binds stage objects of its real vertex and pixel "
            "shader (VK_EXT_shader_object, compiled apart) with all state "
            "dynamic, instead of waiting for the pipeline (7s). It waits only "
            "for a stage object that is not compiled yet. Off: 7s as before "
            "(the radar may still run, to be measured alone).",
            "XPS360");
DEFINE_bool(ps5_ss_psless, true,
            "XPS360 ss: draws without a pixel shader take the stage-object "
            "path too (depth-only / float24 substitute fragment objects made "
            "at start). Off: they keep 7s.",
            "XPS360");
DEFINE_bool(ps5_ss_force, false,
            "XPS360 ss diagnostic: every draw the stage-object path can take "
            "is drawn with stage objects even when its pipeline is ready "
            "(picture A/B of the path itself).",
            "XPS360");
DEFINE_bool(ps5_ss_iface_strict, false,
            "XPS360 ss: refuse a draw whose pixel shader reads interpolators "
            "its vertex shader does not write (unlinked objects: the driver "
            "feeds zero there, as the translated pipeline does; strict = do "
            "not rely on that).",
            "XPS360");
DEFINE_uint32(ps5_ss_refuse, 0,
              "XPS360 ss diagnostic: bit mask of draw kinds kept on the old "
              "path: 1 MSAA, 2 no pixel shader, 4 blending, 8 depth written "
              "or converted in the pixel shader (float24 / polygon offset), "
              "16 stencil test, 32 vertex shader with textures.",
              "XPS360");
DEFINE_int32(ps5_ss_threads, 4,
             "XPS360 ss: threads compiling the stage objects draws wait for "
             "(1-8, pipeline-creation priority).",
             "XPS360");
DEFINE_bool(ps5_ss_binary_cache, true,
            "XPS360 ss: keep the driver binary of every stage object in "
            "/data/xps360/cache/ss (vkGetShaderBinaryDataEXT) and create from "
            "it on later launches (the driver has no other cache for shader "
            "objects).",
            "XPS360");
DEFINE_bool(ps5_ss_probe, false,
            "XPS360 ss probe (needs ps5_speedshader): one line for each new "
            "vertex / pixel stage a draw asks for (hash, real and stage "
            "modification bits, whether the draw has a pixel shader) and one "
            "for each stage object compiled (hash, stage, SPIR-V bytes, ms); "
            "first 600 of each. Off: only the first 40 compile lines.",
            "XPS360");
DEFINE_bool(ps5_ss_radar, false,
            "XPS360 ss (needs ps5_speedshader): the radar. Pixel-shader "
            "microcode is looked for in the file blocks the game reads and "
            "its stage object is compiled ahead, in the background.",
            "XPS360");
DEFINE_bool(ps5_ss_radar_container, true,
            "XPS360 ss radar reader 1: shader containers (10 2A 11 00).",
            "XPS360");
DEFINE_bool(ps5_ss_radar_headerless, true,
            "XPS360 ss radar reader 2: bare microcode with the compiler "
            "trailer, no container (Halo 3 maps).",
            "XPS360");
DEFINE_bool(ps5_ss_radar_deflate, true,
            "XPS360 ss radar reader 3: containers inside raw-deflate members "
            "of RPF archives (GTA IV, Midnight Club).",
            "XPS360");
DEFINE_int32(ps5_ss_radar_threads, 2,
             "XPS360 ss radar: threads compiling ahead (0-4), at "
             "ps5_ss_radar_priority.",
             "XPS360");
DEFINE_int32(ps5_ss_radar_priority, 740,
             "XPS360 ss radar: PS5 priority of the scan thread and the "
             "compile-ahead threads (256 highest .. 767 lowest; guest CPUs "
             "and pipeline creation 700).",
             "XPS360");
DEFINE_uint32(ps5_ss_radar_variants, 1,
              "XPS360 ss radar: how many pixel-shader variants are compiled "
              "ahead for each shader found (the most used state templates "
              "of the draws seen so far, 1-4).",
              "XPS360");
DEFINE_uint32(ps5_ss_radar_max, 3000,  // round 2: was 1500 (cut Halo's level)
              "XPS360 ss radar: most stage objects compiled ahead a launch.",
              "XPS360");
DEFINE_uint32(ps5_ss_radar_scan_mb, 8192,
              "XPS360 ss radar: most file data scanned a launch, MiB (0 = no "
              "limit).",
              "XPS360");
// --- round 2 ------------------------------------------------------------------
DEFINE_bool(ps5_ss_radar_headers, true,
            "XPS360 ss radar, round 2: a shader's container header gives the "
            "register values the game binds it with (param gen on/off and "
            "position, register count, centroid pattern) - the variant "
            "compiled ahead uses them. Off: round-1 guess (no param gen, "
            "shaders with dynamic registers left out).",
            "XPS360");
DEFINE_bool(ps5_ss_radar_pair, true,
            "XPS360 ss radar, round 2 (needs ps5_ss_radar_headers): bare "
            "microcode is matched with its container kept apart in the same "
            "file (blanked code part, code packed in container order - Halo "
            "3 maps) to get that header. Off: bare microcode has no header.",
            "XPS360");
DEFINE_bool(ps5_ss_radar_blind, true,
            "XPS360 ss radar, round 2: compile ahead from the start, in the "
            "prior variant (float24 depth mode once the game has a float "
            "depth buffer, every written colour target bound, no MSAA) until "
            "4 draws of shaders writing the same targets have shown the "
            "real one. Off: round 1 - nothing is compiled ahead before 4 "
            "draws, then the most used variant of all draws.",
            "XPS360");
DEFINE_uint32(ps5_ss_radar_neighbours, 8,
              "XPS360 ss radar, round 2: when the game loads a pixel shader, "
              "this many found shaders before and after it in the same file "
              "are compiled ahead first (0 = off: newest found first only).",
              "XPS360");
DEFINE_uint32(ps5_ss_radar_sweep_mb, 64,
              "XPS360 ss radar, round 2: a file up to this many MiB in which "
              "a shader container was found is scanned whole, once - a "
              "shader archive the game reads one shader at a time, right "
              "before its first use (Skyrim). 0 = only the blocks read.",
              "XPS360");
DEFINE_uint32(ps5_ss_take, 1,
              "XPS360 ss, round 2: which draws take the stage-object path. 0 "
              "= every eligible one (round 1). 1 = not a draw none of whose "
              "own stages exists yet (it waits for its quick pipeline as "
              "without ss; its stages are compiled in the background for "
              "later draws) - unless ps5_ss_quick makes that worth it: set "
              "0 together with ps5_ss_quick. 2 = only draws whose stages are "
              "all compiled (ss never waits). 3 (ss-c) = the pixel stage must be "
              "compiled, a missing vertex stage is compiled for the draw.",
              "XPS360");
DEFINE_bool(ps5_ss_race, true,
            "XPS360 ss, round 2: a submission that waits for stage objects "
            "also pushes the draw's real pipeline (front of the creation "
            "queue, creation threads boosted as for a 7s wait, and - without "
            "ps5_ss_quick - built on the GPU thread if no thread has taken "
            "it, exactly as 7s does) and goes on with whichever is there "
            "first: never a longer wait than without ss. Off: round 1.",
            "XPS360");
DEFINE_bool(ps5_ss_quick, false,
            "XPS360 ss, round 2: stage objects are compiled without "
            "optimisation, like ps5_fast_pipelines pipelines (private "
            "create-flag bit 0x20000000 of our driver from patch level p3g "
            "on; older drivers ignore it). Own binary-cache keys.",
            "XPS360");
DEFINE_int32(ps5_ss_priority, 700,
             "XPS360 ss, round 2: PS5 priority of the stage compile threads "
             "(256 highest .. 767 lowest; 700 = as round 1).",
             "XPS360");
DEFINE_bool(ps5_ss_wait_boost, true,
            "XPS360 ss, round 2: while a submission waits for stage objects, "
            "their compiles are moved to the front of the queue and the "
            "stage compile threads run at ps5_ss_boost_priority (as "
            "ps5_pc_wait_boost does for pipelines). Off: round 1.",
            "XPS360");
DEFINE_int32(ps5_ss_boost_priority, 690,
             "XPS360 ss, round 2: the priority for ps5_ss_wait_boost.",
             "XPS360");
DEFINE_uint32(ps5_ss_radar_deflate_mb, 512,
              "XPS360 ss radar: most unpacked archive data a launch, MiB (0 = "
              "no limit).",
              "XPS360");
// Round 3 (ss-c), all off.
DEFINE_bool(ps5_dead_raster, false,
            "XPS360 ss-c: a point-list draw that only exports to memory (no "
            "pixel shader, no colour write, no depth write, no stencil, not "
            "counted by an occlusion report - the 2v 'nothing can be seen' "
            "test with a memory export) gets a pipeline with rasterizer "
            "discard: vertex shader only, no point-expansion geometry shader, "
            "no fragment stage. The driver's pipeline key then no longer "
            "holds the render pass, so the same giant vertex shader is "
            "compiled once and not again for the next render pass. Does not "
            "need ps5_speedshader. Off: point geometry shader + empty "
            "fragment shader (before).",
            "XPS360");
DEFINE_bool(ps5_ss_bindings, false,
            "XPS360 ss-c (needs ps5_speedshader): the texture / sampler "
            "bindings of a shader (they do not depend on the modification) "
            "are taken from the private copy a stage compile thread has "
            "already translated, so the GPU thread does not translate that "
            "shader for a late-bound draw - the pipeline's creation thread "
            "does. Every later translation is checked against the handed-over "
            "bindings ('bindings MISMATCH' in the log must never appear). "
            "Off: the GPU thread translates both shaders of every new pair "
            "(before).",
            "XPS360");
DEFINE_bool(ps5_ss_yield, false,
            "XPS360 ss-c: while the pipeline creation queue has work (the "
            "game's real pipelines are being built), the radar's "
            "compile-ahead threads start nothing new and background stage "
            "compiles wait - a burst frame keeps the CPUs it has without ss. "
            "Use with ps5_ss_take = 2 or 3 (no stage compiled for a draw "
            "beside its pipeline). Off: ss-b.",
            "XPS360");
DEFINE_bool(ps5_ss_radar_msaa_prior, false,
            "XPS360 ss-c radar: the variant compiled ahead before enough "
            "draws of a shader's kind were seen takes the MSAA mode of the "
            "most used template so far (Midnight Club: 79 of 90 wrong "
            "variants were MSAA draws). Off: no MSAA (ss-b).",
            "XPS360");
DEFINE_bool(ps5_ss_radar_sweep_archives, false,
            "XPS360 ss-c radar: a packed archive up to ps5_ss_radar_sweep_mb "
            "in which a member held shaders is unpacked whole once (GTA IV: "
            "the game reads its 17 MB shader archive in pieces - 51 of 614 "
            "pixel shaders found). Off: only the blocks the game reads "
            "(ss-b).",
            "XPS360");// v1.1 (ss-d): vertex stand-ins (gpu/vulkan/xps360_vss.inc), all off.
DEFINE_bool(ps5_vs_standin, false,
            "XPS360 ss-d (SpeedShader v1.1, does not need ps5_speedshader; "
            "needs ps5_dead_raster and ps5_late_bind): the radar also takes "
            "the vertex-shader microcode it finds in the game's files (fetch "
            "instructions blank on the disc). A body that exports to memory "
            "is compiled ahead as a stand-in: the disc body translated with "
            "every vertex fetch reading its layout from a small uniform "
            "block, in a vertex-only rasterizer-discard pipeline. A "
            "dead-raster draw whose real pipeline is still compiling is "
            "drawn with the stand-in (the real shader's fetches mapped to "
            "the disc's on the CPU; refused when not provably exact) instead "
            "of waited for; the real pipeline is built in the background and "
            "takes over. Log: 'XPS360 vss:'. Off: ss-c.",
            "XPS360");
DEFINE_bool(ps5_vs_standin_force, false,
            "XPS360 ss-d, diagnostic (needs ps5_vs_standin): every eligible "
            "draw is drawn with its stand-in, also when its real pipeline "
            "exists - what the stand-in computes stays on screen (particles "
            "and effects fed by memory export) for a comparison with the "
            "switch off.",
            "XPS360");
DEFINE_bool(ps5_vs_standin_quick, true,
            "XPS360 ss-d: stand-in pipelines are compiled without driver "
            "optimisation (as ps5_fast_pipelines does for a first build). "
            "Off: optimised (slower to compile, faster to run).",
            "XPS360");
DEFINE_bool(ps5_vs_standin_yield, true,
            "XPS360 ss-d: the stand-in compile thread starts nothing while "
            "the game's real pipelines are being built.",
            "XPS360");
DEFINE_uint32(ps5_vs_standin_max, 96,
              "XPS360 ss-d: most stand-ins compiled a launch.", "XPS360");
DEFINE_int32(ps5_vs_standin_priority, 740,
             "XPS360 ss-d: priority of the stand-in compile thread (256 "
             "highest .. 767 lowest; the game's threads and the pipeline "
             "threads run at 700).",
             "XPS360");
DEFINE_bool(ps5_vs_standin_constants, false,
            "XPS360 ss-d: a stand-in is also used when a fetch of the real "
            "shader writes a constant (0 / 1, or a component its format "
            "lacks). Off: refused - the exact shader has that constant at "
            "compile time and the driver folds the arithmetic after it, the "
            "stand-in's GPU computes it at run time: the same value, not "
            "always the same bits (PC check).",
            "XPS360");
