/**
 * XPS360 cc-b: private heap arenas for compile work (ps5_cc_heap, OFF by
 * default). The implementation is app_ps5/xps360_cc_heap.inc (included by
 * app_ps5/syscall_stats_ps5.cc); on other platforms everything here is a
 * no-op.
 *
 * The title heap (the platform's ps5platform heap) is dlmalloc mspaces, eight
 * arenas handed out round robin to threads at their first allocation, each
 * behind a spin lock that calls sched_yield every 64 tries (PROGRESS 6v). The
 * pipeline creation threads share their arenas with the GPU thread, the
 * guest CPU threads and each other; the console's compile meter (cc-a) saw
 * 7.5 % of the compile wall time of a Halo 3 burst frame spent in those
 * yields.
 *
 * With the switch on, a compile job (a shader translation, a pipeline
 * creation, a vertex stand-in compile) runs inside a Scope: the thread takes
 * one of up to 24 arenas of its own (dlmalloc mspaces made the way the
 * platform makes its arenas, so their memory lies in the heap's range) and
 * every malloc / calloc / memalign / realloc(NULL) it makes until the scope
 * ends is served there, with no other thread on that lock. free and realloc
 * are untouched: dlmalloc's FOOTERS send every block back to the arena it
 * came from, from any thread, so blocks that outlive the job (pipelines,
 * translations) are freed correctly whenever and wherever. At the end of a
 * job an arena holding more than 24 MiB gives its free top and empty
 * segments back to the system (keeping 4 MiB). Nested scopes do nothing.
 *
 * dt-a cap (console cc-b: held grew 48 -> 336 MiB over Halo's levels, 12
 * arenas, never given back): at a swap where the arenas hold more than
 * ps5_cc_heap_keep_mb (64) and no compile job is running (end of a burst;
 * at the latest 600 frames after the last pass, idle arenas only), every
 * idle arena is trimmed with no free space kept at its top. Arenas are not
 * destroyed: blocks made in them (pipelines, translations) live on and are
 * freed later through their footers, and the platform exports nothing that
 * tells whether an arena is empty. While held stays over the limit after a
 * trim, no NEW arena is made (a job finding no idle made arena uses the
 * shared heap, counted "held back"). Log "XPS360 cc heap cap: ..." with held
 * before -> after (cap 200 lines).
 *
 * Off: no key, no arena; each allocation wrap pays one relaxed load.
 */
#ifndef XENIA_BASE_XPS360_CC_HEAP_H_
#define XENIA_BASE_XPS360_CC_HEAP_H_

#include <cstdint>

#include "xenia/base/platform.h"

namespace xps360_cch {

#if XE_PLATFORM_PS5
// Once, before compile threads run (VulkanPipelineCache::Initialize).
// dt-a: |keep_mb| = ps5_cc_heap_keep_mb (see the cap note above).
void Setup(bool on, uint32_t keep_mb = 64);
bool On();
// true = this call took an arena (the outermost scope of the thread).
bool Enter();
void Leave(bool took);
// The GPU thread at every swap: a line when the arenas' peak grew.
void Frame(uint64_t frame);
// One line for the cc meter (only when on).
void MeterLine(uint64_t frame);
#else
inline void Setup(bool, uint32_t = 64) {}
inline bool On() { return false; }
inline bool Enter() { return false; }
inline void Leave(bool) {}
inline void Frame(uint64_t) {}
inline void MeterLine(uint64_t) {}
#endif

class Scope {
 public:
  Scope() : took_(Enter()) {}
  ~Scope() { Leave(took_); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  bool took_;
};

}  // namespace xps360_cch

#endif  // XENIA_BASE_XPS360_CC_HEAP_H_
