/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_PIPELINE_CREATION_QUEUE_H_
#define XENIA_GPU_PIPELINE_CREATION_QUEUE_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "xenia/base/assert.h"
#include "xenia/base/logging.h"
#include "xenia/base/threading.h"
#include "xenia/gpu/pipeline_publish_order.h"
#include "xenia/base/platform.h"  // XPS360 dt-f bg include
#include <chrono>
#include <unordered_map>
#if XE_PLATFORM_PS5
#include <pthread.h>
extern "C" int scePthreadSetprio(pthread_t thread, int priority);
#include "xenia/base/xps360_stats.h"  // XPS360 dt-g meter include
#endif

namespace xe {
namespace gpu {

// Asynchronous pipeline creation, shared by the backends: the request queue,
// the creation threads, the publish ordering and the completion handshake. The
// backend supplies the request, the handle creating it produces, the state a
// creation thread needs to do the work, and the two functions that create and
// store one pipeline.
template <typename TRequest, typename THandle, typename TThreadContext>
class PipelineCreationQueue {
 public:
  using Publication = std::pair<TRequest, THandle>;
  // Creates one pipeline, returning a null handle if it failed. Runs on a
  // creation thread with that thread's context, or with its own on the thread
  // expediting the request or finishing a warm-up.
  using Creator = std::function<THandle(const TRequest&, TThreadContext*)>;
  // Swaps a created pipeline - or a failure, a null handle - into its entry.
  // Called in queue order unless expedited, under the publish order's lock
  // for ordered requests, never the queue's.
  using Store = std::function<void(const TRequest&, THandle)>;
  // The state one creation thread builds and owns for its lifetime.
  using ContextFactory = std::function<std::unique_ptr<TThreadContext>()>;
  // Told true when the queue or a BusyScope turns busy and false once all are
  // idle again.
  // Called under the queue's lock, so the reports arrive in order.
  using BusyChanged = std::function<void(bool)>;

  // Reports pipeline work done outside the queue, such as a pipeline created on
  // the draw thread, through BusyChanged while it lasts. FinishWarmUp ignores
  // it.
  class BusyScope {
   public:
    explicit BusyScope(PipelineCreationQueue& owner) : owner_(owner) {
      owner_.AddOutsideWork(1);
    }
    ~BusyScope() { owner_.AddOutsideWork(-1); }
    BusyScope(const BusyScope&) = delete;
    BusyScope& operator=(const BusyScope&) = delete;

   private:
    PipelineCreationQueue& owner_;
  };

  // Prepares the queue. Call it even with no creation threads, as the storage
  // warm-up goes through it all the same.
  void Initialize(const char* thread_name, Creator creator, Store store,
                  ContextFactory context_factory, BusyChanged busy_changed) {
    thread_name_ = thread_name;
    creator_ = std::move(creator);
    store_ = std::move(store);
    context_factory_ = std::move(context_factory);
    busy_changed_ = std::move(busy_changed);
    busy_reported_ = false;
    threads_busy_ = 0;
    completion_set_event_ = false;
    threads_shutdown_from_ = SIZE_MAX;
    completion_event_ = xe::threading::Event::CreateManualResetEvent(true);
    assert_not_null(completion_event_);
  }

  // Stops the threads and drops everything still queued. Returns what was held
  // back for publishing, for the backend to destroy - nothing will publish it
  // now.
  std::vector<Publication> Shutdown() {
    {
      // Silenced first, so threads finishing don't report into the teardown.
      std::lock_guard<std::mutex> lock(lock_);
      busy_changed_ = nullptr;
    }
    SetThreadCount(0);
    completion_event_.reset();
    std::vector<Publication> held;
    for (Created& created : publish_order_.Reset()) {
      held.emplace_back(std::move(created.taken->second), created.handle);
    }
    {
      std::lock_guard<std::mutex> lock(lock_);
      queue_.clear();
      taken_.clear();
      xps360_bg_.clear();  // XPS360 dt-f bg shutdown
      xps360_held_.clear();  // XPS360 dt-g hold shutdown
      completion_callback_ = nullptr;
      awaiting_completion_.store(false, std::memory_order_release);
      completion_set_event_ = false;
    }
    return held;
  }

  bool has_threads() const { return !threads_.empty(); }

  // XPS360 pc: calls |f| for every creation thread that is not being shut
  // down (alive: a leaving thread is marked under lock_ before it is joined;
  // the vector is guarded by xps360_threads_mutex_).
  template <typename F>
  void Xps360ForEachLiveThread(F f) {
    std::lock_guard<std::mutex> threads_lock(xps360_threads_mutex_);
    std::lock_guard<std::mutex> lock(lock_);
    for (size_t i = 0; i < threads_.size() && i < threads_shutdown_from_;
         ++i) {
      f(threads_[i].get());
    }
  }

  // Grows or shrinks the pool. Shrink with the queue drained - a thread only
  // leaves between requests, so anything still queued would be stranded.
  void SetThreadCount(size_t count) {
    if (count < threads_.size()) {
      {
        std::lock_guard<std::mutex> lock(lock_);
        threads_shutdown_from_ = count;
      }
      cond_.notify_all();
      while (threads_.size() > count) {
        xe::threading::Wait(threads_.back().get(), false);
        std::lock_guard<std::mutex> xps360_tl(xps360_threads_mutex_);  // XPS360 pc pop
        threads_.pop_back();
      }
      // So threads can be added again later.
      std::lock_guard<std::mutex> lock(lock_);
      threads_shutdown_from_ = SIZE_MAX;
      return;
    }
    while (threads_.size() < count) {
      size_t thread_index = threads_.size();
      std::unique_ptr<xe::threading::Thread> thread =
          xe::threading::Thread::Create(
              {}, [this, thread_index]() { ThreadMain(thread_index); });
      if (!thread) {
        XELOGW("Pipeline creation: thread {} of {} could not start; {} run",
               thread_index + 1, count, threads_.size());
        break;
      }
      thread->set_name(thread_name_);
      std::lock_guard<std::mutex> xps360_tl(xps360_threads_mutex_);  // XPS360 pc push
      threads_.push_back(std::move(thread));
    }
  }

  // Queues a pipeline the game is drawing now - it is stored once every request
  // queued before it has been.
  void Push(TRequest request) { PushRequest(std::move(request), true); }

  // Queues one nothing is drawing yet (the storage warm-up), stored as soon as
  // it is built.
  void PushUnordered(TRequest request) {
    PushRequest(std::move(request), false);
  }

  // Wakes a creation thread without waiting for it.
  void Notify() { cond_.notify_one(); }

  // Finishes a storage warm-up queued with PushUnordered. When blocking, or
  // with no creation threads to leave it to, it's created here with |context|.
  // Otherwise |completion_callback| is taken to be invoked once everything
  // queued is created, and left with the caller if that already is.
  void FinishWarmUp(bool blocking, TThreadContext* context,
                    std::function<void()>& completion_callback) {
    if (blocking || threads_.empty()) {
      DrainOnCallingThread(context);
      AwaitCompletion();
      return;
    }
    TakeCompletionCallback(completion_callback);
  }

  // Whether FinishWarmUp is still waiting for everything queued to be created.
  bool IsAwaitingCompletion() const {
    return awaiting_completion_.load(std::memory_order_acquire);
  }

  // Stores the request |match| picks without waiting for anything queued
  // before it, for a draw that can't use a stand-in. It's created here with
  // |context| if no creation thread has taken it yet. Returns once it's
  // stored.
  template <typename Match>
  void Expedite(Match match, TThreadContext* context) {
    auto matches = [&](const std::pair<uint32_t, TRequest>& entry) {
      return match(entry.second);
    };
    std::unique_lock<std::mutex> lock(lock_);
    auto queued = std::find_if(queue_.begin(), queue_.end(), matches);
    if (queued != queue_.end()) {
      Xps360BgPromoteLocked(queued->first);  // XPS360 dt-f bg expedite
      auto taken = taken_.insert(taken_.end(), std::move(*queued));
      queue_.erase(queued);
      ++threads_busy_;
      lock.unlock();
      publish_order_.Expedite(taken->first, StoreCreated());
      Create(taken, context);
      return;
    }
    auto taken = std::find_if(taken_.begin(), taken_.end(), matches);
    if (taken == taken_.end()) {
      return;
    }
    uint32_t sequence = taken->first;
    Xps360BgPromoteLocked(sequence);  // XPS360 dt-f bg expedite taken
    lock.unlock();
    publish_order_.Expedite(sequence, StoreCreated());
    lock.lock();
    stored_cond_.wait(lock, [&]() {
      return std::none_of(taken_.begin(), taken_.end(), matches);
    });
  }

  // XPS360 6j prioritize: the request |match| picks goes to the front of the
  // queue and is stored as soon as it is built (ahead of its turn). Never
  // waits. Returns whether it was found (queued or being built).
  template <typename Match>
  bool Prioritize(Match match) {
    auto matches = [&](const std::pair<uint32_t, TRequest>& entry) {
      return match(entry.second);
    };
    uint32_t sequence = 0;
    {
      std::lock_guard<std::mutex> lock(lock_);
      auto queued = std::find_if(queue_.begin(), queue_.end(), matches);
      if (queued != queue_.end()) {
        sequence = queued->first;
        Xps360BgPromoteLocked(sequence);  // XPS360 dt-f bg prioritize
        if (queued != queue_.begin()) {
          std::pair<uint32_t, TRequest> entry = std::move(*queued);
          queue_.erase(queued);
          queue_.push_front(std::move(entry));
        }
      } else {
        auto taken = std::find_if(taken_.begin(), taken_.end(), matches);
        if (taken == taken_.end()) {
          return false;
        }
        sequence = taken->first;
        Xps360BgPromoteLocked(sequence);  // XPS360 dt-f bg prioritize taken
      }
    }
    if (sequence) {
      publish_order_.Expedite(sequence, StoreCreated());
    }
    return true;
  }

  // XPS360 dt-f bg: background requests. A request no draw waits for (its
  // draws are served by stage objects) is demoted: unordered in the publish
  // order, taken by a creation thread only when no urgent request is queued,
  // by at most |max_threads| threads at once, each at |priority| while it
  // builds, and only after |quiet_ns| without Xps360BgActivity (a shader
  // burst). |never| (W12 diagnostic): never taken by a creation thread.
  // Prioritize / Expedite make a request urgent again (and a running one's
  // thread gets its priority back). max_threads 0 and never false = off: the
  // background list becomes urgent again.
  void Xps360BgConfigure(size_t max_threads, int priority, uint64_t quiet_ns,
                         bool never) {
    {
      std::lock_guard<std::mutex> lock(lock_);
      xps360_bg_max_ = max_threads;
      xps360_bg_prio_ = priority;
      xps360_bg_quiet_ns_ = quiet_ns;
      xps360_bg_never_ = never;
      if (!max_threads && !never) {
        xps360_bg_.clear();
      }
    }
    cond_.notify_all();
  }
  void Xps360BgActivity() {
    xps360_bg_last_ns_.store(Xps360BgNow(), std::memory_order_relaxed);
  }
  template <typename Match>
  bool Xps360BgDemote(Match match) {
    uint32_t sequence = 0;
    {
      std::lock_guard<std::mutex> lock(lock_);
      if (!xps360_bg_max_ && !xps360_bg_never_) {
        return false;
      }
      auto queued = std::find_if(
          queue_.begin(), queue_.end(),
          [&](const std::pair<uint32_t, TRequest>& entry) {
            return entry.first != 0 && match(entry.second);
          });
      if (queued == queue_.end()) {
        // XPS360 dt-g: already being built (taken as urgent before its draw
        // decided): with the hold on, the thread building it gets the
        // background priority.
        if (xps360_hold_ns_) {
          Xps360BgLowerTakenLocked(match);
        }
        return false;
      }
      if (!xps360_bg_.emplace(queued->first, Xps360BgNow()).second) {
        return false;
      }
      sequence = queued->first;
      ++xps360_bg_demoted_;
      if (xps360_held_.erase(sequence)) {
        ++xps360_from_held_;  // XPS360 dt-g: decided within the hold
      }
    }
    publish_order_.Xps360Unorder(sequence, StoreCreated());
    return true;
  }
  // XPS360 dt-g hold (dt-g queue marker): a request pushed held is not taken
  // by a creation thread until Xps360Release / Xps360BgDemote / a promotion
  // decides it, or its hold (|hold_ns|) runs out; it keeps its place in the
  // publish order meanwhile. 0 = off (dt-f).
  void Xps360HoldConfigure(uint64_t hold_ns) {
    {
      std::lock_guard<std::mutex> lock(lock_);
      xps360_hold_ns_ = hold_ns;
      if (!hold_ns) {
        xps360_held_.clear();
      }
    }
    cond_.notify_all();
  }
  void Xps360PushHeld(TRequest request) {
    {
      std::lock_guard<std::mutex> lock(lock_);
      const uint32_t sequence = publish_order_.NextSequence();
      queue_.emplace_back(sequence, std::move(request));
      if (xps360_hold_ns_ && sequence) {
        xps360_held_[sequence] = Xps360BgNow() + xps360_hold_ns_;
        ++xps360_held_n_;
      }
      ReportBusyLocked();
    }
    cond_.notify_one();
  }
  template <typename Match>
  void Xps360Release(Match match) {
    bool released = false;
    {
      std::lock_guard<std::mutex> lock(lock_);
      if (xps360_held_.empty()) {
        return;
      }
      for (const std::pair<uint32_t, TRequest>& entry : queue_) {
        if (entry.first && match(entry.second)) {
          if (xps360_held_.erase(entry.first)) {
            ++xps360_released_;
            released = true;
          }
          break;
        }
      }
    }
    if (released) {
      cond_.notify_one();
    }
  }
  struct Xps360BgStats {
    uint64_t demoted, started, promoted, delay_ns, delay_max_ns;
    size_t urgent, deferred, running;
    // XPS360 dt-g hold / lowering.
    uint64_t held_n, released, from_held, expired, taken_found, lowered;
    size_t held_now;
  };
  Xps360BgStats Xps360BgSnapshot() {
    std::lock_guard<std::mutex> lock(lock_);
    Xps360BgStats s;
    s.demoted = xps360_bg_demoted_;
    s.started = xps360_bg_started_;
    s.promoted = xps360_bg_promoted_;
    s.delay_ns = xps360_bg_delay_ns_;
    s.delay_max_ns = xps360_bg_delay_max_ns_;
    s.deferred = xps360_bg_.size();
    s.held_now = xps360_held_.size();
    s.urgent = queue_.size() -
               std::min(queue_.size(), s.deferred + s.held_now);
    s.running = xps360_bg_running_;
    s.held_n = xps360_held_n_;
    s.released = xps360_released_;
    s.from_held = xps360_from_held_;
    s.expired = xps360_expired_;
    s.taken_found = xps360_taken_found_;
    s.lowered = xps360_lowered_;
    return s;
  }

 private:
  static uint64_t Xps360BgNow() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
  }
  bool Xps360BgMayStartLocked() const {
    if (xps360_bg_never_ || xps360_bg_running_ >= xps360_bg_max_) {
      return false;
    }
    const uint64_t last = xps360_bg_last_ns_.load(std::memory_order_relaxed);
    return !last || Xps360BgNow() - last >= xps360_bg_quiet_ns_;
  }
  // XPS360 dt-g (dt-g private marker): a request still held (its draw has not
  // decided); one whose hold ran out is urgent from now on.
  bool Xps360HeldLocked(uint32_t sequence) {
    if (!sequence || xps360_held_.empty()) {
      return false;
    }
    auto held = xps360_held_.find(sequence);
    if (held == xps360_held_.end()) {
      return false;
    }
    if (Xps360BgNow() >= held->second) {
      xps360_held_.erase(held);
      ++xps360_expired_;
      return false;
    }
    return true;
  }
  bool Xps360UrgentLocked(uint32_t sequence) {
    return !sequence ||
           (!xps360_bg_.count(sequence) && !Xps360HeldLocked(sequence));
  }
  // Something a creation thread may take now (queue_ not empty).
  bool Xps360TakeableLocked() {
    if (xps360_bg_.empty() && xps360_held_.empty()) {
      return true;
    }
    for (const std::pair<uint32_t, TRequest>& entry : queue_) {
      if (Xps360UrgentLocked(entry.first)) {
        return true;
      }
    }
    return !xps360_bg_.empty() && Xps360BgMayStartLocked();
  }
  void Xps360BgPromoteLocked(uint32_t sequence) {
    if (!sequence) {
      return;
    }
    xps360_held_.erase(sequence);  // XPS360 dt-g: a draw waits: urgent
    if (xps360_bg_.erase(sequence)) {
      ++xps360_bg_promoted_;
    }
#if XE_PLATFORM_PS5
    auto runner = xps360_bg_runners_.find(sequence);
    if (runner != xps360_bg_runners_.end() && runner->second.prio >= 0) {
      if (runner->second.prio > 0) {
        scePthreadSetprio(runner->second.thread, runner->second.prio);
        ++xps360_bg_promoted_;
      } else if (runner->second.bg) {
        ++xps360_bg_promoted_;
      }
      runner->second.prio = -1;  // urgent now: not lowered / restored again
    }
#endif
  }
  // XPS360 dt-g: Xps360BgDemote found its request already taken by a
  // creation thread (as urgent): that thread gets the background priority
  // until it is done (restored in CreateOneQueued, or at a promotion).
  template <typename Match>
  void Xps360BgLowerTakenLocked(Match match) {
    auto taken = std::find_if(
        taken_.begin(), taken_.end(),
        [&](const std::pair<uint32_t, TRequest>& entry) {
          return entry.first != 0 && match(entry.second);
        });
    if (taken == taken_.end()) {
      return;
    }
    ++xps360_taken_found_;
#if XE_PLATFORM_PS5
    auto runner = xps360_bg_runners_.find(taken->first);
    if (runner == xps360_bg_runners_.end() || runner->second.prio != 0) {
      return;  // not on a creation thread, or lowered / promoted already
    }
    int policy = 0;
    sched_param sp{};
    if (pthread_getschedparam(runner->second.thread, &policy, &sp) != 0 ||
        sp.sched_priority >= xps360_bg_prio_ ||
        scePthreadSetprio(runner->second.thread, xps360_bg_prio_) != 0) {
      return;
    }
    runner->second.prio = sp.sched_priority;
    ++xps360_lowered_;
#endif
  }
#if XE_PLATFORM_PS5
  // The calling creation thread, about to build background |sequence|.
  void Xps360BgLower(uint32_t sequence) {
    int policy = 0;
    sched_param sp{};
    if (pthread_getschedparam(pthread_self(), &policy, &sp) != 0 ||
        sp.sched_priority >= xps360_bg_prio_ ||
        scePthreadSetprio(pthread_self(), xps360_bg_prio_) != 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(lock_);
    auto runner = xps360_bg_runners_.find(sequence);
    if (runner == xps360_bg_runners_.end() || runner->second.prio < 0) {
      scePthreadSetprio(pthread_self(), sp.sched_priority);  // promoted
      return;
    }
    runner->second.prio = sp.sched_priority;
  }
#endif

  using TakenList = std::list<std::pair<uint32_t, TRequest>>;
  // What the publish order carries for one created request.
  struct Created {
    typename TakenList::iterator taken;
    THandle handle;
  };

  bool IsBusyLocked() const { return !queue_.empty() || threads_busy_ != 0; }

  // Blocks until everything queued has been created.
  void AwaitCompletion() {
    if (threads_.empty()) {
      return;
    }
    bool await;
    {
      std::lock_guard<std::mutex> lock(lock_);
      await = IsBusyLocked();
      if (await) {
        completion_event_->Reset();
        completion_set_event_ = true;
      }
    }
    if (await) {
      cond_.notify_one();
      xe::threading::Wait(completion_event_.get(), false);
    }
  }

  // Takes the callback to invoke when everything queued has been created, and
  // leaves it with the caller if there is nothing to wait for.
  void TakeCompletionCallback(std::function<void()>& callback) {
    std::lock_guard<std::mutex> lock(lock_);
    if (!IsBusyLocked()) {
      return;
    }
    completion_callback_ = std::move(callback);
    callback = nullptr;
    awaiting_completion_.store(true, std::memory_order_release);
  }

  // Creates whatever is queued on the calling thread, with a context of its
  // own.
  void DrainOnCallingThread(TThreadContext* context) {
    while (CreateOneQueued(context)) {
    }
  }

  void AddOutsideWork(int delta) {
    std::lock_guard<std::mutex> lock(lock_);
    outside_work_ += delta;
    ReportBusyLocked();
  }

  void ReportBusyLocked() {
    bool busy = IsBusyLocked() || outside_work_ != 0;
    if (busy_reported_ == busy) {
      return;
    }
    busy_reported_ = busy;
    if (busy_changed_) {
      busy_changed_(busy);
    }
  }

  void PushRequest(TRequest request, bool ordered) {
    {
      std::lock_guard<std::mutex> lock(lock_);
      // Numbered under the lock that orders the push, so the publish order
      // matches the queue order.
      queue_.emplace_back(ordered ? publish_order_.NextSequence() : 0,
                          std::move(request));
      ReportBusyLocked();
    }
    cond_.notify_one();
  }

  // Creates the next queued pipeline, or returns false with nothing queued.
  // XPS360 dt-f bg take: |xps360_any| = a drain on the calling thread (takes
  // background requests too, at its own priority); creation threads pass
  // false: urgent requests first, background ones only through the gate.
  bool CreateOneQueued(TThreadContext* context, bool xps360_any = true) {
    typename TakenList::iterator taken;
    bool xps360_bg = false;
    // XPS360 dt-g take (dt-g take marker): a creation thread's request is
    // tracked while it builds (its thread may be lowered by a late demote);
    // held requests are skipped like background ones until decided.
    bool xps360_track = false;
    uint32_t xps360_seq = 0;
    {
      std::lock_guard<std::mutex> lock(lock_);
      if (queue_.empty()) {
        return false;
      }
      auto pick = queue_.begin();
      if (!xps360_bg_.empty() || !xps360_held_.empty()) {
        pick = std::find_if(queue_.begin(), queue_.end(),
                            [this](const std::pair<uint32_t, TRequest>& entry) {
                              return Xps360UrgentLocked(entry.first);
                            });
        if (pick == queue_.end()) {
          if (xps360_any) {
            pick = queue_.begin();  // a drain takes everything
          } else {
            if (xps360_bg_.empty() || !Xps360BgMayStartLocked()) {
              return false;
            }
            pick = std::find_if(
                queue_.begin(), queue_.end(),
                [this](const std::pair<uint32_t, TRequest>& entry) {
                  return entry.first && xps360_bg_.count(entry.first) != 0;
                });
            if (pick == queue_.end()) {
              return false;
            }
          }
          xps360_seq = pick->first;
          xps360_held_.erase(xps360_seq);
          auto bg = xps360_bg_.find(xps360_seq);
          if (bg != xps360_bg_.end()) {
            const uint64_t delay = Xps360BgNow() - bg->second;
            xps360_bg_delay_ns_ += delay;
            xps360_bg_delay_max_ns_ = std::max(xps360_bg_delay_max_ns_, delay);
            xps360_bg_.erase(bg);
            ++xps360_bg_started_;
            if (!xps360_any) {
              xps360_bg = true;
              ++xps360_bg_running_;
            }
          }
        }
      }
      if (!xps360_any && pick->first &&
          (xps360_bg ||
           ((xps360_bg_max_ || xps360_bg_never_) && xps360_hold_ns_))) {
        xps360_seq = pick->first;
        xps360_track = true;
#if XE_PLATFORM_PS5
        xps360_bg_runners_[xps360_seq] = Xps360Runner{pthread_self(), 0,
                                                      xps360_bg};
#endif
      }
      // Busy until the pipeline is created rather than just dequeued: other
      // threads must be able to take requests, but must not report completion
      // while this one is still building.
      taken = taken_.insert(taken_.end(), std::move(*pick));
      queue_.erase(pick);
      ++threads_busy_;
    }
#if XE_PLATFORM_PS5
    if (xps360_bg) {
      Xps360BgLower(xps360_seq);
    }
    const uint64_t xps360_t0 = xps360_any ? 0 : xps360_stats::Ticks();
    if (!xps360_any) {
      xps360_stats::DtgCreating(1);
    }
#endif
    Create(taken, context);
#if XE_PLATFORM_PS5
    if (!xps360_any) {
      const uint64_t xps360_dt = xps360_stats::Ticks() - xps360_t0;
      xps360_stats::DtgCreating(-1);
      xps360_stats::Add(xps360_stats::dtg_create_ticks, xps360_dt);
      if (xps360_bg) {
        xps360_stats::Add(xps360_stats::dtg_create_bg_ticks, xps360_dt);
      }
    }
#endif
    if (xps360_bg || xps360_track) {
      std::lock_guard<std::mutex> lock(lock_);
      if (xps360_bg) {
        --xps360_bg_running_;
      }
#if XE_PLATFORM_PS5
      auto runner = xps360_bg_runners_.find(xps360_seq);
      if (runner != xps360_bg_runners_.end()) {
        if (runner->second.prio > 0) {
          scePthreadSetprio(pthread_self(), runner->second.prio);
        }
        xps360_bg_runners_.erase(runner);
      }
#endif
      if (xps360_bg) {
        cond_.notify_one();  // another background request may start now
      }
    }
    return true;
  }

  // Creates and publishes a request taken off the queue, counted in
  // threads_busy_.
  void Create(typename TakenList::iterator taken, TThreadContext* context) {
    THandle handle = creator_(taken->second, context);
    // Published even when creation failed: the order has to advance past a
    // failure, or everything queued after it waits on it forever.
    publish_order_.Publish(taken->first, {taken, handle}, StoreCreated());
    std::unique_lock<std::mutex> lock(lock_);
    --threads_busy_;
    ReportBusyLocked();
    SignalCompletionLocked(lock);
  }

  // Stores a created request and stops tracking it, under the publish order's
  // lock for ordered requests.
  auto StoreCreated() {
    return [this](Created& created) {
      store_(created.taken->second, created.handle);
      std::lock_guard<std::mutex> lock(lock_);
      taken_.erase(created.taken);
      stored_cond_.notify_all();
    };
  }

  // Called by an idle thread with the lock held, which it drops around the
  // callback.
  void SignalCompletionLocked(std::unique_lock<std::mutex>& lock) {
    if (IsBusyLocked()) {
      return;
    }
    if (completion_set_event_) {
      // Blocking mode.
      completion_set_event_ = false;
      completion_event_->Set();
    }
    awaiting_completion_.store(false, std::memory_order_release);
    if (completion_callback_) {
      // Non-blocking mode.
      auto callback = std::move(completion_callback_);
      completion_callback_ = nullptr;
      lock.unlock();
      callback();
      lock.lock();
    }
  }

  void ThreadMain(size_t thread_index) {
    std::unique_ptr<TThreadContext> context =
        context_factory_ ? context_factory_() : nullptr;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(lock_);
        // A thread being shut down stops taking work, leaving the rest of the
        // queue to whoever is left.
        if (thread_index >= threads_shutdown_from_ || queue_.empty() ||
            !Xps360TakeableLocked()) {  // XPS360 dt-f bg wait
          // Also the path a thread woken only to report completion takes.
          SignalCompletionLocked(lock);
          if (thread_index >= threads_shutdown_from_) {
            return;
          }
          if (!queue_.empty()) {
            // Only background requests, gate closed: look again shortly.
            // XPS360 dt-g hold wait: held requests run out within ms.
            cond_.wait_for(lock, std::chrono::milliseconds(
                                     xps360_held_.empty() ? 20 : 1));
          } else {
            cond_.wait(lock);
          }
          continue;
        }
      }
      CreateOneQueued(context.get(), false);
    }
  }

  std::string thread_name_;
  Creator creator_;
  Store store_;
  ContextFactory context_factory_;
  // All guarded by lock_.
  BusyChanged busy_changed_;
  bool busy_reported_ = false;
  // Open BusyScopes.
  int outside_work_ = 0;

  std::mutex lock_;
  std::condition_variable cond_;
  // Pipelines are never evicted - games have a finite set that should all stay
  // cached - so this holds nothing but requests waiting for a thread. FIFO, so
  // they build in the order the game first drew them, unless one is expedited.
  std::deque<std::pair<uint32_t, TRequest>> queue_;
  // Requests taken off the queue and not stored yet. Guarded by lock_.
  TakenList taken_;
  // Notified when one of taken_ is stored.
  std::condition_variable stored_cond_;
  PipelinePublishOrder<Created> publish_order_;
  // Threads that have taken a request but not finished creating it. Guarded by
  // lock_.
  size_t threads_busy_ = 0;
  // Manual-reset event set when the queue drains, for a blocking wait. Whether
  // it is wanted is guarded by lock_.
  std::unique_ptr<xe::threading::Event> completion_event_;
  bool completion_set_event_ = false;
  // Invoked instead when the wait is non-blocking. Guarded by lock_.
  std::function<void()> completion_callback_;
  // Set while a non-blocking wait is pending, written under lock_.
  std::atomic<bool> awaiting_completion_{false};
  // Threads with this index or above leave as soon as they are idle. Guarded
  // by lock_, notify_all cond_ when set.
  size_t threads_shutdown_from_ = SIZE_MAX;
  std::vector<std::unique_ptr<xe::threading::Thread>> threads_;
  std::mutex xps360_threads_mutex_;  // XPS360 pc member
  // XPS360 dt-f bg members (guarded by lock_ unless atomic): background
  // requests by sequence -> when demoted (ns), the gate, counters, and the
  // threads building one (sequence -> thread, priority to restore; -1 =
  // promoted).
  std::unordered_map<uint32_t, uint64_t> xps360_bg_;
  size_t xps360_bg_max_ = 0, xps360_bg_running_ = 0;
  int xps360_bg_prio_ = 767;
  uint64_t xps360_bg_quiet_ns_ = 0;
  bool xps360_bg_never_ = false;
  std::atomic<uint64_t> xps360_bg_last_ns_{0};
  uint64_t xps360_bg_demoted_ = 0, xps360_bg_started_ = 0,
           xps360_bg_promoted_ = 0, xps360_bg_delay_ns_ = 0,
           xps360_bg_delay_max_ns_ = 0;
  // XPS360 dt-g members: held requests (sequence -> when the hold runs
  // out, ns), the hold, counters; the threads building a tracked request
  // (sequence -> thread, priority to restore: 0 = not lowered, -1 =
  // promoted; whether it is a background request).
  std::unordered_map<uint32_t, uint64_t> xps360_held_;
  uint64_t xps360_hold_ns_ = 0;
  uint64_t xps360_held_n_ = 0, xps360_released_ = 0, xps360_from_held_ = 0,
           xps360_expired_ = 0, xps360_taken_found_ = 0, xps360_lowered_ = 0;
#if XE_PLATFORM_PS5
  struct Xps360Runner {
    pthread_t thread;
    int prio;
    bool bg;
  };
  std::unordered_map<uint32_t, Xps360Runner> xps360_bg_runners_;
#endif
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_PIPELINE_CREATION_QUEUE_H_
