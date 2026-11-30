// XPS360 3i/3j: GPU command thread split, steps 0-3 (see xps360_split.h).
// 3j v2: targeted wake-ups (private mutex / condvar), memory waits v2.
// 3j v3 (step 4 part): fence polls answered from the record stream, shader
// analysis on A, constant runs merged over small gaps, register runs read
// from the ring in place, no yield phase in B's spin.
// Included at the end of pm4_command_processor_implement.h, so it is built
// once per COMMAND_PROCESSOR (the base class and the Vulkan backend), inside
// their namespaces. No includes here.
//
// Ownership:
//   A ("GPU Commands", the worker thread): reader_, xps360_front_regs_ (front
//     register file), the front shader copies, bin_mask_/bin_select_,
//     me_bin_, the record run, the log's producer side, read_ptr_index_,
//     trace state, pending_fns_.
//   Back end: register_file_, active_*_shader_*, held_guest_signals_,
//     queries/VIZ/ZPD, swap state, read pointer publishing, memexport
//     tracking, everything Vulkan, the log's consumer side.
//     Step 1 (ps5_gpu_split=1): the back end runs on A, right after each
//     event. Steps 2-3: thread B ("GPU Builder") owns it, except while A
//     has "parked" B (xps360_a_owns_back_): then A runs the back end itself,
//     exactly as in step 1. B parks only with the log drained.
//
// Record set (xps360_split::Op): kOpRegs / kOpRegsRaw / kOpRegSpecial
// (register changes), kOpShader (IM_LOAD*), kOpPacket (draw + resolve,
// XE_SWAP, XE_SET_SCALER, INTERRUPT, MEM_WRITE, EVENT_WRITE, EVENT_WRITE_SHD,
// EVENT_WRITE_EXT, EVENT_WRITE_ZPD, VIZ_QUERY - replayed through today's
// handler, which reads the copied packet through XPS360_SPLIT_READER),
// kOpRegToMem, kOpMemWrite1 (COND_WRITE to memory), kOpReadPtr,
// kOpPrimaryEnd, kOpCoher (3j). Sync points (A parks B, then runs the B code):
// WAIT_REG_MEM / COND_WRITE on memory, held-signal submits and the wait hooks
// inside a WAIT_REG_MEM that doesn't match, WAIT_FOR_IDLE, COHER while
// awaited memexport output is outstanding, DC_LUT gamma writes, pending
// CallInThread functions, a burst that runs inline (trace, debug markers,
// split off), a trace starting.

// 3j: timer sites for B (and A's waits for B), so the per-section report
// shows B's work under its own names; IssueDraw & co. keep their own sites.
enum : uint32_t {
  kXps360SiteBDrain = 0x100,
  kXps360SiteAWait = 0x101,
};
static ::xe::ps5scope::Site& Xps360SplitSite(uint32_t which) {
  static ::xe::ps5scope::Site drain("GPU Builder: replay (registers + glue)",
                                    "xps360_split_implement.inc", 1);
  static ::xe::ps5scope::Site a_wait("GPU Commands: waits for GPU Builder",
                                     "xps360_split_implement.inc", 2);
  static ::xe::ps5scope::Site draw("GPU Builder: DRAW_INDX",
                                   "xps360_split_implement.inc", 3);
  static ::xe::ps5scope::Site draw2("GPU Builder: DRAW_INDX_2",
                                    "xps360_split_implement.inc", 4);
  static ::xe::ps5scope::Site swap("GPU Builder: XE_SWAP",
                                   "xps360_split_implement.inc", 5);
  static ::xe::ps5scope::Site shd("GPU Builder: EVENT_WRITE_SHD",
                                  "xps360_split_implement.inc", 6);
  static ::xe::ps5scope::Site intr("GPU Builder: INTERRUPT",
                                   "xps360_split_implement.inc", 7);
  static ::xe::ps5scope::Site zpd("GPU Builder: EVENT_WRITE_ZPD / VIZ_QUERY",
                                  "xps360_split_implement.inc", 8);
  static ::xe::ps5scope::Site other("GPU Builder: other events",
                                    "xps360_split_implement.inc", 9);
  switch (which) {
    case kXps360SiteBDrain:
      return drain;
    case kXps360SiteAWait:
      return a_wait;
    case PM4_DRAW_INDX:
      return draw;
    case PM4_DRAW_INDX_2:
      return draw2;
    case PM4_XE_SWAP:
      return swap;
    case PM4_EVENT_WRITE_SHD:
      return shd;
    case PM4_INTERRUPT:
      return intr;
    case PM4_EVENT_WRITE_ZPD:
    case PM4_VIZ_QUERY:
      return zpd;
    default:
      return other;
  }
}

// ---------------------------------------------------------------------------
// Step 0: counted at the type-3 dispatch, in all modes.
void COMMAND_PROCESSOR::Xps360CountType3(uint32_t opcode, uint32_t count) {
#if !defined(XPS360_SPLIT_STATS) || !XPS360_SPLIT_STATS
  // XPS360 pd: compiled out like Xps360CountRegWrite (5g) - the counters
  // only feed the "split log" line, and this ran for every type-3 packet
  // (0.9 % of the GPU thread in Fable II towns).
  (void)opcode;
  (void)count;
  return;
#endif
  namespace sp = xps360_split;
  const uint32_t packet_record = sp::Log::Size(count * uint32_t(sizeof(uint32_t)));
  switch (opcode) {
    case PM4_DRAW_INDX:
    case PM4_DRAW_INDX_2:
      sp::Bump(sp::kDrawPackets);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_XE_SWAP:
      sp::Bump(sp::kSwaps);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_XE_SET_SCALER:
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_INTERRUPT:
      sp::Bump(sp::kInterrupts);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_MEM_WRITE:
      sp::Bump(sp::kMemWrite);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_REG_TO_MEM:
      sp::Bump(sp::kRegToMem);
      sp::Bump(sp::kEventBytesEst, sizeof(sp::Rec));
      break;
    case PM4_EVENT_WRITE:
      sp::Bump(sp::kEventWrite);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_EVENT_WRITE_SHD:
      sp::Bump(sp::kEventShd);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_EVENT_WRITE_EXT:
      sp::Bump(sp::kEventExt);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_EVENT_WRITE_ZPD:
      sp::Bump(sp::kEventZpd);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_VIZ_QUERY:
      sp::Bump(sp::kVizQuery);
      sp::Bump(sp::kEventBytesEst, packet_record);
      break;
    case PM4_WAIT_FOR_IDLE:
      sp::Bump(sp::kWaitForIdle);
      break;
    case PM4_IM_LOAD:
    case PM4_IM_LOAD_IMMEDIATE:
      sp::Bump(sp::kImLoad);
      sp::Bump(sp::kEventBytesEst, sp::Log::Size(sizeof(void*)));
      break;
    case PM4_LOAD_ALU_CONSTANT:
      if (count >= 3) {
        RingBuffer peek = reader_;
        peek.AdvanceRead(2 * sizeof(uint32_t));
        sp::Bump(sp::kLoadAluDwords, peek.ReadAndSwap<uint32_t>() & 0xFFF);
      }
      break;
    case PM4_WAIT_REG_MEM: {
      RingBuffer peek = reader_;
      sp::Bump((peek.ReadAndSwap<uint32_t>() & 0x10) ? sp::kWaitMem
                                                     : sp::kWaitReg);
    } break;
    case PM4_COND_WRITE: {
      RingBuffer peek = reader_;
      const uint32_t wait_info = peek.ReadAndSwap<uint32_t>();
      sp::Bump((wait_info & 0x10) ? sp::kCondWriteMem : sp::kCondWriteReg);
      if (wait_info & 0x100) {
        sp::Bump(sp::kEventBytesEst, sizeof(sp::Rec));
      }
    } break;
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// Burst start / end (ExecutePrimaryBuffer).
void COMMAND_PROCESSOR::Xps360SplitBurstBegin() {
  xps360_split_a_ = false;
  const uint32_t mode = cvars::ps5_gpu_split;
  // The trace writer and debug markers expect everything inline.
  if (!mode || trace_writer_.is_open() ||
      COMMAND_PROCESSOR::debug_markers_enabled()) {
    // 3j: B parks with the log applied; today's code runs on A.
    COMMAND_PROCESSOR::Xps360SplitReplay();
    xps360_front_valid_.store(false, std::memory_order_relaxed);
    return;
  }
  if (!xps360_front_regs_) {
    if (!xps360_split_log_.Init()) {
      if (!xps360_split_warned_) {
        xps360_split_warned_ = true;
        XELOGE("XPS360 split: no memory for the record log, split stays off");
      }
      return;
    }
    xps360_front_owner_ = std::make_unique<RegisterFile>();
    xps360_front_regs_ = xps360_front_owner_.get();
    xps360_front_.store(xps360_front_regs_, std::memory_order_release);
    XELOGI(
        "XPS360 split: front register file + record log on (ps5_gpu_split={}), "
        "verify {}",
        mode, cvars::ps5_gpu_split_verify);
  }
  xps360_mode_ = mode;
  if (mode >= 2 && !xps360_b_thread_) {
    if (COMMAND_PROCESSOR::Xps360SplitStartB()) {
      XELOGI(
          "XPS360 split: step {} on: thread B \"GPU Builder\" runs draws, "
          "resolves, swaps and guest signals{}",
          mode >= 3 ? 3 : 2,
          mode >= 3 ? "; run-ahead (A waits only at sync points, a full log "
                      "and one swap ahead)"
                    : "; lockstep (A waits after every event record)");
    } else {
      if (!xps360_split_warned_) {
        xps360_split_warned_ = true;
        XELOGE("XPS360 split: thread B could not start, running step 1");
      }
      xps360_mode_ = 1;
    }
  } else if (mode == 1 && !xps360_split_step1_logged_) {
    xps360_split_step1_logged_ = true;
    XELOGI(
        "XPS360 split: step 1 on (front register file + record log, replayed "
        "on the GPU command thread), verify {}",
        cvars::ps5_gpu_split_verify);
  }
  // MMIO writes go to both files (Xps360MirrorMmio); anything else that wrote
  // register_file_ outside a split burst cleared xps360_front_valid_.
  if (!xps360_front_valid_.exchange(true, std::memory_order_acq_rel)) {
    // B's file is the state at this point once B is parked and the log is
    // applied (a no-op in step 1: the log is empty between bursts there).
    COMMAND_PROCESSOR::Xps360SplitReplay();
    std::memcpy(xps360_front_regs_->values, register_file_->values,
                sizeof(uint32_t) * RegisterFile::kRegisterCount);
    xps360_front_vs_ = active_vertex_shader_;
    xps360_front_ps_ = active_pixel_shader_;
    xps360_front_vs_addr_ = active_vertex_shader_ucode_address_;
    if (mode >= 2) {
      // v3: B may draw with these before A loads another (B is parked here).
      if (active_vertex_shader_) {
        this->Xps360AnalyzeShader(active_vertex_shader_);
      }
      if (active_pixel_shader_) {
        this->Xps360AnalyzeShader(active_pixel_shader_);
      }
    }
  } else if (xps360_a_owns_back_) {
    // Step 1 (no B): as before. With B parked, B's shaders are current too.
    xps360_front_vs_ = active_vertex_shader_;
    xps360_front_ps_ = active_pixel_shader_;
    xps360_front_vs_addr_ = active_vertex_shader_ucode_address_;
  }
  xps360_run_n_ = 0;
  xps360_split_a_ = true;
}

void COMMAND_PROCESSOR::Xps360SplitLeave() {
  if (!xps360_split_a_) {
    return;
  }
  COMMAND_PROCESSOR::Xps360SplitReplay();
  xps360_split_a_ = false;
  xps360_front_valid_.store(false, std::memory_order_relaxed);
}

void COMMAND_PROCESSOR::Xps360SplitPrimaryEnd(uint32_t end_index) {
  namespace sp = xps360_split;
  COMMAND_PROCESSOR::Xps360RunFlush();
  // 3j: with thread B, B also does WorkerThreadMain's end of burst (held
  // signals + the final read pointer write-back) when it gets there.
  const bool b_end = xps360_mode_ >= 2 && xps360_b_thread_;
  COMMAND_PROCESSOR::Xps360Append(sp::kOpPrimaryEnd, end_index, 0, nullptr, 0,
                                  b_end ? sp::kFlagBEnd : 0);
  if (b_end) {
    xps360_b_end_ = true;
    if (read_ptr_writeback_ptr_) {
      COMMAND_PROCESSOR::Xps360PendNote(read_ptr_writeback_ptr_, 4,
                                        sp::kPendStore | (sp::kSrcPrimEnd << 8));  // v2
    }
  }
  COMMAND_PROCESSOR::Xps360SplitEvent();
  // Step 1: front == back now; the front file stays valid for the next burst.
  xps360_split_a_ = false;
}

void COMMAND_PROCESSOR::Xps360SplitReadPtr(uint32_t offset_dwords) {
  COMMAND_PROCESSOR::Xps360RunFlush();
  COMMAND_PROCESSOR::Xps360Append(xps360_split::kOpReadPtr, offset_dwords, 0,
                                  nullptr, 0);
  if (read_ptr_writeback_ptr_) {
    COMMAND_PROCESSOR::Xps360PendNote(read_ptr_writeback_ptr_, 4,
                                      xps360_split::kPendStore | (xps360_split::kSrcReadPtr << 8));  // v2
  }
  COMMAND_PROCESSOR::Xps360SplitEvent();
}

bool COMMAND_PROCESSOR::Xps360SplitTakeBEnd() {
  const bool b_end = xps360_b_end_;
  xps360_b_end_ = false;
  return b_end;
}

// ---------------------------------------------------------------------------
// A: register writes into the front file, changed runs into the log.
void COMMAND_PROCESSOR::Xps360FrontWrite(uint32_t index, uint32_t value) {
  namespace sp = xps360_split;
  if (index >= RegisterFile::kRegisterCount) {
    XELOGW("CommandProcessor::WriteRegister index out of bounds: {}", index);
    return;
  }
  uint32_t* const front = xps360_front_regs_->values;
  const bool changed = front[index] != value;
  sp::Bump(sp::kRegWrites);
  if (changed) {
    sp::Bump(sp::kRegChanged);
  }
  // The registers CommandProcessor::WriteRegister hands to
  // HandleSpecialRegisterWrite: B runs that (guest-visible scratch write-back,
  // gamma ramp), so they are events, in order, every time.
  const bool dc_lut = (index - XE_GPU_REG_DC_LUT_RW_INDEX) <=
                      (XE_GPU_REG_DC_LUT_30_COLOR - XE_GPU_REG_DC_LUT_RW_INDEX);
  if ((index - XE_GPU_REG_SCRATCH_REG0 < 8) ||
      index == XE_GPU_REG_COHER_STATUS_HOST || dc_lut) {
    COMMAND_PROCESSOR::Xps360RunFlush();
    front[index] = value;
    if (index == XE_GPU_REG_COHER_STATUS_HOST) {
      front[index] |= UINT32_C(0x80000000);  // as HandleSpecialRegisterWrite
    }
    COMMAND_PROCESSOR::Xps360Append(sp::kOpRegSpecial, index, value, nullptr,
                                    0);
    const uint32_t scratch_reg = index - XE_GPU_REG_SCRATCH_REG0;
    if (scratch_reg < 8 &&
        ((UINT32_C(1) << scratch_reg) & front[XE_GPU_REG_SCRATCH_UMSK])) {
      // v2: B writes it back to guest memory (HandleSpecialRegisterWrite).
      COMMAND_PROCESSOR::Xps360PendNote(
          front[XE_GPU_REG_SCRATCH_ADDR] + scratch_reg * 4, 4,
          ((cvars::ps5_gpu_split_predict & 1) ? sp::kPendKnown
                                              : sp::kPendStore) |
              (sp::kSrcScratch << 8),
          true, xe::byte_swap(value));  // 6d: B stores it big-endian
    }
    COMMAND_PROCESSOR::Xps360SplitEvent();
    if (dc_lut) {
      // B advanced DC_LUT_RW_INDEX itself. Step 1: it already ran. Steps
      // 2-3: a sync point (gamma ramp uploads are rare).
      if (xps360_mode_ >= 2) {
        sp::Bump(sp::kSyncs);
        COMMAND_PROCESSOR::Xps360SplitReplay();
      }
      front[XE_GPU_REG_DC_LUT_RW_INDEX] =
          register_file_->values[XE_GPU_REG_DC_LUT_RW_INDEX];
    }
    return;
  }
  if (!changed) {
    // Same bits. VulkanCommandProcessor::WriteRegister still has side effects
    // for these, so they are logged anyway (exactly today's behaviour).
    bool apply;
    if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
      apply = !cvars::ps5_skip_same_constants;
    } else {
      apply = index == XE_GPU_REG_VGT_MAX_VTX_INDX ||
              index == XE_GPU_REG_VGT_MIN_VTX_INDX ||
              index == XE_GPU_REG_VGT_INDX_OFFSET ||
              index == XE_GPU_REG_VGT_DMA_SIZE ||
              index == XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL ||
              index == XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL ||
              (index >= XE_GPU_REG_PA_CL_UCP_0_X &&
               index <= XE_GPU_REG_PA_CL_UCP_5_W) ||
              index == XE_GPU_REG_PA_CL_CLIP_CNTL;
    }
    if (!apply) {
      return;
    }
  }
  front[index] = value;
  if (xps360_run_n_) {
    const uint32_t next = xps360_run_base_ + xps360_run_n_;
    const uint32_t gap = index - next;  // huge when index < next
    if (gap && gap <= kXps360RunGapMax &&
        xps360_run_n_ + gap < kXps360RunMax &&
        cvars::ps5_skip_same_constants &&
        xps360_split::ConstClassOf(index) != 0 &&
        xps360_split::ConstClassOf(index) == xps360_split::ConstClassOf(xps360_run_base_)) {
      // v3: float or fetch constants a few dwords apart: one run with the
      // unchanged dwords in between (B's bulk path skips same values, so
      // they have no effect there). About 2.7 dwords a run before.
      for (uint32_t r = next; r < index; ++r) {
        xps360_run_vals_[xps360_run_n_++] = front[r];
      }
    } else if (gap || xps360_run_n_ == kXps360RunMax) {
      COMMAND_PROCESSOR::Xps360RunFlush();
    }
  }
  if (!xps360_run_n_) {
    xps360_run_base_ = index;
  }
  xps360_run_vals_[xps360_run_n_++] = value;
}

void COMMAND_PROCESSOR::Xps360FrontWriteRangeBE(uint32_t base,
                                               const uint32_t* guest_values,
                                               uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    COMMAND_PROCESSOR::Xps360FrontWrite(
        base + i, xe::load_and_swap<uint32_t>(guest_values + i));
  }
}

void COMMAND_PROCESSOR::Xps360FrontWriteRangeFromRing(xe::RingBuffer* ring,
                                                     uint32_t base,
                                                     uint32_t n) {
  // v3: straight from the ring (no copy into a chunk first).
  if (!n) {
    return;
  }
  const RingBuffer::ReadRange range = ring->BeginRead(n * sizeof(uint32_t));
  const uint32_t first = uint32_t(range.first_length / sizeof(uint32_t));
  COMMAND_PROCESSOR::Xps360FrontWriteRangeBE(
      base, reinterpret_cast<const uint32_t*>(range.first), first);
  if (range.second) {
    COMMAND_PROCESSOR::Xps360FrontWriteRangeBE(
        base + first, reinterpret_cast<const uint32_t*>(range.second),
        uint32_t(range.second_length / sizeof(uint32_t)));
  }
  ring->EndRead(range);
}

void COMMAND_PROCESSOR::Xps360FrontMakeCoherent() {
  // CommandProcessor::MakeCoherent on the front file; the clear goes to B as a
  // raw store (MakeCoherent writes no other state).
  uint32_t* const front = xps360_front_regs_->values;
  auto status_host = xe::memory::Reinterpret<reg::COHER_STATUS_HOST>(
      front[XE_GPU_REG_COHER_STATUS_HOST]);
  if (!status_host.status) {
    return;
  }
  const uint32_t base_host = front[XE_GPU_REG_COHER_BASE_HOST];
  const uint32_t size_host = front[XE_GPU_REG_COHER_SIZE_HOST];
  XELOGGPU("Make {:08X} -> {:08X} ({}b) coherent (split front)", base_host,
           base_host + size_host, size_host);
  front[XE_GPU_REG_COHER_STATUS_HOST] = 0;
  COMMAND_PROCESSOR::Xps360RunFlush();
  const uint32_t zero = 0;
  COMMAND_PROCESSOR::Xps360Append(xps360_split::kOpRegsRaw,
                                  XE_GPU_REG_COHER_STATUS_HOST, 1, &zero,
                                  sizeof(zero));
}

// ---------------------------------------------------------------------------
// A: the record log.
void COMMAND_PROCESSOR::Xps360RunFlush() {
  if (!xps360_run_n_) {
    return;
  }
  const uint32_t n = xps360_run_n_;
  xps360_run_n_ = 0;
  xps360_split::Bump(xps360_split::kRegRuns);
  COMMAND_PROCESSOR::Xps360Append(xps360_split::kOpRegs, xps360_run_base_, n,
                                  xps360_run_vals_, n * sizeof(uint32_t));
}

uint8_t* COMMAND_PROCESSOR::Xps360Reserve(uint32_t size) {
  namespace sp = xps360_split;
  uint8_t* space = xps360_split_log_.Reserve(size);
  while (!space) {
    // Full: B catches up (step 1, or B parked: here; steps 2-3: A waits).
    sp::Bump(sp::kLogFull);
    if (xps360_b_thread_ && !xps360_a_owns_back_) {
      COMMAND_PROCESSOR::Xps360SplitWaitB(
          sp::kWaitConsumed, xps360_split_log_.RoomTarget(size),
          sp::kAWaitFull);
    } else {
      COMMAND_PROCESSOR::Xps360DrainLog();
    }
    space = xps360_split_log_.Reserve(size);
  }
  return space;
}

void COMMAND_PROCESSOR::Xps360Append(uint16_t op, uint32_t a, uint32_t b,
                                     const void* payload, uint32_t bytes,
                                     uint16_t flags) {
  namespace sp = xps360_split;
  const uint32_t size = sp::Log::Size(bytes);
  uint8_t* space = COMMAND_PROCESSOR::Xps360Reserve(size);
  sp::Rec* rec = reinterpret_cast<sp::Rec*>(space);
  rec->op = op;
  rec->flags = flags;
  rec->size = size;
  rec->a = a;
  rec->b = b;
  if (bytes <= 8 * sizeof(uint32_t) && !(bytes & 3)) {
    // v3: register runs average ~3 dwords: no memcpy call for them.
    uint32_t* dst = reinterpret_cast<uint32_t*>(space + sizeof(sp::Rec));
    const uint32_t* src = static_cast<const uint32_t*>(payload);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
      dst[i] = src[i];
    }
  } else if (bytes) {
    std::memcpy(space + sizeof(sp::Rec), payload, bytes);
  }
  xps360_split_log_.Commit(size);
  sp::Bump(sp::kLogBytes, size);
  sp::Bump(sp::kLogRecords);
}

void COMMAND_PROCESSOR::Xps360SplitEvent() {
  namespace sp = xps360_split;
  if (xps360_mode_ < 2 || !xps360_b_thread_) {
    // Step 1: B runs everything up to and including this record right away,
    // so the guest sees exactly today's order.
    COMMAND_PROCESSOR::Xps360SplitReplay();
    return;
  }
  // Steps 2-3: hand the record to B (B goes on from where it parked if A had
  // it parked).
  if (xps360_a_owns_back_) {
    COMMAND_PROCESSOR::Xps360SplitRelease();
  } else {
    xps360_split_log_.Publish();
    COMMAND_PROCESSOR::Xps360SplitWakeB();
  }
  if (xps360_mode_ == 2) {
    // Lockstep: until B has done it.
    COMMAND_PROCESSOR::Xps360SplitWaitB(
        sp::kWaitConsumed, xps360_split_log_.Written(), sp::kAWaitLockstep);
  }
  if (xps360_verify_due_) {
    // B done with everything so far and idle: front and back at one point.
    COMMAND_PROCESSOR::Xps360SplitWaitB(
        sp::kWaitConsumed, xps360_split_log_.Written(), sp::kAWaitVerify);
    const char* where = xps360_verify_due_;
    xps360_verify_due_ = nullptr;
    COMMAND_PROCESSOR::Xps360SplitVerify(where);
  }
}

bool COMMAND_PROCESSOR::Xps360SplitSync(uint32_t kind, uint32_t a,
                                        uint32_t b) {
  namespace sp = xps360_split;
  sp::Bump(sp::kSyncs);
  // B catches up on everything before this point (steps 2-3: B drains the
  // log and parks until the next event record), then A runs the B code the
  // parser needs.
  COMMAND_PROCESSOR::Xps360SplitReplay();
  const bool parsing = xps360_split_a_;
  xps360_split_a_ = false;
  bool result = true;
  switch (kind) {
    case sp::kSyncAwaitHeldWriting:
      COMMAND_PROCESSOR::AwaitHeldSignalsWriting(a);
      break;
    case sp::kSyncCoherency:
      COMMAND_PROCESSOR::AwaitMemexportForCoherency(a, b);
      break;
    case sp::kSyncSubmitHeld:
      result = false;
      if (!held_guest_signals_.empty()) {
        const size_t held_count = held_guest_signals_.size();
        COMMAND_PROCESSOR::SubmitHeldSignals();
        result = held_guest_signals_.size() != held_count;
      }
      break;
    case sp::kSyncPrepareForWait:
      PrepareForWait();
      break;
    case sp::kSyncReturnFromWait:
      ReturnFromWait();
      break;
    case sp::kSyncAwaitHeldAndMemexport:
      COMMAND_PROCESSOR::AwaitHeldSignalsAndMemexport();
      break;
    default:
      assert_always();
      break;
  }
  xps360_b_mx_await_.store(this->Xps360MemexportAwaitPending() ? 1 : 0,
                           std::memory_order_relaxed);
  xps360_split_a_ = parsing;
  return result;
}

// 3j: COHER_STATUS_HOST pending in a WAIT_REG_MEM. Today's
// AwaitMemexportForCoherency does something only while awaited memexport
// output is outstanding in that range. B tells A (xps360_b_mx_await_) whether
// any is; if not, B makes the range coherent in stream order (a record, A
// goes on); if so, B is parked and A does it here, as in step 1.
void COMMAND_PROCESSOR::Xps360SplitCoher(uint32_t base, uint32_t size) {
  namespace sp = xps360_split;
  if (xps360_mode_ >= 2 && xps360_b_thread_ && !xps360_a_owns_back_) {
    if (!xps360_b_mx_await_.load(std::memory_order_acquire)) {
      sp::Bump(sp::kCoherInOrder);
      COMMAND_PROCESSOR::Xps360RunFlush();
      COMMAND_PROCESSOR::Xps360Append(sp::kOpCoher, base, size, nullptr, 0);
      // v2: AwaitMemexportForCoherency may copy export output into the range.
      COMMAND_PROCESSOR::Xps360PendNote(base, size, sp::kPendStore | (sp::kSrcCoher << 8));
      COMMAND_PROCESSOR::Xps360SplitEvent();
      return;
    }
    sp::Bump(sp::kCoherDrains);
  }
  COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncCoherency, base, size);
}

// ---------------------------------------------------------------------------
// The back end, run by A: parks B (steps 2-3), then applies what is left in
// the log on this thread.
void COMMAND_PROCESSOR::Xps360SplitReplay() {
  COMMAND_PROCESSOR::Xps360SplitAcquire();
  if (xps360_split_replaying_) {
    return;
  }
  COMMAND_PROCESSOR::Xps360RunFlush();
  COMMAND_PROCESSOR::Xps360DrainLog();
  if (xps360_verify_due_) {
    // Log empty and no open run: front and back are at the same point.
    const char* where = xps360_verify_due_;
    xps360_verify_due_ = nullptr;
    COMMAND_PROCESSOR::Xps360SplitVerify(where);
  }
}

// Applies the log up to its end. on_b: thread B (steps 2-3), else A while it
// owns the back end (step 1, or B parked).
void COMMAND_PROCESSOR::Xps360DrainLog(bool on_b) {
  namespace sp = xps360_split;
  if (xps360_split_replaying_ || xps360_split_log_.Empty()) {
    return;
  }
  sp::Bump(sp::kReplays);
  const bool parsing = xps360_split_a_;
  if (!on_b) {
    xps360_split_a_ = false;  // A's flag: only A touches it
  }
  xps360_split_replaying_ = true;
  while (const sp::Rec* rec = xps360_split_log_.Front()) {
    const uint8_t* payload =
        reinterpret_cast<const uint8_t*>(rec) + sizeof(sp::Rec);
    switch (rec->op) {
      case sp::kOpRegs:
        // ApplyRegister*: the bodies of today's WriteRegister / 2l bulk path.
        this->Xps360ApplyRegisterRun(
            rec->a, reinterpret_cast<const uint32_t*>(payload), rec->b);
        break;
      case sp::kOpRegsRaw:
        std::memcpy(register_file_->values + rec->a, payload,
                    rec->b * sizeof(uint32_t));
        break;
      case sp::kOpRegSpecial:
        WriteRegister(rec->a, rec->b);
        break;
      case sp::kOpShader: {
        Shader* shader;
        std::memcpy(&shader, payload, sizeof(shader));
        if (static_cast<xenos::ShaderType>(rec->a) ==
            xenos::ShaderType::kVertex) {
          active_vertex_shader_ = shader;
          active_vertex_shader_ucode_address_ = rec->b;
        } else {
          active_pixel_shader_ = shader;
        }
      } break;
      case sp::kOpPacket: {
        const uint32_t opcode = (rec->a >> 8) & 0x7F;
        bool result;
        if (on_b) {
          ::xe::ps5scope::Timer<true> timer(Xps360SplitSite(opcode));
          result = COMMAND_PROCESSOR::Xps360ReplayPacket(rec->a, rec->b,
                                                         payload);
        } else {
          result = COMMAND_PROCESSOR::Xps360ReplayPacket(rec->a, rec->b,
                                                         payload);
          xps360_split_packet_result_ = result;
        }
        (void)result;
        if (opcode == PM4_XE_SWAP) {
          // 3j: for A's one-swap-ahead bound.
          xps360_b_swaps_done_.store(
              xps360_b_swaps_done_.load(std::memory_order_relaxed) + 1,
              std::memory_order_seq_cst);
        }
      } break;
      case sp::kOpRegToMem: {
        // Today's REG_TO_MEM store; the value was read from the front file.
        const auto endianness = static_cast<xenos::Endian>(rec->a & 0x3);
        const uint32_t mem_addr = rec->a & ~uint32_t(0x3);
        xe::store(memory_->TranslatePhysical(mem_addr),
                  GpuSwap(rec->b, endianness));
      } break;
      case sp::kOpMemWrite1: {
        // Today's COND_WRITE memory target.
        COMMAND_PROCESSOR::SubmitResolvesForGuestSync();
        const auto endianness = static_cast<xenos::Endian>(rec->a & 0x3);
        const uint32_t write_addr = rec->a & ~uint32_t(0x3);
        xe::store(memory_->TranslatePhysical(write_addr),
                  GpuSwap(rec->b, endianness));
      } break;
      case sp::kOpReadPtr: {
        // ExecutePrimaryBuffer's mid-burst read pointer write-back.
        COMMAND_PROCESSOR::PerformCompletedHeldSignals();
        uint32_t writeback_ptr = read_ptr_writeback_ptr_;
        if (writeback_ptr) {
          std::atomic_thread_fence(std::memory_order_release);
          xe::store_and_swap<uint32_t>(
              memory_->TranslatePhysical(writeback_ptr), rec->a);
        }
      } break;
      case sp::kOpPrimaryEnd:
        COMMAND_PROCESSOR::OnPrimaryBufferEnd();
        if (rec->flags & sp::kFlagBEnd) {
          // 3j: WorkerThreadMain's end of a burst, in stream order.
          COMMAND_PROCESSOR::PerformCompletedHeldSignals();
          uint32_t writeback_ptr = read_ptr_writeback_ptr_;
          if (writeback_ptr) {
            std::atomic_thread_fence(std::memory_order_release);
            xe::store_and_swap<uint32_t>(
                memory_->TranslatePhysical(writeback_ptr), rec->a);
          }
        }
        break;
      case sp::kOpCoher:
        // 3j: the COHER wait's back-end part, in stream order.
        COMMAND_PROCESSOR::AwaitMemexportForCoherency(rec->a, rec->b);
        break;
      default:
        XELOGE("XPS360 split: bad record op {}", uint32_t(rec->op));
        assert_always();
        break;
    }
    if (sp::IsEvent(rec->op)) {
      // 3j: whether awaited memexport output is outstanding, for COHER.
      xps360_b_mx_await_.store(this->Xps360MemexportAwaitPending() ? 1 : 0,
                               std::memory_order_relaxed);
      // v2: the held fences' addresses, before A can see this record done.
      COMMAND_PROCESSOR::Xps360SplitPublishHeld();
      if (on_b) {
        xps360_split_log_.PopSync(rec->size);
        COMMAND_PROCESSOR::Xps360SplitWakeA();
        if (xps360_b_stop_.load(std::memory_order_relaxed)) {
          break;
        }
        continue;
      }
    }
    xps360_split_log_.Pop(rec->size);
  }
  xps360_split_replaying_ = false;
  if (!on_b) {
    xps360_split_a_ = parsing;
  }
}

bool COMMAND_PROCESSOR::Xps360ReplayPacket(uint32_t packet, uint32_t count,
                                           const uint8_t* payload) {
  // Today's handler, unchanged, reading the copied packet instead of the
  // ring through XPS360_SPLIT_READER (A's reader_ is left alone, so B can
  // run this while A parses). It writes register_file_ (B's file) as now.
  const uint32_t opcode = (packet >> 8) & 0x7F;
  const size_t bytes = count * sizeof(uint32_t);
  RingBuffer replay_reader(const_cast<uint8_t*>(payload), bytes);
  replay_reader.set_write_offset(bytes);
  RingBuffer* const outer_reader = xps360_replay_reader_;
  xps360_replay_reader_ = &replay_reader;
  bool result = true;
  switch (opcode) {
    case PM4_INTERRUPT:
      result = COMMAND_PROCESSOR::ExecutePacketType3_INTERRUPT(packet, count);
      break;
    case PM4_XE_SWAP:
      result = COMMAND_PROCESSOR::ExecutePacketType3_XE_SWAP(packet, count);
      break;
    case PM4_XE_SET_SCALER:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_XE_SET_SCALER(packet, count);
      break;
    case PM4_MEM_WRITE:
      result = COMMAND_PROCESSOR::ExecutePacketType3_MEM_WRITE(packet, count);
      break;
    case PM4_EVENT_WRITE:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_EVENT_WRITE(packet, count);
      break;
    case PM4_EVENT_WRITE_SHD:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_EVENT_WRITE_SHD(packet, count);
      break;
    case PM4_EVENT_WRITE_EXT:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_EVENT_WRITE_EXT(packet, count);
      break;
    case PM4_EVENT_WRITE_ZPD:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_EVENT_WRITE_ZPD(packet, count);
      break;
    case PM4_VIZ_QUERY:
      result = COMMAND_PROCESSOR::ExecutePacketType3_VIZ_QUERY(packet, count);
      break;
    case PM4_DRAW_INDX:
      result = COMMAND_PROCESSOR::ExecutePacketType3_DRAW_INDX(packet, count);
      break;
    case PM4_DRAW_INDX_2:
      result =
          COMMAND_PROCESSOR::ExecutePacketType3_DRAW_INDX_2(packet, count);
      break;
    default:
      XELOGE("XPS360 split: no replay for opcode {:02X}", opcode);
      assert_always();
      break;
  }
  xps360_replay_reader_ = outer_reader;
  return result;
}

// Front == back at a draw / swap (ps5_gpu_split_verify). Only where both are
// at one point: step 1 after a replay, steps 2-3 with B idle after the log.
void COMMAND_PROCESSOR::Xps360SplitVerify(const char* where) {
  namespace sp = xps360_split;
  if (!xps360_front_regs_) {
    return;
  }
  sp::Bump(sp::kVerifyChecks);
  const uint32_t* front = xps360_front_regs_->values;
  const uint32_t* back = register_file_->values;
  const bool shaders_same =
      xps360_front_vs_ == active_vertex_shader_ &&
      xps360_front_ps_ == active_pixel_shader_ &&
      xps360_front_vs_addr_ == active_vertex_shader_ucode_address_;
  if (shaders_same &&
      !std::memcmp(front, back,
                   sizeof(uint32_t) * RegisterFile::kRegisterCount)) {
    return;
  }
  const uint32_t frame = xps360_stats::frame.load(std::memory_order_relaxed);
  uint32_t diffs = 0;
  for (uint32_t i = 0; i < RegisterFile::kRegisterCount; ++i) {
    // CP_RB_WPTR: the guest's MMIO write lands in both files one after the
    // other, so a check can fall between the two.
    if (front[i] == back[i] || i == 0x01C5) {
      continue;
    }
    ++diffs;
    if (xps360_verify_logged_ < 64) {
      ++xps360_verify_logged_;
      const RegisterInfo* info = RegisterFile::GetRegisterInfo(i);
      XELOGW(
          "XPS360 split verify: {} (frame {}): register {:04X} {} front "
          "{:08X} back {:08X}",
          where, frame, i, info ? info->name : "?", front[i], back[i]);
    }
  }
  if (!shaders_same && xps360_verify_logged_ < 64) {
    ++xps360_verify_logged_;
    XELOGW(
        "XPS360 split verify: {} (frame {}): shaders front VS {} @{:08X} PS {} "
        "back VS {} @{:08X} PS {}",
        where, frame, static_cast<const void*>(xps360_front_vs_),
        xps360_front_vs_addr_, static_cast<const void*>(xps360_front_ps_),
        static_cast<const void*>(active_vertex_shader_),
        active_vertex_shader_ucode_address_,
        static_cast<const void*>(active_pixel_shader_));
  }
  if (diffs || !shaders_same) {
    sp::Bump(sp::kVerifyMismatches);
  }
}

// ---------------------------------------------------------------------------
// A: type-3 packets in split mode. false = not the split's, today's switch
// runs it (pure parser packets and the register-writing ones, whose writes
// reach the front file through the intercepted Write*From* entry points).
bool COMMAND_PROCESSOR::Xps360SplitType3(uint32_t packet, uint32_t opcode,
                                         uint32_t count, bool* result) {
  if (trace_writer_.is_open() || COMMAND_PROCESSOR::debug_markers_enabled()) {
    // A trace started on the last swap: everything inline from here.
    COMMAND_PROCESSOR::Xps360SplitLeave();
    return false;
  }
  switch (opcode) {
    case PM4_INTERRUPT:
    case PM4_XE_SWAP:
    case PM4_XE_SET_SCALER:
    case PM4_MEM_WRITE:
    case PM4_EVENT_WRITE:
    case PM4_EVENT_WRITE_SHD:
    case PM4_EVENT_WRITE_EXT:
    case PM4_EVENT_WRITE_ZPD:
    case PM4_VIZ_QUERY:
    case PM4_DRAW_INDX:
    case PM4_DRAW_INDX_2:
      *result = COMMAND_PROCESSOR::Xps360SplitPacket(packet, opcode, count);
      return true;
    case PM4_WAIT_REG_MEM:
      *result = COMMAND_PROCESSOR::Xps360SplitWaitRegMem(packet, count);
      return true;
    case PM4_COND_WRITE:
      *result = COMMAND_PROCESSOR::Xps360SplitCondWrite(packet, count);
      return true;
    case PM4_REG_RMW:
      *result = COMMAND_PROCESSOR::Xps360SplitRegRmw(packet, count);
      return true;
    case PM4_REG_TO_MEM:
      *result = COMMAND_PROCESSOR::Xps360SplitRegToMem(packet, count);
      return true;
    case PM4_IM_LOAD:
      *result = COMMAND_PROCESSOR::Xps360SplitImLoad(packet, count, false);
      return true;
    case PM4_IM_LOAD_IMMEDIATE:
      *result = COMMAND_PROCESSOR::Xps360SplitImLoad(packet, count, true);
      return true;
    case PM4_WAIT_FOR_IDLE: {
      assert_true(count == 1);
      uint32_t value = reader_.ReadAndSwap<uint32_t>();
      XELOGGPU("GPU wait for idle = {:08X}", value);
      (void)value;
      COMMAND_PROCESSOR::Xps360SplitSync(xps360_split::kSyncAwaitHeldAndMemexport);
      *result = true;
      return true;
    }
    default:
      return false;
  }
}

bool COMMAND_PROCESSOR::Xps360SplitPacket(uint32_t packet, uint32_t opcode,
                                          uint32_t count) {
  namespace sp = xps360_split;
  const uint32_t bytes = count * uint32_t(sizeof(uint32_t));
  COMMAND_PROCESSOR::Xps360RunFlush();
  if (opcode == PM4_XE_SWAP) {
    // 3j (step 3): at most one swap ahead of B - before swap n, B has
    // finished swap n - 1. (With B parked it has finished all of them.)
    if (xps360_mode_ >= 3 && xps360_b_thread_ && !xps360_a_owns_back_) {
      COMMAND_PROCESSOR::Xps360SplitWaitB(sp::kWaitSwaps, xps360_a_swaps_,
                                          sp::kAWaitSwap);
    }
    ++xps360_a_swaps_;
  }
  const uint32_t size = sp::Log::Size(bytes);
  uint8_t* space = COMMAND_PROCESSOR::Xps360Reserve(size);
  sp::Rec* rec = reinterpret_cast<sp::Rec*>(space);
  rec->op = sp::kOpPacket;
  rec->flags = 0;
  rec->size = size;
  rec->a = packet;
  rec->b = count;
  uint8_t* payload = space + sizeof(sp::Rec);
  reader_.Read(payload, bytes);
  // The registers today's handler stores directly (not through
  // WriteRegister), mirrored into the front file; B's replay of the handler
  // stores them into its file.
  uint32_t* const front = xps360_front_regs_->values;
  auto dword = [payload](uint32_t i) {
    return xe::load_and_swap<uint32_t>(payload + sizeof(uint32_t) * i);
  };
  const uint32_t verify = cvars::ps5_gpu_split_verify;
  switch (opcode) {
    case PM4_EVENT_WRITE:
    case PM4_EVENT_WRITE_SHD:
    case PM4_EVENT_WRITE_EXT:
    case PM4_EVENT_WRITE_ZPD:
      front[XE_GPU_REG_VGT_EVENT_INITIATOR] = dword(0) & 0x3F;
      break;
    case PM4_VIZ_QUERY:
      front[XE_GPU_REG_VGT_EVENT_INITIATOR] =
          (dword(0) & 0x100) ? uint32_t(VIZQUERY_END) : uint32_t(VIZQUERY_START);
      break;
    case PM4_DRAW_INDX:
    case PM4_DRAW_INDX_2: {
      // DRAW_INDX starts with the VIZ token.
      const uint32_t first = opcode == PM4_DRAW_INDX ? 1 : 0;
      if (count > first) {
        reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
        vgt_draw_initiator.value = dword(first);
        front[XE_GPU_REG_VGT_DRAW_INITIATOR] = vgt_draw_initiator.value;
        if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
          if (count > first + 1) {
            front[XE_GPU_REG_VGT_DMA_BASE] = dword(first + 1);
          }
          if (count > first + 2) {
            front[XE_GPU_REG_VGT_DMA_SIZE] = dword(first + 2);
          }
        }
      }
      // Verify after this draw (decided by A; B never touches this).
      if (verify >= 2 || (verify == 1 && !(++xps360_verify_draws_ & 255))) {
        xps360_verify_due_ = "draw";
      }
    } break;
    case PM4_XE_SWAP:
      if (verify) {
        xps360_verify_due_ = "swap";
      }
      break;
    default:
      break;
  }
  xps360_split_log_.Commit(size);
  sp::Bump(sp::kLogBytes, size);
  sp::Bump(sp::kLogRecords);
  // v2: the guest memory this record writes, for memory waits.
  switch (opcode) {
    case PM4_MEM_WRITE:
      if (count >= 2) {
        COMMAND_PROCESSOR::Xps360PendNote(dword(0) & ~uint32_t(3),
                                          (count - 1) * 4, sp::kPendStore | (sp::kSrcMemWrite << 8));
      }
      break;
    case PM4_EVENT_WRITE_SHD:
      if (count >= 3) {
        // As the handler: the write-back window maps to its offset.
        const uint32_t address = dword(1) & ~uint32_t(3);
        uint32_t physical = address;
        if (address > 0x1FFFFFFF) {
          const uint32_t wb_base = front[XE_GPU_REG_WRITEBACK_START];
          const uint32_t wb_size = front[XE_GPU_REG_WRITEBACK_SIZE];
          const uint32_t wb_offset = address - wb_base;
          if (wb_base != 0 && wb_offset < wb_size) {
            physical = wb_offset;
          }
        }
        // v3: the dword the fence leaves in guest RAM, as the handler and
        // PerformGuestSignal store it, unless it writes the vblank counter.
        const bool value_known = !(dword(0) & 0x80000000u);
        const uint32_t raw = xenos::GpuSwap(
            dword(2), static_cast<xenos::Endian>(dword(1) & 0x3));
        COMMAND_PROCESSOR::Xps360PendNote(physical, 4, sp::kPendFence | (sp::kSrcShd << 8),
                                          value_known, raw);
      }
      break;
    case PM4_EVENT_WRITE_EXT:
      if (count >= 2) {
        COMMAND_PROCESSOR::Xps360PendNote(dword(1) & ~uint32_t(3), 12,
                                          sp::kPendStore | (sp::kSrcEventExt << 8));
      }
      break;
    case PM4_EVENT_WRITE_ZPD:
      if (front[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR]) {
        COMMAND_PROCESSOR::Xps360PendNote(
            front[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR],
            uint32_t(sizeof(xe_gpu_depth_sample_counts)), sp::kPendStore | (sp::kSrcZpd << 8));
      }
      break;
    case PM4_INTERRUPT:
      // Guest code runs: it may write anything.
      COMMAND_PROCESSOR::Xps360PendNote(0, 4, sp::kPendAny | (sp::kSrcInterrupt << 8));
      break;
    default:
      break;
  }
  xps360_split_packet_result_ = true;
  COMMAND_PROCESSOR::Xps360SplitEvent();
  if (opcode == PM4_XE_SWAP && xps360_mode_ >= 2 &&
      (trace_state_ != TraceState::kDisabled ||
       !trace_frame_numbers_.empty())) {
    // 3j: a trace may open right after this swap (ExecutePacketType3): B
    // parked first, the trace then switches the split off.
    COMMAND_PROCESSOR::Xps360SplitReplay();
  }
  // Step 1: the replayed handler's own result (a malformed packet stops the
  // buffer exactly as today). Steps 2-3: B has it, the parser goes on.
  return xps360_mode_ >= 2 ? true : xps360_split_packet_result_;
}

bool COMMAND_PROCESSOR::Xps360SplitWaitRegMem(uint32_t packet,
                                              uint32_t count) {
  namespace sp = xps360_split;
  // Today's WAIT_REG_MEM with registers from the front file and the B parts
  // as sync points.
  uint32_t wait_info = reader_.ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader_.ReadAndSwap<uint32_t>();
  uint32_t ref = reader_.ReadAndSwap<uint32_t>();
  uint32_t mask = reader_.ReadAndSwap<uint32_t>();
  uint32_t wait = reader_.ReadAndSwap<uint32_t>();
  const bool is_memory = (wait_info & 0x10) != 0;
  assert_true(is_memory || poll_reg_addr < RegisterFile::kRegisterCount);
  uint32_t* const front = xps360_front_regs_->values;
  const volatile uint32_t& value_ref =
      is_memory ? *reinterpret_cast<uint32_t*>(memory_->TranslatePhysical(
                      poll_reg_addr & ~uint32_t(0x3)))
                : front[poll_reg_addr];
  // Don't read what a held-back fence is yet to write there. v2: B stays
  // on unless something B hasn't done (or holds back) may write that dword.
  // v3: a fence with a known value answers the poll from the stream: if the
  // value it leaves matches, the wait is over (today's thread would have
  // waited for exactly that fence and then matched); if not, as before.
  bool use_predicted = false;
  bool use_predicted_mismatch = false;  // 6d
  uint32_t predicted_raw = 0;
  if (is_memory) {
    const bool b_running =
        xps360_mode_ >= 2 && xps360_b_thread_ && !xps360_a_owns_back_;
    switch (COMMAND_PROCESSOR::Xps360SplitMemPredict(
        poll_reg_addr & ~uint32_t(0x3), &predicted_raw)) {
      case sp::kMemFinal:
        sp::Bump(sp::kMemWaitFree);
        break;
      case sp::kMemPredicted:
        use_predicted_mismatch = true;  // 6d: unless it matches below
        if (MatchValueAndRef(
                xenos::GpuSwap(predicted_raw, static_cast<xenos::Endian>(
                                                  poll_reg_addr & 0x3)) &
                    mask,
                ref, wait_info)) {
          sp::Bump(sp::kMemWaitPredicted);
          use_predicted = true;
          use_predicted_mismatch = false;
          break;
        }
        [[fallthrough]];
      default:
        if (b_running) {
          sp::Bump(sp::kMemWaitPark);
          sp::BumpWhy(use_predicted_mismatch ? sp::kWhyMismatch
                                             : sp::park_why_last);  // 6d
        }
        COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncAwaitHeldWriting,
                                           poll_reg_addr & ~uint32_t(0x3));
        break;
    }
    // 6d verify: a wait answered without parking B (predicted, or RAM read
    // past an INTERRUPT): park B now and check the outcome against RAM.
    const bool answered_free =
        b_running && (use_predicted || sp::predict_crossed_irq);
    if (answered_free && sp::predict_crossed_irq) {
      sp::Bump(sp::kMemWaitPastIrq);
    }
    if (answered_free && cvars::ps5_gpu_split_predict_verify) {
      const auto endian = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
      const uint32_t before = use_predicted ? predicted_raw : value_ref;
      COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncAwaitHeldWriting,
                                         poll_reg_addr & ~uint32_t(0x3));
      const uint32_t after = value_ref;
      sp::Bump(sp::kPredVerifyChecks);
      const bool m_before =
          MatchValueAndRef(xenos::GpuSwap(before, endian) & mask, ref, wait_info);
      const bool m_after =
          MatchValueAndRef(xenos::GpuSwap(after, endian) & mask, ref, wait_info);
      // Only "answered as matched, but RAM after B doesn't match" is a
      // wrong answer; not matched parks B in the poll loop anyway.
      if (m_before && !m_after) {
        sp::Bump(sp::kPredVerifyMismatch);
        static uint32_t logged = 0;
        if (logged < 16) {
          ++logged;
          XELOGI("XPS360 6d predict verify: poll {:08X} {} raw {:08X} matched "
                 "{}, RAM after B {:08X} matched {} (past INTERRUPT {})",
                 poll_reg_addr, use_predicted ? "predicted" : "read", before,
                 m_before, after, m_after, sp::predict_crossed_irq);
        }
      }
    }
  }
  bool matched = false;
  bool first_poll = true;
  do {
    uint32_t value = value_ref;
    if (use_predicted) {
      // Guest-order dword as it will be in RAM once B performs the fence.
      value = predicted_raw;
      use_predicted = false;
    }
    if (is_memory) {
      value = xenos::GpuSwap(value,
                             static_cast<xenos::Endian>(poll_reg_addr & 0x3));
    } else if (poll_reg_addr == XE_GPU_REG_COHER_STATUS_HOST) {
      if (front[XE_GPU_REG_COHER_STATUS_HOST]) {
        sp::Bump(sp::kCoherWaits);
        COMMAND_PROCESSOR::Xps360SplitCoher(front[XE_GPU_REG_COHER_BASE_HOST],
                                            front[XE_GPU_REG_COHER_SIZE_HOST]);
      }
      COMMAND_PROCESSOR::Xps360FrontMakeCoherent();
      value = value_ref;
    }
    matched = MatchValueAndRef(value & mask, ref, wait_info);
    if (!matched) {
      if (first_poll) {
        sp::Bump(is_memory ? sp::kWaitMemBlocked : sp::kWaitRegBlocked);
        first_poll = false;
      }
      // The guest may be waiting for a held-back signal before it writes
      // what this waits for.
      if (COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncSubmitHeld)) {
        continue;
      }
      if (wait >= 0x100) {
        COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncPrepareForWait);
        if (cvars::guest_display_refresh_cap) {
          xe::threading::Sleep(std::chrono::milliseconds(wait / 0x100));
        }
        COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncReturnFromWait);
        if (!worker_running_) {
          return false;
        }
      }
    }
  } while (!matched);
  return true;
}

bool COMMAND_PROCESSOR::Xps360SplitCondWrite(uint32_t packet, uint32_t count) {
  namespace sp = xps360_split;
  uint32_t wait_info = reader_.ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader_.ReadAndSwap<uint32_t>();
  uint32_t ref = reader_.ReadAndSwap<uint32_t>();
  uint32_t mask = reader_.ReadAndSwap<uint32_t>();
  uint32_t write_reg_addr = reader_.ReadAndSwap<uint32_t>();
  uint32_t write_data = reader_.ReadAndSwap<uint32_t>();
  uint32_t value;
  if (wait_info & 0x10) {
    // Memory, which a held-back fence may be yet to write.
    auto endianness = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
    poll_reg_addr &= ~0x3;
    uint32_t predicted_raw = 0;
    const uint32_t prediction =
        COMMAND_PROCESSOR::Xps360SplitMemPredict(poll_reg_addr,
                                                 &predicted_raw);  // v2/v3
    if (prediction == sp::kMemPredicted) {
      // v3: the dword the fence leaves (COND_WRITE polls once).
      sp::Bump(sp::kMemWaitPredicted);
      value = predicted_raw;
    } else {
      if (prediction == sp::kMemFinal) {
        sp::Bump(sp::kMemWaitFree);
      } else {
        if (xps360_mode_ >= 2 && xps360_b_thread_ && !xps360_a_owns_back_) {
          sp::Bump(sp::kMemWaitPark);
          sp::BumpWhy(sp::park_why_last);  // 6d
        }
        COMMAND_PROCESSOR::Xps360SplitSync(sp::kSyncAwaitHeldWriting,
                                           poll_reg_addr);
      }
      value = xe::load<uint32_t>(memory_->TranslatePhysical(poll_reg_addr));
    }
    value = GpuSwap(value, endianness);
  } else {
    assert_true(poll_reg_addr < RegisterFile::kRegisterCount);
    value = xps360_front_regs_->values[poll_reg_addr];
  }
  if (MatchValueAndRef(value & mask, ref, wait_info)) {
    if (wait_info & 0x100) {
      COMMAND_PROCESSOR::Xps360RunFlush();
      COMMAND_PROCESSOR::Xps360Append(sp::kOpMemWrite1, write_reg_addr,
                                      write_data, nullptr, 0);
      COMMAND_PROCESSOR::Xps360PendNote(write_reg_addr & ~uint32_t(3), 4,
                                        sp::kPendStore | (sp::kSrcCondWrite << 8));  // v2
      COMMAND_PROCESSOR::Xps360SplitEvent();
    } else {
      COMMAND_PROCESSOR::Xps360FrontWrite(write_reg_addr, write_data);
    }
  }
  return true;
}

bool COMMAND_PROCESSOR::Xps360SplitRegRmw(uint32_t packet, uint32_t count) {
  uint32_t rmw_info = reader_.ReadAndSwap<uint32_t>();
  uint32_t and_mask = reader_.ReadAndSwap<uint32_t>();
  uint32_t or_mask = reader_.ReadAndSwap<uint32_t>();
  const uint32_t* front = xps360_front_regs_->values;
  uint32_t value = front[rmw_info & 0x1FFF];
  if ((rmw_info >> 31) & 0x1) {
    value &= front[and_mask & 0x1FFF];
  } else {
    value &= and_mask;
  }
  if ((rmw_info >> 30) & 0x1) {
    value |= front[or_mask & 0x1FFF];
  } else {
    value |= or_mask;
  }
  COMMAND_PROCESSOR::Xps360FrontWrite(rmw_info & 0x1FFF, value);
  return true;
}

bool COMMAND_PROCESSOR::Xps360SplitRegToMem(uint32_t packet, uint32_t count) {
  uint32_t reg_addr = reader_.ReadAndSwap<uint32_t>();
  uint32_t mem_addr = reader_.ReadAndSwap<uint32_t>();
  assert_true(reg_addr < RegisterFile::kRegisterCount);
  // The value at this point of the stream (real hardware takes it at CP
  // time too); B stores it.
  const uint32_t reg_val = reg_addr < RegisterFile::kRegisterCount
                               ? xps360_front_regs_->values[reg_addr]
                               : 0;
  COMMAND_PROCESSOR::Xps360RunFlush();
  COMMAND_PROCESSOR::Xps360Append(xps360_split::kOpRegToMem, mem_addr, reg_val,
                                  nullptr, 0);
  COMMAND_PROCESSOR::Xps360PendNote(mem_addr & ~uint32_t(3), 4,
                                    xps360_split::kPendStore | (xps360_split::kSrcRegToMem << 8));  // v2
  COMMAND_PROCESSOR::Xps360SplitEvent();
  return true;
}

bool COMMAND_PROCESSOR::Xps360SplitImLoad(uint32_t packet, uint32_t count,
                                          bool immediate) {
  // Today's IM_LOAD / IM_LOAD_IMMEDIATE: LoadShader stays on A, the active
  // shaders become a record for B.
  xenos::ShaderType shader_type;
  uint32_t addr = 0;
  uint32_t size_dwords;
  Shader* shader;
  if (!immediate) {
    uint32_t addr_type = reader_.ReadAndSwap<uint32_t>();
    shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
    addr = addr_type & ~0x3;
    uint32_t start_size = reader_.ReadAndSwap<uint32_t>();
    size_dwords = start_size & 0xFFFF;
    assert_true((start_size >> 16) == 0);
    shader = COMMAND_PROCESSOR::LoadShader(
        shader_type, memory_->TranslatePhysical<uint32_t*>(addr), size_dwords);
  } else {
    uint32_t dword0 = reader_.ReadAndSwap<uint32_t>();
    uint32_t dword1 = reader_.ReadAndSwap<uint32_t>();
    shader_type = static_cast<xenos::ShaderType>(dword0);
    size_dwords = dword1 & 0xFFFF;
    assert_true((dword1 >> 16) == 0);
    assert_true(count - 2 >= size_dwords);
    shader = COMMAND_PROCESSOR::LoadShader(
        shader_type, reinterpret_cast<uint32_t*>(reader_.read_ptr()),
        size_dwords);
  }
  if (xps360_mode_ >= 2 && shader) {
    // v3 (step 4): A is the only one that analyzes ucode in steps 2-3; B
    // gets the shader after this, analyzed (its AnalyzeShaderUcode returns at
    // once). New shaders no longer cost B the analysis.
    this->Xps360AnalyzeShader(shader);
  }
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      xps360_front_vs_ = shader;
      // Embedded in the command buffer: no tracked address.
      xps360_front_vs_addr_ = immediate ? 0 : addr;
      break;
    case xenos::ShaderType::kPixel:
      xps360_front_ps_ = shader;
      break;
    default:
      assert_unhandled_case(shader_type);
      return false;
  }
  if (immediate) {
    reader_.AdvanceRead(size_dwords * sizeof(uint32_t));
  }
  COMMAND_PROCESSOR::Xps360RunFlush();
  COMMAND_PROCESSOR::Xps360Append(
      xps360_split::kOpShader, uint32_t(shader_type),
      shader_type == xenos::ShaderType::kVertex ? xps360_front_vs_addr_ : 0,
      &shader, sizeof(shader));
  return true;
}

// ---------------------------------------------------------------------------
// 3j: thread B and the A <-> B handshakes.
//
// A waits for B only where it would otherwise do B's work itself (lockstep,
// a full log, the swap bound, parking B for a sync point); B waits for A only
// for records, a release or stop.
// v2 (after the first console run): sleeping and waking use a private
// mutex + condition variable per side, and B wakes a sleeping A only when
// what A waits for has happened. The first version set an xe::threading Event
// (robust mutex = a system call) after every event record while A slept:
// ~140k mutex_lock + 26k cond_timedwait a second, about 14 ms a frame of B's
// 32. Each flag pair is still store-then-load seq_cst on both sides, and the
// sleeper re-checks under its mutex, so no wake-up is lost (1-2 ms timeouts
// stay as a second net).
bool COMMAND_PROCESSOR::Xps360SplitStartB() {
  xps360_b_stop_.store(0, std::memory_order_relaxed);
  xps360_a_idle_.store(0, std::memory_order_relaxed);
  xps360_a_waiting_.store(0, std::memory_order_relaxed);
  xps360_b_sleeping_.store(0, std::memory_order_relaxed);
  xps360_b_parked_ack_.store(0, std::memory_order_relaxed);
  xps360_b_held_ver_.store(0, std::memory_order_relaxed);
  xps360_b_held_n_.store(0, std::memory_order_relaxed);
  xps360_b_held_published_ = false;
  xps360_pend_n_ = 0;
  xps360_pend_lost_seq_ = 0;
  // B starts parked: A owns the back end until its first event record.
  if (!++xps360_park_seq_) {
    ++xps360_park_seq_;
  }
  xps360_b_want_park_.store(xps360_park_seq_, std::memory_order_seq_cst);
  xps360_a_owns_back_ = true;
  xps360_b_thread_ =
      kernel::object_ref<kernel::XHostThread>(new kernel::XHostThread(
          kernel_state_, 128 * 1024, 0,
          [this]() {
            if (cvars::ps5_pin_gpu_threads) {  // XPS360 2u
              scePthreadSetaffinity(
                  pthread_self(),
                  uint64_t(1) << (cvars::ps5_gpu_split_b_cpu & 15));
            }
            this->Xps360BThreadMain();
            return 0;
          },
          kernel_state_->GetIdleProcess()));
  // "GPU Builder": the profiler (sampling) and the syscall counters see it as
  // a GPU thread (app_ps5 profiler_ps5.cc / syscall_stats_ps5.cc).
  xps360_b_thread_->set_name("GPU Builder");
  if (XFAILED(xps360_b_thread_->Create())) {
    xps360_b_thread_.reset();
    return false;
  }
  return true;
}

void COMMAND_PROCESSOR::Xps360SplitStopB() {
  if (!xps360_b_thread_) {
    return;
  }
  // B ends after the record it is on (or from its park / sleep); what is left
  // in the log is dropped - this is the guest going away.
  xps360_b_stop_.store(1, std::memory_order_seq_cst);
  COMMAND_PROCESSOR::Xps360SplitNotifyB();
  xps360_b_thread_->Wait(0, 0, 0, nullptr);
  xps360_b_thread_.reset();
  xps360_b_stop_.store(0, std::memory_order_relaxed);
  xps360_b_want_park_.store(0, std::memory_order_relaxed);
  xps360_b_parked_ack_.store(0, std::memory_order_relaxed);
  xps360_a_idle_.store(0, std::memory_order_relaxed);
  xps360_a_owns_back_ = true;
  xps360_b_end_ = false;
  xps360_split_log_.Reset();
  xps360_front_valid_.store(false, std::memory_order_relaxed);
  xps360_a_swaps_ = 0;
  xps360_b_swaps_done_.store(0, std::memory_order_relaxed);
  xps360_split_a_ = false;
  xps360_run_n_ = 0;
  xps360_pend_n_ = 0;
  xps360_pend_lost_seq_ = 0;
}

// A: wake B unconditionally (park requests, release, stop: rare).
void COMMAND_PROCESSOR::Xps360SplitNotifyB() {
  { std::lock_guard<std::mutex> lock(xps360_b_mutex_); }
  xps360_b_cv_.notify_one();
}

// A, after publishing something B may be sleeping for.
void COMMAND_PROCESSOR::Xps360SplitWakeB() {
  if (xps360_b_sleeping_.load(std::memory_order_seq_cst)) {
    xps360_split::Bump(xps360_split::kWakeB);
    COMMAND_PROCESSOR::Xps360SplitNotifyB();
  }
}

// What A waits for (also evaluated by B before it wakes A).
bool COMMAND_PROCESSOR::Xps360SplitADone(uint32_t what, uint64_t target) {
  namespace sp = xps360_split;
  switch (what) {
    case sp::kWaitConsumed:
      return xps360_split_log_.Consumed() >= target;
    case sp::kWaitParked:
      return xps360_b_parked_ack_.load(std::memory_order_seq_cst) ==
             uint32_t(target);
    default:
      return xps360_b_swaps_done_.load(std::memory_order_seq_cst) >= target;
  }
}

// B, after progress A may wait for (an event record done, the log ran dry, a
// park acknowledged, a swap done): only if A sleeps and its wait is over.
void COMMAND_PROCESSOR::Xps360SplitWakeA() {
  if (!xps360_a_waiting_.load(std::memory_order_seq_cst)) {
    return;
  }
  if (!COMMAND_PROCESSOR::Xps360SplitADone(
          xps360_a_wait_what_.load(std::memory_order_relaxed),
          xps360_a_wait_target_.load(std::memory_order_relaxed))) {
    return;
  }
  xps360_split::Bump(xps360_split::kWakeA);
  { std::lock_guard<std::mutex> lock(xps360_a_mutex_); }
  xps360_a_cv_.notify_one();
}

// A: park B. B first applies everything published (it parks only with the log
// empty), then acknowledges this request and touches nothing until released.
void COMMAND_PROCESSOR::Xps360SplitAcquire() {
  if (xps360_a_owns_back_) {
    return;
  }
  xps360_split::Bump(xps360_split::kParks);
  if (!++xps360_park_seq_) {
    ++xps360_park_seq_;
  }
  xps360_split_log_.Publish();
  xps360_b_want_park_.store(xps360_park_seq_, std::memory_order_seq_cst);
  COMMAND_PROCESSOR::Xps360SplitNotifyB();
  COMMAND_PROCESSOR::Xps360SplitWaitB(xps360_split::kWaitParked,
                                      xps360_park_seq_,
                                      xps360_split::kAWaitPark);
  xps360_a_owns_back_ = true;
}

// A: B goes on from the log (records A appended while it owned the back end
// included).
void COMMAND_PROCESSOR::Xps360SplitRelease() {
  if (!xps360_a_owns_back_ || !xps360_b_thread_) {
    return;
  }
  xps360_a_owns_back_ = false;
  xps360_split_log_.Publish();
  xps360_b_want_park_.store(0, std::memory_order_seq_cst);
  COMMAND_PROCESSOR::Xps360SplitNotifyB();
}

void COMMAND_PROCESSOR::Xps360SplitWaitB(uint32_t what, uint64_t target,
                                         uint32_t reason) {
  namespace sp = xps360_split;
  if (COMMAND_PROCESSOR::Xps360SplitADone(what, target)) {
    return;
  }
  ::xe::ps5scope::Timer<true> timer(Xps360SplitSite(kXps360SiteAWait));
  const uint64_t t0 = __builtin_ia32_rdtsc();
  // Everything A has must be visible to B.
  xps360_split_log_.Publish();
  COMMAND_PROCESSOR::Xps360SplitWakeB();
  bool done = false;
  for (uint32_t i = 0; i < 4096; ++i) {
    if ((done = COMMAND_PROCESSOR::Xps360SplitADone(what, target))) {
      break;
    }
    __builtin_ia32_pause();
  }
  if (!done) {
    std::unique_lock<std::mutex> lock(xps360_a_mutex_);
    xps360_a_wait_what_.store(what, std::memory_order_relaxed);
    xps360_a_wait_target_.store(target, std::memory_order_relaxed);
    xps360_a_waiting_.store(1, std::memory_order_seq_cst);
    while (!COMMAND_PROCESSOR::Xps360SplitADone(what, target)) {
      xps360_a_cv_.wait_for(lock, std::chrono::milliseconds(1));
    }
    xps360_a_waiting_.store(0, std::memory_order_relaxed);
  }
  sp::Bump(sp::kAWaits);
  sp::Bump(static_cast<sp::Counter>(reason), __builtin_ia32_rdtsc() - t0);
}

// A runs out of commands. True: B does the GPU side of waiting
// (PrepareForWait, held signals, strict ZPD) once it has caught up, A only
// waits for the guest. False: A does it as today (no B, or B parked).
bool COMMAND_PROCESSOR::Xps360SplitIdleBegin() {
  if (!xps360_b_thread_ || xps360_a_owns_back_) {
    return false;
  }
  xps360_split_log_.Publish();
  xps360_a_idle_.store(1, std::memory_order_seq_cst);
  COMMAND_PROCESSOR::Xps360SplitWakeB();
  return true;
}

void COMMAND_PROCESSOR::Xps360SplitIdleEnd() {
  xps360_a_idle_.store(0, std::memory_order_seq_cst);
}

// B: sleep until something B waits for may have changed (or the timeout).
void COMMAND_PROCESSOR::Xps360SplitBSleep(uint32_t ms, bool wake_on_log,
                                          uint32_t want_seen,
                                          uint32_t idle_seen) {
  std::unique_lock<std::mutex> lock(xps360_b_mutex_);
  xps360_b_sleeping_.store(1, std::memory_order_seq_cst);
  if ((!wake_on_log || xps360_split_log_.EmptySync()) &&
      xps360_b_want_park_.load(std::memory_order_seq_cst) == want_seen &&
      xps360_a_idle_.load(std::memory_order_seq_cst) == idle_seen &&
      !xps360_b_stop_.load(std::memory_order_seq_cst)) {
    xps360_split::Bump(xps360_split::kBSleeps);
    xps360_b_cv_.wait_for(lock, std::chrono::milliseconds(ms));
  }
  xps360_b_sleeping_.store(0, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// 3j v2: memory waits without parking B. A notes every record that writes
// guest memory at an address it knows (MEM_WRITE, REG_TO_MEM, COND_WRITE,
// EVENT_WRITE_SHD fences, EVENT_WRITE_EXT, ZPD reports, scratch write-backs,
// read pointer write-backs, COHER flushes) and every record whose writes it
// can't know (INTERRUPT: guest code runs). B publishes the addresses of the
// fences it holds back. A memory WAIT_REG_MEM / COND_WRITE parks B (today's
// AwaitHeldSignalsWriting, run by A) only if the polled dword may still be
// written by something B hasn't done; else A reads guest RAM right away, as
// today's thread does after AwaitHeldSignalsWriting found nothing. A poll
// that doesn't match still parks B (SubmitHeld), as before.
void COMMAND_PROCESSOR::Xps360PendNote(uint32_t lo, uint32_t bytes,
                                       uint32_t kind, bool known,
                                       uint32_t raw) {
  namespace sp = xps360_split;
  if (xps360_mode_ < 2 || !xps360_b_thread_) {
    return;  // step 1: memory waits replay inline anyway
  }
  // Called right after the record's Append / Commit: done once consumed
  // reaches the position after it.
  const uint64_t seq = xps360_split_log_.Written();
  lo &= 0x1FFFFFFF;
  if (xps360_pend_n_ == sp::kPendCap) {
    // Full: forget the oldest; if it may still be pending, every memory
    // wait parks until B is past it.
    const sp::PendingWrite& oldest =
        xps360_pend_[(xps360_pend_head_ + sp::kPendCap - xps360_pend_n_) %
                     sp::kPendCap];
    if (oldest.seq > xps360_pend_lost_seq_) {
      xps360_pend_lost_seq_ = oldest.seq;
    }
    --xps360_pend_n_;
  }
  sp::PendingWrite& entry = xps360_pend_[xps360_pend_head_];
  entry.seq = seq;
  entry.lo = lo;
  entry.hi = lo + (bytes ? bytes : 4);
  entry.kind = kind & 0xFF;
  entry.src = kind >> 8;  // 6d: which record (park reasons)
  entry.known = known ? 1 : 0;
  entry.raw = raw;
  xps360_pend_head_ = (xps360_pend_head_ + 1) % sp::kPendCap;
  ++xps360_pend_n_;
  if ((kind & 0xFF) == sp::kPendFence) {
    // v3: fences stay known after B did them (B may hold them back).
    sp::FenceNote& fence = xps360_fences_[xps360_fence_head_];
    fence.addr = lo;
    fence.known = known ? 1 : 0;
    fence.raw = raw;
    xps360_fence_head_ = (xps360_fence_head_ + 1) % sp::kFenceCap;
    if (xps360_fence_n_ < sp::kFenceCap) {
      ++xps360_fence_n_;
    }
  }
}

// v3: what A may assume about the polled dword at this point of the stream.
//   kMemFinal: nothing B hasn't done (or holds back) writes it: read RAM.
//   kMemPredicted: the last write to it is a fence with a known value (B
//     hasn't done it yet, or holds it back until the GPU is past it): *raw is
//     the dword it leaves there - what today's AwaitHeldSignalsWriting would
//     have waited for. Not with awaited memexport output outstanding.
//   kMemPark: anything else: park B, today's inline sync.
uint32_t COMMAND_PROCESSOR::Xps360SplitMemPredict(uint32_t physical_address,
                                                  uint32_t* raw) {
  namespace sp = xps360_split;
  if (xps360_mode_ < 2 || !xps360_b_thread_ || xps360_a_owns_back_) {
    return sp::kMemPark;  // the sync is a plain inline call there
  }
  sp::park_why_last = sp::kWhyNone;  // 6d
  sp::predict_crossed_irq = false;
  const uint64_t consumed = xps360_split_log_.Consumed();
  // Drop what B has done (oldest first).
  while (xps360_pend_n_) {
    const sp::PendingWrite& oldest =
        xps360_pend_[(xps360_pend_head_ + sp::kPendCap - xps360_pend_n_) %
                     sp::kPendCap];
    if (oldest.seq > consumed) {
      break;
    }
    --xps360_pend_n_;
  }
  if (xps360_pend_lost_seq_ > consumed) {
    sp::park_why_last = sp::kWhyLost;  // 6d
    return sp::kMemPark;
  }
  const uint32_t addr = physical_address & 0x1FFFFFFF;
  const bool memexport_free =
      !xps360_b_mx_await_.load(std::memory_order_acquire);
  // Newest pending write to this dword (or anything unknown) first.
  for (uint32_t i = 0; i < xps360_pend_n_; ++i) {
    const sp::PendingWrite& entry =
        xps360_pend_[(xps360_pend_head_ + sp::kPendCap - 1 - i) % sp::kPendCap];
    if (entry.kind == sp::kPendAny) {
      if (cvars::ps5_gpu_split_predict & 2) {
        // 6d: the INTERRUPT's guest callback runs when B gets there; the
        // real GPU doesn't wait for it either. A poll that doesn't match
        // still parks B below (SubmitHeld), so B runs the callback first.
        sp::predict_crossed_irq = true;
        continue;
      }
      sp::park_why_last = sp::kWhyAny;  // 6d
      sp::NoteParkSample(addr, entry.lo, entry.hi, entry.src, i);
      return sp::kMemPark;
    }
    if (addr + 4 > entry.lo && addr < entry.hi) {
      if ((entry.kind == sp::kPendFence || entry.kind == sp::kPendKnown) &&
          entry.known && entry.lo == addr && entry.hi == addr + 4 &&
          memexport_free) {
        *raw = entry.raw;
        return sp::kMemPredicted;
      }
      sp::park_why_last = entry.kind == sp::kPendFence
                              ? sp::kWhyFenceUnknown
                              : sp::kWhyStoreBase + entry.src;  // 6d
      sp::NoteParkSample(addr, entry.lo, entry.hi, entry.src, i);
      return sp::kMemPark;
    }
  }
  // Fences B has done but holds back (2k / memexport): their addresses.
  bool held;
  for (;;) {
    const uint32_t ver1 = xps360_b_held_ver_.load(std::memory_order_acquire);
    if (ver1 & 1) {
      __builtin_ia32_pause();
      continue;
    }
    const uint32_t n = xps360_b_held_n_.load(std::memory_order_relaxed);
    held = n == sp::kHeldOverflow;
    for (uint32_t i = 0; !held && i < n && i < sp::kHeldMax; ++i) {
      held = xps360_b_held_addr_[i].load(std::memory_order_relaxed) == addr;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (xps360_b_held_ver_.load(std::memory_order_relaxed) == ver1) {
      break;
    }
  }
  if (!held) {
    return sp::kMemFinal;
  }
  // Held: held fences are performed in order, so the newest fence to this
  // dword is what it ends up holding (also what today's await leaves).
  for (uint32_t i = 0; i < xps360_fence_n_; ++i) {
    const sp::FenceNote& fence =
        xps360_fences_[(xps360_fence_head_ + sp::kFenceCap - 1 - i) %
                       sp::kFenceCap];
    if (fence.addr == addr) {
      if (fence.known && memexport_free) {
        *raw = fence.raw;
        return sp::kMemPredicted;
      }
      sp::park_why_last = sp::kWhyHeldUnknown;  // 6d
      return sp::kMemPark;
    }
  }
  sp::park_why_last = sp::kWhyHeldNoNote;  // 6d
  return sp::kMemPark;
}

// Back end (B, or A while it owns it): publish the held fences' addresses
// when the held queue may have changed. Called after every event record and
// in B's idle loop; the list only ever lags as a superset (performing a
// held signal shrinks it), never as a subset.
void COMMAND_PROCESSOR::Xps360SplitPublishHeld() {
  namespace sp = xps360_split;
  const bool held = !held_guest_signals_.empty();
  if (!held && !xps360_b_held_published_) {
    return;
  }
  uint32_t addrs[sp::kHeldMax];
  uint32_t n = 0;
  for (const HeldGuestSignal& signal : held_guest_signals_) {
    if (!signal.destination) {
      continue;
    }
    if (n == sp::kHeldMax) {
      n = sp::kHeldOverflow;
      break;
    }
    addrs[n++] = signal.physical_address & 0x1FFFFFFF;
  }
  const uint32_t ver = xps360_b_held_ver_.load(std::memory_order_relaxed);
  xps360_b_held_ver_.store(ver + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  xps360_b_held_n_.store(n, std::memory_order_relaxed);
  for (uint32_t i = 0; n != sp::kHeldOverflow && i < n; ++i) {
    xps360_b_held_addr_[i].store(addrs[i], std::memory_order_relaxed);
  }
  xps360_b_held_ver_.store(ver + 2, std::memory_order_release);
  xps360_b_held_published_ = held;
}

void COMMAND_PROCESSOR::Xps360BThreadMain() {
  namespace sp = xps360_split;
  uint32_t spins = 0;
  uint32_t idle_loops = 0;
  for (;;) {
    if (xps360_b_stop_.load(std::memory_order_acquire)) {
      break;
    }
    const uint32_t want = xps360_b_want_park_.load(std::memory_order_acquire);
    const bool log_empty = xps360_split_log_.Empty();
    if (want &&
        xps360_b_parked_ack_.load(std::memory_order_relaxed) == want) {
      // Parked: A owns the back end. Touch nothing until released.
      COMMAND_PROCESSOR::Xps360SplitBSleep(2, false, want,
                                           xps360_a_idle_.load());
      continue;
    }
    if (!log_empty) {
      // Records (also when a park is requested: B parks with the log empty).
      if (xps360_b_in_wait_) {
        ReturnFromWait();
        xps360_b_in_wait_ = false;
      }
      spins = 0;
      const uint64_t t0 = __builtin_ia32_rdtsc();
      {
        ::xe::ps5scope::Timer<true> timer(Xps360SplitSite(kXps360SiteBDrain));
        COMMAND_PROCESSOR::Xps360DrainLog(true);
      }
      sp::Bump(sp::kBBusy, __builtin_ia32_rdtsc() - t0);
      // The log may have run dry (a full log, or anything A waits on).
      std::atomic_thread_fence(std::memory_order_seq_cst);
      COMMAND_PROCESSOR::Xps360SplitWakeA();
      continue;
    }
    if (want) {
      // Log empty: park.
      if (xps360_b_in_wait_) {
        ReturnFromWait();
        xps360_b_in_wait_ = false;
      }
      xps360_b_parked_ack_.store(want, std::memory_order_seq_cst);
      COMMAND_PROCESSOR::Xps360SplitWakeA();
      continue;
    }
    const uint64_t t0 = __builtin_ia32_rdtsc();
    const uint32_t a_idle = xps360_a_idle_.load(std::memory_order_acquire);
    if (a_idle) {
      // A has run out of commands and B has done all of them: today's stall
      // loop body for the GPU side (WorkerThreadMain).
      if (!xps360_b_in_wait_) {
        PrepareForWait();
        xps360_b_in_wait_ = true;
        idle_loops = 0;
      }
      if (idle_loops > 500) {
        COMMAND_PROCESSOR::Xps360SplitBSleep(2, true, 0, a_idle);
        // Strict ZPD may still owe the guest a report it's spinning on with
        // nothing left in the ring.
        if (zpd_mode_ == ZPDMode::kStrict && zpd_awaited_report_count_) {
          PrepareForWait();
        }
      } else if (cvars::ps5_gpu_idle_spin) {
        // XPS360 4b: pause, no system call (see WorkerThreadMain's stall loop).
        xps360_p1::PauseSlice();
        xps360_p1::Add(xps360_p1::gpu_idle_pauses, 1);
      } else {
        xe::threading::MaybeYield();
      }
      ++idle_loops;
      // The guest may be spinning on a held-back signal.
      COMMAND_PROCESSOR::SubmitHeldSignals();
      COMMAND_PROCESSOR::Xps360SplitPublishHeld();  // v2: for memory waits
    } else {
      if (xps360_b_in_wait_) {
        ReturnFromWait();
        xps360_b_in_wait_ = false;
      }
      // A is parsing: its next event record is near. v3: pause only (the
      // sched_yield phase cost ~44k system calls a second), then sleep.
      if (spins < 8192) {
        __builtin_ia32_pause();
      } else {
        COMMAND_PROCESSOR::Xps360SplitBSleep(1, true, 0, 0);
      }
      ++spins;
    }
    sp::Bump(sp::kBIdle, __builtin_ia32_rdtsc() - t0);
  }
  if (xps360_b_in_wait_) {
    ReturnFromWait();
    xps360_b_in_wait_ = false;
  }
}
