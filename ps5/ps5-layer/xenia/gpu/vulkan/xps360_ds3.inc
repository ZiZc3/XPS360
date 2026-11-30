/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * XPS360 ds3 (2026-11-22): draw-speed step 3, the VulkanCommandProcessor     *
 * parts (see xenia/gpu/xps360_ds3.h). Included by vulkan_command_processor.cc*
 * after the ds2 code. Everything OFF unless its switch (or ps5_ds3) is on.   *
 ******************************************************************************
 */

DECLARE_bool(gpu_allow_invalid_fetch_constants);  // XPS360 ds3 C1 key

namespace xe {
namespace gpu {
namespace vulkan {

#if XE_PLATFORM_PS5
namespace {
// XPS360 ds3 A3: the physical-memory write watch -> ucode page generations.
std::pair<uint32_t, uint32_t> Xps360Ds3PageThunk(void* context,
                                                 uint32_t physical_address_start,
                                                 uint32_t length,
                                                 bool exact_range) {
  (void)context;
  (void)exact_range;
  return xps360_ds3::Invalidated(physical_address_start, length);
}
bool xps360_ds3_page_cb = false;
}  // namespace

// ---------------------------------------------------------------------------
// A1: type-0 register packets through the class table.
void VulkanCommandProcessor::Xps360Ds3BuildClasses() {
  xps360_ds3::RegIdx r;
  r.scratch0 = XE_GPU_REG_SCRATCH_REG0;
  r.coher_status_host = XE_GPU_REG_COHER_STATUS_HOST;
  r.dc_lut_rw_index = XE_GPU_REG_DC_LUT_RW_INDEX;
  r.dc_lut_30_color = XE_GPU_REG_DC_LUT_30_COLOR;
  r.float0 = XE_GPU_REG_SHADER_CONSTANT_000_X;
  r.float_last = XE_GPU_REG_SHADER_CONSTANT_511_W;
  r.fetch0 = XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
  r.fetch_last = XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5;
  r.bool0 = XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031;
  r.loop_last = XE_GPU_REG_SHADER_CONSTANT_LOOP_31;
  r.vgt_max = XE_GPU_REG_VGT_MAX_VTX_INDX;
  r.vgt_min = XE_GPU_REG_VGT_MIN_VTX_INDX;
  r.vgt_indx_offset = XE_GPU_REG_VGT_INDX_OFFSET;
  r.vgt_dma_size = XE_GPU_REG_VGT_DMA_SIZE;
  r.hos_max = XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL;
  r.hos_min = XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL;
  r.ucp0 = XE_GPU_REG_PA_CL_UCP_0_X;
  r.ucp_last = XE_GPU_REG_PA_CL_UCP_5_W;
  r.clip_cntl = XE_GPU_REG_PA_CL_CLIP_CNTL;
  static_assert(xps360_ds3::kRegs == RegisterFile::kRegisterCount,
                "XPS360 ds3: register count");
  static_assert(XE_GPU_REG_SHADER_CONSTANT_000_X == 0x4000 &&
                    XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 == 0x4800,
                "XPS360 ds3: constant bases (A1Apply uses them)");
  xps360_ds3::BuildClasses(xps360_ds3_cls_, r);
  xps360_ds3_cls_ready_ = true;
}

void VulkanCommandProcessor::Xps360Ds3Flush(xps360_ds3::A1State& s) {
  if (s.state) {
    xps360_state_written_ = true;  // XPS360 2y (ds3: once a packet)
    ++xps360_ds_gen_;              // XPS360 DS gen (ds3)
    xps360_dp::Bump(xps360_dp_ver_, s.dp);  // XPS360 dp versions (ds3)
  }
  if (s.fetch) {
    xps360_fetch_written_ = true;  // XPS360 3e (ds3)
    ++xps360_ds_fetch_gen_;        // XPS360 DS fetch gen (ds3)
    xps360_fetch_changed_slots_ |= s.slots;  // XPS360 4g (ds3)
  }
  current_constant_buffers_up_to_date_ &= ~s.cb_clear;
  if (s.slots && texture_cache_) {
    uint32_t slots = s.slots, slot;
    while (xe::bit_scan_forward(slots, &slot)) {
      slots &= slots - 1;
      texture_cache_->TextureFetchConstantWritten(slot);
    }
  }
  s.ClearOut();
}

void VulkanCommandProcessor::Xps360Ds3Type0Piece(const uint32_t* src,
                                                 uint32_t base, uint32_t n) {
  xps360_ds3::A1State s;
  s.values = register_file_->values;
  s.frame_open = frame_open_;
  s.fmap_vertex = current_float_constant_map_vertex_;
  s.fmap_pixel = current_float_constant_map_pixel_;
  s.dp_mask = xps360_dp::kMask.data();  // XPS360 dp versions
  s.census = xps360_dp::f.census ? xps360_dp::census_dirty : nullptr;
  const xps360_ds3::CbBits cb = {
      uint32_t(SpirvShaderTranslator::kConstantBufferFloatVertex),
      uint32_t(SpirvShaderTranslator::kConstantBufferFloatPixel),
      uint32_t(SpirvShaderTranslator::kConstantBufferBoolLoop),
      uint32_t(SpirvShaderTranslator::kConstantBufferFetch),
      uint32_t(SpirvShaderTranslator::kConstantBufferSystem)};
  const uint32_t specials = xps360_ds3::A1Apply<true>(
      xps360_ds3_cls_, src, base, n, s, cb, [&](uint32_t index, uint32_t value) {
        // The outputs so far first, then the full path (same order of
        // effects as one WriteRegister call a dword).
        Xps360Ds3Flush(s);
        VulkanCommandProcessor::WriteRegister(index, value);
        s.frame_open = frame_open_;
      });
  Xps360Ds3Flush(s);
  xps360_g4_reg_fast_ += s.reg_fast;
  xps360_ds3::g.a1_special += specials;
}

namespace {
struct Xps360Ds3A1Snap {
  bool state_written, fetch_written;
  uint64_t ds_gen, ds_fetch_gen;
  uint32_t fetch_slots, cb;
  uint64_t reg_fast, vgt_skips;
  uint32_t in_sync;
};
}  // namespace

void VulkanCommandProcessor::Xps360Ds3Type0Ring(xe::RingBuffer* ring,
                                                uint32_t base, uint32_t n) {
  if (!xps360_ds3_cls_ready_) {
    Xps360Ds3BuildClasses();
  }
  xps360_ds3::g.a1_packets += 1;
  xps360_ds3::g.a1_dwords += n;
  const RingBuffer::ReadRange range = ring->BeginRead(n * sizeof(uint32_t));
  const uint32_t n0 = uint32_t(range.first_length / sizeof(uint32_t));
  const uint32_t* const p0 = reinterpret_cast<const uint32_t*>(range.first);
  const uint32_t* const p1 = reinterpret_cast<const uint32_t*>(range.second);
  const uint32_t n1 =
      range.second ? uint32_t(range.second_length / sizeof(uint32_t)) : 0;
  bool verify = false;
  if (xps360_ds3::f.a1_verify && n <= 2048 &&
      ++xps360_ds3_a1_n_ >= xps360_ds3::f.a1_verify) {
    xps360_ds3_a1_n_ = 0;
    verify = base + n <= xps360_ds3::kRegs;
    for (uint32_t i = 0; verify && i < n; ++i) {
      verify = xps360_ds3_cls_[base + i] != xps360_ds3::kSpecial;
    }
  }
  if (!verify) {
    Xps360Ds3Type0Piece(p0, base, n0);
    if (n1) Xps360Ds3Type0Piece(p1, base + n0, n1);
    ring->EndRead(range);
    return;
  }
  // Check mode: the old path on the current state, then the state put back
  // and the new path; registers + every dirty bit compared.
  uint32_t* const values = register_file_->values;
  alignas(32) uint32_t data[2048], before[2048], after_old[2048];
  for (uint32_t i = 0; i < n0; ++i) data[i] = xe::byte_swap(p0[i]);
  for (uint32_t i = 0; i < n1; ++i) data[n0 + i] = xe::byte_swap(p1[i]);
  std::memcpy(before, values + base, n * sizeof(uint32_t));
  auto snap = [&]() {
    Xps360Ds3A1Snap q;
    q.state_written = xps360_state_written_;
    q.fetch_written = xps360_fetch_written_;
    q.ds_gen = xps360_ds_gen_;
    q.ds_fetch_gen = xps360_ds_fetch_gen_;
    q.fetch_slots = xps360_fetch_changed_slots_;
    q.cb = current_constant_buffers_up_to_date_;
    q.reg_fast = xps360_g4_reg_fast_;
    q.vgt_skips = xps360_g4_vgt_skips_;
    q.in_sync = texture_cache_ ? texture_cache_->Xps360Ds3InSyncRef() : 0;
    return q;
  };
  auto put = [&](const Xps360Ds3A1Snap& q) {
    xps360_state_written_ = q.state_written;
    xps360_fetch_written_ = q.fetch_written;
    xps360_ds_gen_ = q.ds_gen;
    xps360_ds_fetch_gen_ = q.ds_fetch_gen;
    xps360_fetch_changed_slots_ = q.fetch_slots;
    current_constant_buffers_up_to_date_ = q.cb;
    xps360_g4_reg_fast_ = q.reg_fast;
    xps360_g4_vgt_skips_ = q.vgt_skips;
    if (texture_cache_) texture_cache_->Xps360Ds3InSyncRef() = q.in_sync;
  };
  const Xps360Ds3A1Snap s0 = snap();
  for (uint32_t i = 0; i < n; ++i) {  // = the 4g loop of WriteRegisterRangeFromRing
    const uint32_t index = base + i;
    if (index < XE_GPU_REG_SHADER_CONSTANT_000_X &&
        values[index] == data[i] && !Xps360SideEffectRegister(index)) {
      ++xps360_g4_reg_fast_;
      continue;
    }
    VulkanCommandProcessor::WriteRegister(index, data[i]);
  }
  const Xps360Ds3A1Snap s_old = snap();
  std::memcpy(after_old, values + base, n * sizeof(uint32_t));
  std::memcpy(values + base, before, n * sizeof(uint32_t));
  put(s0);
  Xps360Ds3Type0Piece(p0, base, n0);
  if (n1) Xps360Ds3Type0Piece(p1, base + n0, n1);
  ring->EndRead(range);
  const Xps360Ds3A1Snap s_new = snap();
  const bool regs_same = !std::memcmp(after_old, values + base, n * 4);
  const bool same =
      regs_same && s_old.state_written == s_new.state_written &&
      s_old.fetch_written == s_new.fetch_written &&
      (s_old.ds_gen != s0.ds_gen) == (s_new.ds_gen != s0.ds_gen) &&
      (s_old.ds_fetch_gen != s0.ds_fetch_gen) ==
          (s_new.ds_fetch_gen != s0.ds_fetch_gen) &&
      s_old.fetch_slots == s_new.fetch_slots && s_old.cb == s_new.cb &&
      s_old.reg_fast == s_new.reg_fast && s_old.vgt_skips == s_new.vgt_skips &&
      s_old.in_sync == s_new.in_sync;
  ++xps360_ds3::g.a1_verified;
  if (!same) {
    ++xps360_ds3::g.a1_bad;
    if (xps360_ds3::g_bad_logs < 24) {
      ++xps360_ds3::g_bad_logs;
      XELOGE(
          "XPS360 ds3 A1 verify: DIFFERENT at type-0 {:04X} x{} | regs {} | "
          "2y {}/{} 3e {}/{} gen moved {}/{} fetch gen moved {}/{} slots "
          "{:08X}/{:08X} cb {:08X}/{:08X} 4g {}/{} in sync {:08X}/{:08X} "
          "(old/new)",
          base, n, regs_same ? "same" : "differ", s_old.state_written,
          s_new.state_written, s_old.fetch_written, s_new.fetch_written,
          s_old.ds_gen != s0.ds_gen, s_new.ds_gen != s0.ds_gen,
          s_old.ds_fetch_gen != s0.ds_fetch_gen,
          s_new.ds_fetch_gen != s0.ds_fetch_gen, s_old.fetch_slots,
          s_new.fetch_slots, s_old.cb, s_new.cb,
          s_old.reg_fast - s0.reg_fast, s_new.reg_fast - s0.reg_fast,
          s_old.in_sync, s_new.in_sync);
    }
  }
}

// ---------------------------------------------------------------------------
// A3: IM_LOAD on the ucode pages' write generation, IM_LOAD_IMMEDIATE by
// content.
Shader* VulkanCommandProcessor::Xps360Ds3LoadBase(xenos::ShaderType shader_type,
                                                  const uint32_t* host_address,
                                                  uint32_t dword_count) {
  // = LoadShader without ds3 (fsx memo, the pipeline cache, the manifest).
  if (cvars::ps5_fsx_imload_memo) {
    if (void* hit = xps360_fsx::ImFind(uint32_t(shader_type), host_address,
                                       dword_count)) {
      return static_cast<Shader*>(hit);
    }
  }
  Shader* shader =
      pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
  if (cvars::ps5_fsx_imload_memo && shader) {
    xps360_fsx::ImStore(uint32_t(shader_type), host_address, dword_count,
                        shader);
  }
  if (shader && xe::xps360_manifest::On()) {
    xe::xps360_manifest::RecordShader(
        shader->ucode_data_hash(), memory_->HostToGuestVirtual(host_address),
        dword_count, shader_type == xenos::ShaderType::kVertex ? 0 : 1);
  }
  return shader;
}

Shader* VulkanCommandProcessor::Xps360Ds3LoadShader(
    xenos::ShaderType shader_type, const uint32_t* host_address,
    uint32_t dword_count) {
  namespace d3 = xps360_ds3;
  const uint32_t type = uint32_t(shader_type);
  // IM_LOAD_IMMEDIATE reads its ucode out of the command buffer being read.
  const uint8_t* const rb = reader_.buffer();
  const uint8_t* const hp = reinterpret_cast<const uint8_t*>(host_address);
  if (rb && hp >= rb && hp < rb + reader_.capacity()) {
    if (void* hit = d3::ImmFind(type, host_address, dword_count)) {
      ++d3::g.a3i_hits;
      return static_cast<Shader*>(hit);
    }
    ++d3::g.a3i_misses;
    Shader* shader = Xps360Ds3LoadBase(shader_type, host_address, dword_count);
    d3::ImmStore(type, host_address, dword_count, shader);
    return shader;
  }
  const uint8_t* const pm = memory_->TranslatePhysical<const uint8_t*>(0);
  const uintptr_t off = uintptr_t(hp) - uintptr_t(pm);
  uint32_t page0 = 0, npages = 0;
  if (hp < pm || off >= 0x20000000u ||
      !d3::ImSpan(uint32_t(off), dword_count, page0, npages)) {
    return Xps360Ds3LoadBase(shader_type, host_address, dword_count);
  }
  if (!xps360_ds3_page_cb) {
    xps360_ds3_page_cb = true;
    d3::EnsurePages();
    memory_->RegisterPhysicalMemoryInvalidationCallback(Xps360Ds3PageThunk,
                                                        nullptr);
    XELOGI("XPS360 ds3 A3: ucode page write generations on (memory write "
           "watch callback registered)");
  }
  if (void* hit = d3::ImFind(type, host_address, dword_count)) {
    ++d3::g.a3_hits;
    if (d3::f.a3_verify && ++xps360_ds3_a3_n_ >= d3::f.a3_verify) {
      xps360_ds3_a3_n_ = 0;
      const d3::ImEntry& e = d3::im[d3::ImSlotOf(host_address, dword_count)];
      if (e.bytes.size() == dword_count) {
        ++d3::g.a3_verified;
        if (std::memcmp(e.bytes.data(), host_address, size_t(dword_count) * 4)) {
          ++d3::g.a3_bad;
          if (d3::g_bad_logs < 24) {
            ++d3::g_bad_logs;
            XELOGE("XPS360 ds3 A3 verify: ucode at physical {:08X} ({} dwords) "
                   "CHANGED without a page generation move",
                   uint32_t(off), dword_count);
          }
          // Do not trust it: the full path.
          d3::im[d3::ImSlotOf(host_address, dword_count)].shader = nullptr;
          return Xps360Ds3LoadBase(shader_type, host_address, dword_count);
        }
      }
    }
    return static_cast<Shader*>(hit);
  }
  ++d3::g.a3_misses;
  d3::ImEntry& e = d3::im[d3::ImSlotOf(host_address, dword_count)];
  e.shader = nullptr;
  if (e.arms >= 6) {
    // Written again and again (noisy page): no watch for it this window.
    ++d3::g.a3_noisy;
    return Xps360Ds3LoadBase(shader_type, host_address, dword_count);
  }
  ++e.arms;
  // Arm first, take the generations, read the bytes after: a write at any
  // point after the arm moves a generation past the snapshot.
  d3::MarkArmed(page0, npages);
  memory_->EnablePhysicalMemoryAccessCallbacks(page0 << 12, npages << 12, true,
                                               false);
  if (!memory_->Xps360WriteWatched(page0 << 12, npages << 12)) {
    // Hot page (2r), a read-only page or outside the heaps: never memoized.
    ++d3::g.a3_not_armed;
    return Xps360Ds3LoadBase(shader_type, host_address, dword_count);
  }
  ++d3::g.a3_armed;
  uint32_t gens[d3::kImMaxPages];
  d3::ImSnapshot(page0, npages, gens);
  Shader* shader = Xps360Ds3LoadBase(shader_type, host_address, dword_count);
  if (shader) {
    e.host = host_address;
    e.dwords = dword_count;
    e.type = type;
    e.page0 = page0;
    e.npages = npages;
    std::memcpy(e.gens, gens, sizeof(uint32_t) * npages);
    if (d3::f.a3_verify) {
      e.bytes.assign(host_address, host_address + dword_count);
    } else {
      e.bytes.clear();
    }
    e.shader = shader;
  }
  return shader;
}

// ---------------------------------------------------------------------------
// C1: per fetch slot sampler memo on the words that feed the sampler.
VkSampler VulkanCommandProcessor::Xps360Ds3SamplerFromSlot(
    const VulkanShader::SamplerBinding& binding,
    VulkanTextureCache::SamplerParameters& parameters_out) {
  namespace d3 = xps360_ds3;
  const uint32_t fetch = binding.fetch_constant & 31;
  const uint32_t* const w =
      &register_file_->values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 +
                              fetch * 6];
  uint32_t key[6];
  d3::SamplerKeyWords(w, key);
  const uint32_t bits =
      0x80000000u | uint32_t(binding.mag_filter) |
      (uint32_t(binding.min_filter) << 3) | (uint32_t(binding.mip_filter) << 6) |
      (uint32_t(binding.aniso_filter) << 9) |
      ((uint32_t(cvars::anisotropic_override + 1) & 0xFF) << 13) |
      (uint32_t(cvars::gpu_allow_invalid_fetch_constants) << 21);
  d3::C1Slot& cs = xps360_ds3_c1_[fetch];
  const uint64_t submission = GetCurrentSubmission();
  d3::C1Entry* e = nullptr;
  for (uint32_t k = 0; k < d3::kC1Ways; ++k) {
    d3::C1Entry& c = cs.e[k];
    if (c.binding_bits == bits && c.key[0] == key[0] && c.key[1] == key[1] &&
        c.key[2] == key[2] && c.key[3] == key[3] && c.key[4] == key[4] &&
        c.key[5] == key[5]) {
      e = &c;
      break;
    }
  }
  if (e) {
    ++d3::g.c1_hits;
    parameters_out.value = e->parameters;
    if (d3::f.c1_verify && ++xps360_ds3_c1_n_ >= d3::f.c1_verify) {
      xps360_ds3_c1_n_ = 0;
      ++d3::g.c1_verified;
      const VulkanTextureCache::SamplerParameters full =
          texture_cache_->GetSamplerParameters(binding);
      if (full.value != e->parameters) {
        ++d3::g.c1_bad;
        if (d3::g_bad_logs < 24) {
          ++d3::g_bad_logs;
          XELOGE("XPS360 ds3 C1 verify: DIFFERENT sampler for fetch {} "
                 "({:08X} {:08X} {:08X} {:08X} {:08X} {:08X}): memo {:08X}, "
                 "full {:08X}",
                 fetch, w[0], w[1], w[2], w[3], w[4], w[5], e->parameters,
                 full.value);
        }
        parameters_out = full;
        e->binding_bits = 0;
        bool overflowed;
        return texture_cache_->UseSampler(parameters_out, overflowed);
      }
    }
    if (e->submission == submission && e->sampler) {
      ++d3::g.c1_hits_sub;
      return (VkSampler)(uintptr_t)e->sampler;
    }
  } else {
    ++d3::g.c1_misses;
    parameters_out = texture_cache_->GetSamplerParameters(binding);
    e = &cs.e[cs.next++ % d3::kC1Ways];
    std::memcpy(e->key, key, sizeof(key));
    e->binding_bits = bits;
    e->parameters = parameters_out.value;
  }
  bool overflowed;
  const VkSampler sampler =
      texture_cache_->UseSampler(parameters_out, overflowed);
  e->sampler = uint64_t((uintptr_t)sampler);
  e->submission = sampler != VK_NULL_HANDLE ? submission : 0;
  // VK_NULL_HANDLE: IssueDraw's UseSampler loop retries and handles overflow.
  return sampler;
}
#endif  // XE_PLATFORM_PS5

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
