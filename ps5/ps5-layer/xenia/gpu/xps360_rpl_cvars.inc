// XPS360 rpl cvars (2026-11-22), included by command_processor.cc at global
// scope after xps360_ds3_cvars.inc (patch section rpl). See xps360_rpl.h.

DEFINE_bool(ps5_gpn_census, false,  // XPS360 rpl cvars
            "XPS360 rpl R0: GPU command census meter - byte-identical "
            "indirect buffers, tile re-runs / passes, draws from IBs vs the "
            "ring, constant sources, D3D draw shape, state repeats ('XPS360 "
            "gpn census:' line). Meter only; holds ds3 A1/A2/A4 off.",
            "XPS360");
DEFINE_uint32(ps5_gpn_census_swaps, 300,
              "XPS360 rpl: swaps per census / rpl line.", "XPS360");
DEFINE_bool(ps5_rpl_tile, false,
            "XPS360 rpl R2: a draw at the same indirect-buffer position later "
            "in the same frame (predicated-tiling bands) with the same render "
            "state hash and inputs reuses the first band's shader-modification "
            "and pipeline decisions. Needs ps5_draw_memo. Default off.",
            "XPS360");
DEFINE_bool(ps5_rpl_frame, false,
            "XPS360 rpl R1: the same as ps5_rpl_tile across frames (the same "
            "indirect-buffer position in an earlier frame). Default off.",
            "XPS360");
DEFINE_uint32(ps5_rpl_verify, 0,
              "XPS360 rpl: one slot hit in N takes the real path and compares "
              "(plus a state hash recompute); a difference blacklists the IB, "
              "two turn rpl off for the launch. 0 = no verify.",
              "XPS360");

// The state hash leaves out these registers (xps360_rpl.h kExcluded).
static_assert(::xe::gpu::XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL == 0x200E &&
                  ::xe::gpu::XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR == 0x200F &&
                  ::xe::gpu::XE_GPU_REG_PA_SC_WINDOW_OFFSET == 0x2080 &&
                  ::xe::gpu::XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL == 0x2081 &&
                  ::xe::gpu::XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR == 0x2082 &&
                  ::xe::gpu::XE_GPU_REG_VGT_EVENT_INITIATOR == 0x21F9 &&
                  ::xe::gpu::XE_GPU_REG_VGT_DMA_BASE == 0x21FA &&
                  ::xe::gpu::XE_GPU_REG_VGT_DMA_SIZE == 0x21FB &&
                  ::xe::gpu::XE_GPU_REG_VGT_DRAW_INITIATOR == 0x21FC &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_CONTROL == 0x2318 &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_DEST_BASE == 0x2319 &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_DEST_PITCH == 0x231A &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_DEST_INFO == 0x231B &&
                  ::xe::gpu::XE_GPU_REG_RB_DEPTH_CLEAR == 0x231D &&
                  ::xe::gpu::XE_GPU_REG_RB_COLOR_CLEAR == 0x231E &&
                  ::xe::gpu::XE_GPU_REG_RB_COLOR_CLEAR_LO == 0x231F &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_FUNC == 0x2320 &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_REF == 0x2321 &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_MASK == 0x2322 &&
                  ::xe::gpu::XE_GPU_REG_RB_COPY_SURFACE_SLICE == 0x2323 &&
                  ::xe::gpu::XE_GPU_REG_SHADER_CONSTANT_000_X == 0x4000,
              "XPS360 rpl: excluded register numbers");
