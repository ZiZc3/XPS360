// XPS360 fsx cvars (xenia/gpu/xps360_fsx.h). Included by command_processor.cc
// at global scope (patch section fsx). ALL OFF: off = dt-j3.

DEFINE_bool(ps5_fsx_meter, false,
            "XPS360 fsx: blocked WAIT_REG_MEM meter - held signals at the "
            "block, who ended the wait (our held-signal perform or another "
            "thread), interrupt holds; 'XPS360 fsx waits' every 300 swaps.",
            "XPS360");
DEFINE_bool(ps5_fsx_pm4_meter, false,
            "XPS360 fsx: PM4 packet profile (own time per packet type, "
            "IssueDraw / IssueCopy apart); costs ~0.5 ms a frame while on.",
            "XPS360");
DEFINE_bool(ps5_fsx_irq_early, false,
            "XPS360 fsx: a command-stream interrupt whose own needs are met "
            "is performed at once instead of queuing behind guest fences that "
            "are held only for zero-copy reads (7u).",
            "XPS360");
DEFINE_uint32(ps5_fsx_fence_kick_draws, 0,
              "XPS360 fsx: a guest fence held for zero-copy reads ends the "
              "open submission at once when it holds at least this many "
              "draws (0 = off).",
              "XPS360");
DEFINE_uint32(ps5_fsx_wrm_spin_us, 0,
              "XPS360 fsx: a WAIT_REG_MEM that does not match spins (pause) "
              "for this many us before it sleeps (0 = off).",
              "XPS360");
DEFINE_bool(ps5_fsx_alu_bulk, false,
            "XPS360 fsx: LOAD_ALU_CONSTANT float / fetch constant runs from "
            "guest RAM through the bulk path (as SET_CONSTANT runs from the "
            "ring) instead of one register write call a dword.",
            "XPS360");
DEFINE_bool(ps5_fsx_imload_memo, false,
            "XPS360 fsx: IM_LOAD of a remembered address / size with the same "
            "bytes reuses its shader without hashing the microcode.",
            "XPS360");
