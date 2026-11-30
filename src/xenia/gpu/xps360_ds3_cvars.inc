// XPS360 ds3 cvars (xenia/gpu/xps360_ds3.h). Included by command_processor.cc
// at global scope (patch section ds3). ALL OFF: off = fcr2.

DEFINE_bool(ps5_ds3, false,
            "XPS360 ds3: turns on all of draw-speed step 3 (A1 type-0 class "
            "table, A2 fast indirect-buffer loop, A3 IM_LOAD page memo, A4 "
            "DRAW_INDX fast, B1 TB per-texture generations, B2 bind skip, C1 "
            "sampler word memo). Each also has its own switch.",
            "XPS360");
DEFINE_bool(ps5_ds3_meter, false,
            "XPS360 ds3: 'XPS360 ds3:' line every 300 swaps (hits / misses of "
            "every ds3 item; also written while ps5_gpt_meter is on).",
            "XPS360");
DEFINE_bool(ps5_pm4_reg_class, false,
            "XPS360 ds3 A1: type-0 register packets through a register class "
            "table (one switch a dword, dirty bits once a packet).",
            "XPS360");
DEFINE_uint32(ps5_pm4_reg_class_verify, 0,
              "XPS360 ds3 A1: 1 in N type-0 packets (without special "
              "registers) also runs the old path on the same state and "
              "compares registers + dirty bits (0 = off; check mode).",
              "XPS360");
DEFINE_bool(ps5_pm4_fast_ib, false,
            "XPS360 ds3 A2: indirect buffers run through one tight dispatch "
            "loop (hot opcodes inline, the rest through the normal handler) "
            "without the whole-buffer prefetch.",
            "XPS360");
DEFINE_uint32(ps5_pm4_ib_prefetch, 0,
              "XPS360 ds3 A2: bytes of an indirect buffer prefetched at its "
              "start in the fast loop (0 = none; Edge prefetches all).",
              "XPS360");
DEFINE_bool(ps5_imload_page_memo, false,
            "XPS360 ds3 A3: IM_LOAD reuses its shader while the ucode pages "
            "were not written since (write watch generations, no compare); "
            "IM_LOAD_IMMEDIATE by size + first / last dwords + compare.",
            "XPS360");
DEFINE_uint32(ps5_imload_page_memo_verify, 0,
              "XPS360 ds3 A3: 1 in N page-memo hits also compares the ucode "
              "bytes with the copy made at the load (0 = off).",
              "XPS360");
DEFINE_bool(ps5_pm4_draw_fast, false,
            "XPS360 ds3 A4: DRAW_INDX / DRAW_INDX_2 read straight from the "
            "indirect buffer words (works inside ps5_pm4_fast_ib).",
            "XPS360");
DEFINE_bool(ps5_tb_cache_fine, false,
            "XPS360 ds3 B1: the TB texture-binding cache checks each bound "
            "texture's own generation (a resolve into one texture drops only "
            "the entries binding it), up to 16 slots. Needs ps5_tb_cache.",
            "XPS360");
DEFINE_uint32(ps5_tb_verify, 0,
              "XPS360 ds3 B1: 1 in N TB cache hits runs the full path instead "
              "and compares bindings + views (0 = off).",
              "XPS360");
DEFINE_bool(ps5_ds_bind_skip, false,
            "XPS360 ds3 B2: on a DS pipeline memo hit whose pipeline and "
            "layout are already bound, the bind block after RequestTextures "
            "is skipped. Needs ps5_draw_memo.",
            "XPS360");
DEFINE_bool(ps5_sampler_word_memo, false,
            "XPS360 ds3 C1: per fetch slot sampler memo keyed by the fetch "
            "words a sampler depends on (texture address only as zero / not).",
            "XPS360");
DEFINE_uint32(ps5_sampler_word_memo_verify, 0,
              "XPS360 ds3 C1: 1 in N sampler memo hits recomputes the sampler "
              "parameters and compares (0 = off).",
              "XPS360");
