// Class-body fragment, so whole-file and range formatting disagree on indent.
// clang-format off
#if defined(OVERRIDING_BASE_CMDPROCESSOR)
#define PM4_OVERRIDE override
#else
#define PM4_OVERRIDE
#endif
void ExecuteIndirectBuffer(uint32_t ptr, uint32_t count) XE_RESTRICT;
virtual uint32_t ExecutePrimaryBuffer(uint32_t start_index, uint32_t end_index)
    XE_RESTRICT PM4_OVERRIDE;
virtual bool ExecutePacket() PM4_OVERRIDE;

public:
// Virtual so trace playback, which only holds a CommandProcessor*, reaches the
// backend's executor instead of the base one whose IssueDraw is a stub.
virtual void ExecutePacket(uint32_t ptr, uint32_t count) PM4_OVERRIDE;

protected:
XE_NOINLINE
void DisassembleCurrentPacket() XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType0(uint32_t packet) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType1(uint32_t packet) XE_RESTRICT;

bool ExecutePacketType2(uint32_t packet) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3(uint32_t packet) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_ME_INIT(uint32_t packet, uint32_t count) XE_RESTRICT;
bool ExecutePacketType3_NOP(uint32_t packet, uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_INTERRUPT(uint32_t packet, uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_XE_SWAP(uint32_t packet, uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_XE_SET_SCALER(uint32_t packet,
                                      uint32_t count) XE_RESTRICT;
XE_NOINLINE
void IssueScalerSwap() XE_RESTRICT;

bool ExecutePacketType3_INDIRECT_BUFFER(uint32_t packet,
                                        uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_WAIT_REG_MEM(uint32_t packet,
                                     uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_REG_RMW(uint32_t packet, uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_REG_TO_MEM(uint32_t packet, uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_MEM_WRITE(uint32_t packet, uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_COND_WRITE(uint32_t packet, uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_EVENT_WRITE(uint32_t packet,
                                    uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_EVENT_WRITE_SHD(uint32_t packet,
                                        uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_EVENT_WRITE_EXT(uint32_t packet,
                                        uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_EVENT_WRITE_ZPD(uint32_t packet,
                                        uint32_t count) XE_RESTRICT;

bool ExecutePacketType3Draw(uint32_t packet, const char* opcode_name,
                            uint32_t viz_query_condition,
                            uint32_t count_remaining) XE_RESTRICT;

bool ExecutePacketType3_DRAW_INDX(uint32_t packet, uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_DRAW_INDX_2(uint32_t packet,
                                    uint32_t count) XE_RESTRICT;
XE_FORCEINLINE
bool ExecutePacketType3_SET_CONSTANT(uint32_t packet,
                                     uint32_t count) XE_RESTRICT;
XE_NOINLINE
bool ExecutePacketType3_SET_CONSTANT2(uint32_t packet,
                                      uint32_t count) XE_RESTRICT;
XE_FORCEINLINE
bool ExecutePacketType3_LOAD_ALU_CONSTANT(uint32_t packet,
                                          uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_SET_SHADER_CONSTANTS(uint32_t packet,
                                             uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_IM_LOAD(uint32_t packet, uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_IM_LOAD_IMMEDIATE(uint32_t packet,
                                          uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_INVALIDATE_STATE(uint32_t packet,
                                         uint32_t count) XE_RESTRICT;

bool ExecutePacketType3_VIZ_QUERY(uint32_t packet, uint32_t count) XE_RESTRICT;

XE_FORCEINLINE
void WriteEventInitiator(uint32_t value) XE_RESTRICT;

XE_NOINLINE
XE_COLD
bool HitUnimplementedOpcode(uint32_t opcode, uint32_t count) XE_RESTRICT;

XE_FORCEINLINE
XE_NOALIAS
uint32_t GetCurrentRingReadCount();

XE_NOINLINE
XE_COLD
bool ExecutePacketType3_CountOverflow(uint32_t count);
XE_NOINLINE
XE_COLD
bool ExecutePacketType0_CountOverflow(uint32_t count);

#if XE_PLATFORM_PS5
// XPS360 3i: GPU thread split, steps 0-1 (xps360_split_implement.inc).
// XPS360 3j: steps 2-3 (thread B, handshakes); PrimaryEnd, Append and
// DrainLog take an argument more.
virtual void Xps360FrontWrite(uint32_t index, uint32_t value) PM4_OVERRIDE;
virtual void Xps360SplitReplay() PM4_OVERRIDE;
virtual void Xps360BThreadMain() PM4_OVERRIDE;
void Xps360CountType3(uint32_t opcode, uint32_t count);
// XPS360 ds3 decl: A2 fast indirect-buffer loop, A4 DRAW_INDX from the words.
void Xps360Ds3ExecuteIb(uint32_t ptr, uint32_t count) XE_RESTRICT;
bool Xps360Ds3Type3Hot(uint32_t packet, uint32_t opcode) XE_RESTRICT;
bool Xps360Ds3Draw(uint32_t packet, uint32_t count, bool viz) XE_RESTRICT;
void Xps360SplitBurstBegin();
void Xps360SplitLeave();
void Xps360SplitPrimaryEnd(uint32_t end_index);
void Xps360SplitReadPtr(uint32_t offset_dwords);
bool Xps360SplitTakeBEnd();
void Xps360FrontWriteRangeBE(uint32_t base, const uint32_t* guest_values,
                             uint32_t n);
void Xps360FrontWriteRangeFromRing(xe::RingBuffer* ring, uint32_t base,
                                   uint32_t n);
void Xps360FrontMakeCoherent();
void Xps360RunFlush();
uint8_t* Xps360Reserve(uint32_t size);
void Xps360Append(uint16_t op, uint32_t a, uint32_t b, const void* payload,
                  uint32_t bytes, uint16_t flags = 0);
void Xps360SplitEvent();
bool Xps360SplitSync(uint32_t kind, uint32_t a = 0, uint32_t b = 0);
void Xps360SplitCoher(uint32_t base, uint32_t size);
void Xps360DrainLog(bool on_b = false);
bool Xps360SplitStartB();
void Xps360SplitStopB();
void Xps360SplitNotifyB();
void Xps360SplitWakeB();
void Xps360SplitWakeA();
bool Xps360SplitADone(uint32_t what, uint64_t target);
void Xps360PendNote(uint32_t lo, uint32_t bytes, uint32_t kind,
                    bool known = false, uint32_t raw = 0);
uint32_t Xps360SplitMemPredict(uint32_t physical_address, uint32_t* raw);
void Xps360SplitPublishHeld();
void Xps360SplitAcquire();
void Xps360SplitRelease();
void Xps360SplitWaitB(uint32_t what, uint64_t target, uint32_t reason);
bool Xps360SplitIdleBegin();
void Xps360SplitIdleEnd();
void Xps360SplitBSleep(uint32_t ms, bool wake_on_log, uint32_t want_seen,
                       uint32_t idle_seen);
bool Xps360ReplayPacket(uint32_t packet, uint32_t count,
                        const uint8_t* payload);
void Xps360SplitVerify(const char* where);
bool Xps360SplitType3(uint32_t packet, uint32_t opcode, uint32_t count,
                      bool* result);
bool Xps360SplitPacket(uint32_t packet, uint32_t opcode, uint32_t count);
bool Xps360SplitWaitRegMem(uint32_t packet, uint32_t count);
bool Xps360SplitCondWrite(uint32_t packet, uint32_t count);
bool Xps360SplitRegRmw(uint32_t packet, uint32_t count);
bool Xps360SplitRegToMem(uint32_t packet, uint32_t count);
bool Xps360SplitImLoad(uint32_t packet, uint32_t count, bool immediate);
#endif
#undef PM4_OVERRIDE
// clang-format on
