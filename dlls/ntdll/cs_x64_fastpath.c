/*
 * ARM64EC: x64 fast paths for hot ntdll/kernelbase exports
 *
 * Copyright 2026 meshoklv
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

/* Included by loader.c (ARM64EC only).
 *
 * Every x64 call of an ARM64EC export goes through the export's x64 "fast
 * forward sequence" (FFS, in .hexpthk: mov rax,rsp; mov [rax+20h],rbx;
 * push rbp; pop rbp; jmp <EC>) and then leaves the emulator's JIT code for
 * native code and comes back: ~100 cycles of glue per call. Games call
 * EnterCriticalSection/LeaveCriticalSection millions of times a second
 * (Dark Souls III: ~3.3 M/s on the main thread), almost always uncontended.
 *
 * With MADEIRA_CS_X64=1 the FFS of RtlEnterCriticalSection,
 * RtlLeaveCriticalSection and RtlTryEnterCriticalSection is overwritten with
 * `jmp [rip]` to small x64 routines that do the uncontended / recursive cases
 * in x64 (translated once by the JIT, run inline) and jump to the original EC
 * function (the FFS's own target) for everything else: contention, waking a
 * waiter (RtlpUnWaitCriticalSection), errors. They use Wine's lock protocol
 * (LockCount -1 = free, +1 per owner and waiter), so x64 and EC callers can
 * share one section. ARM64EC callers are unaffected (they bind through the
 * redirection metadata, not the FFS bytes).
 *
 * With MADEIRA_TLS_X64=1 kernelbase's TlsGetValue and TlsSetValue FFS get
 * the same treatment: index < 64 is read/written from TEB->TlsSlots in x64,
 * the rest goes to the EC function.
 *
 * With MADEIRA_CRT_X64=1 hot ucrtbase leaf exports (memcpy/memmove/memset
 * <=1024B, _finite, and truncf/floorf/ceilf/trunc/floor/ceil) run inline in
 * x64 instead of bouncing to ARM64EC.
 *
 * Installed once, from load_arm64ec_module() after arm64ec_process_init():
 * the emulator is up and no x64 code has run yet. Any FFS whose bytes are not
 * the linker's pattern (someone hooked it already) is left alone.
 */

#include <stdbool.h>

/* The stubs hard-code the x64 layouts. */
C_ASSERT( offsetof(RTL_CRITICAL_SECTION, LockCount) == 0x08 );
C_ASSERT( offsetof(RTL_CRITICAL_SECTION, RecursionCount) == 0x0c );
C_ASSERT( offsetof(RTL_CRITICAL_SECTION, OwningThread) == 0x10 );
C_ASSERT( offsetof(TEB, ClientId.UniqueThread) == 0x48 );
C_ASSERT( offsetof(TEB, LastErrorValue) == 0x68 );
C_ASSERT( offsetof(TEB, TlsSlots) == 0x1480 );

/* lld's x64 entry for an ARM64EC export, up to the rel32 of the final jmp. */
static const BYTE x64_ffs_prefix[10] = { 0x48,0x8b,0xc4, 0x48,0x89,0x58,0x20, 0x55, 0x5d, 0xe9 };
#define X64_FFS_SIZE 14

/* RtlEnterCriticalSection, rcx = crit. Slot at +0x3c: EC RtlEnterCriticalSection. */
static const BYTE cs_enter_x64[] =
{
    0x65,0x8b,0x14,0x25,0x48,0x00,0x00,0x00,  /* mov edx, gs:[48h]  (TEB ClientId.UniqueThread) */
    0xb8,0xff,0xff,0xff,0xff,                 /* mov eax, -1 */
    0x45,0x31,0xc0,                           /* xor r8d, r8d */
    0xf0,0x44,0x0f,0xb1,0x41,0x08,            /* lock cmpxchg [rcx+8], r8d   LockCount -1 -> 0 */
    0x75,0x0e,                                /* jne recur */
    0x48,0x89,0x51,0x10,                      /* mov [rcx+10h], rdx          OwningThread */
    0xc7,0x41,0x0c,0x01,0x00,0x00,0x00,       /* mov dword [rcx+0Ch], 1      RecursionCount */
    0x31,0xc0, 0xc3,                          /* xor eax, eax; ret           STATUS_SUCCESS */
    0x48,0x39,0x51,0x10,                      /* recur: cmp [rcx+10h], rdx */
    0x75,0x0a,                                /* jne slow */
    0xf0,0xff,0x41,0x08,                      /* lock inc dword [rcx+8] */
    0xff,0x41,0x0c,                           /* inc dword [rcx+0Ch] */
    0x31,0xc0, 0xc3,                          /* xor eax, eax; ret */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* slow: jmp [rip] */
    0,0,0,0,0,0,0,0,
};
#define CS_ENTER_SLOT 0x3c

/* RtlLeaveCriticalSection. Slots: +0x34 EC RtlpUnWaitCriticalSection, +0x42 EC RtlLeaveCriticalSection. */
static const BYTE cs_leave_x64[] =
{
    0x8b,0x41,0x0c,                           /* mov eax, [rcx+0Ch] */
    0x83,0xf8,0x01,                           /* cmp eax, 1 */
    0x7c,0x34,                                /* jl slow     (not acquired: Wine's ERR path) */
    0x75,0x18,                                /* jne recur   (> 1) */
    0x48,0xc7,0x41,0x10,0,0,0,0,              /* mov qword [rcx+10h], 0 */
    0xc7,0x41,0x0c,0,0,0,0,                   /* mov dword [rcx+0Ch], 0 */
    0xf0,0xff,0x49,0x08,                      /* lock dec dword [rcx+8] */
    0x79,0x0f,                                /* jns wake    (>= 0: someone is waiting) */
    0x31,0xc0, 0xc3,                          /* xor eax, eax; ret */
    0xff,0xc8,                                /* recur: dec eax */
    0x89,0x41,0x0c,                           /* mov [rcx+0Ch], eax */
    0xf0,0xff,0x49,0x08,                      /* lock dec dword [rcx+8] */
    0x31,0xc0, 0xc3,                          /* xor eax, eax; ret */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* wake: jmp [rip] */
    0,0,0,0,0,0,0,0,
    0xff,0x25,0x00,0x00,0x00,0x00,            /* slow: jmp [rip] */
    0,0,0,0,0,0,0,0,
};
#define CS_LEAVE_WAKE_SLOT 0x34
#define CS_LEAVE_SLOW_SLOT 0x42

/* RtlTryEnterCriticalSection: complete in x64 (same logic as Wine's). */
static const BYTE cs_tryenter_x64[] =
{
    0x65,0x8b,0x14,0x25,0x48,0x00,0x00,0x00,  /* mov edx, gs:[48h] */
    0xb8,0xff,0xff,0xff,0xff,                 /* mov eax, -1 */
    0x45,0x31,0xc0,                           /* xor r8d, r8d */
    0xf0,0x44,0x0f,0xb1,0x41,0x08,            /* lock cmpxchg [rcx+8], r8d */
    0x75,0x11,                                /* jne recur */
    0x48,0x89,0x51,0x10,                      /* mov [rcx+10h], rdx */
    0xc7,0x41,0x0c,0x01,0x00,0x00,0x00,       /* mov dword [rcx+0Ch], 1 */
    0xb8,0x01,0x00,0x00,0x00, 0xc3,           /* mov eax, 1; ret */
    0x48,0x39,0x51,0x10,                      /* recur: cmp [rcx+10h], rdx */
    0x75,0x0d,                                /* jne fail */
    0xf0,0xff,0x41,0x08,                      /* lock inc dword [rcx+8] */
    0xff,0x41,0x0c,                           /* inc dword [rcx+0Ch] */
    0xb8,0x01,0x00,0x00,0x00, 0xc3,           /* mov eax, 1; ret */
    0x31,0xc0, 0xc3,                          /* fail: xor eax, eax; ret */
};

/* kernelbase TlsGetValue, ecx = index. Slot at +0x23: EC TlsGetValue. */
static const BYTE tls_get_x64[] =
{
    0x65,0xc7,0x04,0x25,0x68,0,0,0, 0,0,0,0,  /* mov dword gs:[68h], 0      SetLastError(0) */
    0x83,0xf9,0x40,                           /* cmp ecx, 64 */
    0x73,0x0c,                                /* jae slow */
    0x89,0xc8,                                /* mov eax, ecx */
    0x65,0x48,0x8b,0x04,0xc5,0x80,0x14,0,0,   /* mov rax, gs:[1480h + rax*8]  TlsSlots[index] */
    0xc3,                                     /* ret */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* slow: jmp [rip] */
    0,0,0,0,0,0,0,0,
};
#define TLS_GET_SLOT 0x23

/* GetCurrentThreadId: read TEB->ClientId.UniqueThread directly in x64 (9 bytes, fits in FFS). */
static const BYTE tid_get_x64[] =
{
    0x65,0x8b,0x04,0x25,0x48,0x00,0x00,0x00,  /* mov eax, dword ptr gs:[48h] */
    0xc3,                                     /* ret */
};

/* RtlQueryPerformanceCounter, rcx = LARGE_INTEGER *counter.
 * Reads rdtscp >> tsc_shift (calibrated once from CPUID 0x15) on 24 MHz or 1 GHz Apple Silicon
 * when ios_qpc_x64.ready == 1 and <1s since last sync; otherwise tail-calls qpc_slow_slot. */
static const BYTE qpc_x64[] =
{
    0x49,0x89,0xc8,                           /* mov r8, rcx */
    0x4c,0x8b,0x15,0x8e,0x00,0x00,0x00,       /* mov r10, qword ptr [rip + 0x8e] */
    0x41,0x83,0x3a,0x01,                      /* cmp dword ptr [r10 + 0], 1 */
    0x75,0x7f,                                /* jne slow */
    0x45,0x8b,0x4a,0x04,                      /* mov r9d, dword ptr [r10 + 4] */
    0x41,0x83,0xf9,0x40,                      /* cmp r9d, 0x40 */
    0x73,0x40,                                /* jae probe */
    0x0f,0x01,0xf9,                           /* have_shift: rdtscp */
    0x89,0xc0,                                /* mov eax, eax */
    0x48,0xc1,0xe2,0x20,                      /* shl rdx, 32 */
    0x48,0x09,0xd0,                           /* or rax, rdx */
    0x44,0x89,0xc9,                           /* mov ecx, r9d */
    0x48,0xd3,0xe8,                           /* shr rax, cl */
    0x49,0x89,0xc3,                           /* mov r11, rax */
    0x4d,0x2b,0x5a,0x10,                      /* sub r11, qword ptr [r10 + 16] */
    0x4d,0x3b,0x5a,0x18,                      /* cmp r11, qword ptr [r10 + 24] */
    0x73,0x56,                                /* jae slow */
    0x48,0x89,0xc2,                           /* mov rdx, rax */
    0x48,0xc1,0xea,0x3d,                      /* shr rdx, 61 */
    0x75,0x4d,                                /* jne slow */
    0x49,0xf7,0x62,0x20,                      /* mul qword ptr [r10 + 32] */
    0x41,0x8b,0x4a,0x28,                      /* mov ecx, dword ptr [r10 + 40] */
    0x48,0xd3,0xea,                           /* shr rdx, cl */
    0x49,0x03,0x52,0x08,                      /* add rdx, qword ptr [r10 + 8] */
    0x49,0x89,0x10,                           /* mov qword ptr [r8], rdx */
    0xb8,0x01,0x00,0x00,0x00,                 /* mov eax, 1 */
    0xc3,                                     /* ret */
    0x53,                                     /* probe: push rbx */
    0xb8,0x15,0x00,0x00,0x00,                 /* mov eax, 0x15 */
    0x31,0xc9,                                /* xor ecx, ecx */
    0x0f,0xa2,                                /* cpuid */
    0x83,0xf8,0x01,                           /* cmp eax, 1 */
    0x75,0x1e,                                /* jne probe_fail */
    0x89,0xc9,                                /* mov ecx, ecx */
    0x49,0x3b,0x4a,0x18,                      /* cmp rcx, qword ptr [r10 + 24] */
    0x75,0x16,                                /* jne probe_fail */
    0x85,0xdb,                                /* test ebx, ebx */
    0x74,0x12,                                /* je probe_fail */
    0x8d,0x53,0xff,                           /* lea edx, [rbx - 1] */
    0x85,0xd3,                                /* test ebx, edx */
    0x75,0x0b,                                /* jne probe_fail */
    0x44,0x0f,0xbc,0xcb,                      /* bsf r9d, ebx */
    0x5b,                                     /* pop rbx */
    0x45,0x89,0x4a,0x04,                      /* mov dword ptr [r10 + 4], r9d */
    0xeb,0x93,                                /* jmp have_shift */
    0x5b,                                     /* probe_fail: pop rbx */
    0x41,0xc7,0x02,0xff,0xff,0xff,0xff,       /* mov dword ptr [r10], -1 */
    0x4c,0x89,0xc1,                           /* slow: mov rcx, r8 */
    0xff,0x25,0x08,0x00,0x00,0x00,            /* jmp qword ptr [rip + 0x8] */
    0,0,0,0,0,0,0,0,                          /* QPC_STATE_SLOT (+0x98) */
    0,0,0,0,0,0,0,0,                          /* QPC_SLOW_SLOT  (+0xa0) */
};
#define QPC_STATE_SLOT 0x98
#define QPC_SLOW_SLOT  0xa0

/* RtlAcquireSRWLockExclusive, rcx = RTL_SRWLOCK *lock.
 * Fast path: 0 -> {exclusive_waiters=1, owners=1, shared_waiters=0} (0x00010001). */
static const BYTE srw_acq_excl_x64[] =
{
    0x31,0xc0,                                /* xor eax, eax */
    0xba,0x01,0x00,0x01,0x00,                 /* mov edx, 0x00010001 */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0x01,                                /* jne slow */
    0xc3,                                     /* ret */
    0xff,0x25,0x03,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip + 3] */
    0x90,0x90,0x90,                           /* nop padding */
    0,0,0,0,0,0,0,0,                          /* SRW_ACQ_SLOW_SLOT (+0x18) */
};
#define SRW_ACQ_SLOW_SLOT 0x18

/* RtlReleaseSRWLockExclusive, rcx = RTL_SRWLOCK *lock.
 * Fast path: {exclusive_waiters=1, owners=1, shared_waiters=0} (0x00010001) -> 0. */
static const BYTE srw_rel_excl_x64[] =
{
    0xb8,0x01,0x00,0x01,0x00,                 /* mov eax, 0x00010001 */
    0x31,0xd2,                                /* xor edx, edx */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0x01,                                /* jne slow */
    0xc3,                                     /* ret */
    0xff,0x25,0x03,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip + 3] */
    0x90,0x90,0x90,                           /* nop padding */
    0,0,0,0,0,0,0,0,                          /* SRW_REL_SLOW_SLOT (+0x18) */
};
#define SRW_REL_SLOW_SLOT 0x18

/* RtlTryAcquireSRWLockExclusive, rcx = RTL_SRWLOCK *lock.
 * Full inline CAS loop matching sync.c; preserves shared_waiters (bits 32..63) via 64-bit r8. */
static const BYTE srw_try_excl_x64[] =
{
    0x41,0xb8,0x01,0x00,0x01,0x00,            /* mov r8d, 0x00010001 */
    0x48,0x8b,0x01,                           /* mov rax, qword ptr [rcx] */
    0xa9,0x00,0x00,0xff,0xff,                 /* loop: test eax, 0xffff0000 */
    0x75,0x13,                                /* jne busy */
    0x48,0x89,0xc2,                           /* mov rdx, rax */
    0x4c,0x09,0xc2,                           /* or rdx, r8 */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0xec,                                /* jne loop */
    0xb8,0x01,0x00,0x00,0x00,                 /* mov eax, 1 */
    0xc3,                                     /* ret */
    0x31,0xc0,                                /* busy: xor eax, eax */
    0xc3,                                     /* ret */
};

/* RtlAcquireSRWLockShared, rcx = RTL_SRWLOCK *lock.
 * Fast path: exclusive_waiters == 0 && owners < 0xffff -> owners++. Preserves shared_waiters. */
static const BYTE srw_acq_shared_x64[] =
{
    0x48,0x8b,0x01,                           /* mov rax, qword ptr [rcx] */
    0x66,0x85,0xc0,                           /* loop: test ax, ax */
    0x75,0x1c,                                /* jnz slow */
    0x89,0xc2,                                /* mov edx, eax */
    0x81,0xc2,0x00,0x00,0x01,0x00,            /* add edx, 0x00010000 */
    0x72,0x12,                                /* jc slow (owners == 0xffff guard) */
    0x48,0x89,0xc2,                           /* mov rdx, rax */
    0x48,0x81,0xc2,0x00,0x00,0x01,0x00,       /* add rdx, 0x00010000 */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0xe0,                                /* jne loop */
    0xc3,                                     /* ret */
    0xff,0x25,0x06,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip + 6] */
    0x90,0x90,0x90,0x90,0x90,0x90,            /* nop padding */
    0,0,0,0,0,0,0,0,                          /* SRW_ACQ_SH_SLOW_SLOT (+0x30) */
};
#define SRW_ACQ_SH_SLOW_SLOT 0x30

/* RtlReleaseSRWLockShared, rcx = RTL_SRWLOCK *lock.
 * Fast path: !exclusive_held && owners >= 1 && !(owners == 1 && exclusive_waiters != 0) -> owners--. */
static const BYTE srw_rel_shared_x64[] =
{
    0x48,0x8b,0x01,                           /* mov rax, qword ptr [rcx] */
    0xa8,0x01,                                /* loop: test al, 1 */
    0x75,0x25,                                /* jnz slow (held exclusive -> ERR) */
    0xa9,0x00,0x00,0xff,0xff,                 /* test eax, 0xffff0000 */
    0x74,0x1e,                                /* jz slow (owners == 0 -> ERR) */
    0x66,0x85,0xc0,                           /* test ax, ax */
    0x74,0x07,                                /* jz cas (no exclusive waiters) */
    0x3d,0x00,0x00,0x02,0x00,                 /* cmp eax, 0x00020000 */
    0x72,0x12,                                /* jb slow (owners == 1 && excl waiters -> wake) */
    0x48,0x89,0xc2,                           /* cas: mov rdx, rax */
    0x48,0x81,0xea,0x00,0x00,0x01,0x00,       /* sub rdx, 0x00010000 */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0xd8,                                /* jne loop */
    0xc3,                                     /* ret */
    0xff,0x25,0x06,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip + 6] */
    0x90,0x90,0x90,0x90,0x90,0x90,            /* nop padding */
    0,0,0,0,0,0,0,0,                          /* SRW_REL_SH_SLOW_SLOT (+0x38) */
};
#define SRW_REL_SH_SLOW_SLOT 0x38

/* RtlTryAcquireSRWLockShared, rcx = RTL_SRWLOCK *lock.
 * Inline CAS loop matching sync.c when exclusive_waiters == 0 && owners < 0xffff. */
static const BYTE srw_try_shared_x64[] =
{
    0x48,0x8b,0x01,                           /* mov rax, qword ptr [rcx] */
    0x66,0x85,0xc0,                           /* loop: test ax, ax */
    0x75,0x21,                                /* jnz fail */
    0x89,0xc2,                                /* mov edx, eax */
    0x81,0xc2,0x00,0x00,0x01,0x00,            /* add edx, 0x00010000 */
    0x72,0x1a,                                /* jc slow (owners == 0xffff guard) */
    0x48,0x89,0xc2,                           /* mov rdx, rax */
    0x48,0x81,0xc2,0x00,0x00,0x01,0x00,       /* add rdx, 0x00010000 */
    0xf0,0x48,0x0f,0xb1,0x11,                 /* lock cmpxchg qword ptr [rcx], rdx */
    0x75,0xe0,                                /* jne loop */
    0xb8,0x01,0x00,0x00,0x00,                 /* mov eax, 1 */
    0xc3,                                     /* ret */
    0x31,0xc0,                                /* fail: xor eax, eax */
    0xc3,                                     /* ret */
    0xff,0x25,0x06,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip + 6] */
    0x90,0x90,0x90,0x90,0x90,0x90,            /* nop padding */
    0,0,0,0,0,0,0,0,                          /* SRW_TRY_SH_SLOW_SLOT (+0x38) */
};
#define SRW_TRY_SH_SLOW_SLOT 0x38

/* kernelbase TlsSetValue, ecx = index, rdx = value.
 * Fast path: index < 64 writes TEB->TlsSlots[index] directly and returns 1
 * without modifying LastErrorValue (matching Wine kernelbase/thread.c). */
static const BYTE tls_set_x64[] =
{
    0x83,0xf9,0x40,                           /* cmp ecx, 64 */
    0x73,0x11,                                /* jae slow */
    0x89,0xc8,                                /* mov eax, ecx */
    0x65,0x48,0x89,0x14,0xc5,0x80,0x14,0,0,   /* mov qword gs:[1480h + rax*8], rdx */
    0xb8,0x01,0x00,0x00,0x00,                 /* mov eax, 1 */
    0xc3,                                     /* ret */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* slow: jmp qword ptr [rip] */
    0,0,0,0,0,0,0,0,                          /* TLS_SET_SLOT (+0x1c) */
};
#define TLS_SET_SLOT 0x1c

/* Inline 7-byte SSE4.1 rounding stubs for ucrtbase (fit inside X64_FFS_SIZE). */
static const BYTE round_truncf_x64[] = { 0x66,0x0f,0x3a,0x0a,0xc0,0x0b,0xc3 }; /* roundss xmm0, xmm0, 0x0b; ret */
static const BYTE round_floorf_x64[] = { 0x66,0x0f,0x3a,0x0a,0xc0,0x09,0xc3 }; /* roundss xmm0, xmm0, 0x09; ret */
static const BYTE round_ceilf_x64[]  = { 0x66,0x0f,0x3a,0x0a,0xc0,0x0a,0xc3 }; /* roundss xmm0, xmm0, 0x0a; ret */
static const BYTE round_trunc_x64[]  = { 0x66,0x0f,0x3a,0x0b,0xc0,0x0b,0xc3 }; /* roundsd xmm0, xmm0, 0x0b; ret */
static const BYTE round_floor_x64[]  = { 0x66,0x0f,0x3a,0x0b,0xc0,0x09,0xc3 }; /* roundsd xmm0, xmm0, 0x09; ret */
static const BYTE round_ceil_x64[]   = { 0x66,0x0f,0x3a,0x0b,0xc0,0x0a,0xc3 }; /* roundsd xmm0, xmm0, 0x0a; ret */

/* ucrtbase _finite(double x in xmm0): returns 1 if exponent bits < 0x7ff, else 0. */
static const BYTE finite_x64[] =
{
    0x66,0x48,0x0f,0x7e,0xc0,                 /* movq rax, xmm0 */
    0x48,0xc1,0xe8,0x34,                      /* shr rax, 52 */
    0x25,0xff,0x07,0x00,0x00,                 /* and eax, 0x7ff */
    0x3d,0xff,0x07,0x00,0x00,                 /* cmp eax, 0x7ff */
    0x0f,0x95,0xc0,                           /* setne al */
    0x0f,0xb6,0xc0,                           /* movzx eax, al */
    0xc3,                                     /* ret */
};

/* ucrtbase memcpy / memmove (rcx = dst, rdx = src, r8 = size).
 * Overlap-safe fast path up to 1024 bytes using volatile registers only
 * (rax, rcx, rdx, r8, r9, r10, xmm0-xmm3); bulk (>1024B) or backward-overlap
 * (>64B) tail-calls EC slow_slot with original rcx/rdx/r8 intact. */
static const BYTE memcopy_x64[] =
{
    0x49,0x81,0xf8,0x00,0x04,0x00,0x00,       /* cmp r8, 1024 */
    0x0f,0x87,0x49,0x01,0x00,0x00,            /* ja slow */
    0x48,0x89,0xc8,                           /* mov rax, rcx */
    0x49,0x83,0xf8,0x10,                      /* cmp r8, 16 */
    0x0f,0x82,0xe7,0x00,0x00,0x00,            /* jb lt16 */
    0x49,0x83,0xf8,0x20,                      /* cmp r8, 32 */
    0x0f,0x86,0xc6,0x00,0x00,0x00,            /* jbe sz16_32 */
    0x49,0x83,0xf8,0x40,                      /* cmp r8, 64 */
    0x0f,0x86,0x8d,0x00,0x00,0x00,            /* jbe sz33_64 */
    0x49,0x89,0xc9,                           /* mov r9, rcx */
    0x49,0x29,0xd1,                           /* sub r9, rdx */
    0x4d,0x39,0xc1,                           /* cmp r9, r8 */
    0x0f,0x82,0x19,0x01,0x00,0x00,            /* jb slow (dst >= src && dst-src < n) */
    0x49,0xf7,0xd9,                           /* neg r9 */
    0x49,0x83,0xf9,0x40,                      /* cmp r9, 64 */
    0x0f,0x82,0x0c,0x01,0x00,0x00,            /* jb slow (dst < src && src-dst < 64) */
    /* loop64: */
    0xf3,0x0f,0x6f,0x02,                      /* movdqu xmm0, [rdx] */
    0xf3,0x0f,0x6f,0x4a,0x10,                 /* movdqu xmm1, [rdx + 16] */
    0xf3,0x0f,0x6f,0x52,0x20,                 /* movdqu xmm2, [rdx + 32] */
    0xf3,0x0f,0x6f,0x5a,0x30,                 /* movdqu xmm3, [rdx + 48] */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x0f,0x7f,0x49,0x10,                 /* movdqu [rcx + 16], xmm1 */
    0xf3,0x0f,0x7f,0x51,0x20,                 /* movdqu [rcx + 32], xmm2 */
    0xf3,0x0f,0x7f,0x59,0x30,                 /* movdqu [rcx + 48], xmm3 */
    0x48,0x83,0xc2,0x40,                      /* add rdx, 64 */
    0x48,0x83,0xc1,0x40,                      /* add rcx, 64 */
    0x49,0x83,0xe8,0x40,                      /* sub r8, 64 */
    0x49,0x83,0xf8,0x40,                      /* cmp r8, 64 */
    0x77,0xc8,                                /* ja loop64 */
    0xf3,0x42,0x0f,0x6f,0x44,0x02,0xc0,       /* movdqu xmm0, [rdx + r8 - 64] */
    0xf3,0x42,0x0f,0x6f,0x4c,0x02,0xd0,       /* movdqu xmm1, [rdx + r8 - 48] */
    0xf3,0x42,0x0f,0x6f,0x54,0x02,0xe0,       /* movdqu xmm2, [rdx + r8 - 32] */
    0xf3,0x42,0x0f,0x6f,0x5c,0x02,0xf0,       /* movdqu xmm3, [rdx + r8 - 16] */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xc0,       /* movdqu [rcx + r8 - 64], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x4c,0x01,0xd0,       /* movdqu [rcx + r8 - 48], xmm1 */
    0xf3,0x42,0x0f,0x7f,0x54,0x01,0xe0,       /* movdqu [rcx + r8 - 32], xmm2 */
    0xf3,0x42,0x0f,0x7f,0x5c,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm3 */
    0xc3,                                     /* ret */
    /* sz33_64: */
    0xf3,0x0f,0x6f,0x02,                      /* movdqu xmm0, [rdx] */
    0xf3,0x0f,0x6f,0x4a,0x10,                 /* movdqu xmm1, [rdx + 16] */
    0xf3,0x42,0x0f,0x6f,0x54,0x02,0xe0,       /* movdqu xmm2, [rdx + r8 - 32] */
    0xf3,0x42,0x0f,0x6f,0x5c,0x02,0xf0,       /* movdqu xmm3, [rdx + r8 - 16] */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x0f,0x7f,0x49,0x10,                 /* movdqu [rcx + 16], xmm1 */
    0xf3,0x42,0x0f,0x7f,0x54,0x01,0xe0,       /* movdqu [rcx + r8 - 32], xmm2 */
    0xf3,0x42,0x0f,0x7f,0x5c,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm3 */
    0xc3,                                     /* ret */
    /* sz16_32: */
    0xf3,0x0f,0x6f,0x02,                      /* movdqu xmm0, [rdx] */
    0xf3,0x42,0x0f,0x6f,0x4c,0x02,0xf0,       /* movdqu xmm1, [rdx + r8 - 16] */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x4c,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm1 */
    0xc3,                                     /* ret */
    /* lt16: */
    0x41,0x83,0xf8,0x08,                      /* cmp r8d, 8 */
    0x72,0x11,                                /* jb lt8 */
    0x4c,0x8b,0x0a,                           /* mov r9, [rdx] */
    0x4e,0x8b,0x54,0x02,0xf8,                 /* mov r10, [rdx + r8 - 8] */
    0x4c,0x89,0x09,                           /* mov [rcx], r9 */
    0x4e,0x89,0x54,0x01,0xf8,                 /* mov [rcx + r8 - 8], r10 */
    0xc3,                                     /* ret */
    /* lt8: */
    0x41,0x83,0xf8,0x04,                      /* cmp r8d, 4 */
    0x72,0x11,                                /* jb lt4 */
    0x44,0x8b,0x0a,                           /* mov r9d, [rdx] */
    0x46,0x8b,0x54,0x02,0xfc,                 /* mov r10d, [rdx + r8 - 4] */
    0x44,0x89,0x09,                           /* mov [rcx], r9d */
    0x46,0x89,0x54,0x01,0xfc,                 /* mov [rcx + r8 - 4], r10d */
    0xc3,                                     /* ret */
    /* lt4: */
    0x41,0x83,0xf8,0x02,                      /* cmp r8d, 2 */
    0x72,0x15,                                /* jb lt2 */
    0x66,0x44,0x8b,0x0a,                      /* mov r9w, [rdx] */
    0x66,0x46,0x8b,0x54,0x02,0xfe,            /* mov r10w, [rdx + r8 - 2] */
    0x66,0x44,0x89,0x09,                      /* mov [rcx], r9w */
    0x66,0x46,0x89,0x54,0x01,0xfe,            /* mov [rcx + r8 - 2], r10w */
    0xc3,                                     /* ret */
    /* lt2: */
    0x45,0x85,0xc0,                           /* test r8d, r8d */
    0x74,0x06,                                /* jz done */
    0x44,0x8a,0x0a,                           /* mov r9b, [rdx] */
    0x44,0x88,0x09,                           /* mov [rcx], r9b */
    /* done: */
    0xc3,                                     /* ret */
    /* slow: */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* jmp qword ptr [rip] */
    0,0,0,0,0,0,0,0,                          /* MEMCOPY_SLOW_SLOT (+0x15c) */
};
#define MEMCOPY_SLOW_SLOT 0x15c

/* ucrtbase memset (rcx = dst, edx = val, r8 = size). Volatile registers only. */
static const BYTE memset_x64[] =
{
    0x49,0x81,0xf8,0x00,0x04,0x00,0x00,       /* cmp r8, 1024 */
    0x0f,0x87,0xce,0x00,0x00,0x00,            /* ja slow */
    0x48,0x89,0xc8,                           /* mov rax, rcx */
    0x4d,0x85,0xc0,                           /* test r8, r8 */
    0x0f,0x84,0xc1,0x00,0x00,0x00,            /* jz done */
    0x44,0x0f,0xb6,0xca,                      /* movzx r9d, dl */
    0x49,0xba,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, /* movabs r10, 0x0101010101010101 */
    0x4d,0x0f,0xaf,0xca,                      /* imul r9, r10 */
    0x49,0x83,0xf8,0x10,                      /* cmp r8, 16 */
    0x72,0x77,                                /* jb lt16 */
    0x66,0x49,0x0f,0x6e,0xc1,                 /* movq xmm0, r9 */
    0x66,0x0f,0x6c,0xc0,                      /* punpcklqdq xmm0, xmm0 */
    0x49,0x83,0xf8,0x20,                      /* cmp r8, 32 */
    0x76,0x5c,                                /* jbe sz16_32 */
    0x49,0x83,0xf8,0x40,                      /* cmp r8, 64 */
    0x76,0x3e,                                /* jbe sz33_64 */
    /* loop64: */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x0f,0x7f,0x41,0x10,                 /* movdqu [rcx + 16], xmm0 */
    0xf3,0x0f,0x7f,0x41,0x20,                 /* movdqu [rcx + 32], xmm0 */
    0xf3,0x0f,0x7f,0x41,0x30,                 /* movdqu [rcx + 48], xmm0 */
    0x48,0x83,0xc1,0x40,                      /* add rcx, 64 */
    0x49,0x83,0xe8,0x40,                      /* sub r8, 64 */
    0x49,0x83,0xf8,0x40,                      /* cmp r8, 64 */
    0x77,0xdf,                                /* ja loop64 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xc0,       /* movdqu [rcx + r8 - 64], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xd0,       /* movdqu [rcx + r8 - 48], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xe0,       /* movdqu [rcx + r8 - 32], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm0 */
    0xc3,                                     /* ret */
    /* sz33_64: */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x0f,0x7f,0x41,0x10,                 /* movdqu [rcx + 16], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xe0,       /* movdqu [rcx + r8 - 32], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm0 */
    0xc3,                                     /* ret */
    /* sz16_32: */
    0xf3,0x0f,0x7f,0x01,                      /* movdqu [rcx], xmm0 */
    0xf3,0x42,0x0f,0x7f,0x44,0x01,0xf0,       /* movdqu [rcx + r8 - 16], xmm0 */
    0xc3,                                     /* ret */
    /* lt16: */
    0x41,0x83,0xf8,0x08,                      /* cmp r8d, 8 */
    0x72,0x09,                                /* jb lt8 */
    0x4c,0x89,0x09,                           /* mov [rcx], r9 */
    0x4e,0x89,0x4c,0x01,0xf8,                 /* mov [rcx + r8 - 8], r9 */
    0xc3,                                     /* ret */
    /* lt8: */
    0x41,0x83,0xf8,0x04,                      /* cmp r8d, 4 */
    0x72,0x09,                                /* jb lt4 */
    0x44,0x89,0x09,                           /* mov [rcx], r9d */
    0x46,0x89,0x4c,0x01,0xfc,                 /* mov [rcx + r8 - 4], r9d */
    0xc3,                                     /* ret */
    /* lt4: */
    0x41,0x83,0xf8,0x02,                      /* cmp r8d, 2 */
    0x72,0x0b,                                /* jb lt2 */
    0x66,0x44,0x89,0x09,                      /* mov [rcx], r9w */
    0x66,0x46,0x89,0x4c,0x01,0xfe,            /* mov [rcx + r8 - 2], r9w */
    0xc3,                                     /* ret */
    /* lt2: */
    0x44,0x88,0x09,                           /* mov [rcx], r9b */
    /* done: */
    0xc3,                                     /* ret */
    /* slow: */
    0xff,0x25,0x00,0x00,0x00,0x00,            /* jmp qword ptr [rip] */
    0,0,0,0,0,0,0,0,                          /* MEMSET_SLOW_SLOT (+0xe1) */
};
#define MEMSET_SLOW_SLOT 0xe1

/* Byte counts checked against an assembler listing (clang -c, llvm-objdump). */
C_ASSERT( sizeof(cs_enter_x64) == 0x44 && CS_ENTER_SLOT + 8 == sizeof(cs_enter_x64) );
C_ASSERT( sizeof(cs_leave_x64) == 0x4a && CS_LEAVE_SLOW_SLOT + 8 == sizeof(cs_leave_x64) );
C_ASSERT( sizeof(cs_tryenter_x64) == 0x3f );
C_ASSERT( sizeof(tls_get_x64) == 0x2b && TLS_GET_SLOT + 8 == sizeof(tls_get_x64) );
C_ASSERT( sizeof(tid_get_x64) == 9 && sizeof(tid_get_x64) <= X64_FFS_SIZE );
C_ASSERT( sizeof(RTL_SRWLOCK) == 8 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, ready) == 0 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, tsc_shift) == 4 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, offset) == 8 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, last_sync) == 16 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, freq) == 24 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, mul) == 32 );
C_ASSERT( offsetof(struct ios_qpc_x64_state, post_shift) == 40 );
C_ASSERT( sizeof(qpc_x64) == 0xa8 && QPC_SLOW_SLOT + 8 == sizeof(qpc_x64) && sizeof(qpc_x64) <= 0x100 );
C_ASSERT( sizeof(srw_acq_excl_x64) == 0x20 && SRW_ACQ_SLOW_SLOT + 8 == sizeof(srw_acq_excl_x64) && sizeof(srw_acq_excl_x64) <= 0x80 );
C_ASSERT( sizeof(srw_rel_excl_x64) == 0x20 && SRW_REL_SLOW_SLOT + 8 == sizeof(srw_rel_excl_x64) && sizeof(srw_rel_excl_x64) <= 0x80 );
C_ASSERT( sizeof(srw_try_excl_x64) == 0x26 && sizeof(srw_try_excl_x64) <= 0x80 );
C_ASSERT( sizeof(srw_acq_shared_x64) == 0x38 && SRW_ACQ_SH_SLOW_SLOT + 8 == sizeof(srw_acq_shared_x64) && sizeof(srw_acq_shared_x64) <= 0x80 );
C_ASSERT( sizeof(srw_rel_shared_x64) == 0x40 && SRW_REL_SH_SLOW_SLOT + 8 == sizeof(srw_rel_shared_x64) && sizeof(srw_rel_shared_x64) <= 0x80 );
C_ASSERT( sizeof(srw_try_shared_x64) == 0x40 && SRW_TRY_SH_SLOW_SLOT + 8 == sizeof(srw_try_shared_x64) && sizeof(srw_try_shared_x64) <= 0x80 );
C_ASSERT( sizeof(tls_set_x64) == 0x24 && TLS_SET_SLOT + 8 == sizeof(tls_set_x64) && sizeof(tls_set_x64) <= 0x80 );
C_ASSERT( sizeof(round_truncf_x64) == 7 && sizeof(round_floorf_x64) == 7 && sizeof(round_ceilf_x64) == 7 );
C_ASSERT( sizeof(round_trunc_x64) == 7 && sizeof(round_floor_x64) == 7 && sizeof(round_ceil_x64) == 7 );
C_ASSERT( sizeof(finite_x64) == 0x1a && sizeof(finite_x64) <= 0x80 );
C_ASSERT( sizeof(memcopy_x64) == 0x164 && MEMCOPY_SLOW_SLOT + 8 == sizeof(memcopy_x64) && sizeof(memcopy_x64) <= 0x180 );
C_ASSERT( sizeof(memset_x64) == 0xe9 && MEMSET_SLOW_SLOT + 8 == sizeof(memset_x64) && sizeof(memset_x64) <= 0x180 );

/* Read once at startup. Unset means `dflt`; "1" on, anything else off. */
static BOOL flag( const WCHAR *name, BOOL dflt )
{
    UNICODE_STRING nm, val;
    WCHAR buf[8];

    RtlInitUnicodeString( &nm, name );
    val.Buffer = buf; val.Length = 0; val.MaximumLength = sizeof(buf);
    if (RtlQueryEnvironmentVariable_U( NULL, &nm, &val )) return dflt;
    return val.Length && buf[0] == '1';
}

static BOOL x64_fp_in_section( HMODULE module, const void *p, const char *name )
{
    const IMAGE_NT_HEADERS *nt = RtlImageNtHeader( module );
    const IMAGE_SECTION_HEADER *sec;
    ULONG_PTR rva = (const BYTE *)p - (const BYTE *)module;
    unsigned int i;

    if (!nt) return FALSE;
    sec = IMAGE_FIRST_SECTION( nt );
    for (i = 0; i < nt->FileHeader.NumberOfSections; i++, sec++)
        if (!strncmp( (const char *)sec->Name, name, IMAGE_SIZEOF_SHORT_NAME ) &&
            rva >= sec->VirtualAddress && rva < sec->VirtualAddress + sec->Misc.VirtualSize)
            return TRUE;
    return FALSE;
}

/* The export's own address (no forwarders, no EC redirection): what an x64
 * importer is bound to. NULL unless it is an unmodified FFS. */
static BYTE *x64_fp_find_ffs( HMODULE module, const char *name, void **ec_target )
{
    const IMAGE_EXPORT_DIRECTORY *exp;
    const DWORD *names, *functions;
    const WORD *ordinals;
    ULONG size;
    DWORD i;

    if (!module) return NULL;
    if (!(exp = RtlImageDirectoryEntryToData( module, TRUE, IMAGE_DIRECTORY_ENTRY_EXPORT, &size ))) return NULL;
    names = (const DWORD *)((const BYTE *)module + exp->AddressOfNames);
    ordinals = (const WORD *)((const BYTE *)module + exp->AddressOfNameOrdinals);
    functions = (const DWORD *)((const BYTE *)module + exp->AddressOfFunctions);
    for (i = 0; i < exp->NumberOfNames; i++)
    {
        BYTE *ffs;
        DWORD rva;
        LONG rel;

        if (strcmp( (const char *)module + names[i], name )) continue;
        if (ordinals[i] >= exp->NumberOfFunctions) return NULL;
        rva = functions[ordinals[i]];
        if (rva >= (const BYTE *)exp - (const BYTE *)module &&
            rva < (const BYTE *)exp - (const BYTE *)module + size)
        {
            ERR( "[cs-x64] %s is a forwarder, not patched\n", name );
            return NULL;
        }
        ffs = (BYTE *)module + rva;
        if (!x64_fp_in_section( module, ffs, ".hexpthk" ) || memcmp( ffs, x64_ffs_prefix, sizeof(x64_ffs_prefix) ))
        {
            ERR( "[cs-x64] %s at %p is not the linker's x64 entry (%02x %02x %02x %02x %02x %02x): "
                 "already hooked? not patched\n", name, ffs, ffs[0], ffs[1], ffs[2], ffs[3], ffs[4], ffs[5] );
            return NULL;
        }
        memcpy( &rel, ffs + 10, sizeof(rel) );
        *ec_target = ffs + X64_FFS_SIZE + rel;
        if (!x64_fp_in_section( module, *ec_target, ".text" ))
        {
            ERR( "[cs-x64] %s: FFS target %p is not in .text, not patched\n", name, *ec_target );
            return NULL;
        }
        return ffs;
    }
    return NULL;
}

/* Overwrite an FFS in place with a short x64 routine (<= X64_FFS_SIZE bytes, padded with int3). */
static BOOL x64_fp_write_inline( BYTE *ffs, const BYTE *stub, SIZE_T len )
{
    BYTE code[X64_FFS_SIZE];
    void *addr = ffs;
    SIZE_T size = X64_FFS_SIZE;
    ULONG old, tmp;
    NTSTATUS status;

    if (len > sizeof(code)) return FALSE;
    memset( code, 0xcc, sizeof(code) );
    memcpy( code, stub, len );
    if ((status = NtProtectVirtualMemory( GetCurrentProcess(), &addr, &size, PAGE_EXECUTE_READWRITE, &old )))
    {
        ERR( "[cs-x64] protect %p -> rwx failed %lx\n", ffs, status );
        return FALSE;
    }
    memcpy( ffs, code, sizeof(code) );
    addr = ffs; size = X64_FFS_SIZE;
    NtProtectVirtualMemory( GetCurrentProcess(), &addr, &size, old, &tmp );  /* iOS: syncs the pool copy */
    NtFlushInstructionCache( GetCurrentProcess(), ffs, X64_FFS_SIZE );      /* the emulator drops its blocks */
    return TRUE;
}

/* Overwrite an FFS with `jmp qword ptr [rip+0]; dq stub` (14 bytes, the FFS's size). */
static BOOL x64_fp_redirect( BYTE *ffs, const void *stub )
{
    BYTE code[X64_FFS_SIZE] = { 0xff, 0x25, 0, 0, 0, 0 };

    memcpy( code + 6, &stub, sizeof(stub) );
    return x64_fp_write_inline( ffs, code, sizeof(code) );
}

/* `slot`: offset of the 8-byte address after a `jmp [rip]`. */
static void x64_fp_fill_slot( BYTE *stub, unsigned int slot, void *target )
{
    memcpy( stub + slot, &target, sizeof(target) );
}

static void *x64_fp_k32_thunk_target( const char *name )
{
    HMODULE kernel32 = NULL;
    UNICODE_STRING us;
    const IMAGE_EXPORT_DIRECTORY *exp;
    const DWORD *names, *functions;
    const WORD *ordinals;
    ULONG size;
    DWORD i;

    RtlInitUnicodeString( &us, L"kernel32.dll" );
    LdrGetDllHandle( NULL, 0, &us, &kernel32 );
    if (!kernel32) return NULL;
    if (!(exp = RtlImageDirectoryEntryToData( kernel32, TRUE, IMAGE_DIRECTORY_ENTRY_EXPORT, &size ))) return NULL;
    names = (const DWORD *)((const BYTE *)kernel32 + exp->AddressOfNames);
    ordinals = (const WORD *)((const BYTE *)kernel32 + exp->AddressOfNameOrdinals);
    functions = (const DWORD *)((const BYTE *)kernel32 + exp->AddressOfFunctions);
    for (i = 0; i < exp->NumberOfNames; i++)
    {
        const BYTE *k32;
        DWORD rva;

        if (strcmp( (const char *)kernel32 + names[i], name )) continue;
        if (ordinals[i] >= exp->NumberOfFunctions) return NULL;
        rva = functions[ordinals[i]];
        if (rva >= (const BYTE *)exp - (const BYTE *)kernel32 &&
            rva < (const BYTE *)exp - (const BYTE *)kernel32 + size)
            return NULL;
        k32 = (const BYTE *)kernel32 + rva;
        if (k32[0] == 0xff && k32[1] == 0x25)
        {
            LONG rel;
            memcpy( &rel, k32 + 2, sizeof(rel) );
            return *(void **)(k32 + 6 + rel);
        }
        return NULL;
    }
    return NULL;
}

static void madeira_x64_fastpath_install(void)
{
    /* x64 fast path for EnterCriticalSection/LeaveCriticalSection/TryEnterCriticalSection.
     * Default on. An uncontended or recursive critical section is taken and released inside the
     * x64 JIT code instead of a round trip into native ntdll; contention still goes to Wine's
     * code. 0: restore the ARM64EC round trip. Read when a 64-bit program starts. */
    BOOL cs = flag( L"MADEIRA_CS_X64", TRUE );
    /* x64 fast path for TlsGetValue / TlsSetValue (kernelbase). Default on. 1 (or unset): a TLS
     * index below 64 is read/written in the x64 JIT code, without a round trip into native code. 0: restore the ARM64EC round trip. Read when a 64-bit program starts. */
    BOOL tls = flag( L"MADEIRA_TLS_X64", TRUE );
    /* x64 fast path for hot ucrtbase leaf exports (memcpy/memmove/memset <=1024B, _finite,
     * truncf/floorf/ceilf/trunc/floor/ceil). Default on. 0: restore ARM64EC round trips. */
    BOOL crt = flag( L"MADEIRA_CRT_X64", TRUE );
    /* x64 fast path for GetCurrentThreadId (kernel32 and kernelbase). Default on.
     * 0: restore the ARM64EC round trip. Read when a 64-bit program starts. */
    BOOL tid = flag( L"MADEIRA_TID_X64", TRUE );
    /* x64 fast path for RtlQueryPerformanceCounter / QueryPerformanceCounter. Default on.
     * Computes QPC ticks inline from rdtscp + calibrated 24 MHz offset within 1s sync windows;
     * 0: restore the ARM64EC round trip. Read when a 64-bit program starts. */
    BOOL qpc = flag( L"MADEIRA_QPC_X64", TRUE );
    /* x64 fast path for exclusive and shared SRW locks (RtlAcquire/Release/TryAcquireSRWLock{Exclusive,Shared},
     * also covering kernel32/kernelbase forwarders). Default on (automatically disabled when MADEIRA_SYNC_LEAN=0
     * so SRW ring history stays intact). 0: restore the ARM64EC round trip. Read when a 64-bit program starts. */
    BOOL srw_req = flag( L"MADEIRA_SRW_X64", TRUE );
    BOOL sync_lean = flag( L"MADEIRA_SYNC_LEAN", TRUE );
    BOOL srw = sync_lean && srw_req;
    BYTE *enter_ffs = NULL, *leave_ffs = NULL, *try_ffs = NULL, *unwait_ffs = NULL, *tls_ffs = NULL, *tls_set_ffs = NULL;
    BYTE *qpc_ffs = NULL, *srw_acq_ffs = NULL, *srw_rel_ffs = NULL, *srw_try_ffs = NULL;
    BYTE *srw_acq_sh_ffs = NULL, *srw_rel_sh_ffs = NULL, *srw_try_sh_ffs = NULL;
    BYTE *memcpy_ffs = NULL, *memmove_ffs = NULL, *memset_ffs = NULL, *finite_ffs = NULL;
    BYTE *truncf_ffs = NULL, *floorf_ffs = NULL, *ceilf_ffs = NULL;
    BYTE *trunc_ffs = NULL, *floor_ffs = NULL, *ceil_ffs = NULL;
    void *enter_ec = NULL, *leave_ec = NULL, *try_ec = NULL, *unwait_ec = NULL, *tls_ec = NULL, *tls_set_ec = NULL;
    void *qpc_ec = NULL, *srw_acq_ec = NULL, *srw_rel_ec = NULL, *srw_try_ec = NULL;
    void *srw_acq_sh_ec = NULL, *srw_rel_sh_ec = NULL, *srw_try_sh_ec = NULL;
    void *memcpy_ec = NULL, *memmove_ec = NULL, *memset_ec = NULL, *unused_crt_ec = NULL;
    BYTE *page = NULL;
    SIZE_T size = 0x1000;
    ULONG old;
    HMODULE ntdll = NULL, kernelbase = NULL, kernel32 = NULL, ucrtbase = NULL;
    UNICODE_STRING us;

    if (srw_req && !sync_lean)
        ERR( "[srw-x64] v1 skipped: MADEIRA_SYNC_LEAN=0 keeps SRW history ring active\n" );

    if (tid)
    {
        BYTE *k32_ffs = NULL, *kbase_ffs = NULL;
        void *unused_ec = NULL;
        BOOL k32_ok = FALSE, kbase_ok = FALSE;

        RtlInitUnicodeString( &us, L"kernel32.dll" );
        LdrGetDllHandle( NULL, 0, &us, &kernel32 );
        if ((k32_ffs = x64_fp_find_ffs( kernel32, "GetCurrentThreadId", &unused_ec )))
            k32_ok = x64_fp_write_inline( k32_ffs, tid_get_x64, sizeof(tid_get_x64) );

        RtlInitUnicodeString( &us, L"kernelbase.dll" );
        LdrGetDllHandle( NULL, 0, &us, &kernelbase );
        if ((kbase_ffs = x64_fp_find_ffs( kernelbase, "GetCurrentThreadId", &unused_ec )))
            kbase_ok = x64_fp_write_inline( kbase_ffs, tid_get_x64, sizeof(tid_get_x64) );

        ERR( "[tid-x64] v1 k32=%p(%s) kbase=%p(%s)\n",
             k32_ffs, k32_ok ? "patched" : "skipped",
             kbase_ffs, kbase_ok ? "patched" : "skipped" );
    }

    if (!cs && !tls && !qpc && !srw && !crt) return;

    RtlInitUnicodeString( &us, L"ntdll.dll" );
    LdrGetDllHandle( NULL, 0, &us, &ntdll );
    if (cs)
    {
        enter_ffs  = x64_fp_find_ffs( ntdll, "RtlEnterCriticalSection", &enter_ec );
        leave_ffs  = x64_fp_find_ffs( ntdll, "RtlLeaveCriticalSection", &leave_ec );
        try_ffs    = x64_fp_find_ffs( ntdll, "RtlTryEnterCriticalSection", &try_ec );
        unwait_ffs = x64_fp_find_ffs( ntdll, "RtlpUnWaitCriticalSection", &unwait_ec );
        /* All or nothing, so the log line describes one state. */
        if (!enter_ffs || !leave_ffs || !try_ffs || !unwait_ffs)
        {
            ERR( "[cs-x64] v1 not installed: enter=%p leave=%p try=%p unwait=%p\n",
                 enter_ffs, leave_ffs, try_ffs, unwait_ffs );
            cs = FALSE;
        }
    }
    if (tls)
    {
        RtlInitUnicodeString( &us, L"kernelbase.dll" );
        LdrGetDllHandle( NULL, 0, &us, &kernelbase );
        if (!(tls_ffs = x64_fp_find_ffs( kernelbase, "TlsGetValue", &tls_ec )))
        {
            ERR( "[tls-x64] v1 not installed: kernelbase=%p\n", kernelbase );
            tls = FALSE;
        }
        else
        {
            tls_set_ffs = x64_fp_find_ffs( kernelbase, "TlsSetValue", &tls_set_ec );
        }
    }
    if (crt)
    {
        RtlInitUnicodeString( &us, L"ucrtbase.dll" );
        LdrGetDllHandle( NULL, 0, &us, &ucrtbase );
        if (!ucrtbase)
        {
            ERR( "[crt-x64] v1 skipped: ucrtbase.dll not loaded\n" );
            crt = FALSE;
        }
        else
        {
            memcpy_ffs  = x64_fp_find_ffs( ucrtbase, "memcpy", &memcpy_ec );
            memmove_ffs = x64_fp_find_ffs( ucrtbase, "memmove", &memmove_ec );
            memset_ffs  = x64_fp_find_ffs( ucrtbase, "memset", &memset_ec );
            finite_ffs  = x64_fp_find_ffs( ucrtbase, "_finite", &unused_crt_ec );
            truncf_ffs  = x64_fp_find_ffs( ucrtbase, "truncf", &unused_crt_ec );
            floorf_ffs  = x64_fp_find_ffs( ucrtbase, "floorf", &unused_crt_ec );
            ceilf_ffs   = x64_fp_find_ffs( ucrtbase, "ceilf", &unused_crt_ec );
            trunc_ffs   = x64_fp_find_ffs( ucrtbase, "trunc", &unused_crt_ec );
            floor_ffs   = x64_fp_find_ffs( ucrtbase, "floor", &unused_crt_ec );
            ceil_ffs    = x64_fp_find_ffs( ucrtbase, "ceil", &unused_crt_ec );
        }
    }
    if (qpc)
    {
        if (!(qpc_ffs = x64_fp_find_ffs( ntdll, "RtlQueryPerformanceCounter", &qpc_ec )))
        {
            ERR( "[qpc-x64] v1 not installed: ntdll=%p\n", ntdll );
            qpc = FALSE;
        }
    }
    if (srw)
    {
        srw_acq_ffs    = x64_fp_find_ffs( ntdll, "RtlAcquireSRWLockExclusive", &srw_acq_ec );
        srw_rel_ffs    = x64_fp_find_ffs( ntdll, "RtlReleaseSRWLockExclusive", &srw_rel_ec );
        srw_try_ffs    = x64_fp_find_ffs( ntdll, "RtlTryAcquireSRWLockExclusive", &srw_try_ec );
        srw_acq_sh_ffs = x64_fp_find_ffs( ntdll, "RtlAcquireSRWLockShared", &srw_acq_sh_ec );
        srw_rel_sh_ffs = x64_fp_find_ffs( ntdll, "RtlReleaseSRWLockShared", &srw_rel_sh_ec );
        srw_try_sh_ffs = x64_fp_find_ffs( ntdll, "RtlTryAcquireSRWLockShared", &srw_try_sh_ec );
        if (!srw_acq_ffs || !srw_rel_ffs || !srw_try_ffs ||
            !srw_acq_sh_ffs || !srw_rel_sh_ffs || !srw_try_sh_ffs)
        {
            ERR( "[srw-x64] v1 not installed: acq=%p rel=%p try=%p acq_sh=%p rel_sh=%p try_sh=%p\n",
                 srw_acq_ffs, srw_rel_ffs, srw_try_ffs,
                 srw_acq_sh_ffs, srw_rel_sh_ffs, srw_try_sh_ffs );
            srw = FALSE;
        }
    }
    if (!cs && !tls && !qpc && !srw && !crt) return;

    if (NtAllocateVirtualMemory( GetCurrentProcess(), (void **)&page, 0, &size,
                                 MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE ))
    {
        ERR( "[cs-x64] v1 not installed: no memory for the stubs\n" );
        return;
    }
    memset( page, 0xcc, size );
    memcpy( page + 0x000, cs_enter_x64, sizeof(cs_enter_x64) );
    x64_fp_fill_slot( page + 0x000, CS_ENTER_SLOT, enter_ec );
    memcpy( page + 0x080, cs_leave_x64, sizeof(cs_leave_x64) );
    x64_fp_fill_slot( page + 0x080, CS_LEAVE_WAKE_SLOT, unwait_ec );
    x64_fp_fill_slot( page + 0x080, CS_LEAVE_SLOW_SLOT, leave_ec );
    memcpy( page + 0x100, cs_tryenter_x64, sizeof(cs_tryenter_x64) );
    memcpy( page + 0x180, tls_get_x64, sizeof(tls_get_x64) );
    x64_fp_fill_slot( page + 0x180, TLS_GET_SLOT, tls_ec );
    memcpy( page + 0x200, qpc_x64, sizeof(qpc_x64) );
    x64_fp_fill_slot( page + 0x200, QPC_STATE_SLOT, &ios_qpc_x64 );
    x64_fp_fill_slot( page + 0x200, QPC_SLOW_SLOT, qpc_ec );
    memcpy( page + 0x300, srw_acq_excl_x64, sizeof(srw_acq_excl_x64) );
    x64_fp_fill_slot( page + 0x300, SRW_ACQ_SLOW_SLOT, srw_acq_ec );
    memcpy( page + 0x380, srw_rel_excl_x64, sizeof(srw_rel_excl_x64) );
    x64_fp_fill_slot( page + 0x380, SRW_REL_SLOW_SLOT, srw_rel_ec );
    memcpy( page + 0x400, srw_try_excl_x64, sizeof(srw_try_excl_x64) );
    memcpy( page + 0x480, srw_acq_shared_x64, sizeof(srw_acq_shared_x64) );
    x64_fp_fill_slot( page + 0x480, SRW_ACQ_SH_SLOW_SLOT, srw_acq_sh_ec );
    memcpy( page + 0x500, srw_rel_shared_x64, sizeof(srw_rel_shared_x64) );
    x64_fp_fill_slot( page + 0x500, SRW_REL_SH_SLOW_SLOT, srw_rel_sh_ec );
    memcpy( page + 0x580, srw_try_shared_x64, sizeof(srw_try_shared_x64) );
    x64_fp_fill_slot( page + 0x580, SRW_TRY_SH_SLOW_SLOT, srw_try_sh_ec );
    if (tls_set_ffs)
    {
        memcpy( page + 0x600, tls_set_x64, sizeof(tls_set_x64) );
        x64_fp_fill_slot( page + 0x600, TLS_SET_SLOT, tls_set_ec );
    }
    if (crt)
    {
        if (finite_ffs) memcpy( page + 0x680, finite_x64, sizeof(finite_x64) );
        if (memcpy_ffs)
        {
            memcpy( page + 0x700, memcopy_x64, sizeof(memcopy_x64) );
            x64_fp_fill_slot( page + 0x700, MEMCOPY_SLOW_SLOT, memcpy_ec );
        }
        if (memmove_ffs)
        {
            memcpy( page + 0x880, memcopy_x64, sizeof(memcopy_x64) );
            x64_fp_fill_slot( page + 0x880, MEMCOPY_SLOW_SLOT, memmove_ec );
        }
        if (memset_ffs)
        {
            memcpy( page + 0xa00, memset_x64, sizeof(memset_x64) );
            x64_fp_fill_slot( page + 0xa00, MEMSET_SLOW_SLOT, memset_ec );
        }
    }
    NtProtectVirtualMemory( GetCurrentProcess(), (void **)&page, &size, PAGE_EXECUTE_READ, &old );
    NtFlushInstructionCache( GetCurrentProcess(), page, size );

    if (cs)
    {
        /* Leave and TryEnter first: an Enter that took the new path must never meet the old Leave
         * (both protocols are the same, so this is belt and braces; no x64 code runs yet). */
        BOOL ok = x64_fp_redirect( leave_ffs, page + 0x080 ) &&
                  x64_fp_redirect( try_ffs, page + 0x100 ) &&
                  x64_fp_redirect( enter_ffs, page + 0x000 );
        ERR( "[cs-x64] v1 %s enter=%p->%p leave=%p->%p try=%p->%p (ec %p %p %p unwait %p) stubs=%p\n",
             ok ? "installed" : "PARTIAL", enter_ffs, page, leave_ffs, page + 0x80, try_ffs, page + 0x100,
             enter_ec, leave_ec, try_ec, unwait_ec, page );
    }
    if (tls)
    {
        BOOL ok = x64_fp_redirect( tls_ffs, page + 0x180 );
        void *k32_thunk_target = x64_fp_k32_thunk_target( "TlsGetValue" );
        BOOL set_ok = tls_set_ffs ? x64_fp_redirect( tls_set_ffs, page + 0x600 ) : FALSE;
        void *k32_set_target = x64_fp_k32_thunk_target( "TlsSetValue" );
        ERR( "[tls-x64] v1 %s TlsGetValue=%p->%p (ec %p, k32 %p %s) TlsSetValue=%p->%p (%s, k32 %p %s)\n",
             ok ? "installed" : "FAILED", tls_ffs, page + 0x180, tls_ec, k32_thunk_target,
             k32_thunk_target == tls_ffs ? "covered" : "NOT covered",
             tls_set_ffs, page + 0x600, set_ok ? "patched" : "skipped", k32_set_target,
             (tls_set_ffs && k32_set_target == tls_set_ffs) ? "covered" : "NOT covered" );
    }
    if (crt)
    {
        BOOL mc_ok = memcpy_ffs ? x64_fp_redirect( memcpy_ffs, page + 0x700 ) : FALSE;
        BOOL mm_ok = memmove_ffs ? x64_fp_redirect( memmove_ffs, page + 0x880 ) : FALSE;
        BOOL ms_ok = memset_ffs ? x64_fp_redirect( memset_ffs, page + 0xa00 ) : FALSE;
        BOOL fn_ok = finite_ffs ? x64_fp_redirect( finite_ffs, page + 0x680 ) : FALSE;
        BOOL tf_ok = truncf_ffs ? x64_fp_write_inline( truncf_ffs, round_truncf_x64, sizeof(round_truncf_x64) ) : FALSE;
        BOOL ff_ok = floorf_ffs ? x64_fp_write_inline( floorf_ffs, round_floorf_x64, sizeof(round_floorf_x64) ) : FALSE;
        BOOL cf_ok = ceilf_ffs  ? x64_fp_write_inline( ceilf_ffs,  round_ceilf_x64,  sizeof(round_ceilf_x64) ) : FALSE;
        BOOL td_ok = trunc_ffs  ? x64_fp_write_inline( trunc_ffs,  round_trunc_x64,  sizeof(round_trunc_x64) ) : FALSE;
        BOOL fd_ok = floor_ffs  ? x64_fp_write_inline( floor_ffs,  round_floor_x64,  sizeof(round_floor_x64) ) : FALSE;
        BOOL cd_ok = ceil_ffs   ? x64_fp_write_inline( ceil_ffs,   round_ceil_x64,   sizeof(round_ceil_x64) ) : FALSE;
        ERR( "[crt-x64] v1 installed ucrtbase=%p memcpy=%s memmove=%s memset=%s _finite=%s "
             "round(tf/ff/cf/t/f/c)=%d/%d/%d/%d/%d/%d\n",
             ucrtbase,
             mc_ok ? "ok" : "skip", mm_ok ? "ok" : "skip", ms_ok ? "ok" : "skip", fn_ok ? "ok" : "skip",
             tf_ok ? 1 : 0, ff_ok ? 1 : 0, cf_ok ? 1 : 0, td_ok ? 1 : 0, fd_ok ? 1 : 0, cd_ok ? 1 : 0 );
    }
    if (qpc)
    {
        BOOL ok = x64_fp_redirect( qpc_ffs, page + 0x200 );
        void *k32_thunk_target = x64_fp_k32_thunk_target( "QueryPerformanceCounter" );
        ERR( "[qpc-x64] v1 %s RtlQueryPerformanceCounter=%p->%p (ec %p state %p); kernel32 thunk -> %p (%s)\n",
             ok ? "installed" : "FAILED", qpc_ffs, page + 0x200, qpc_ec, &ios_qpc_x64, k32_thunk_target,
             k32_thunk_target == qpc_ffs ? "covered" : "NOT covered: kernel32 thunk mismatch" );
    }
    if (srw)
    {
        BOOL ok = x64_fp_redirect( srw_acq_ffs, page + 0x300 ) &&
                  x64_fp_redirect( srw_rel_ffs, page + 0x380 ) &&
                  x64_fp_redirect( srw_try_ffs, page + 0x400 ) &&
                  x64_fp_redirect( srw_acq_sh_ffs, page + 0x480 ) &&
                  x64_fp_redirect( srw_rel_sh_ffs, page + 0x500 ) &&
                  x64_fp_redirect( srw_try_sh_ffs, page + 0x580 );
        ERR( "[srw-x64] v1 %s acq=%p->%p rel=%p->%p try=%p->%p acq_sh=%p->%p rel_sh=%p->%p try_sh=%p->%p (ec %p %p %p / %p %p %p) stubs=%p\n",
             ok ? "installed" : "PARTIAL", srw_acq_ffs, page + 0x300, srw_rel_ffs, page + 0x380,
             srw_try_ffs, page + 0x400, srw_acq_sh_ffs, page + 0x480, srw_rel_sh_ffs, page + 0x500,
             srw_try_sh_ffs, page + 0x580, srw_acq_ec, srw_rel_ec, srw_try_ec,
             srw_acq_sh_ec, srw_rel_sh_ec, srw_try_sh_ec, page );
    }
}
