//! Clean-room Rust surgical recompilation of RAGE's hottest core runtime
//! helpers (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `RAGE_SetTlsBitsetPlaneFlags` (`+0x12ec180`, 3,423 xrefs): collapses 4
//!   nested calls + duplicated `RAGE_GetArrayElementPtr` into 1 leaf.
//! - `RAGE_PushAndCopyFivePlaneBitset` (`+0x1c86590`, 2,075 xrefs): collapses
//!   5 redundant array lookups + `VZEROUPPER` calls into 1 lookup + 5 384B copies.
//! - `RAGE_ClearFivePlaneBitsetArray` (`+0x1c864b0`, 1,299 xrefs): collapses
//!   5 array lookups + 5 `memset(0x180)` calls into 1 `write_bytes(0x780)`.
//! - `RAGE_SetTlsSecondaryBitsetFlags` (`+0x12ec470`, 865 xrefs): inlines
//!   `tls[+0x128]` load + 6 bitmask updates directly.
//! - `RAGE_CopyCStringBounded` (`+0x4dac8f0`, 506 xrefs): hoists `*src_ptr`
//!   load and null check outside the per-byte copy loop.
//! - `PED_FindActiveTaskInTree` (`+0x4f3ea40`, 1,633 xrefs) &
//!   `AI_SearchTaskTreeDfsByType` (`+0x4f3eaa0`): inlines active-task bitset
//!   check + fast zero-stack linear chain DFS.
//! - `ANIM_CheckClipStateActiveDispatch` (`+0x4f97ea0`, 860 xrefs) &
//!   `ANIM_CheckClipStateActiveBase` (`+0x4f97ff0`, 638 xrefs): devirtualizes
//!   base clip checks and eliminates duplicate `vtable[+0x28]`/`[+0x20]` call.
//! - `RAGE_UnlinkPoolListNode` (`+0x50cb0e0`, 3,633 xrefs) &
//!   `RAGE_AddWeakRefNodeToObject` (`+0x50caf90`, 838 xrefs): eliminates 64-bit
//!   hardware `DIV` (`(idx * stride) / stride == idx`), calls Rust CS lock/unlock
//!   directly, and adds `spin_loop()` on ABA CAS loops.

use std::sync::atomic::{
    AtomicU8, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::{FunctionTarget, RecompStatus};

pub const SET_TLS_BITSET_PLANE_FLAGS_RVA: usize = 0x12e_c180;
pub const PUSH_AND_COPY_FIVE_PLANE_BITSET_RVA: usize = 0x1c8_6590;
pub const CLEAR_FIVE_PLANE_BITSET_ARRAY_RVA: usize = 0x1c8_64b0;
pub const SET_TLS_SECONDARY_BITSET_FLAGS_RVA: usize = 0x12e_c470;
pub const COPY_CSTRING_BOUNDED_RVA: usize = 0x4da_c8f0;
pub const PED_FIND_ACTIVE_TASK_IN_TREE_RVA: usize = 0x4f3_ea40;
pub const AI_SEARCH_TASK_TREE_DFS_RVA: usize = 0x4f3_eaa0;
pub const ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA: usize = 0x4f9_7ea0;
pub const ANIM_CHECK_CLIP_ACTIVE_BASE_RVA: usize = 0x4f9_7ff0;
pub const UNLINK_POOL_LIST_NODE_RVA: usize = 0x50c_b0e0;
pub const ADD_WEAK_REF_NODE_TO_OBJECT_RVA: usize = 0x50c_af90;
pub const POOL_GET_HANDLE_SLOT_PTR_RVA: usize = 0x4da_2450;
pub const FW_EXTENSION_LIST_GET_RVA: usize = 0x4e8_f440;
pub const STREAM_FLUSH_DEFERRED_LIST_RVA: usize = 0x520_5220;

const STREAM_FLUSH_CS_RVA: usize = 0x91f_9470;
const STREAM_FLUSH_ITER_CNT_RVA: usize = 0x924_7e38;
const STREAM_FLUSH_FREE_CNT_RVA: usize = 0x924_7e3c;
const STREAM_FLUSH_MASK_RVA: usize = 0x924_7e40;
const STREAM_FLUSH_ITEM_PREP_RVA: usize = 0x4f5_4cd0;
const STREAM_FLUSH_ITEM_ENQUEUE_RVA: usize = 0x520_5340;
const STREAM_FLUSH_ITEM_FREE_RVA: usize = 0x034_c5a0;

const TLS_BITSET_CTX_OFFSET: usize = 0x128;
const PLANE_GUARD_MASKS_RVA: usize = 0x764_a8c0;
const PUSH_BITSET_FRAME_RVA: usize = 0x258_d750;
const ENGINE_ALLOC_RVA: usize = 0x4d9_c140;
const ENGINE_FREE_RVA: usize = 0x4d9_c130;
const ACTIVE_TASK_BANK_RVA: usize = 0x7c3_4258;
const ACTIVE_TASK_BITSET_RVA: usize = 0xa95_5010;
const ANIM_CLIP_ID_CHECK_RVA: usize = 0x4f9_82e0;
const ANIM_DEFAULT_END_TIME_FN_RVA: usize = 0x5ea_6300;
const ANIM_GET_FIELD_FC_FN_RVA: usize = 0x522_fbd0;
const ANIM_GET_ZERO_FN_RVA: usize = 0x4e5_9bb0;
const ANIM_GET_ONE_FN_RVA: usize = 0x093_cd00;
const WEAK_REF_CS_RVA: usize = 0xabb_f350;
const WEAK_REF_POOL_PTR_RVA: usize = 0xabb_f370;
const POOL_PIN_PAGES_RVA: usize = 0x004_c030;
const POOL_UNPIN_PAGES_RVA: usize = 0x018_9080;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

pub(crate) const SET_TLS_BITSET_PLANE_FLAGS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28,
    0x44, 0x89, 0xc3, 0x89,
];

pub(crate) const PUSH_AND_COPY_FIVE_PLANE_BITSET_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x58,
];

pub(crate) const CLEAR_FIVE_PLANE_BITSET_ARRAY_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x36, 0x5d, 0x66, 0xff, 0x48, 0x89,
    0xc6, 0x48, 0x8b, 0x80,
];

pub(crate) const SET_TLS_SECONDARY_BITSET_FLAGS_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0xe8, 0x94, 0xfd, 0xff, 0xff,
    0x48, 0x89, 0xc1, 0x89,
];

pub(crate) const COPY_CSTRING_BOUNDED_PROLOGUE: &[u8] = &[
    0x48, 0x89, 0xc8, 0x49, 0xff, 0xc8, 0x74, 0x2f, 0x45, 0x31, 0xc9, 0x48,
    0x89, 0xc1, 0x66, 0x90,
];

pub(crate) const PED_FIND_ACTIVE_TASK_IN_TREE_PROLOGUE: &[u8] = &[
    0x44, 0x8b, 0x41, 0x10, 0x41, 0x83, 0xf8, 0xff, 0x0f, 0x85, 0x12, 0x00,
    0x00, 0x00, 0x31, 0xc0,
];

pub(crate) const AI_SEARCH_TASK_TREE_DFS_PROLOGUE: &[u8] = &[
    0x48, 0x81, 0xec, 0x08, 0x01, 0x00, 0x00, 0x48, 0x89, 0xd0, 0x8b, 0x92,
    0xd0, 0x00, 0x00, 0x00,
];

pub(crate) const ANIM_CHECK_CLIP_ACTIVE_DISPATCH_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0xc5, 0xf8, 0x29, 0x74, 0x24,
    0x20, 0x48, 0x8b, 0x01,
];

pub(crate) const ANIM_CHECK_CLIP_ACTIVE_BASE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0xc5, 0xf8, 0x29, 0x74, 0x24,
    0x20, 0xf6, 0x41, 0x1c,
];

pub(crate) const UNLINK_POOL_LIST_NODE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28,
];

pub(crate) const ADD_WEAK_REF_NODE_TO_OBJECT_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x48, 0x8d,
    0x0d, 0xaf, 0x43, 0xaf,
];

pub(crate) const POOL_GET_HANDLE_SLOT_PTR_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0xe8, 0x47, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00,
    0x48, 0x83, 0xc4, 0x28, 0xc3,
];

pub(crate) const FW_EXTENSION_LIST_GET_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xd6, 0x48, 0x89, 0xcf,
    0xe8, 0x3f, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x1f, 0x48, 0x85, 0xdb, 0x0f,
];

pub(crate) const STREAM_FLUSH_DEFERRED_LIST_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x8a, 0x82, 0xdc, 0xa6, 0x1d, 0x00, 0x48, 0x89,
];

// ---------------------------------------------------------------------------
// 1. Five-plane TLS bitset helpers (`+0x12ec180`, `+0x1c86590`, `+0x1c864b0`, `+0x12ec470`).

#[inline(always)]
unsafe fn tls_bitset_ctx() -> *mut u8 {
    // SAFETY: verified against `RAGE_GetTlsBitsetStackContext` (`+0x12ec210`).
    unsafe {
        let tls = super::sync::current_title_tls_block();
        (tls.add(TLS_BITSET_CTX_OFFSET) as *const *mut u8).read()
    }
}

#[inline(always)]
unsafe fn top_bitset_frame(ctx: *mut u8) -> *mut u8 {
    // SAFETY: verified against `RAGE_GetTopBitsetStackFrame` (`+0x12ec1f0`).
    unsafe {
        let cnt = (ctx.add(0x3c) as *const u32).read().wrapping_sub(1);
        let arr = (ctx.add(0x40) as *const *const *mut u8).read();
        arr.add(cnt as usize).read()
    }
}

#[inline(always)]
unsafe fn frame_bitset_element(frame: *mut u8) -> *mut u8 {
    // SAFETY: verified against `RAGE_GetArrayElementPtr` (`+0x4f2e340`).
    unsafe {
        let outer = (frame.add(0x80) as *const *const u8).read();
        let idx = (frame.add(0x88) as *const u32).read();
        let table = (outer.add(0x20) as *const *const *mut u8).read();
        table.add(idx as usize).read()
    }
}

#[inline(always)]
unsafe fn update_five_plane_bitset_mask(
    elem: *mut u8,
    bit_idx: i16,
    flag_a: u8,
    flag_b: u8,
    plane_mask: u64,
    guards: *const u64,
) {
    let bit = i32::from(bit_idx) as u32;
    let word_off = ((bit >> 6) as usize) * 8;
    let set_mask = 1u64 << (bit & 63);
    let clr_mask = !set_mask;
    let mask_a = u64::from(flag_a).wrapping_sub(1) & set_mask;
    let mask_b = u64::from(flag_b).wrapping_sub(1) & set_mask;

    // SAFETY: verified instruction-by-instruction against `+0x12ec230`.
    unsafe {
        for p in 0..5usize {
            let req = guards.add(p).read();
            if (!plane_mask & req) == 0 {
                let base_word = elem.add(p * 0x180 + word_off);
                let w0 = base_word as *mut u64;
                let w1 = base_word.add(0x40) as *mut u64;
                let w2 = base_word.add(0x80) as *mut u64;
                let w3 = base_word.add(0xc0) as *mut u64;
                let w4 = base_word.add(0x100) as *mut u64;
                let w5 = base_word.add(0x140) as *mut u64;

                w0.write(w0.read() | set_mask);
                w1.write((w1.read() & clr_mask) | mask_a);
                w2.write(w2.read() | set_mask);
                w3.write((w3.read() & clr_mask) | mask_b);
                w4.write(w4.read() & clr_mask);
                w5.write(w5.read() & clr_mask);
            }
        }
    }
}

/// Replacement for `RAGE_SetTlsBitsetPlaneFlags` (`+0x12ec180`, 3,423 xrefs).
pub extern "win64" fn recomp_set_tls_bitset_plane_flags(bit_idx: i16, flag_a: u8, flag_b: u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x12ec180` + `+0x12ec1f0` + `+0x12ec210` + `+0x4f2e340` + `+0x12ec230`.
    unsafe {
        let ctx = tls_bitset_ctx();
        let frame = top_bitset_frame(ctx);
        let elem = frame_bitset_element(frame);
        let plane_mask = (elem.add(0xf20) as *const u64).read();
        let guards = (base + PLANE_GUARD_MASKS_RVA) as *const u64;
        update_five_plane_bitset_mask(elem, bit_idx, flag_a, flag_b, plane_mask, guards);
    }
}

type PushBitsetFrameFn = unsafe extern "win64" fn(*mut u8, *const [u8; 32], u32) -> *mut u8;
type EngineAllocFn = unsafe extern "win64" fn(u32, u32) -> *mut usize;
type EngineFreeFn = unsafe extern "win64" fn(*mut usize);

/// Replacement for `RAGE_PushAndCopyFivePlaneBitset` (`+0x1c86590`, 2,075 xrefs).
pub extern "win64" fn recomp_push_and_copy_five_plane_bitset(
    desc: *const [u8; 32],
    arg2: u32,
    extra_item: usize,
) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x1c86590`.
    unsafe {
        let ctx = tls_bitset_ctx();
        let local_desc = desc.read();
        let push_frame: PushBitsetFrameFn = std::mem::transmute(base + PUSH_BITSET_FRAME_RVA);
        let new_frame = push_frame(ctx, &local_desc, arg2);

        if extra_item != 0 {
            let top = top_bitset_frame(ctx);
            let elem = frame_bitset_element(top);
            let len_ptr = elem.add(0xf08) as *mut u16;
            let cap_ptr = elem.add(0xf0a) as *mut u16;
            let buf_ptr = elem.add(0xf00) as *mut *mut usize;
            let mut len = len_ptr.read();
            let cap = cap_ptr.read();
            let mut buf = buf_ptr.read();
            if len == cap {
                let alloc_fn: EngineAllocFn = std::mem::transmute(base + ENGINE_ALLOC_RVA);
                let new_buf = alloc_fn(8, u32::from(len) * 8 + 0x20);
                if len != 0 {
                    std::ptr::copy_nonoverlapping(buf, new_buf, usize::from(len));
                }
                if !buf.is_null() {
                    let free_fn: EngineFreeFn = std::mem::transmute(base + ENGINE_FREE_RVA);
                    free_fn(buf);
                }
                cap_ptr.write(len.wrapping_add(4));
                buf_ptr.write(new_buf);
                buf = new_buf;
                len = len_ptr.read();
            }
            len_ptr.write(len.wrapping_add(1));
            buf.add(usize::from(len)).write(extra_item);
            top.add(0xf6).write(1);
        }

        (new_frame.add(0xd8) as *mut u32).write((ctx.add(0x120) as *const u32).read());
        let dst = frame_bitset_element(new_frame);
        let src = ctx.add(0x128);
        for p in 0..5usize {
            std::ptr::copy_nonoverlapping(src, dst.add(p * 0x180), 0x180);
        }
        (ctx.add(0x478) as *mut u16).write(0);
        new_frame
    }
}

/// Replacement for `RAGE_ClearFivePlaneBitsetArray` (`+0x1c864b0`, 1,299 xrefs).
pub extern "win64" fn recomp_clear_five_plane_bitset_array() {
    // SAFETY: verified against `+0x1c864b0` (5 contiguous 0x180-byte planes = 0x780 bytes).
    unsafe {
        let ctx = tls_bitset_ctx();
        let frame = top_bitset_frame(ctx);
        let elem = frame_bitset_element(frame);
        std::ptr::write_bytes(elem, 0, 0x780);
    }
}

/// Replacement for `RAGE_SetTlsSecondaryBitsetFlags` (`+0x12ec470`, 865 xrefs).
pub extern "win64" fn recomp_set_tls_secondary_bitset_flags(bit_idx: u16) {
    // SAFETY: verified instruction-by-instruction against `+0x12ec470` + `+0x12ec490`.
    unsafe {
        let ctx = tls_bitset_ctx();
        let bit = u32::from(bit_idx);
        let word_off = ((bit >> 6) as usize) * 8;
        let set_mask = 1u64 << (bit & 63);
        let clr_mask = !set_mask;

        let p0 = ctx.add(0x2b8 + word_off) as *mut u64;
        let p1 = ctx.add(0x2f8 + word_off) as *mut u64;
        let p2 = ctx.add(0x338 + word_off) as *mut u64;
        let p3 = ctx.add(0x378 + word_off) as *mut u64;
        let p4 = ctx.add(0x3b8 + word_off) as *mut u64;
        let p5 = ctx.add(0x3f8 + word_off) as *mut u64;

        p0.write(p0.read() | set_mask);
        p1.write(p1.read() & clr_mask);
        p2.write(p2.read() | set_mask);
        p3.write(p3.read() | set_mask);
        p4.write(p4.read() & clr_mask);
        p5.write(p5.read() & clr_mask);
    }
}

// ---------------------------------------------------------------------------
// 2. Bounded C-string copy (`+0x4dac8f0`).

/// Replacement for `RAGE_CopyCStringBounded` (`+0x4dac8f0`, 506 xrefs):
/// hoists `*src_ptr` dereference and null check outside the byte copy loop.
pub extern "win64" fn recomp_copy_cstring_bounded(
    dst: *mut u8,
    src_ptr: *const *const u8,
    cap: usize,
) -> *mut u8 {
    let max_copy = cap.wrapping_sub(1);
    // SAFETY: verified instruction-by-instruction against `+0x4dac8f0`.
    unsafe {
        if max_copy == 0 {
            dst.write(0);
            return dst;
        }
        let src = src_ptr.read();
        if src.is_null() {
            dst.write(0);
            return dst;
        }
        let mut i = 0usize;
        while i < max_copy {
            let b = src.add(i).read();
            if b == 0 {
                break;
            }
            dst.add(i).write(b);
            i += 1;
        }
        dst.add(i).write(0);
        dst
    }
}

// ---------------------------------------------------------------------------
// 3. Ped task tree lookup & DFS (`+0x4f3ea40`, `+0x4f3eaa0`).

/// Replacement for `AI_SearchTaskTreeDfsByType` (`+0x4f3eaa0`): fast zero-stack
/// linear chain traversal for single-child chains (~95% of task trees) with
/// uninitialized LIFO stack fallback for multi-child branches.
pub extern "win64" fn recomp_ai_search_task_tree_dfs(task_type: i32, root: *mut u8) -> *mut u8 {
    let mut stack = [std::mem::MaybeUninit::<*mut u8>::uninit(); 64];
    let mut sp = 0usize;
    let mut cur = root;
    // SAFETY: verified instruction-by-instruction against `+0x4f3eaa0`.
    unsafe {
        loop {
            let raw = (cur.add(0xd0) as *const i32).read();
            let node_type = raw.wrapping_shl(21) >> 21;
            if node_type == task_type {
                return cur;
            }
            let count = (cur.add(0x68) as *const i32).read();
            if count > 0 {
                let children = cur.add(0x20) as *const *mut u8;
                // Push children in reverse order `[count - 1 ..= 0]` so `children[0]`
                // is visited first (matching original pre-order DFS), keeping the
                // next child in `cur` directly to avoid stack spills on linear chains.
                let mut next_cur: *mut u8 = std::ptr::null_mut();
                let mut i = (count as usize) - 1;
                loop {
                    let child = children.add(i).read();
                    if !child.is_null() {
                        if !next_cur.is_null() {
                            stack[sp].write(next_cur);
                            sp += 1;
                        }
                        next_cur = child;
                    }
                    if i == 0 {
                        break;
                    }
                    i -= 1;
                }
                if !next_cur.is_null() {
                    cur = next_cur;
                    continue;
                }
            }
            if sp == 0 {
                return std::ptr::null_mut();
            }
            sp -= 1;
            cur = stack[sp].assume_init();
        }
    }
}

/// Replacement for `PED_FindActiveTaskInTree` (`+0x4f3ea40`, 1,633 xrefs).
pub extern "win64" fn recomp_ped_find_active_task_in_tree(
    tree: *const u8,
    task_type: i32,
) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4f3ea40` + `+0x4f3ea60`.
    unsafe {
        let slot_idx = (tree.add(0x10) as *const i32).read();
        if slot_idx == -1 {
            return std::ptr::null_mut();
        }
        let bank = ((base + ACTIVE_TASK_BANK_RVA) as *const u32).read() as usize;
        let bitset = (base + ACTIVE_TASK_BITSET_RVA + (bank << 7)) as *const u64;
        let t = task_type as u32;
        let word = bitset.add((t >> 6) as usize).read();
        if (word & (1u64 << (t & 63))) == 0 {
            return std::ptr::null_mut();
        }
        let root = (tree.add(0x20) as *const *mut u8).add(slot_idx as u32 as usize).read();
        if root.is_null() {
            return std::ptr::null_mut();
        }
        recomp_ai_search_task_tree_dfs(task_type, root)
    }
}

// ---------------------------------------------------------------------------
// 4. Animation clip active-state checks (`+0x4f97ea0`, `+0x4f97ff0`).

type AnimClipBoolMethodFn = unsafe extern "win64" fn(*const u8) -> u8;
type AnimClipFloatMethodFn = unsafe extern "win64" fn(*const u8) -> f32;
type AnimClipIdCheckFn = unsafe extern "win64" fn(u32) -> u8;

#[inline(always)]
unsafe fn anim_check_clip_state_active_base_inner(this: *const u8, base: usize) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x4f97ff0`.
    unsafe {
        if (this.add(0x1c).read() & 0x1f) != 0 {
            return 1;
        }
        if (this.add(0x28).read() & 0x10) == 0 {
            let vt = (this as *const *const usize).read();
            let f_c0: AnimClipBoolMethodFn = std::mem::transmute(vt.add(0xc0 / 8).read());
            if f_c0(this) != 0 {
                return 0;
            }
            let vt2 = (this as *const *const usize).read();
            let f_c8: AnimClipBoolMethodFn = std::mem::transmute(vt2.add(0xc8 / 8).read());
            if f_c8(this) != 0 {
                return 0;
            }
        }
        let id_check: AnimClipIdCheckFn = std::mem::transmute(base + ANIM_CLIP_ID_CHECK_RVA);
        if id_check((this.add(0x30) as *const u32).read()) != 0 {
            return 0;
        }
        if (this.add(0x20).read() & 1) != 0 {
            return u8::from((this.add(0x1c).read() & 0x1f) != 0);
        }

        let vt = (this as *const *const usize).read();
        let v28 = vt.add(0x28 / 8).read();
        let end_time = if v28 == base + ANIM_DEFAULT_END_TIME_FN_RVA {
            let v20 = vt.add(0x20 / 8).read();
            let raw_end = if v20 == base + ANIM_GET_FIELD_FC_FN_RVA {
                (this.add(0xfc) as *const f32).read()
            } else if v20 == base + ANIM_GET_ZERO_FN_RVA {
                0.0f32
            } else if v20 == base + ANIM_GET_ONE_FN_RVA {
                1.0f32
            } else {
                let f20: AnimClipFloatMethodFn = std::mem::transmute(v20);
                f20(this)
            };
            raw_end + (this.add(0x2c) as *const f32).read()
        } else {
            let f28: AnimClipFloatMethodFn = std::mem::transmute(v28);
            f28(this)
        };

        let cur_time = (this.add(0x14) as *const f32).read();
        if cur_time > end_time {
            return 1;
        }
        let rate = (this.add(0x18) as *const f32).read();
        if rate >= 0.0 && cur_time >= end_time {
            return 1;
        }
        u8::from((this.add(0x1c).read() & 0x1f) != 0)
    }
}

/// Replacement for `ANIM_CheckClipStateActiveDispatch` (`+0x4f97ea0`, 860 xrefs).
pub extern "win64" fn recomp_anim_check_clip_active_dispatch(this: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4f97ea0`.
    unsafe {
        let vt = (this as *const *const usize).read();
        let v40 = vt.add(0x40 / 8).read();
        if v40 != base + ANIM_CHECK_CLIP_ACTIVE_BASE_RVA {
            let override_fn: AnimClipBoolMethodFn = std::mem::transmute(v40);
            return override_fn(this);
        }
        anim_check_clip_state_active_base_inner(this, base)
    }
}

/// Replacement for `ANIM_CheckClipStateActiveBase` (`+0x4f97ff0`, 638 xrefs).
pub extern "win64" fn recomp_anim_check_clip_active_base(this: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4f97ff0`.
    unsafe { anim_check_clip_state_active_base_inner(this, base) }
}

// ---------------------------------------------------------------------------
// 5. Weak-ref intrusive pool list unlink & insert (`+0x50cb0e0`, `+0x50caf90`).

type PoolPageHookFn = unsafe extern "win64" fn(*mut u8, *mut u8);

#[inline(always)]
unsafe fn pool_slot_if_used(storage: *mut u8, stride: u32, bitmap: *const u8, idx: u16) -> *mut u8 {
    let i = usize::from(idx);
    // SAFETY: caller holds weak-ref pool critical section.
    unsafe {
        if (bitmap.add(i >> 3).read() & (1u8 << (i & 7))) != 0 {
            storage.add(i * (stride as usize))
        } else {
            std::ptr::null_mut()
        }
    }
}

/// Replacement for `RAGE_UnlinkPoolListNode` (`+0x50cb0e0`, 3,633 xrefs):
/// eliminates 64-bit hardware `DIV`, calls Rust CS lock/unlock directly, and
/// adds `spin_loop()` on the ABA freelist CAS.
pub extern "win64" fn recomp_unlink_pool_list_node(obj: *mut u8, target: usize) {
    let base = IMAGE_BASE.load(Relaxed);
    let cs = (base + WEAK_REF_CS_RVA) as *mut u8;
    // SAFETY: verified instruction-by-instruction against `+0x50cb0e0`.
    unsafe {
        super::sync::recomp_critical_section_lock(cs);
        let mut idx = (obj.add(0x8) as *const u16).read();
        if idx != 0xffff {
            let pool = ((base + WEAK_REF_POOL_PTR_RVA) as *const *mut u8).read();
            let storage = (pool as *const *mut u8).read();
            let stride = (pool.add(0x8) as *const u32).read();
            let bitmap = (pool.add(0x28) as *const *mut u8).read();
            loop {
                if idx == 0xffff {
                    break;
                }
                let node = pool_slot_if_used(storage, stride, bitmap, idx);
                let val = (node as *const usize).read();
                if val == target {
                    let prev = (node.add(0x8) as *const u16).read();
                    let next = (node.add(0xa) as *const u16).read();
                    if prev == 0xffff {
                        (obj.add(0x8) as *mut u16).write(next);
                    } else {
                        let prev_node = pool_slot_if_used(storage, stride, bitmap, prev);
                        (prev_node.add(0xa) as *mut u16).write(next);
                    }
                    if next != 0xffff {
                        let next_node = pool_slot_if_used(storage, stride, bitmap, next);
                        (next_node.add(0x8) as *mut u16).write(prev);
                    }

                    // Clear used bit and return `idx` directly (eliminates 64-bit `DIV`).
                    let slot = u32::from(idx);
                    let byte_atom = &*(bitmap.add((slot >> 3) as usize) as *const AtomicU8);
                    byte_atom.fetch_and(!(1u8 << (slot & 7)), AcqRel);
                    let active_atom = &*(pool.add(0x10) as *const AtomicU32);
                    active_atom.fetch_sub(1, AcqRel);

                    let free_atom = &*(pool.add(0x20) as *const AtomicU64);
                    let mut old = free_atom.load(Relaxed);
                    loop {
                        (node as *mut u32).write(old as u32);
                        let next_aba = (old & 0xffff_ffff_0000_0000)
                            .wrapping_add(0x0000_0001_0000_0000)
                            | u64::from(slot);
                        match free_atom.compare_exchange_weak(old, next_aba, AcqRel, Relaxed) {
                            Ok(_) => break,
                            Err(actual) => {
                                old = actual;
                                core::hint::spin_loop();
                            }
                        }
                    }

                    if (pool.add(0x18) as *const usize).read() != 0 {
                        let unpin: PoolPageHookFn = std::mem::transmute(base + POOL_UNPIN_PAGES_RVA);
                        unpin(pool, node);
                    }
                    break;
                }
                idx = (node.add(0xa) as *const u16).read();
            }
        }
        super::sync::recomp_critical_section_unlock(cs);
    }
}

/// Replacement for `RAGE_AddWeakRefNodeToObject` (`+0x50caf90`, 838 xrefs):
/// eliminates 64-bit hardware `DIV`, calls Rust CS lock/unlock directly, and
/// adds `spin_loop()` on the ABA freelist CAS.
pub extern "win64" fn recomp_add_weak_ref_node_to_object(obj: *mut u8, target: usize) -> u32 {
    let base = IMAGE_BASE.load(Relaxed);
    let cs = (base + WEAK_REF_CS_RVA) as *mut u8;
    // SAFETY: verified instruction-by-instruction against `+0x50caf90`.
    unsafe {
        super::sync::recomp_critical_section_lock(cs);
        let pool = ((base + WEAK_REF_POOL_PTR_RVA) as *const *mut u8).read();
        let free_atom = &*(pool.add(0x20) as *const AtomicU64);
        let mut old = free_atom.load(Relaxed);
        let slot: u32 = loop {
            let head = old as u32;
            if head == 0xffff_fffe {
                #[cfg(target_arch = "x86_64")]
                std::arch::asm!("int3", options(nostack, nomem));
                return 0;
            }
            let storage = (pool as *const *mut u8).read();
            let stride = (pool.add(0x8) as *const u32).read();
            let next_head = (storage.add((head as usize) * (stride as usize)) as *const u32).read();
            let next_aba = (old & 0xffff_ffff_0000_0000) | u64::from(next_head);
            match free_atom.compare_exchange_weak(old, next_aba, AcqRel, Relaxed) {
                Ok(_) => break head,
                Err(actual) => {
                    old = actual;
                    core::hint::spin_loop();
                }
            }
        };

        let active_atom = &*(pool.add(0x10) as *const AtomicU32);
        active_atom.fetch_add(1, AcqRel);
        let bitmap = (pool.add(0x28) as *const *mut u8).read();
        let byte_atom = &*(bitmap.add((slot >> 3) as usize) as *const AtomicU8);
        byte_atom.fetch_or(1u8 << (slot & 7), AcqRel);

        let storage = (pool as *const *mut u8).read();
        if storage.is_null() {
            #[cfg(target_arch = "x86_64")]
            std::arch::asm!("int3", options(nostack, nomem));
            return 0;
        }
        let stride = (pool.add(0x8) as *const u32).read();
        let node = storage.add((slot as usize) * (stride as usize));
        if (pool.add(0x18) as *const usize).read() != 0 {
            let pin: PoolPageHookFn = std::mem::transmute(base + POOL_PIN_PAGES_RVA);
            pin(pool, node);
        }

        let old_head = (obj.add(0x8) as *const u16).read();
        // Inline `FUN_1450cb0c0(node, target, old_head)`.
        (node as *mut usize).write(target);
        (node.add(0x8) as *mut u16).write(0xffff);
        (node.add(0xa) as *mut u16).write(old_head);

        if old_head != 0xffff {
            let head_node = pool_slot_if_used(storage, stride, bitmap, old_head);
            (head_node.add(0x8) as *mut u16).write(slot as u16);
        }
        (obj.add(0x8) as *mut u16).write(slot as u16);

        super::sync::recomp_critical_section_unlock(cs);
        slot
    }
}

// ---------------------------------------------------------------------------
// 7. High-frequency pool handle lookup, extension list lookup, and deferred
//    list flush (`+0x4da2450`, `+0x4e8f440`, `+0x5205220`).

/// Replacement for `POOL_GetHandleSlotPtr` (`+0x4da2450`, 17 B):
/// inlines the callee `+0x4da24a0` directly to eliminate the stack frame,
/// extra call/ret, and redundant bit-shift instructions.
pub extern "win64" fn recomp_pool_get_handle_slot_ptr(pool: *const u8, handle: u32) -> usize {
    // SAFETY: verified instruction-by-instruction against `+0x4da2450` and `+0x4da24a0`.
    unsafe {
        let masked = handle & 0x003f_ffff;
        let idx = if masked == 0x003f_ffff { u32::MAX } else { masked };
        let bitmap = (pool.add(0x60) as *const *const u8).read();
        let byte = bitmap.add((idx >> 3) as usize).read();
        if (byte & (1u8 << (idx & 7))) == 0 {
            return 0;
        }
        let stride = (pool.add(0x40) as *const u32).read();
        let base_ptr = (pool.add(0x38) as *const usize).read();
        let slot = base_ptr.wrapping_add(idx.wrapping_mul(stride) as usize);
        (slot as *const usize).read()
    }
}

/// Replacement for `FW_ExtensionListGet` (`+0x4e8f440`, 80 B):
/// inlines the 62-bit bitset filter `+0x4e8f490` directly (fast leaf return on
/// miss without spilling callee-saved registers) and prefetches `node->next`
/// while dispatching each virtual `GetExtensionId()` call.
pub extern "win64" fn recomp_fw_extension_list_get(list: *const u8, ext_id: u32) -> *mut u8 {
    if ext_id > 0x3d {
        return std::ptr::null_mut();
    }
    // SAFETY: verified instruction-by-instruction against `+0x4e8f440` and `+0x4e8f490`.
    unsafe {
        let bitset = (list.add(0x8) as *const u64).read();
        if ((bitset >> ext_id) & 1) == 0 {
            return std::ptr::null_mut();
        }
        let mut node = (list as *const *const usize).read();
        while !node.is_null() {
            let ext = node.read() as *mut u8;
            let next = node.add(1).read() as *const usize;
            #[cfg(target_arch = "x86_64")]
            if !next.is_null() {
                core::arch::x86_64::_mm_prefetch(next as *const i8, core::arch::x86_64::_MM_HINT_T0);
            }
            let vtbl = (ext as *const *const usize).read();
            let get_id: unsafe extern "win64" fn(*mut u8) -> u32 =
                std::mem::transmute(vtbl.add(1).read());
            if get_id(ext) == ext_id {
                return ext;
            }
            node = next;
        }
        std::ptr::null_mut()
    }
}

type StreamFlushPrepFn = unsafe extern "win64" fn(*mut u8, u32) -> *mut u8;
type StreamFlushEnqueueFn = unsafe extern "win64" fn(*mut u8, *mut u8);
type StreamFlushFreeFn = unsafe extern "win64" fn(*mut u8, *mut u8);

/// Replacement for `STREAM_FlushDeferredSceneList` (`+0x5205220`, 287 B):
/// fast early-out on idle mask before spilling 8 registers, direct Rust CS
/// lock/unlock, and dual cache-line prefetch (`+0x528` next link and `+0x690`
/// state line) on the next node to hide the LLC pointer-chase stalls.
pub extern "win64" fn recomp_stream_flush_deferred_list(owner: *mut u8, ctx: *const u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x5205220`.
    unsafe {
        let shift = ctx.add(0x1da6dc).read();
        let bit_u32 = 1u32 << (shift & 31);
        let mask_u8 = bit_u32 as u8;
        let mask_u32 = u32::from(mask_u8);
        let global_mask = &*((base + STREAM_FLUSH_MASK_RVA) as *const AtomicU32);
        if (global_mask.load(Relaxed) & mask_u32) == 0 {
            return;
        }

        let cs = (base + STREAM_FLUSH_CS_RVA) as *mut u8;
        super::sync::recomp_critical_section_lock(cs);

        let head_slot = owner.add(0x18) as *mut *mut u8;
        let pool_arg = owner.add(0x20);
        let iter_cnt = (base + STREAM_FLUSH_ITER_CNT_RVA) as *mut u32;
        let free_cnt = (base + STREAM_FLUSH_FREE_CNT_RVA) as *mut u32;

        let mut cur = head_slot.read();
        let mut prev: *mut u8 = std::ptr::null_mut();
        while !cur.is_null() {
            let next_hint = (cur.add(0x528) as *const *mut u8).read();
            #[cfg(target_arch = "x86_64")]
            if !next_hint.is_null() {
                core::arch::x86_64::_mm_prefetch(
                    next_hint.add(0x528) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
                core::arch::x86_64::_mm_prefetch(
                    next_hint.add(0x690) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }

            if cur.add(0x690).read() == 1 {
                let flags_ptr = cur.add(0x695);
                if (u32::from(flags_ptr.read()) & bit_u32) == 0 {
                    let flags_atom = &*(flags_ptr as *const AtomicU8);
                    flags_atom.fetch_or(mask_u8, AcqRel);
                    let prep: StreamFlushPrepFn =
                        std::mem::transmute(base + STREAM_FLUSH_ITEM_PREP_RVA);
                    let idx_u32 = (ctx.add(0x1da6dc) as *const u32).read();
                    let prepared = prep(cur, idx_u32);
                    let enqueue: StreamFlushEnqueueFn =
                        std::mem::transmute(base + STREAM_FLUSH_ITEM_ENQUEUE_RVA);
                    let queue_obj = (ctx.add(0x1ca040) as *const *mut u8).read();
                    enqueue(queue_obj, prepared);
                }
                if flags_ptr.read() == 0x0f {
                    let next = (cur.add(0x528) as *const *mut u8).read();
                    if prev.is_null() {
                        head_slot.write(next);
                    } else {
                        (prev.add(0x528) as *mut *mut u8).write(next);
                    }
                    let free_fn: StreamFlushFreeFn =
                        std::mem::transmute(base + STREAM_FLUSH_ITEM_FREE_RVA);
                    free_fn(pool_arg, cur);
                    free_cnt.write(free_cnt.read().wrapping_add(1));
                    iter_cnt.write(iter_cnt.read().wrapping_add(1));
                    cur = next;
                    continue;
                }
            }

            let next = (cur.add(0x528) as *const *mut u8).read();
            prev = cur;
            iter_cnt.write(iter_cnt.read().wrapping_add(1));
            cur = next;
        }

        global_mask.fetch_and(!mask_u32, AcqRel);
        super::sync::recomp_critical_section_unlock(cs);
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);

    let targets = [
        FunctionTarget {
            name: "RAGE_SetTlsBitsetPlaneFlags",
            offset: SET_TLS_BITSET_PLANE_FLAGS_RVA,
            prologue: SET_TLS_BITSET_PLANE_FLAGS_PROLOGUE,
            replacement: recomp_set_tls_bitset_plane_flags as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_PushAndCopyFivePlaneBitset",
            offset: PUSH_AND_COPY_FIVE_PLANE_BITSET_RVA,
            prologue: PUSH_AND_COPY_FIVE_PLANE_BITSET_PROLOGUE,
            replacement: recomp_push_and_copy_five_plane_bitset as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_ClearFivePlaneBitsetArray",
            offset: CLEAR_FIVE_PLANE_BITSET_ARRAY_RVA,
            prologue: CLEAR_FIVE_PLANE_BITSET_ARRAY_PROLOGUE,
            replacement: recomp_clear_five_plane_bitset_array as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_SetTlsSecondaryBitsetFlags",
            offset: SET_TLS_SECONDARY_BITSET_FLAGS_RVA,
            prologue: SET_TLS_SECONDARY_BITSET_FLAGS_PROLOGUE,
            replacement: recomp_set_tls_secondary_bitset_flags as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_CopyCStringBounded",
            offset: COPY_CSTRING_BOUNDED_RVA,
            prologue: COPY_CSTRING_BOUNDED_PROLOGUE,
            replacement: recomp_copy_cstring_bounded as *const () as usize,
        },
        FunctionTarget {
            name: "PED_FindActiveTaskInTree",
            offset: PED_FIND_ACTIVE_TASK_IN_TREE_RVA,
            prologue: PED_FIND_ACTIVE_TASK_IN_TREE_PROLOGUE,
            replacement: recomp_ped_find_active_task_in_tree as *const () as usize,
        },
        FunctionTarget {
            name: "AI_SearchTaskTreeDfsByType",
            offset: AI_SEARCH_TASK_TREE_DFS_RVA,
            prologue: AI_SEARCH_TASK_TREE_DFS_PROLOGUE,
            replacement: recomp_ai_search_task_tree_dfs as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_CheckClipStateActiveDispatch",
            offset: ANIM_CHECK_CLIP_ACTIVE_DISPATCH_RVA,
            prologue: ANIM_CHECK_CLIP_ACTIVE_DISPATCH_PROLOGUE,
            replacement: recomp_anim_check_clip_active_dispatch as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_CheckClipStateActiveBase",
            offset: ANIM_CHECK_CLIP_ACTIVE_BASE_RVA,
            prologue: ANIM_CHECK_CLIP_ACTIVE_BASE_PROLOGUE,
            replacement: recomp_anim_check_clip_active_base as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_UnlinkPoolListNode",
            offset: UNLINK_POOL_LIST_NODE_RVA,
            prologue: UNLINK_POOL_LIST_NODE_PROLOGUE,
            replacement: recomp_unlink_pool_list_node as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_AddWeakRefNodeToObject",
            offset: ADD_WEAK_REF_NODE_TO_OBJECT_RVA,
            prologue: ADD_WEAK_REF_NODE_TO_OBJECT_PROLOGUE,
            replacement: recomp_add_weak_ref_node_to_object as *const () as usize,
        },
        FunctionTarget {
            name: "POOL_GetHandleSlotPtr",
            offset: POOL_GET_HANDLE_SLOT_PTR_RVA,
            prologue: POOL_GET_HANDLE_SLOT_PTR_PROLOGUE,
            replacement: recomp_pool_get_handle_slot_ptr as *const () as usize,
        },
        FunctionTarget {
            name: "FW_ExtensionListGet",
            offset: FW_EXTENSION_LIST_GET_RVA,
            prologue: FW_EXTENSION_LIST_GET_PROLOGUE,
            replacement: recomp_fw_extension_list_get as *const () as usize,
        },
        FunctionTarget {
            name: "STREAM_FlushDeferredSceneList",
            offset: STREAM_FLUSH_DEFERRED_LIST_RVA,
            prologue: STREAM_FLUSH_DEFERRED_LIST_PROLOGUE,
            replacement: recomp_stream_flush_deferred_list as *const () as usize,
        },
        FunctionTarget {
            name: "RENDER_ClearClzeroBuffers",
            offset: RENDER_CLEAR_CLZERO_BUFFERS_RVA,
            prologue: RENDER_CLEAR_CLZERO_BUFFERS_PROLOGUE,
            replacement: recomp_render_clear_clzero_buffers as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_DecrementNodePendingCount",
            offset: VIS_DECREMENT_NODE_PENDING_RVA,
            prologue: VIS_DECREMENT_NODE_PENDING_PROLOGUE,
            replacement: recomp_vis_decrement_node_pending as *const () as usize,
        },
        FunctionTarget {
            name: "ENTITY_HasActiveChildFlag",
            offset: ENTITY_HAS_ACTIVE_CHILD_FLAG_RVA,
            prologue: ENTITY_HAS_ACTIVE_CHILD_FLAG_PROLOGUE,
            replacement: recomp_entity_has_active_child_flag as *const () as usize,
        },
        FunctionTarget {
            name: "STREAM_IsHandleFlagBitSet",
            offset: STREAM_IS_HANDLE_FLAG_BIT_SET_RVA,
            prologue: STREAM_IS_HANDLE_FLAG_BIT_SET_PROLOGUE,
            replacement: recomp_stream_is_handle_flag_bit_set as *const () as usize,
        },
        FunctionTarget {
            name: "ENTITY_DispatchRangeVfunc4",
            offset: ENTITY_DISPATCH_RANGE_VFUNC4_RVA,
            prologue: ENTITY_DISPATCH_RANGE_VFUNC4_PROLOGUE,
            replacement: recomp_entity_dispatch_range_vfunc4 as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_AccumulateEntityBitsets",
            offset: VIS_ACCUMULATE_ENTITY_BITSETS_RVA,
            prologue: VIS_ACCUMULATE_ENTITY_BITSETS_PROLOGUE,
            replacement: recomp_vis_accumulate_entity_bitsets as *const () as usize,
        },
        FunctionTarget {
            name: "BEZIER_ComputeArcLength",
            offset: BEZIER_COMPUTE_ARC_LENGTH_RVA,
            prologue: BEZIER_COMPUTE_ARC_LENGTH_PROLOGUE,
            replacement: recomp_bezier_compute_arc_length as *const () as usize,
        },
        FunctionTarget {
            name: "CACHE_LookupSpinBucket",
            offset: CACHE_LOOKUP_SPIN_BUCKET_RVA,
            prologue: CACHE_LOOKUP_SPIN_BUCKET_PROLOGUE,
            replacement: recomp_cache_lookup_spin_bucket as *const () as usize,
        },
        FunctionTarget {
            name: "BEZIER_ClosestPoint",
            offset: BEZIER_CLOSEST_POINT_RVA,
            prologue: BEZIER_CLOSEST_POINT_PROLOGUE,
            replacement: recomp_bezier_closest_point as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_CheckBonesMatchPose",
            offset: ANIM_CHECK_BONES_MATCH_POSE_RVA,
            prologue: ANIM_CHECK_BONES_MATCH_POSE_PROLOGUE,
            replacement: recomp_anim_check_bones_match_pose as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_TestEntityAndSubmit",
            offset: VIS_TEST_ENTITY_AND_SUBMIT_RVA,
            prologue: VIS_TEST_ENTITY_AND_SUBMIT_PROLOGUE,
            replacement: recomp_vis_test_entity_and_submit as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_AccumulateDrawStats",
            offset: RAGE_ACCUMULATE_DRAW_STATS_RVA,
            prologue: RAGE_ACCUMULATE_DRAW_STATS_PROLOGUE,
            replacement: recomp_rage_accumulate_draw_stats as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_GatherScatterCopy",
            offset: ANIM_GATHER_SCATTER_COPY_RVA,
            prologue: ANIM_GATHER_SCATTER_COPY_PROLOGUE,
            replacement: recomp_anim_gather_scatter_copy as *const () as usize,
        },
        FunctionTarget {
            name: "BITSET_ShiftOrMask",
            offset: BITSET_SHIFT_OR_MASK_RVA,
            prologue: BITSET_SHIFT_OR_MASK_PROLOGUE,
            replacement: recomp_bitset_shift_or_mask as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_CopyFrameChannels",
            offset: ANIM_COPY_FRAME_CHANNELS_RVA,
            prologue: ANIM_COPY_FRAME_CHANNELS_PROLOGUE,
            replacement: recomp_anim_copy_frame_channels as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_GetComponentPtr",
            offset: RAGE_GET_COMPONENT_PTR_RVA,
            prologue: RAGE_GET_COMPONENT_PTR_PROLOGUE,
            replacement: recomp_rage_get_component_ptr as *const () as usize,
        },
        FunctionTarget {
            name: "STREAM_IsEntryResidentOrActive",
            offset: STREAM_IS_ENTRY_RESIDENT_OR_ACTIVE_RVA,
            prologue: STREAM_IS_ENTRY_RESIDENT_OR_ACTIVE_PROLOGUE,
            replacement: recomp_stream_is_entry_resident_or_active as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_DualBinarySearchU32",
            offset: RAGE_DUAL_BINARY_SEARCH_U32_RVA,
            prologue: RAGE_DUAL_BINARY_SEARCH_U32_PROLOGUE,
            replacement: recomp_rage_dual_binary_search_u32 as *const () as usize,
        },
        FunctionTarget {
            name: "SPATIAL_TestShapeAndInsertSorted",
            offset: SPATIAL_TEST_SHAPE_AND_INSERT_SORTED_RVA,
            prologue: SPATIAL_TEST_SHAPE_AND_INSERT_SORTED_PROLOGUE,
            replacement: recomp_spatial_test_shape_and_insert_sorted as *const () as usize,
        },
        FunctionTarget {
            name: "SPATIAL_TestShapeT",
            offset: SPATIAL_TEST_SHAPE_T_RVA,
            prologue: SPATIAL_TEST_SHAPE_T_PROLOGUE,
            replacement: recomp_spatial_test_shape_t as *const () as usize,
        },
        FunctionTarget {
            name: "ENTITY_IsRenderableActive",
            offset: ENTITY_IS_RENDERABLE_ACTIVE_RVA,
            prologue: ENTITY_IS_RENDERABLE_ACTIVE_PROLOGUE,
            replacement: recomp_entity_is_renderable_active as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_UpdateClipGraphNode",
            offset: ANIM_UPDATE_CLIP_GRAPH_NODE_RVA,
            prologue: ANIM_UPDATE_CLIP_GRAPH_NODE_PROLOGUE,
            replacement: recomp_anim_update_clip_graph_node as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_CheckLodRangeAndSubmit",
            offset: VIS_CHECK_LOD_RANGE_AND_SUBMIT_RVA,
            prologue: VIS_CHECK_LOD_RANGE_AND_SUBMIT_PROLOGUE,
            replacement: recomp_vis_check_lod_range_and_submit as *const () as usize,
        },
        FunctionTarget {
            name: "RENDER_AppendDrawItem",
            offset: RENDER_APPEND_DRAW_ITEM_RVA,
            prologue: RENDER_APPEND_DRAW_ITEM_PROLOGUE,
            replacement: recomp_render_append_draw_item as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_ComputeBlendThresholds",
            offset: ANIM_COMPUTE_BLEND_THRESHOLDS_RVA,
            prologue: ANIM_COMPUTE_BLEND_THRESHOLDS_PROLOGUE,
            replacement: recomp_anim_compute_blend_thresholds as *const () as usize,
        },
        FunctionTarget {
            name: "BEZIER_PointAtDistance",
            offset: BEZIER_POINT_AT_DISTANCE_RVA,
            prologue: BEZIER_POINT_AT_DISTANCE_PROLOGUE,
            replacement: recomp_bezier_point_at_distance as *const () as usize,
        },
        FunctionTarget {
            name: "PHYS_ClassifyBoxOutcodeAndTest",
            offset: PHYS_CLASSIFY_BOX_OUTCODE_AND_TEST_RVA,
            prologue: PHYS_CLASSIFY_BOX_OUTCODE_AND_TEST_PROLOGUE,
            replacement: recomp_phys_classify_box_outcode_and_test as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_CreateBufferSRV",
            offset: GFX_CREATE_BUFFER_SRV_RVA,
            prologue: GFX_CREATE_BUFFER_SRV_PROLOGUE,
            replacement: recomp_gfx_create_buffer_srv as *const () as usize,
        },
        FunctionTarget {
            name: "ENTITY_IsStreamedOrLoaded",
            offset: ENTITY_IS_STREAMED_OR_LOADED_RVA,
            prologue: ENTITY_IS_STREAMED_OR_LOADED_PROLOGUE,
            replacement: recomp_entity_is_streamed_or_loaded as *const () as usize,
        },
        FunctionTarget {
            name: "AI_CheckConditionAndDispatch",
            offset: AI_CHECK_CONDITION_AND_DISPATCH_RVA,
            prologue: AI_CHECK_CONDITION_AND_DISPATCH_PROLOGUE,
            replacement: recomp_ai_check_condition_and_dispatch as *const () as usize,
        },
        FunctionTarget {
            name: "RAGE_GetComponentTarget",
            offset: RAGE_GET_COMPONENT_TARGET_RVA,
            prologue: RAGE_GET_COMPONENT_TARGET_PROLOGUE,
            replacement: recomp_rage_get_component_target as *const () as usize,
        },
        FunctionTarget {
            name: "STREAM_ResolveAndTrackAsset",
            offset: STREAM_RESOLVE_AND_TRACK_ASSET_RVA,
            prologue: STREAM_RESOLVE_AND_TRACK_ASSET_PROLOGUE,
            replacement: recomp_stream_resolve_and_track_asset as *const () as usize,
        },
        FunctionTarget {
            name: "LIGHT_SubmitVisibleCoronas",
            offset: LIGHT_SUBMIT_VISIBLE_CORONAS_RVA,
            prologue: LIGHT_SUBMIT_VISIBLE_CORONAS_PROLOGUE,
            replacement: recomp_light_submit_visible_coronas as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_LookupSwissTableLocked",
            offset: HASH_LOOKUP_SWISS_TABLE_LOCKED_RVA,
            prologue: HASH_LOOKUP_SWISS_TABLE_LOCKED_PROLOGUE,
            replacement: recomp_hash_lookup_swiss_table_locked as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_CachedPairCheck",
            offset: VIS_CACHED_PAIR_CHECK_RVA,
            prologue: VIS_CACHED_PAIR_CHECK_PROLOGUE,
            replacement: recomp_vis_cached_pair_check as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_UpdateEntityBoundsAndTest",
            offset: VIS_UPDATE_ENTITY_BOUNDS_AND_TEST_RVA,
            prologue: VIS_UPDATE_ENTITY_BOUNDS_AND_TEST_PROLOGUE,
            replacement: recomp_vis_update_entity_bounds_and_test as *const () as usize,
        },
        FunctionTarget {
            name: "PHYS_BvhPairOverlapDfs",
            offset: PHYS_BVH_PAIR_OVERLAP_DFS_RVA,
            prologue: PHYS_BVH_PAIR_OVERLAP_DFS_PROLOGUE,
            replacement: recomp_phys_bvh_pair_overlap_dfs as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_TestAabbAgainstTlsFrustum4",
            offset: VIS_TEST_AABB_AGAINST_TLS_FRUSTUM4_RVA,
            prologue: VIS_TEST_AABB_AGAINST_TLS_FRUSTUM4_PROLOGUE,
            replacement: recomp_vis_test_aabb_against_tls_frustum4 as *const () as usize,
        },
        FunctionTarget {
            name: "RENDER_CollectEntityHandlesBatch",
            offset: RENDER_COLLECT_ENTITY_HANDLES_BATCH_RVA,
            prologue: RENDER_COLLECT_ENTITY_HANDLES_BATCH_PROLOGUE,
            replacement: recomp_render_collect_entity_handles_batch as *const () as usize,
        },
        FunctionTarget {
            name: "LIGHT_BuildClusteredLightGrid3D",
            offset: LIGHT_BUILD_CLUSTERED_LIGHT_GRID_3D_RVA,
            prologue: LIGHT_BUILD_CLUSTERED_LIGHT_GRID_3D_PROLOGUE,
            replacement: recomp_light_build_clustered_light_grid_3d as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_TestPolyAgainstHiZ",
            offset: OCCL_TEST_POLY_AGAINST_HIZ_RVA,
            prologue: OCCL_TEST_POLY_AGAINST_HIZ_PROLOGUE,
            replacement: recomp_occl_test_poly_against_hiz as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_TestBoxAgainstHiZ",
            offset: OCCL_TEST_BOX_AGAINST_HIZ_RVA,
            prologue: OCCL_TEST_BOX_AGAINST_HIZ_PROLOGUE,
            replacement: recomp_occl_test_box_against_hiz as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    for t in &targets {
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [core_rt]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [core_rt]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [core_rt]: detour install failed"
                );
            }
        }
    }
    replaced
}

/// `RENDER_ClearClzeroBuffers` (`+0x04e8aa10`, 0.13% of 5m drive — 100% of all
/// `clzero` samples in `game_scarlett_master.exe`).
pub const RENDER_CLEAR_CLZERO_BUFFERS_RVA: usize = 0x04e8_aa10;
pub const RENDER_CLEAR_CLZERO_BUFFERS_PROLOGUE: &[u8] = &[
    0x48, 0x8d, 0x41, 0x40, 0x4c, 0x8d, 0x91, 0xc0, 0x39, 0x00, 0x00, 0x4c, 0x8d, 0x89, 0x40, 0x55,
];

/// Replacement for `RENDER_ClearClzeroBuffers` (`+0x04e8aa10`):
/// replaces five contiguous `clzero` loops (`+0x40..+0x7440`, 29 KiB) plus
/// `sfence` — which evict the entire 29 KiB working set straight out of L1/L2/L3
/// to DRAM right before the caller populates it — with temporal AVX2 zeroing.
pub extern "win64" fn recomp_render_clear_clzero_buffers(ctx: *mut u8) {
    // SAFETY: verified instruction-by-instruction against `+0x04e8aa10..+0x04e8ab25`.
    // Five contiguous ranges: 0x40+0x3980=0x39c0, +0x1b80=0x5540, +0x0cc0=0x6200,
    // +0x0ec0=0x70c0, +0x0380=0x7440 (total 0x7400 bytes), plus 32 B at +0xda40,
    // 32 B at +0xdac0, and u64 mask 0xffffffffff at +0x20.
    unsafe {
        std::ptr::write_bytes(ctx.add(0x40), 0, 0x7400);
        std::ptr::write_bytes(ctx.add(0xda40), 0, 32);
        std::ptr::write_bytes(ctx.add(0xdac0), 0, 32);
        (ctx.add(0x20) as *mut u64).write(0x0000_00ff_ffff_ffff);
    }
}

/// `VIS_DecrementNodePendingCount` (`+0x04e53880`, 400 B, 0.19% of 5m drive).
pub const VIS_DECREMENT_NODE_PENDING_RVA: usize = 0x04e5_3880;
pub const VIS_DECREMENT_NODE_PENDING_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb6, 0x82, 0xcb, 0x00, 0x00, 0x00, 0x48, 0x89,
];

const VIS_NODE_REJECT_HELPER_RVA: usize = 0x04e5_3a10;
const VIS_NODE_REJECT_PRE_RVA: usize = 0x0003_f890;
const VIS_NODE_ACCEPT_PRE_RVA: usize = 0x0003_f470;
const VIS_NODE_ACCEPT_POST_RVA: usize = 0x04e5_46d0;

type VisCallbackFn = unsafe extern "win64" fn(*mut u8, *mut u8) -> u8;
type VisRejectPreFn = unsafe extern "win64" fn(*mut u8, *mut u8);
type VisRejectHelperFn = unsafe extern "win64" fn(*mut u8, *mut u8, *mut u8);
type VisAcceptPreFn = unsafe extern "win64" fn(*mut u8, *mut u8);
type VisAcceptPostFn = unsafe extern "win64" fn(*mut u8, *mut u8);

#[cold]
#[inline(never)]
unsafe fn vis_decrement_node_zero(mgr: *mut u8, node: *mut u8) -> u32 {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe {
        let obj = (node.add(0x80) as *const *mut u8).read();
        let mut accepted = true;
        if node.add(0xe0).read() == 1 {
            accepted = false;
        } else {
            let m16 = (node.add(0xe4) as *const u16).read();
            if m16 != 0 && (m16 & (obj.add(0x5e) as *const u16).read()) == 0 {
                accepted = false;
            } else if (node.add(0xe1).read() & obj.add(0x70).read()) != node.add(0xe2).read() {
                accepted = false;
            } else {
                let cb_obj = (node.add(0xe8) as *const *mut u8).read();
                if !cb_obj.is_null() {
                    node.add(0xf7).write(1);
                    let aligned_cb = ((cb_obj as usize).wrapping_add(0xf) & !0xfusize) as *mut u8;
                    let cb_fn: VisCallbackFn =
                        std::mem::transmute((cb_obj.add(0x50) as *const usize).read());
                    if cb_fn(aligned_cb, node) == 0 {
                        accepted = false;
                    }
                }
            }
        }

        if !accepted {
            if node.add(0xf8).read() == 1 {
                let sub = (mgr.add(0xa90) as *const *mut u8).read();
                let pre: VisRejectPreFn = std::mem::transmute(base + VIS_NODE_REJECT_PRE_RVA);
                pre(sub, node);
            }
            let helper: VisRejectHelperFn = std::mem::transmute(base + VIS_NODE_REJECT_HELPER_RVA);
            helper(obj, node, mgr);
            return 0;
        }

        let idx_u16 = (node.add(0xce) as *const u16).read();
        let idx_i32 = i32::from(idx_u16 as i16);
        let bucket = (mgr.add(0xa90) as *const *mut u8).read();
        let word_idx = ((idx_i32 as u32) >> 6) as usize;
        let bit_pos = (!idx_i32 as u32) & 63;
        let word_ptr = bucket.add(0x1870 + word_idx * 8) as *mut u64;
        let old_word = word_ptr.read();
        let bit = 1u64 << bit_pos;
        if (old_word & bit) == 0 {
            word_ptr.write(old_word | bit);
            let cnt_ptr = bucket.add(0x1a94) as *mut u16;
            let prev_cnt = cnt_ptr.read();
            cnt_ptr.write(prev_cnt.wrapping_add(1));
            let min_ptr = bucket.add(0x1a90) as *mut u16;
            let max_ptr = bucket.add(0x1a92) as *mut u16;
            if prev_cnt == 0 {
                min_ptr.write(idx_u16);
                max_ptr.write(idx_u16);
            } else if i32::from(min_ptr.read()) > idx_i32 {
                min_ptr.write(idx_u16);
            } else if u32::from(max_ptr.read()) < (idx_i32 as u32) {
                max_ptr.write(idx_u16);
            }
        }

        if node.add(0xf4).read() == 0 && node.add(0xf8).read() == 0 {
            let pre: VisAcceptPreFn = std::mem::transmute(base + VIS_NODE_ACCEPT_PRE_RVA);
            pre(bucket, node);
            let post: VisAcceptPostFn = std::mem::transmute(base + VIS_NODE_ACCEPT_POST_RVA);
            post(bucket, node);
        }
        1
    }
}

/// Replacement for `VIS_DecrementNodePendingCount` (`+0x04e53880`, 400 B):
/// turns the common non-zero counter return into a zero-push leaf function and
/// outlines the zero-reach completion path (`#[cold]`).
pub extern "win64" fn recomp_vis_decrement_node_pending(
    mgr: *mut u8,
    node: *mut u8,
    flag: u8,
) -> u32 {
    // SAFETY: verified instruction-by-instruction against `+0x04e53880..+0x04e53a0f`.
    unsafe {
        let p_cnt = node.add(0xcb);
        let cnt = p_cnt.read().wrapping_sub(1);
        p_cnt.write(cnt);
        if flag == 0 {
            let p_sub = node.add(0xcc);
            p_sub.write(p_sub.read().wrapping_sub(1));
        }
        if cnt != 0 {
            return 0;
        }
        vis_decrement_node_zero(mgr, node)
    }
}

/// `ENTITY_HasActiveChildFlag` (`+0x00116200`, 86 B, 0.11% of 10m drive).
pub const ENTITY_HAS_ACTIVE_CHILD_FLAG_RVA: usize = 0x0011_6200;
pub const ENTITY_HAS_ACTIVE_CHILD_FLAG_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x31, 0xc0, 0x48, 0x83, 0x79, 0x18, 0x00, 0x74, 0x3e,
];

/// Replacement for `ENTITY_HasActiveChildFlag` (`+0x00116200`, 86 B):
/// inlines the 18-byte flag predicate `+0x4f48c60` (`(b & 7) == 2`), turning the
/// entire loop into a zero-push, zero-call leaf with next-element prefetch.
pub extern "win64" fn recomp_entity_has_active_child_flag(entity: *const u8) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x00116200` and `+0x4f48c60`.
    unsafe {
        if (entity.add(0x18) as *const usize).read() == 0 || entity.add(0x3c).read() == 2 {
            return 0;
        }
        let list = (entity.add(0x70) as *const *const u8).read();
        let count = (list.add(4) as *const u32).read() as usize;
        if count == 0 {
            return 0;
        }
        let arr = list.add(8) as *const *const u8;
        for i in 0..count {
            #[cfg(target_arch = "x86_64")]
            if i + 1 < count {
                let next = arr.add(i + 1).read();
                core::arch::x86_64::_mm_prefetch(
                    next.add(0x8c) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
            let item = arr.add(i).read();
            if (item.add(0x8c).read() & 0x7) == 0x2 {
                return 1;
            }
        }
        0
    }
}

/// `STREAM_IsHandleFlagBitSet` (`+0x04e51f40`, 115 B, 0.12% of 10m drive).
pub const STREAM_IS_HANDLE_FLAG_BIT_SET_RVA: usize = 0x04e5_1f40;
pub const STREAM_IS_HANDLE_FLAG_BIT_SET_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0xe8, 0x54, 0xce, 0xf4, 0xff, 0x81, 0xe6, 0xff, 0xff,
];

const STREAM_HANDLE_MGR_PTR_RVA: usize = 0x0764_b240;

/// Replacement for `STREAM_IsHandleFlagBitSet` (`+0x04e51f40`, 115 B):
/// inlines the 1-instruction singleton getter `+0x4d9eda0` (`mov rax, [rip+...]`)
/// to turn the bitset probe into a zero-push, zero-call leaf function.
pub extern "win64" fn recomp_stream_is_handle_flag_bit_set(handle: u32) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x04e51f40` and `+0x4d9eda0`.
    unsafe {
        let mgr = ((base + STREAM_HANDLE_MGR_PTR_RVA) as *const *const u8).read();
        let masked = handle & 0x0fff_ffff;
        if masked == 0x0fff_ffff {
            let sub = (mgr.add(0x7688) as *const *const u8).read();
            let v = (sub.add(0x10_4948) as *const u32).read();
            return u8::from((v & 0x4000) != 0);
        }
        let prod = u64::from(masked).wrapping_mul(0x1049_49cd);
        let word_idx = (prod >> 42) as usize;
        let q = (prod >> 37) as u32;
        let bucket = masked.wrapping_sub(q.wrapping_mul(0x1f7)) as usize;
        let bitset = (mgr.add(bucket * 160 + 0x68) as *const *const u32).read();
        let word = bitset.add(word_idx).read();
        u8::from((word & (1u32 << (q & 31))) != 0)
    }
}

/// `ENTITY_DispatchRangeVfunc4` (`+0x02678660`, 93 B, 0.10% of 10m drive).
pub const ENTITY_DISPATCH_RANGE_VFUNC4_RVA: usize = 0x0267_8660;
pub const ENTITY_DISPATCH_RANGE_VFUNC4_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x39, 0xd1, 0x74, 0x4b, 0x48, 0x89, 0xcf, 0x48, 0x89,
];

/// Replacement for `ENTITY_DispatchRangeVfunc4` (`+0x02678660`, 93 B):
/// replaces cache-bypassing `prefetchnta [next_obj + 0x20]` with temporal
/// `prefetcht0` so dispatched entity headers stay warm in L1/L2/L3.
pub extern "win64" fn recomp_entity_dispatch_range_vfunc4(
    mut cur: *const u8,
    end: *const u8,
) {
    if cur == end {
        return;
    }
    // SAFETY: verified instruction-by-instruction against `+0x02678660..+0x026786bc`.
    unsafe {
        while cur != end {
            let next = cur.add(0x20);
            #[cfg(target_arch = "x86_64")]
            if next < end && (next.add(0xc).read() & 1) != 0 {
                let next_obj = (next as *const *const u8).read();
                if !next_obj.is_null() {
                    core::arch::x86_64::_mm_prefetch(
                        next_obj.add(0x20) as *const i8,
                        core::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            let obj = if (cur.add(0xc).read() & 1) != 0 {
                (cur as *const *mut u8).read()
            } else {
                std::ptr::null_mut()
            };
            let target = (obj.add(0x28) as *const *mut u8).read();
            let vtbl = (target as *const *const usize).read();
            let vfunc: unsafe extern "win64" fn(*mut u8, *mut u8) =
                std::mem::transmute(vtbl.add(4).read());
            vfunc(target, obj);
            cur = next;
        }
    }
}

// ---------------------------------------------------------------------------
// `VIS_AccumulateEntityBitsets` (`+0x5563be0`, 512 B):
// Replaces scalar u32 bitset OR loop with 8-wide AVX2 `vpor` (unrolled 2x = 64 B)
// and replaces unconditional per-dword double `lock orl` with AVX2 zero-skipping
// + read-before-RMW atomic ORs.

pub const VIS_ACCUMULATE_ENTITY_BITSETS_RVA: usize = 0x0556_3be0;
pub const VIS_ACCUMULATE_ENTITY_BITSETS_PROLOGUE: &[u8] = &[
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
    0x48, 0x83, 0xec, 0x18, 0x48, 0x8d, 0x6c, 0x24, 0x10, 0x41, 0x89, 0xd6,
];

const VIS_GET_BITSET_FN_RVA: usize = 0x04ee_bc10;
const VIS_GET_STRIDE_BITS_FN_RVA: usize = 0x052e_d310;
const VIS_SLOT_INDEX_RVA: usize = 0x0ab4_33cc;
const VIS_LIST_INDEX_BASE_RVA: usize = 0x0ab4_3088 + 0x1d0;
const VIS_CTX_INDEX_RVA: usize = 0x0a21_0d10;
const VIS_CTX_ARRAY_RVA: usize = 0x097d_fe58;

#[inline(always)]
unsafe fn or_u32_words_fast(dst: *mut u32, src: *const u32, n: usize) {
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: caller guarantees `dst` and `src` are valid for `n` u32 elements.
    unsafe {
        use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256};
        while i + 16 <= n {
            let d0 = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(dst.add(i + 8) as *const __m256i);
            let s1 = _mm256_loadu_si256(src.add(i + 8) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_or_si256(d0, s0));
            _mm256_storeu_si256(dst.add(i + 8) as *mut __m256i, _mm256_or_si256(d1, s1));
            i += 16;
        }
        while i + 8 <= n {
            let d0 = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_or_si256(d0, s0));
            i += 8;
        }
    }
    // SAFETY: `i < n`.
    unsafe {
        while i < n {
            *dst.add(i) |= *src.add(i);
            i += 1;
        }
    }
}

#[inline(always)]
unsafe fn atomic_or_sparse_pair(
    local: *const u32,
    dst0: *const AtomicU32,
    dst1: *const AtomicU32,
    n: usize,
) {
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: caller guarantees all three buffers hold at least `n` u32 elements.
    unsafe {
        use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_testz_si256};
        while i + 8 <= n {
            let v = _mm256_loadu_si256(local.add(i) as *const __m256i);
            if _mm256_testz_si256(v, v) == 0 {
                for k in 0..8 {
                    let w = *local.add(i + k);
                    if w != 0 {
                        let idx = (i + k) & 0x07ff_ffff;
                        let a0 = &*dst0.add(idx);
                        if (a0.load(Relaxed) & w) != w {
                            a0.fetch_or(w, Relaxed);
                        }
                        let a1 = &*dst1.add(idx);
                        if (a1.load(Relaxed) & w) != w {
                            a1.fetch_or(w, Relaxed);
                        }
                    }
                }
            }
            i += 8;
        }
    }
    // SAFETY: `i < n`.
    unsafe {
        while i < n {
            let w = *local.add(i);
            if w != 0 {
                let idx = i & 0x07ff_ffff;
                let a0 = &*dst0.add(idx);
                if (a0.load(Relaxed) & w) != w {
                    a0.fetch_or(w, Relaxed);
                }
                let a1 = &*dst1.add(idx);
                if (a1.load(Relaxed) & w) != w {
                    a1.fetch_or(w, Relaxed);
                }
            }
            i += 1;
        }
    }
}

pub extern "win64" fn recomp_vis_accumulate_entity_bitsets(start: u32, stride: u32) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x5563be0..+0x5563ddf`.
    unsafe {
        let get_bitset: unsafe extern "win64" fn(u8) -> *const u8 =
            std::mem::transmute(base + VIS_GET_BITSET_FN_RVA);
        let get_stride_bits: unsafe extern "win64" fn() -> u32 =
            std::mem::transmute(base + VIS_GET_STRIDE_BITS_FN_RVA);

        let bs0 = get_bitset(0);
        let bs1 = get_bitset(1);
        let stride_bits = get_stride_bits();

        let bit_count = *(bs0.add(0x0c) as *const i32);
        let rounded = bit_count.wrapping_add(0x1f);
        if (rounded as u32) < 0x20 {
            return;
        }
        let n_words = ((rounded >> 5) as u32).max(1) as usize;

        let slot_idx = *((base + VIS_SLOT_INDEX_RVA) as *const u32) as usize;
        let list_idx = *((base + VIS_LIST_INDEX_BASE_RVA) as *const u32).add(slot_idx) as usize;
        let ctx_idx = *((base + VIS_CTX_INDEX_RVA) as *const i32) as isize;
        let ctx_base = ((base + VIS_CTX_ARRAY_RVA) as *const u8).offset(ctx_idx * 0x548);
        let list_hdr = *(ctx_base.add(0x210 + list_idx * 24) as *const *const u8);
        let count = *(list_hdr.add(0x24) as *const u32);
        if start >= count {
            return;
        }

        let mut stack_buf = [0u32; 2048];
        let mut heap_buf = if n_words > stack_buf.len() {
            vec![0u32; n_words]
        } else {
            Vec::new()
        };
        let local_ptr = if n_words <= stack_buf.len() {
            stack_buf.as_mut_ptr()
        } else {
            heap_buf.as_mut_ptr()
        };

        let entries = *(list_hdr.add(0x28) as *const *const u8);
        let mut idx = start;
        let mut any_or = false;
        while idx < count {
            let entry = entries.add((idx as usize) << 5);
            let obj = *(entry as *const *const u8);
            let ty = *obj.add(0x30);
            if (ty & 0xfe) != 2 {
                let mut skip = false;
                if ty == 4 {
                    let sub = *(entry.add(0x08) as *const *const u8);
                    let sub_ty = *sub.add(0x138) as u32;
                    if sub_ty <= 0x19 && ((0x022c_0000u32 >> sub_ty) & 1) != 0 {
                        skip = true;
                    }
                }
                if !skip {
                    let vis = *(obj.add(0x20) as *const *const u8);
                    if !vis.is_null() && *(vis.add(0xb4) as *const i32) > 0 {
                        let flags = *(entry.add(0x1e) as *const u16) as u32;
                        let bit_idx = (flags & 0x1f).trailing_zeros();
                        let word_off = (bit_idx.wrapping_mul(stride_bits) >> 5) as usize;
                        let src = (*(vis.add(0xa8) as *const *const u32)).add(word_off);
                        or_u32_words_fast(local_ptr, src, n_words);
                        any_or = true;
                    }
                }
            }
            idx = idx.wrapping_add(stride);
        }

        if any_or {
            let dst0 = *(bs0 as *const *const AtomicU32);
            let dst1 = *(bs1 as *const *const AtomicU32);
            atomic_or_sparse_pair(local_ptr, dst0, dst1, n_words);
        }
    }
}

// ---------------------------------------------------------------------------
// `BEZIER_ComputeArcLength` (`+0x4e2ce30`, 374 B):
// Inlines `+0x4e2cfb0` -> `+0x4e2cfe0` (cubic/quadratic Bezier evaluator) in
// Horner polynomial form and uses 8-wide AVX2 FMA + `vsqrtps` for `steps >= 8`,
// eliminating `2*(steps+1)` nested calls, stack spills, and `vrsqrtps` chains.

pub const BEZIER_COMPUTE_ARC_LENGTH_RVA: usize = 0x04e2_ce30;
pub const BEZIER_COMPUTE_ARC_LENGTH_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xc0, 0x00, 0x00,
    0x00, 0xc5, 0x78, 0x29, 0x9c, 0x24, 0xb0, 0x00, 0x00, 0x00, 0xc5, 0x78,
];

#[inline(always)]
fn bezier_arc_length_cubic(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    t0: f32,
    t1: f32,
    steps: usize,
) -> f32 {
    const EPS: f32 = f32::from_bits(0x0080_0000);
    // Convert Bernstein basis to Horner polynomial:
    // P(t) = ((c3*t + c2)*t + c1)*t + c0
    let c0 = p0;
    let c1 = [3.0 * (p1[0] - p0[0]), 3.0 * (p1[1] - p0[1]), 3.0 * (p1[2] - p0[2])];
    let c2 = [
        3.0 * (p0[0] - 2.0 * p1[0] + p2[0]),
        3.0 * (p0[1] - 2.0 * p1[1] + p2[1]),
        3.0 * (p0[2] - 2.0 * p1[2] + p2[2]),
    ];
    let c3 = [
        -p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0],
        -p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1],
        -p0[2] + 3.0 * p1[2] - 3.0 * p2[2] + p3[2],
    ];
    let eval_scalar = |t: f32| -> [f32; 3] {
        [
            ((c3[0] * t + c2[0]) * t + c1[0]) * t + c0[0],
            ((c3[1] * t + c2[1]) * t + c1[1]) * t + c0[1],
            ((c3[2] * t + c2[2]) * t + c1[2]) * t + c0[2],
        ]
    };

    let dt = (t1 - t0) / (steps as f32);
    let mut prev = eval_scalar(t0);
    let mut acc = 0.0f32;
    let mut i = 1usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    if steps >= 8 {
        // SAFETY: compiled with AVX2+FMA.
        unsafe {
            use core::arch::x86_64::*;
            let vc0x = _mm256_set1_ps(c0[0]);
            let vc1x = _mm256_set1_ps(c1[0]);
            let vc2x = _mm256_set1_ps(c2[0]);
            let vc3x = _mm256_set1_ps(c3[0]);
            let vc0y = _mm256_set1_ps(c0[1]);
            let vc1y = _mm256_set1_ps(c1[1]);
            let vc2y = _mm256_set1_ps(c2[1]);
            let vc3y = _mm256_set1_ps(c3[1]);
            let vc0z = _mm256_set1_ps(c0[2]);
            let vc1z = _mm256_set1_ps(c1[2]);
            let vc2z = _mm256_set1_ps(c2[2]);
            let vc3z = _mm256_set1_ps(c3[2]);
            let veps = _mm256_set1_ps(EPS);
            let vdt = _mm256_set1_ps(dt);
            let vt0 = _mm256_set1_ps(t0);
            let vstep = _mm256_set1_ps(8.0);
            let mut vidx = _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
            let mut vacc = _mm256_setzero_ps();

            while i + 7 <= steps {
                let vt = _mm256_fmadd_ps(vidx, vdt, vt0);
                let x = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(vc3x, vt, vc2x), vt, vc1x), vt, vc0x);
                let y = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(vc3y, vt, vc2y), vt, vc1y), vt, vc0y);
                let z = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(vc3z, vt, vc2z), vt, vc1z), vt, vc0z);

                let mut xa = [0.0f32; 8];
                let mut ya = [0.0f32; 8];
                let mut za = [0.0f32; 8];
                _mm256_storeu_ps(xa.as_mut_ptr(), x);
                _mm256_storeu_ps(ya.as_mut_ptr(), y);
                _mm256_storeu_ps(za.as_mut_ptr(), z);

                let px = _mm256_setr_ps(prev[0], xa[0], xa[1], xa[2], xa[3], xa[4], xa[5], xa[6]);
                let py = _mm256_setr_ps(prev[1], ya[0], ya[1], ya[2], ya[3], ya[4], ya[5], ya[6]);
                let pz = _mm256_setr_ps(prev[2], za[0], za[1], za[2], za[3], za[4], za[5], za[6]);

                let dx = _mm256_sub_ps(x, px);
                let dy = _mm256_sub_ps(y, py);
                let dz = _mm256_sub_ps(z, pz);
                let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
                let mask = _mm256_cmp_ps(d2, veps, _CMP_GE_OQ);
                let len = _mm256_and_ps(mask, _mm256_sqrt_ps(d2));
                vacc = _mm256_add_ps(vacc, len);

                prev = [xa[7], ya[7], za[7]];
                vidx = _mm256_add_ps(vidx, vstep);
                i += 8;
            }

            let lo = _mm256_castps256_ps128(vacc);
            let hi = _mm256_extractf128_ps(vacc, 1);
            let sum4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum4);
            let sum2 = _mm_add_ps(sum4, shuf);
            let shuf2 = _mm_movehl_ps(shuf, sum2);
            acc = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
        }
    }

    while i <= steps {
        let t = t0 + (i as f32) * dt;
        let cur = eval_scalar(t);
        let dx = prev[0] - cur[0];
        let dy = prev[1] - cur[1];
        let dz = prev[2] - cur[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 >= EPS {
            acc += d2.sqrt();
        }
        prev = cur;
        i += 1;
    }
    acc
}

pub extern "win64" fn recomp_bezier_compute_arc_length(
    curve: *const u8,
    out_len: *mut [f32; 4],
    t0_ptr: *const [f32; 4],
    t1_ptr: *const [f32; 4],
) {
    // SAFETY: verified instruction-by-instruction against `+0x4e2ce30`, `+0x4e2cfb0`, `+0x4e2cfe0`.
    unsafe {
        let steps = *curve.add(0x49) as usize;
        if steps == 0 {
            out_len.write([0.0; 4]);
            return;
        }
        let degree = *curve.add(0x48);
        let t0 = (*t0_ptr)[0];
        let t1 = (*t1_ptr)[0];

        let acc = if degree == 4 {
            let p0 = *(curve as *const [f32; 4]);
            let p1 = *(curve.add(0x10) as *const [f32; 4]);
            let p2 = *(curve.add(0x20) as *const [f32; 4]);
            let p3 = *(curve.add(0x30) as *const [f32; 4]);
            bezier_arc_length_cubic(
                [p0[0], p0[1], p0[2]],
                [p1[0], p1[1], p1[2]],
                [p2[0], p2[1], p2[2]],
                [p3[0], p3[1], p3[2]],
                t0,
                t1,
                steps,
            )
        } else if degree == 3 {
            const EPS: f32 = f32::from_bits(0x0080_0000);
            let p0 = *(curve as *const [f32; 4]);
            let p1 = *(curve.add(0x10) as *const [f32; 4]);
            let p2 = *(curve.add(0x20) as *const [f32; 4]);
            let c0 = [p0[0], p0[1], p0[2]];
            let c1 = [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1]), 2.0 * (p1[2] - p0[2])];
            let c2 = [
                p0[0] - 2.0 * p1[0] + p2[0],
                p0[1] - 2.0 * p1[1] + p2[1],
                p0[2] - 2.0 * p1[2] + p2[2],
            ];
            let eval = |t: f32| -> [f32; 3] {
                [
                    (c2[0] * t + c1[0]) * t + c0[0],
                    (c2[1] * t + c1[1]) * t + c0[1],
                    (c2[2] * t + c1[2]) * t + c0[2],
                ]
            };
            let dt = (t1 - t0) / (steps as f32);
            let mut prev = eval(t0);
            let mut sum = 0.0f32;
            for i in 1..=steps {
                let cur = eval(t0 + (i as f32) * dt);
                let dx = prev[0] - cur[0];
                let dy = prev[1] - cur[1];
                let dz = prev[2] - cur[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= EPS {
                    sum += d2.sqrt();
                }
                prev = cur;
            }
            sum
        } else {
            0.0
        };

        out_len.write([acc, acc, acc, acc]);
    }
}

// ---------------------------------------------------------------------------
// `CACHE_LookupSpinBucket` (`+0x4e2ad60`, 209 B):
// Replaces an unpaused stack-increment spinloop hammering `lock cmpxchg` with
// TTAS (`load(Relaxed) == 0`) + `spin_loop()` (`pause`) and prefetches
// `node->next` during the linked-list bucket walk.

pub const CACHE_LOOKUP_SPIN_BUCKET_RVA: usize = 0x04e2_ad60;
pub const CACHE_LOOKUP_SPIN_BUCKET_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x8b, 0x99, 0xd0, 0x12, 0x00,
    0x00, 0x89, 0xd2, 0x41, 0xba, 0x01, 0x00, 0x00, 0x00, 0x31, 0xc0, 0x48,
];

const CACHE_HIT_COPY_FN_RVA: usize = 0x04e2_aaa0;

pub extern "win64" fn recomp_cache_lookup_spin_bucket(
    table: *const u8,
    bucket_idx: u32,
    key_u64: u64,
    key_u16: u16,
    out_ptr: *mut u8,
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e2ad60..+0x4e2ae30`.
    unsafe {
        let bucket_off = (bucket_idx as usize) << 4;
        let buckets = *(table.add(0x12d0) as *const *const u8);
        let lock = &*(buckets.add(bucket_off + 8) as *const AtomicU32);

        if lock.compare_exchange_weak(0, 1, Acquire, Relaxed).is_err() {
            loop {
                while lock.load(Relaxed) != 0 {
                    core::hint::spin_loop();
                }
                if lock.compare_exchange_weak(0, 1, Acquire, Relaxed).is_ok() {
                    break;
                }
            }
        }

        let buckets_now = *(table.add(0x12d0) as *const *const u8);
        let mut node = *(buckets_now.add(bucket_off) as *const *const u8);
        let mut found = 0u8;
        while !node.is_null() {
            let next = *(node.add(0x10) as *const *const u8);
            #[cfg(target_arch = "x86_64")]
            if !next.is_null() {
                core::arch::x86_64::_mm_prefetch(next as *const i8, core::arch::x86_64::_MM_HINT_T0);
            }
            if *(node as *const u64) == key_u64 && *(node.add(0x1c) as *const u16) == key_u16 {
                let stamp = *(table.add(0x12dc) as *const u32);
                let val_ptr = *(node.add(0x08) as *const *mut u32);
                *val_ptr = stamp;
                let copy_fn: unsafe extern "win64" fn(*mut u8, *const u8, u8) =
                    std::mem::transmute(base + CACHE_HIT_COPY_FN_RVA);
                copy_fn(out_ptr, node, 1);
                found = 1;
                break;
            }
            node = next;
        }

        lock.store(0, Release);
        found
    }
}

// ---------------------------------------------------------------------------
// `BEZIER_ClosestPoint` (`+0x51bcd80`, 628 B):
// Inlines `+0x4e2cfe0` (`BEZIER_Eval`) in Horner polynomial form using
// register-only 4-lane vector math, eliminating `steps + 1` calls, stack
// spills, and 6x `vhaddps` + `vrcpps` Newton-Raphson chains per segment.

pub const BEZIER_CLOSEST_POINT_RVA: usize = 0x051b_cd80;
pub const BEZIER_CLOSEST_POINT_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0x08, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24,
];

#[inline(always)]
fn bezier_closest_point_step(
    p_prev: [f32; 4],
    p_cur: [f32; 4],
    q: [f32; 4],
    t: f32,
    neg_dt: f32,
    best_d2: &mut f32,
    best_t: &mut f32,
    best_pt: &mut [f32; 4],
    updated: &mut bool,
) {
    const SEG_EPS: f32 = f32::from_bits(0x2b8c_bccc); // 1e-12f32
    let seg = [
        p_cur[0] - p_prev[0],
        p_cur[1] - p_prev[1],
        p_cur[2] - p_prev[2],
        p_cur[3] - p_prev[3],
    ];
    let to_q = [q[0] - p_prev[0], q[1] - p_prev[1], q[2] - p_prev[2]];
    let seg_len2 = seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2];
    let u = if SEG_EPS < seg_len2 {
        let dot = seg[0] * to_q[0] + seg[1] * to_q[1] + seg[2] * to_q[2];
        (dot / seg_len2).max(0.0).min(1.0)
    } else {
        0.0
    };
    let proj = [
        u.mul_add(seg[0], p_prev[0]),
        u.mul_add(seg[1], p_prev[1]),
        u.mul_add(seg[2], p_prev[2]),
        u.mul_add(seg[3], p_prev[3]),
    ];
    let dx = proj[0] - q[0];
    let dy = proj[1] - q[1];
    let dz = proj[2] - q[2];
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2 <= *best_d2 {
        *best_d2 = d2;
        *best_t = (1.0 - u).mul_add(neg_dt, t);
        *best_pt = proj;
        *updated = true;
    }
}

pub extern "win64" fn recomp_bezier_closest_point(
    out_t: *mut [f32; 4],
    pts: *const [f32; 4],
    degree: u32,
    steps: i32,
    query_pt: *const [f32; 4],
    out_closest: *mut [f32; 4],
) {
    // SAFETY: verified instruction-by-instruction against `+0x51bcd80..+0x51bcff3`
    // and `+0x4e2cfe0..+0x4e2d06e`.
    unsafe {
        if steps <= 0 {
            out_t.write([0.0; 4]);
            return;
        }
        let dt = 1.0f32 / (steps as f32);
        let neg_dt = -dt;
        let mut q = query_pt.read();
        let mut best_d2 = f32::MAX;
        let mut best_t = 0.0f32;
        let mut t = 0.0f32;
        let alias_closest = !out_closest.is_null() && (out_closest as *const [f32; 4] == query_pt);

        if degree == 4 {
            let p0 = pts.read();
            let p1 = pts.add(1).read();
            let p2 = pts.add(2).read();
            let p3 = pts.add(3).read();
            let c0 = p0;
            let c1 = [
                3.0 * (p1[0] - p0[0]),
                3.0 * (p1[1] - p0[1]),
                3.0 * (p1[2] - p0[2]),
                3.0 * (p1[3] - p0[3]),
            ];
            let c2 = [
                3.0 * (p0[0] - 2.0 * p1[0] + p2[0]),
                3.0 * (p0[1] - 2.0 * p1[1] + p2[1]),
                3.0 * (p0[2] - 2.0 * p1[2] + p2[2]),
                3.0 * (p0[3] - 2.0 * p1[3] + p2[3]),
            ];
            let c3 = [
                -p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0],
                -p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1],
                -p0[2] + 3.0 * p1[2] - 3.0 * p2[2] + p3[2],
                -p0[3] + 3.0 * p1[3] - 3.0 * p2[3] + p3[3],
            ];
            let mut p_prev = p0;
            let mut best_pt = p0;
            let mut any_updated = false;
            for _ in 0..steps {
                t += dt;
                let p_cur = [
                    c3[0].mul_add(t, c2[0]).mul_add(t, c1[0]).mul_add(t, c0[0]),
                    c3[1].mul_add(t, c2[1]).mul_add(t, c1[1]).mul_add(t, c0[1]),
                    c3[2].mul_add(t, c2[2]).mul_add(t, c1[2]).mul_add(t, c0[2]),
                    c3[3].mul_add(t, c2[3]).mul_add(t, c1[3]).mul_add(t, c0[3]),
                ];
                let mut step_upd = false;
                bezier_closest_point_step(
                    p_prev,
                    p_cur,
                    q,
                    t,
                    neg_dt,
                    &mut best_d2,
                    &mut best_t,
                    &mut best_pt,
                    &mut step_upd,
                );
                if step_upd {
                    any_updated = true;
                    if alias_closest {
                        out_closest.write(best_pt);
                        q = query_pt.read();
                    }
                }
                p_prev = p_cur;
            }
            if any_updated && !out_closest.is_null() && !alias_closest {
                out_closest.write(best_pt);
            }
        } else if degree == 3 {
            let p0 = pts.read();
            let p1 = pts.add(1).read();
            let p2 = pts.add(2).read();
            let c0 = p0;
            let c1 = [
                2.0 * (p1[0] - p0[0]),
                2.0 * (p1[1] - p0[1]),
                2.0 * (p1[2] - p0[2]),
                2.0 * (p1[3] - p0[3]),
            ];
            let c2 = [
                p0[0] - 2.0 * p1[0] + p2[0],
                p0[1] - 2.0 * p1[1] + p2[1],
                p0[2] - 2.0 * p1[2] + p2[2],
                p0[3] - 2.0 * p1[3] + p2[3],
            ];
            let mut p_prev = p0;
            let mut best_pt = p0;
            let mut any_updated = false;
            for _ in 0..steps {
                t += dt;
                let p_cur = [
                    c2[0].mul_add(t, c1[0]).mul_add(t, c0[0]),
                    c2[1].mul_add(t, c1[1]).mul_add(t, c0[1]),
                    c2[2].mul_add(t, c1[2]).mul_add(t, c0[2]),
                    c2[3].mul_add(t, c1[3]).mul_add(t, c0[3]),
                ];
                let mut step_upd = false;
                bezier_closest_point_step(
                    p_prev,
                    p_cur,
                    q,
                    t,
                    neg_dt,
                    &mut best_d2,
                    &mut best_t,
                    &mut best_pt,
                    &mut step_upd,
                );
                if step_upd {
                    any_updated = true;
                    if alias_closest {
                        out_closest.write(best_pt);
                        q = query_pt.read();
                    }
                }
                p_prev = p_cur;
            }
            if any_updated && !out_closest.is_null() && !alias_closest {
                out_closest.write(best_pt);
            }
        } else {
            let zero = [0.0f32; 4];
            let mut best_pt = zero;
            let mut any_updated = false;
            for _ in 0..steps {
                t += dt;
                let mut step_upd = false;
                bezier_closest_point_step(
                    zero,
                    zero,
                    q,
                    t,
                    neg_dt,
                    &mut best_d2,
                    &mut best_t,
                    &mut best_pt,
                    &mut step_upd,
                );
                if step_upd {
                    any_updated = true;
                    if alias_closest {
                        out_closest.write(best_pt);
                        q = query_pt.read();
                    }
                }
            }
            if any_updated && !out_closest.is_null() && !alias_closest {
                out_closest.write(best_pt);
            }
        }

        let clamped = best_t.max(0.0).min(1.0);
        out_t.write([clamped, clamped, clamped, clamped]);
    }
}

// ---------------------------------------------------------------------------
// `ANIM_CheckBonesMatchPose` (`+0x55925a0`, 628 B):
// Inlines `+0x4dacd30` (bone bitset test), hoists the invariant `flags`/`bits`
// base pointers out of both loops, and short-circuits immediately (`return 1`)
// on the first mismatched bone or set bit (function is 100% read-only).

pub const ANIM_CHECK_BONES_MATCH_POSE_RVA: usize = 0x0559_25a0;
pub const ANIM_CHECK_BONES_MATCH_POSE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x8c, 0x24,
];

#[inline(always)]
unsafe fn vec_within_eps_3(a: *const f32, b: *const f32) -> bool {
    const NEG_EPS: f32 = f32::from_bits(0xb400_0000);
    const POS_EPS: f32 = f32::from_bits(0x3400_0000);
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            let va = _mm_loadu_ps(a);
            let vb = _mm_loadu_ps(b);
            let lo = _mm_add_ps(vb, _mm_set1_ps(NEG_EPS));
            let hi = _mm_add_ps(vb, _mm_set1_ps(POS_EPS));
            let ok = _mm_and_ps(_mm_cmple_ps(lo, va), _mm_cmple_ps(va, hi));
            (_mm_movemask_ps(ok) & 0x7) == 0x7
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            let va = *(a as *const [f32; 4]);
            let vb = *(b as *const [f32; 4]);
            (vb[0] + NEG_EPS <= va[0] && va[0] <= vb[0] + POS_EPS)
                && (vb[1] + NEG_EPS <= va[1] && va[1] <= vb[1] + POS_EPS)
                && (vb[2] + NEG_EPS <= va[2] && va[2] <= vb[2] + POS_EPS)
        }
    }
}

#[inline(always)]
unsafe fn vec_within_eps_4(a: *const f32, b: *const f32) -> bool {
    const NEG_EPS: f32 = f32::from_bits(0xb400_0000);
    const POS_EPS: f32 = f32::from_bits(0x3400_0000);
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            let va = _mm_loadu_ps(a);
            let vb = _mm_loadu_ps(b);
            let lo = _mm_add_ps(vb, _mm_set1_ps(NEG_EPS));
            let hi = _mm_add_ps(vb, _mm_set1_ps(POS_EPS));
            let ok = _mm_and_ps(_mm_cmple_ps(lo, va), _mm_cmple_ps(va, hi));
            _mm_movemask_ps(ok) == 0xf
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            let va = *(a as *const [f32; 4]);
            let vb = *(b as *const [f32; 4]);
            (vb[0] + NEG_EPS <= va[0] && va[0] <= vb[0] + POS_EPS)
                && (vb[1] + NEG_EPS <= va[1] && va[1] <= vb[1] + POS_EPS)
                && (vb[2] + NEG_EPS <= va[2] && va[2] <= vb[2] + POS_EPS)
                && (vb[3] + NEG_EPS <= va[3] && va[3] <= vb[3] + POS_EPS)
        }
    }
}

pub extern "win64" fn recomp_anim_check_bones_match_pose(ctx: *const u8) -> u32 {
    // SAFETY: verified instruction-by-instruction against `+0x55925a0..+0x5592813`
    // and `+0x4dacd30..+0x4dacd5c`.
    unsafe {
        let bit_word_off = *(ctx.add(0x1d4) as *const i32);
        if bit_word_off > 0x40 {
            return 0;
        }
        let group_count = *(ctx.add(0x14) as *const u32) as usize;
        if group_count == 0 {
            return 2;
        }

        let pose_base = *(ctx as *const *const u8);
        let slot_off = (*(ctx.add(0x1d8) as *const i32) as isize) * 96;
        let flags_ptr = pose_base.offset(slot_off + 0x30) as *const u16;
        let bits_ptr =
            pose_base.offset(slot_off + (bit_word_off as isize) * 4 + 0x30) as *const u32;
        let ones = [1.0f32; 4];

        let mut bone_idx = 0u32;
        let mut active_idx = 0usize;

        for g in 0..group_count {
            let group = *(ctx.add(0x18 + g * 8) as *const *const u8);
            let n_bones = *(group.add(0x6c) as *const u16) as usize;
            if n_bones == 0 {
                continue;
            }
            let mut src = *(group.add(0x28) as *const *const u8);
            for _ in 0..n_bones {
                if *flags_ptr.add(bone_idx as usize) != 0xffff {
                    let word = *bits_ptr.add((bone_idx >> 5) as usize);
                    if ((word >> (bone_idx & 31)) & 1) != 0 {
                        return 1;
                    }
                    let pose = pose_base.add(active_idx * 48);
                    // Translation (3 lanes), rotation (4 lanes), scale (3 lanes), scale ~= 1.0 (3 lanes).
                    if !vec_within_eps_3(pose.add(0x10) as *const f32, src.add(0x10) as *const f32)
                        || !vec_within_eps_4(pose as *const f32, src as *const f32)
                        || !vec_within_eps_3(
                            pose.add(0x20) as *const f32,
                            src.add(0x20) as *const f32,
                        )
                        || !vec_within_eps_3(ones.as_ptr(), pose.add(0x20) as *const f32)
                    {
                        return 1;
                    }
                    active_idx += 1;
                }
                bone_idx = bone_idx.wrapping_add(1);
                src = src.add(0x50);
            }
        }
        2
    }
}

// ---------------------------------------------------------------------------
// `VIS_TestEntityAndSubmit` (`+0x43c6070`, 469 B):
// Loads the title TLS block ONCE instead of 5 separate `gs:[0x58]` reloads
// (`+0x1298`, `+0x1118`, `+0x1218`, `+0x1128`, `+0x1210`) and keeps the
// visibility/mode-filter hot path straight-line in registers.

pub const VIS_TEST_ENTITY_AND_SUBMIT_RVA: usize = 0x043c_6070;
pub const VIS_TEST_ENTITY_AND_SUBMIT_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48,
    0x8b, 0x31, 0x49, 0x89, 0xcf, 0x89, 0xd1, 0x48, 0x8b, 0x46, 0x08, 0x48,
];

const VIS_RESOLVE_MODE_FN_RVA: usize = 0x0325_a1d0;
const VIS_SUBMIT_ENTITY_FN_RVA: usize = 0x04e7_e620;

pub extern "win64" fn recomp_vis_test_entity_and_submit(ctx: *const u8, entity_idx: i32) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x43c6070..+0x43c6244`.
    unsafe {
        let list = *(ctx as *const *const u8);
        let entities = *(list.add(0x08) as *const *const *const u8);
        let entity = *entities.add(entity_idx as u32 as usize);
        let flags30 = *(entity.add(0x30) as *const u32) & 0xc0;
        if flags30 == 0x40 {
            return;
        }

        let cb1 = *(*(ctx.add(0x08) as *const *const usize));
        let out_vis = *(ctx.add(0x10) as *const *mut u32);
        if cb1 != 0 {
            let bounds_base = *(list.add(0x18) as *const *const u8);
            let bounds = bounds_base.offset(((entity_idx as isize) << 5) + 0x20);
            let f1: unsafe extern "win64" fn(*const u8) -> u32 = std::mem::transmute(cb1);
            let vis = f1(bounds);
            *out_vis = vis;
            if vis == 0 {
                return;
            }
        } else {
            *out_vis = 1;
        }

        let tls = super::sync::current_title_tls_block();
        let mut r14 = *(tls.add(0x1298) as *const *const u8);
        if r14.is_null() {
            let tbl_obj = *(ctx.add(0x18) as *const *const u8);
            let idx_arr = *(list.add(0x20) as *const *const u16);
            let slot = *idx_arr.offset(entity_idx as isize) as usize;
            let ptr_arr = *(tbl_obj.add(0x10) as *const *const *const u8);
            r14 = *ptr_arr.add(slot);
        }

        let cb2 = *(tls.add(0x1118) as *const usize);
        if cb2 != 0 {
            let f2: unsafe extern "win64" fn(*const u8) -> u8 = std::mem::transmute(cb2);
            if f2(*(r14 as *const *const u8)) == 0 {
                return;
            }
        }

        let mut mask = *(*(ctx.add(0x20) as *const *const u32));
        if mask == 0xffff_ffff {
            let tbl_obj = *(ctx.add(0x18) as *const *const u8);
            let idx_arr = *(list.add(0x20) as *const *const u16);
            let slot = *idx_arr.offset(entity_idx as isize) as usize;
            let ptr_arr = *(tbl_obj.add(0x10) as *const *const *const u8);
            mask = *(*ptr_arr.add(slot)).add(0x3c).cast::<u32>();
        }
        let masked = mask & *(*(ctx.add(0x28) as *const *const u32));
        if masked < 0x100 || (masked & 0xff) == 0 {
            return;
        }

        let cb3 = *(tls.add(0x1218) as *const usize);
        if cb3 != 0 {
            let f3: unsafe extern "win64" fn(i32) -> u8 = std::mem::transmute(cb3);
            if f3(entity_idx) == 0 {
                return;
            }
        }

        let mut local_idx = entity_idx;
        let mut local_mode = *(*(ctx.add(0x30) as *const *const u32));
        if local_mode == 4 {
            let cb4 = *(tls.add(0x1128) as *const usize);
            let arg_mode = if cb4 != 0 {
                let f4: unsafe extern "win64" fn(
                    *const u8,
                    *const u8,
                    *const u8,
                    *mut i32,
                    *mut u32,
                ) = std::mem::transmute(cb4);
                f4(r14, list, entity, &mut local_idx, &mut local_mode);
                if local_idx == -1 {
                    return;
                }
                local_mode
            } else {
                4
            };
            let resolve: unsafe extern "win64" fn(*const u8, *const u8, u32) -> u32 =
                std::mem::transmute(base + VIS_RESOLVE_MODE_FN_RVA);
            local_mode = resolve(r14, entity, arg_mode);
            if local_mode == 0x10 {
                return;
            }
        } else if flags30 == 0x80 {
            local_idx = local_idx.wrapping_add(1);
        }

        *(tls.add(0x1210) as *mut i32) = local_idx;
        let submit: unsafe extern "win64" fn(*const u8, u32, *const u8, i32) =
            std::mem::transmute(base + VIS_SUBMIT_ENTITY_FN_RVA);
        submit(r14, local_mode, list, local_idx);
    }
}

// ---------------------------------------------------------------------------
// `RAGE_AccumulateDrawStats` (`+0x4d9df60`, 268 B):
// Inlines all 3 leaf helpers (`+0x4d9e070`, `+0x4d9e090`, `+0x4d9e0b0`) into
// a zero-push, zero-call leaf function.

pub const RAGE_ACCUMULATE_DRAW_STATS_RVA: usize = 0x04d9_df60;
pub const RAGE_ACCUMULATE_DRAW_STATS_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30, 0xc5, 0xf8,
    0x29, 0x74, 0x24, 0x20, 0xf6, 0x42, 0x18, 0x01, 0x48, 0x89, 0xd7, 0x48,
];

#[inline(always)]
unsafe fn add_stat_triple(ptr: *mut u8, a: u64, b: u64) {
    unsafe {
        let p = ptr as *mut u64;
        *p = (*p).wrapping_add(1);
        *p.add(1) = (*p.add(1)).wrapping_add(a);
        *p.add(2) = (*p.add(2)).wrapping_add(b);
    }
}

pub extern "win64" fn recomp_rage_accumulate_draw_stats(stats: *mut u8, item: *const u8) {
    // SAFETY: verified instruction-by-instruction against `+0x4d9df60..+0x4d9e0e2`.
    unsafe {
        let flags = *item.add(0x18);
        let w1a = *(item.add(0x1a) as *const u16);
        let (a, b) = if (flags & 1) != 0 {
            let p10 = stats.add(0x10) as *mut u64;
            *p10 = (*p10).wrapping_add(1);
            (0u64, 0u64)
        } else {
            let p08 = stats.add(0x08) as *mut u64;
            *p08 = (*p08).wrapping_add(1);
            let a = (*(item.add(0x10) as *const u16) as u64)
                << if (flags & 0x08) != 0 { 16 } else { 12 };
            let b = (*(item.add(0x12) as *const u16) as u64)
                << if (flags & 0x10) != 0 { 16 } else { 12 };
            if (w1a & 0x1e0) <= 0x9f {
                let p28 = stats.add(0x28) as *mut u64;
                *p28 = (*p28).wrapping_add(1);
            }
            (a, b)
        };

        let p18 = stats.add(0x18) as *mut u64;
        *p18 = (*p18).wrapping_add(a);
        *p18.add(1) = (*p18.add(1)).wrapping_add(b);

        let sub = ((w1a >> 5) & 0xf) as usize;
        add_stat_triple(stats.add(0x24f0 + sub * 24), a, b);

        let cat = *item.add(0x17) as usize;
        let bucket = stats.add(0x30 + cat * 192);
        add_stat_triple(bucket, a, b);
        add_stat_triple(bucket.add(0x18 + sub * 24), a, b);

        let idx16 = *item.add(0x16) as usize;
        add_stat_triple(stats.add(0x2598 + idx16 * 24), a, b);
    }
}

// ---------------------------------------------------------------------------
// `ANIM_GatherScatterCopy` (`+0x4f180a0`, 307 B):
// Replaces `+0x4f181e0`'s non-temporal `vmovntdq` + `sfence` prefill (which
// evicted `dst` from L1/L2 right before scatter writes) with a temporal
// `write_bytes(0xFF)`, and inlines the `is_direct` `memcpy` fast path.

pub const ANIM_GATHER_SCATTER_COPY_RVA: usize = 0x04f1_80a0;
pub const ANIM_GATHER_SCATTER_COPY_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
    0x28, 0x80, 0xbc, 0x24, 0x80, 0x00, 0x00, 0x00, 0x00, 0x74, 0x15, 0x45,
];

pub extern "win64" fn recomp_anim_gather_scatter_copy(
    dst: *mut u32,
    src: *const u32,
    map: *const u16,
    n_bytes: u32,
    is_direct: u8,
    skip_fill: u8,
) {
    // SAFETY: verified instruction-by-instruction against `+0x4f180a0..+0x4f18272`.
    unsafe {
        if is_direct != 0 {
            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n_bytes as usize);
            return;
        }
        if skip_fill == 0 {
            let fill_len = (n_bytes & !15) as usize;
            if fill_len != 0 {
                std::ptr::write_bytes(dst as *mut u8, 0xff, fill_len);
            }
        }

        let mut p = map;
        let n_vec4_groups = *p as usize;
        p = p.add(1);
        for _ in 0..n_vec4_groups {
            let s0 = *p as usize;
            let d0 = *p.add(1) as usize;
            let v0 = std::ptr::read_unaligned(src.add(s0) as *const [u32; 4]);
            std::ptr::write_unaligned(dst.add(d0) as *mut [u32; 4], v0);

            let s1 = *p.add(2) as usize;
            let d1 = *p.add(3) as usize;
            let v1 = std::ptr::read_unaligned(src.add(s1) as *const [u32; 4]);
            std::ptr::write_unaligned(dst.add(d1) as *mut [u32; 4], v1);

            let s2 = *p.add(4) as usize;
            let d2 = *p.add(5) as usize;
            let v2 = std::ptr::read_unaligned(src.add(s2) as *const [u32; 4]);
            std::ptr::write_unaligned(dst.add(d2) as *mut [u32; 4], v2);

            let s3 = *p.add(6) as usize;
            let d3 = *p.add(7) as usize;
            let v3 = std::ptr::read_unaligned(src.add(s3) as *const [u32; 4]);
            std::ptr::write_unaligned(dst.add(d3) as *mut [u32; 4], v3);

            p = p.add(8);
        }

        let n_scalar_groups = *p as usize;
        p = p.add(1);
        for _ in 0..n_scalar_groups {
            let s0 = *p as usize;
            let d0 = *p.add(1) as usize;
            let s1 = *p.add(2) as usize;
            let d1 = *p.add(3) as usize;
            let s2 = *p.add(4) as usize;
            let d2 = *p.add(5) as usize;
            let s3 = *p.add(6) as usize;
            let d3 = *p.add(7) as usize;
            p = p.add(8);

            let v0 = *src.add(s0);
            let v1 = *src.add(s1);
            let v2 = *src.add(s2);
            let v3 = *src.add(s3);
            *dst.add(d0) = v0;
            *dst.add(d1) = v1;
            *dst.add(d2) = v2;
            *dst.add(d3) = v3;
        }
    }
}

// ---------------------------------------------------------------------------
// `BITSET_ShiftOrMask` (`+0x4e9d670`, 394 B):
// Skips the leading `0..word_off` zero region completely, runs 8-wide AVX2
// `vpslld`/`vpsrld`/`vpor`/`vpand` on the body, and early-returns `1` when
// `dst` is null as soon as any non-zero shifted word is found.

pub const BITSET_SHIFT_OR_MASK_RVA: usize = 0x04e9_d670;
pub const BITSET_SHIFT_OR_MASK_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x85, 0xc9, 0x0f, 0x84,
    0x73, 0x01, 0x00, 0x00, 0x48, 0x8b, 0x74, 0x24, 0x58, 0x45, 0x89, 0xc2,
];

pub extern "win64" fn recomp_bitset_shift_or_mask(
    n_words: u32,
    src: *const u32,
    shift_bits: u32,
    mask: *const u32,
    dst: *mut u32,
) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x4e9d670..+0x4e9d7f9`.
    unsafe {
        let n = n_words as usize;
        let word_off = (shift_bits >> 5) as usize;
        if n == 0 || word_off >= n {
            return 0;
        }
        let bit_shl = shift_bits & 31;
        let has_mask = !mask.is_null();
        let has_dst = !dst.is_null();

        if bit_shl == 0 {
            let len = n - word_off;
            let mut i = 0usize;
            let mut any = 0u32;

            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                use core::arch::x86_64::*;
                let mut vany = _mm256_setzero_si256();
                while i + 8 <= len {
                    let mut v = _mm256_loadu_si256(src.add(i) as *const __m256i);
                    if has_mask {
                        let m = _mm256_loadu_si256(mask.add(word_off + i) as *const __m256i);
                        v = _mm256_and_si256(v, m);
                    }
                    if has_dst {
                        let dp = dst.add(word_off + i) as *mut __m256i;
                        let cur = _mm256_loadu_si256(dp);
                        _mm256_storeu_si256(dp, _mm256_or_si256(cur, v));
                        vany = _mm256_or_si256(vany, v);
                    } else if _mm256_testz_si256(v, v) == 0 {
                        return 1;
                    }
                    i += 8;
                }
                if _mm256_testz_si256(vany, vany) == 0 {
                    any = 1;
                }
            }

            while i < len {
                let mut v = *src.add(i);
                if has_mask {
                    v &= *mask.add(word_off + i);
                }
                if has_dst {
                    *dst.add(word_off + i) |= v;
                    any |= v;
                } else if v != 0 {
                    return 1;
                }
                i += 1;
            }
            return u8::from(any != 0);
        }

        let bit_shr = 32 - bit_shl;
        let mut any = 0u32;

        // First active word at `word_off` has no carry-in from `src[-1]`.
        let mut first = (*src) << bit_shl;
        if has_mask {
            first &= *mask.add(word_off);
        }
        if has_dst {
            *dst.add(word_off) |= first;
            any |= first;
        } else if first != 0 {
            return 1;
        }

        let start = word_off + 1;
        if start >= n {
            return u8::from(any != 0);
        }
        let len = n - start;
        let mut i = 0usize;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use core::arch::x86_64::*;
            let vshl = _mm_cvtsi32_si128(bit_shl as i32);
            let vshr = _mm_cvtsi32_si128(bit_shr as i32);
            let mut vany = _mm256_setzero_si256();
            while i + 8 <= len {
                let hi = _mm256_loadu_si256(src.add(i + 1) as *const __m256i);
                let lo = _mm256_loadu_si256(src.add(i) as *const __m256i);
                let mut v = _mm256_or_si256(_mm256_sll_epi32(hi, vshl), _mm256_srl_epi32(lo, vshr));
                if has_mask {
                    let m = _mm256_loadu_si256(mask.add(start + i) as *const __m256i);
                    v = _mm256_and_si256(v, m);
                }
                if has_dst {
                    let dp = dst.add(start + i) as *mut __m256i;
                    let cur = _mm256_loadu_si256(dp);
                    _mm256_storeu_si256(dp, _mm256_or_si256(cur, v));
                    vany = _mm256_or_si256(vany, v);
                } else if _mm256_testz_si256(v, v) == 0 {
                    return 1;
                }
                i += 8;
            }
            if _mm256_testz_si256(vany, vany) == 0 {
                any = 1;
            }
        }

        while i < len {
            let mut v = ((*src.add(i + 1)) << bit_shl) | ((*src.add(i)) >> bit_shr);
            if has_mask {
                v &= *mask.add(start + i);
            }
            if has_dst {
                *dst.add(start + i) |= v;
                any |= v;
            } else if v != 0 {
                return 1;
            }
            i += 1;
        }
        u8::from(any != 0)
    }
}

// ---------------------------------------------------------------------------
// `ANIM_CopyFrameChannels` (`+0x4da54f0`, 369 B):
// Hoists `src_data`/`dst_data`/`src_descs` out of the sorted two-pointer merge
// loop, terminates early as soon as `j >= src_n`, replaces the indirect jump
// table with a direct `match`, and inlines the equal-layout `memcpy`.

pub const ANIM_COPY_FRAME_CHANNELS_RVA: usize = 0x04da_54f0;
pub const ANIM_COPY_FRAME_CHANNELS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
    0x28, 0x4d, 0x85, 0xc0, 0x75, 0x72, 0x48, 0x8b, 0x41, 0x28, 0x48, 0x3b,
];

const ANIM_COPY_FILTERED_FN_RVA: usize = 0x04a7_9b30;

pub extern "win64" fn recomp_anim_copy_frame_channels(
    dst: *const u8,
    src: *const u8,
    filter: *const u8,
) {
    // SAFETY: verified instruction-by-instruction against `+0x4da54f0..+0x4da5660`
    // and jump table `0x146770748`.
    unsafe {
        if !filter.is_null() {
            let base = IMAGE_BASE.load(Relaxed);
            let mut dst_slot = dst;
            let f: unsafe extern "win64" fn(*mut *const u8, *const u8, *const u8) =
                std::mem::transmute(base + ANIM_COPY_FILTERED_FN_RVA);
            f(&mut dst_slot, src, filter);
            return;
        }

        let dst_hdr = *(dst.add(0x08) as *const *const u8);
        if *(dst.add(0x28) as *const u64) == *(src.add(0x28) as *const u64) {
            if !dst_hdr.is_null() {
                let n_bytes = *(dst_hdr.add(0x34) as *const u32) as usize;
                let dst_buf = *(dst as *const *mut u8);
                let src_buf = *(src as *const *const u8);
                std::ptr::copy_nonoverlapping(src_buf, dst_buf, n_bytes);
            }
            return;
        }

        if dst_hdr.is_null() {
            return;
        }
        let src_hdr = *(src.add(0x08) as *const *const u8);
        if src_hdr.is_null() {
            return;
        }
        let dst_n = *(dst_hdr.add(0x30) as *const i32);
        let src_n = *(src_hdr.add(0x30) as *const i32);
        if dst_n <= 0 || src_n <= 0 {
            return;
        }

        let dst_data = *(dst as *const *mut u32);
        let src_data = *(src as *const *const u32);
        let mut d_desc = *(dst_hdr as *const *const u8);
        let mut s_desc = *(src_hdr as *const *const u8);
        let d_end = d_desc.add((dst_n as usize) * 12);
        let s_end = s_desc.add((src_n as usize) * 12);

        while d_desc < d_end && s_desc < s_end {
            let d_key = std::ptr::read_unaligned(d_desc as *const u64);
            while s_desc < s_end {
                let s_key = std::ptr::read_unaligned(s_desc as *const u64);
                if s_key < d_key {
                    s_desc = s_desc.add(12);
                    continue;
                }
                if s_key == d_key {
                    let s_off = std::ptr::read_unaligned(s_desc.add(0x0a) as *const u16) as usize;
                    if *src_data.add(s_off) != 0xffff_ffff {
                        let d_off =
                            std::ptr::read_unaligned(d_desc.add(0x0a) as *const u16) as usize;
                        match *d_desc.add(0x08) {
                            0 | 1 | 2 => {
                                let v = std::ptr::read_unaligned(
                                    src_data.add(s_off) as *const [u32; 4],
                                );
                                std::ptr::write_unaligned(
                                    dst_data.add(d_off) as *mut [u32; 4],
                                    v,
                                );
                            }
                            3 => {
                                let v =
                                    std::ptr::read_unaligned(src_data.add(s_off) as *const u64);
                                std::ptr::write_unaligned(dst_data.add(d_off) as *mut u64, v);
                            }
                            4 => {
                                *dst_data.add(d_off) = *src_data.add(s_off);
                            }
                            _ => {}
                        }
                    }
                    s_desc = s_desc.add(12);
                }
                break;
            }
            d_desc = d_desc.add(12);
        }
    }
}

// ---------------------------------------------------------------------------
// `RAGE_GetComponentPtr` (`+0x4e258f0`, 69 B):
// Inlines `+0x4e25990` (100 B ECS handle-table lookup) into a zero-push,
// zero-call leaf.

pub const RAGE_GET_COMPONENT_PTR_RVA: usize = 0x04e2_58f0;
pub const RAGE_GET_COMPONENT_PTR_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb6, 0x41, 0x30, 0x48, 0x89, 0xce,
    0x24, 0xfe, 0x3c, 0x02, 0x75, 0x1d, 0x8b, 0x8e, 0x9c, 0x00, 0x00, 0x00,
];

const ECS_COMPONENT_TABLE_RVA: usize = 0x0abb_f3b0;

pub extern "win64" fn recomp_rage_get_component_ptr(obj: *const u8) -> *const u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e258f0..+0x4e25934`
    // and `+0x4e25990..+0x4e259f4`.
    unsafe {
        if (*obj.add(0x30) & 0xfe) == 2 {
            let handle = *(obj.add(0x9c) as *const u32);
            let table_idx = ((handle >> 17) & 0x1f) as usize;
            let entry = ((base + ECS_COMPONENT_TABLE_RVA) as *const u8).add(table_idx * 0x238);
            let stride = *(entry.add(0x14) as *const u32);
            if stride != 0 {
                let sub = *entry.add(0x61) as u32;
                if sub != 0xff {
                    let idx = (handle & 0x1_ffff).wrapping_mul(stride).wrapping_add(sub) as usize;
                    let slot_tbl = *(entry.add(0x20) as *const *const u16);
                    let slot = *slot_tbl.add(idx);
                    if slot != 0xffff {
                        let arr = *(entry.add(0x30) as *const *const u64);
                        let sub_pair = (sub as usize) << 1;
                        let base_ptr = *arr.add(sub_pair);
                        let elem_sz = *arr.add(sub_pair + 1);
                        let comp =
                            base_ptr.wrapping_add((slot as u64).wrapping_mul(elem_sz)) as *const u8;
                        if !comp.is_null() {
                            return *(comp.add(0x18) as *const *const u8);
                        }
                    }
                }
            }
        }
        if (*obj.add(0xb0) & 0x10) != 0 {
            *(obj.add(0x38) as *const *const u8)
        } else {
            std::ptr::null()
        }
    }
}

// ---------------------------------------------------------------------------
// `STREAM_IsEntryResidentOrActive` (`+0x4db64d0`, 196 B):
// Inlines `+0x4d9eda0` (handle manager global) and `+0x4db65a0` (frame counter
// global) and computes the `div/mod 503` magic multiply ONCE -> zero-call leaf.

pub const STREAM_IS_ENTRY_RESIDENT_OR_ACTIVE_RVA: usize = 0x04db_64d0;
pub const STREAM_IS_ENTRY_RESIDENT_OR_ACTIVE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x0f, 0xb7, 0x51, 0x0c, 0xb0, 0x01,
    0x66, 0x0b, 0x51, 0x14, 0x74, 0x07, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e,
];

const STREAM_CUR_FRAME_RVA: usize = 0x0764_aa00;

pub extern "win64" fn recomp_stream_is_entry_resident_or_active(entry: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4db64d0..+0x4db65a6`.
    unsafe {
        if (*(entry.add(0x0c) as *const u16) | *(entry.add(0x14) as *const u16)) != 0 {
            return 1;
        }
        if (*entry.add(0x19) & 0xf1) != 0 {
            return 1;
        }
        if *(entry.add(0x0e) as *const u16) != 0 {
            return 1;
        }
        let frame_tag = *(entry.add(0x08) as *const i32);
        if frame_tag >= 0 {
            let cur_frame = *((base + STREAM_CUR_FRAME_RVA) as *const u32);
            let mut d = (frame_tag as u32).wrapping_sub(cur_frame) as i32;
            d = d.wrapping_add(d) >> 1;
            if (d.wrapping_sub(1) as u32) < 3 {
                return 1;
            }
        }

        let mgr = *((base + STREAM_HANDLE_MGR_PTR_RVA) as *const *const u8);
        let id = *(entry as *const u32) & 0x0fff_ffff;
        let (mod503, div503) = if id == 0x0fff_ffff {
            (0xbdu32, 0x0082_4a4eu32)
        } else {
            let q = ((id as u64).wrapping_mul(0x1049_49cd) >> 37) as u32;
            (id.wrapping_sub(q.wrapping_mul(0x1f7)), q)
        };
        let bits = *(mgr.add(0x58 + (mod503 as usize) * 160) as *const *const u32);
        let word = *bits.add((div503 >> 5) as usize);
        ((word >> (div503 & 31)) & 1) as u8
    }
}

// ---------------------------------------------------------------------------
// `RAGE_DualBinarySearchU32` (`+0x4d9e2f0`, 249 B):
// Inlines `+0x4d9e3f0` (`a < b`) into a branchless zero-push, zero-call leaf
// binary search over both the 12-byte and 32-byte relative-pointer arrays.

pub const RAGE_DUAL_BINARY_SEARCH_U32_RVA: usize = 0x04d9_e2f0;
pub const RAGE_DUAL_BINARY_SEARCH_U32_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x41, 0x18, 0x44, 0x8b, 0x79, 0x14,
];

#[inline(always)]
unsafe fn lower_bound_stride_u32<const STRIDE: usize>(
    base: *const u8,
    count: usize,
    key: u32,
) -> *const u8 {
    unsafe {
        let mut lo = base;
        let mut len = count;
        while len > 0 {
            let half = len >> 1;
            let mid = lo.add(half * STRIDE);
            let less = *(mid as *const u32) < key;
            if less {
                lo = mid.add(STRIDE);
                len -= half + 1;
            } else {
                len = half;
            }
        }
        let end = base.add(count * STRIDE);
        if lo != end && *(lo as *const u32) == key {
            lo
        } else {
            std::ptr::null()
        }
    }
}

pub extern "win64" fn recomp_rage_dual_binary_search_u32(
    table: *const u8,
    key: u32,
) -> *const u8 {
    // SAFETY: verified instruction-by-instruction against `+0x4d9e2f0..+0x4d9e3f5`.
    unsafe {
        let off1 = *(table.add(0x18) as *const usize);
        let base1 = if off1 == 1 {
            std::ptr::null()
        } else {
            table.wrapping_add(0x18).wrapping_add(off1)
        };
        let count1 = (*(table.add(0x14) as *const u32) & 0x7fff_ffff) as usize;
        let hit1 = lower_bound_stride_u32::<12>(base1, count1, key);
        if !hit1.is_null() {
            return hit1;
        }

        let off2 = *(table.add(0x28) as *const usize);
        let base2 = if off2 == 1 {
            std::ptr::null()
        } else {
            table.wrapping_add(0x28).wrapping_add(off2)
        };
        let count2 = (*(table.add(0x24) as *const u32) & 0x7fff_ffff) as usize;
        lower_bound_stride_u32::<32>(base2, count2, key)
    }
}

// ---------------------------------------------------------------------------
// Shared ECS handle lookup helpers + fast 64-bit unsigned division.

#[inline(always)]
unsafe fn ecs_lookup_by_sub_off<const SUB_OFF: usize>(base: usize, handle: u32) -> *const u8 {
    unsafe {
        let table_idx = ((handle >> 17) & 0x1f) as usize;
        let entry = ((base + ECS_COMPONENT_TABLE_RVA) as *const u8).add(table_idx * 0x238);
        let stride = *(entry.add(0x14) as *const u32);
        if stride == 0 {
            return std::ptr::null();
        }
        let sub = *entry.add(SUB_OFF) as u32;
        if sub == 0xff {
            return std::ptr::null();
        }
        let idx = (handle & 0x1_ffff).wrapping_mul(stride).wrapping_add(sub) as usize;
        let slot_tbl = *(entry.add(0x20) as *const *const u16);
        let slot = *slot_tbl.add(idx);
        if slot == 0xffff {
            return std::ptr::null();
        }
        let arr = *(entry.add(0x30) as *const *const u64);
        let sub_pair = (sub as usize) << 1;
        let base_ptr = *arr.add(sub_pair);
        let elem_sz = *arr.add(sub_pair + 1);
        base_ptr.wrapping_add((slot as u64).wrapping_mul(elem_sz)) as *const u8
    }
}

#[inline(always)]
unsafe fn ecs_lookup_fixed<
    const TAG: u32,
    const STRIDE_RVA: usize,
    const SLOTS_RVA: usize,
    const ARR_RVA: usize,
    const SUB: u32,
    const ARR_OFF: usize,
>(
    base: usize,
    handle: u32,
) -> *const u8 {
    unsafe {
        if (handle & 0x3e_0000) != TAG {
            return std::ptr::null();
        }
        let stride = *((base + STRIDE_RVA) as *const u32);
        let slots = *((base + SLOTS_RVA) as *const *const u16);
        let idx = (handle & 0x1_ffff).wrapping_mul(stride).wrapping_add(SUB) as usize;
        let slot = *slots.add(idx);
        if slot == 0xffff {
            return std::ptr::null();
        }
        let arr = *((base + ARR_RVA) as *const *const u8);
        let base_ptr = *(arr.add(ARR_OFF) as *const u64);
        let elem_sz = *(arr.add(ARR_OFF + 8) as *const u64);
        base_ptr.wrapping_add((slot as u64).wrapping_mul(elem_sz)) as *const u8
    }
}

#[inline(always)]
fn fast_div_u64(n: u64, d: u64) -> u64 {
    if d.is_power_of_two() {
        n >> d.trailing_zeros()
    } else if (n | d) <= u32::MAX as u64 {
        ((n as u32) / (d as u32)) as u64
    } else {
        n / d
    }
}

// ---------------------------------------------------------------------------
// `SPATIAL_TestShapeT` (`+0x4e298a0`, 1031 B) &
// `SPATIAL_TestShapeAndInsertSorted` (`+0x4e296b0`, 490 B):
// Inlines the 4-shape ray/swept-box/capsule/OBB-vs-AABB distance test into
// the sorted-hit inserter with zero stack spills, zero indirect jump table,
// direct IEEE division, and inline `ptr::copy`.

pub const SPATIAL_TEST_SHAPE_T_RVA: usize = 0x04e2_98a0;
pub const SPATIAL_TEST_SHAPE_T_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50, 0xc5, 0x78,
    0x29, 0x54, 0x24, 0x40, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30, 0xc5, 0x78,
];

pub const SPATIAL_TEST_SHAPE_AND_INSERT_SORTED_RVA: usize = 0x04e2_96b0;
pub const SPATIAL_TEST_SHAPE_AND_INSERT_SORTED_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00,
    0xc5, 0xf8, 0x29, 0x74, 0x24, 0x70, 0x48, 0x85, 0xc9, 0x0f, 0x84, 0x0c,
];

const SPATIAL_HITS_GROW_FN_RVA: usize = 0x0443_2f70;

#[inline(always)]
fn slab_test_aabb_t(
    origin: [f32; 4],
    dir: [f32; 4],
    bmin: [f32; 4],
    bmax: [f32; 4],
    max_t: f32,
) -> f32 {
    const NEG_MAX: f32 = f32::from_bits(0xff7f_ffff);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is guaranteed on x86_64; LLVM folds the bitwise selects into
    // `vblendvps` on AVX/znver3 builds and uses one 4-lane `vdivps` instead of
    // three scalar `vdivss` + six branches.
    unsafe {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn sel(mask: __m128, t: __m128, f: __m128) -> __m128 {
            unsafe { _mm_or_ps(_mm_and_ps(mask, t), _mm_andnot_ps(mask, f)) }
        }
        let v_orig = _mm_loadu_ps(origin.as_ptr());
        let v_dir = _mm_loadu_ps(dir.as_ptr());
        let v_bmin = _mm_loadu_ps(bmin.as_ptr());
        let v_bmax = _mm_loadu_ps(bmax.as_ptr());
        let v_zero = _mm_setzero_ps();
        let v_neg_max = _mm_set1_ps(NEG_MAX);
        let v_pos_max = _mm_set1_ps(f32::MAX);

        let pos = _mm_cmpgt_ps(v_dir, v_zero);
        let v_near = sel(pos, v_bmin, v_bmax);
        let v_far = sel(pos, v_bmax, v_bmin);
        let d_near = _mm_sub_ps(v_near, v_orig);
        let d_far = _mm_sub_ps(v_far, v_orig);

        let inv = _mm_div_ps(_mm_set1_ps(1.0), v_dir);
        let tn_nz = _mm_mul_ps(d_near, inv);
        let tf_nz = _mm_mul_ps(d_far, inv);

        let is_zero = _mm_cmpeq_ps(v_dir, v_zero);
        let ge_zero = _mm_cmpge_ps(_mm_mul_ps(d_near, d_far), v_zero);
        let tf_z = sel(ge_zero, v_neg_max, v_pos_max);

        let tn = sel(is_zero, v_neg_max, tn_nz);
        let tf = sel(is_zero, tf_z, tf_nz);

        let tn_y = _mm_shuffle_ps::<0x55>(tn, tn);
        let tn_z = _mm_shuffle_ps::<0xAA>(tn, tn);
        let tmin = _mm_cvtss_f32(_mm_max_ss(_mm_max_ss(tn, tn_y), tn_z));

        let tf_y = _mm_shuffle_ps::<0x55>(tf, tf);
        let tf_z = _mm_shuffle_ps::<0xAA>(tf, tf);
        let tmax = _mm_cvtss_f32(_mm_min_ss(_mm_min_ss(tf, tf_y), tf_z));

        if tmin <= max_t && tmax >= 0.0 && tmin < tmax {
            tmin.max(0.0)
        } else {
            NEG_MAX
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut tmin = NEG_MAX;
        let mut tmax = f32::MAX;
        for k in 0..3 {
            let d = dir[k];
            let (near_b, far_b) = if d > 0.0 {
                (bmin[k], bmax[k])
            } else {
                (bmax[k], bmin[k])
            };
            let d_near = near_b - origin[k];
            let d_far = far_b - origin[k];
            let (tn, tf) = if d == 0.0 {
                let tf_zero = if d_near * d_far >= 0.0 {
                    NEG_MAX
                } else {
                    f32::MAX
                };
                (NEG_MAX, tf_zero)
            } else {
                let inv = 1.0 / d;
                (d_near * inv, d_far * inv)
            };
            if k == 0 {
                tmin = tn;
                tmax = tf;
            } else {
                if tn > tmin {
                    tmin = tn;
                }
                if tf < tmax {
                    tmax = tf;
                }
            }
        }
        if tmin <= max_t && tmax >= 0.0 && tmin < tmax {
            tmin.max(0.0)
        } else {
            NEG_MAX
        }
    }
}

#[inline(always)]
unsafe fn spatial_test_shape_t_inline(
    query: *const u8,
    center: [f32; 4],
    extent: [f32; 4],
    max_t: f32,
) -> f32 {
    const NEG_MAX: f32 = f32::from_bits(0xff7f_ffff);
    unsafe {
        match *(query.add(0x80) as *const u32) {
            1 => {
                let origin = *(query as *const [f32; 4]);
                let end = *(query.add(0x10) as *const [f32; 4]);
                let dir = [
                    end[0] - origin[0],
                    end[1] - origin[1],
                    end[2] - origin[2],
                    0.0,
                ];
                let bmin = [
                    center[0] - extent[0],
                    center[1] - extent[1],
                    center[2] - extent[2],
                    0.0,
                ];
                let bmax = [
                    center[0] + extent[0],
                    center[1] + extent[1],
                    center[2] + extent[2],
                    0.0,
                ];
                slab_test_aabb_t(origin, dir, bmin, bmax, max_t)
            }
            3 => {
                let origin = *(query as *const [f32; 4]);
                let d0 = *(query.add(0x10) as *const [f32; 4]);
                let d1 = *(query.add(0x20) as *const [f32; 4]);
                let pad = *(query.add(0x30) as *const [f32; 4]);
                let dir = [d0[0] * d1[0], d0[1] * d1[1], d0[2] * d1[2], 0.0];
                let ext = [
                    extent[0] + pad[0],
                    extent[1] + pad[1],
                    extent[2] + pad[2],
                    0.0,
                ];
                let bmin = [
                    center[0] - ext[0],
                    center[1] - ext[1],
                    center[2] - ext[2],
                    0.0,
                ];
                let bmax = [
                    center[0] + ext[0],
                    center[1] + ext[1],
                    center[2] + ext[2],
                    0.0,
                ];
                slab_test_aabb_t(origin, dir, bmin, bmax, max_t)
            }
            7 => {
                let origin = *(query as *const [f32; 4]);
                let end = *(query.add(0x10) as *const [f32; 4]);
                let pad = *(query.add(0x20) as *const [f32; 4]);
                let dir = [
                    end[0] - origin[0],
                    end[1] - origin[1],
                    end[2] - origin[2],
                    0.0,
                ];
                let ext = [
                    extent[0] + pad[0],
                    extent[1] + pad[1],
                    extent[2] + pad[2],
                    0.0,
                ];
                let bmin = [
                    center[0] - ext[0],
                    center[1] - ext[1],
                    center[2] - ext[2],
                    0.0,
                ];
                let bmax = [
                    center[0] + ext[0],
                    center[1] + ext[1],
                    center[2] + ext[2],
                    0.0,
                ];
                slab_test_aabb_t(origin, dir, bmin, bmax, max_t)
            }
            8 => {
                #[cfg(target_arch = "x86_64")]
                {
                    use core::arch::x86_64::*;
                    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                    let v_center = _mm_loadu_ps(center.as_ptr());
                    let v_extent = _mm_loadu_ps(extent.as_ptr());

                    let a0 = _mm_loadu_ps(query as *const f32);
                    let a1 = _mm_loadu_ps(query.add(0x10) as *const f32);
                    let a2 = _mm_loadu_ps(query.add(0x20) as *const f32);
                    let a3 = _mm_loadu_ps(query.add(0x30) as *const f32);

                    let sum = _mm_add_ps(
                        _mm_add_ps(_mm_and_ps(a0, abs_mask), _mm_and_ps(a1, abs_mask)),
                        _mm_add_ps(_mm_and_ps(a2, abs_mask), v_extent),
                    );
                    let diff = _mm_and_ps(_mm_sub_ps(a3, v_center), abs_mask);
                    if (_mm_movemask_ps(_mm_cmple_ps(diff, sum)) & 0x7) != 0x7 {
                        return NEG_MAX;
                    }

                    let r0 = _mm_loadu_ps(query.add(0x40) as *const f32);
                    let r1 = _mm_loadu_ps(query.add(0x50) as *const f32);
                    let r2 = _mm_loadu_ps(query.add(0x60) as *const f32);
                    let r3 = _mm_loadu_ps(query.add(0x70) as *const f32);

                    let ex = _mm_shuffle_ps::<0x00>(v_extent, v_extent);
                    let ey = _mm_shuffle_ps::<0x55>(v_extent, v_extent);
                    let ez = _mm_shuffle_ps::<0xAA>(v_extent, v_extent);
                    let pe = _mm_add_ps(
                        _mm_mul_ps(_mm_and_ps(r0, abs_mask), ex),
                        _mm_add_ps(
                            _mm_mul_ps(_mm_and_ps(r1, abs_mask), ey),
                            _mm_mul_ps(_mm_and_ps(r2, abs_mask), ez),
                        ),
                    );

                    let cx = _mm_shuffle_ps::<0x00>(v_center, v_center);
                    let cy = _mm_shuffle_ps::<0x55>(v_center, v_center);
                    let cz = _mm_shuffle_ps::<0xAA>(v_center, v_center);
                    let lc = _mm_add_ps(
                        _mm_mul_ps(r0, cx),
                        _mm_add_ps(
                            _mm_mul_ps(r1, cy),
                            _mm_add_ps(_mm_mul_ps(r2, cz), r3),
                        ),
                    );

                    let abs_lc = _mm_and_ps(lc, abs_mask);
                    let limit = _mm_add_ps(pe, _mm_set1_ps(1.0));
                    if (_mm_movemask_ps(_mm_cmple_ps(abs_lc, limit)) & 0x7) != 0x7 {
                        return NEG_MAX;
                    }

                    let proj_x = _mm_cvtss_f32(pe);
                    let local_x = _mm_cvtss_f32(lc);
                    let t = ((1.0 - proj_x) + local_x) * 0.5;
                    if t < max_t {
                        t.max(0.0)
                    } else {
                        NEG_MAX
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let a0 = *(query as *const [f32; 4]);
                    let a1 = *(query.add(0x10) as *const [f32; 4]);
                    let a2 = *(query.add(0x20) as *const [f32; 4]);
                    let a3 = *(query.add(0x30) as *const [f32; 4]);
                    for k in 0..3 {
                        let sum = a0[k].abs() + a1[k].abs() + a2[k].abs() + extent[k];
                        if !((a3[k] - center[k]).abs() <= sum) {
                            return NEG_MAX;
                        }
                    }
                    let r0 = *(query.add(0x40) as *const [f32; 4]);
                    let r1 = *(query.add(0x50) as *const [f32; 4]);
                    let r2 = *(query.add(0x60) as *const [f32; 4]);
                    let r3 = *(query.add(0x70) as *const [f32; 4]);
                    let mut proj_x = 0.0f32;
                    let mut local_x = 0.0f32;
                    for k in 0..3 {
                        let pe = r0[k].abs().mul_add(
                            extent[0],
                            r1[k].abs().mul_add(extent[1], r2[k].abs() * extent[2]),
                        );
                        let lc = r0[k].mul_add(
                            center[0],
                            r1[k].mul_add(center[1], r2[k].mul_add(center[2], r3[k])),
                        );
                        if !(lc.abs() <= pe + 1.0) {
                            return NEG_MAX;
                        }
                        if k == 0 {
                            proj_x = pe;
                            local_x = lc;
                        }
                    }
                    let t = ((1.0 - proj_x) + local_x) * 0.5;
                    if t < max_t {
                        t.max(0.0)
                    } else {
                        NEG_MAX
                    }
                }
            }
            _ => NEG_MAX,
        }
    }
}

pub extern "win64" fn recomp_spatial_test_shape_t(
    query: *const u8,
    out_t: *mut [f32; 4],
    center: *const [f32; 4],
    extent: *const [f32; 4],
    max_t: *const [f32; 4],
) {
    // SAFETY: verified instruction-by-instruction against `+0x4e298a0..+0x4e29ca6`.
    unsafe {
        let t = spatial_test_shape_t_inline(query, center.read(), extent.read(), (*max_t)[0]);
        out_t.write([t, t, t, t]);
    }
}

pub extern "win64" fn recomp_spatial_test_shape_and_insert_sorted(
    item: *const u8,
    query: *mut u8,
) {
    // SAFETY: verified instruction-by-instruction against `+0x4e296b0..+0x4e29899`.
    unsafe {
        if item.is_null() {
            return;
        }
        let bmin = *(item as *const [f32; 4]);
        let bmax = *(item.add(0x10) as *const [f32; 4]);
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
            0.5 * (bmin[3] + bmax[3]),
        ];
        let extent = [
            0.5 * (bmax[0] - bmin[0]),
            0.5 * (bmax[1] - bmin[1]),
            0.5 * (bmax[2] - bmin[2]),
            0.5 * (bmax[3] - bmin[3]),
        ];
        let max_t = (*(query.add(0x20d0) as *const [f32; 4]))[0];
        let t = spatial_test_shape_t_inline(query, center, extent, max_t);
        if !(t >= 0.0) {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            _mm_prefetch(*(item.add(0x30) as *const *const i8), _MM_HINT_NTA);
            _mm_prefetch(*(item.add(0x38) as *const *const i8), _MM_HINT_NTA);
        }

        let mut count = *(query.add(0xc4) as *const u32) as usize;
        let cap = *(query.add(0xc0) as *const u32) as usize;
        let mut hits = *(query.add(0xc8) as *const *mut u8);

        // Upper-bound binary search on 16-byte entries `(item_ptr: *const u8, t: f32, pad: u32)`.
        let mut lo = 0usize;
        let mut len = count;
        while len > 0 {
            let half = len >> 1;
            let mid = lo + half;
            let mid_t = *(hits.add(mid * 16 + 8) as *const f32);
            if mid_t > t {
                len = half;
            } else {
                lo = mid + 1;
                len -= half + 1;
            }
        }

        if count == cap {
            let base = IMAGE_BASE.load(Relaxed);
            let add = if count >= 2 { count >> 1 } else { 1 };
            let new_cap = (count + add) as u32;
            let grow: unsafe extern "win64" fn(*mut u8, u32) =
                std::mem::transmute(base + SPATIAL_HITS_GROW_FN_RVA);
            grow(query.add(0xc0), new_cap);
            hits = *(query.add(0xc8) as *const *mut u8);
            count = *(query.add(0xc4) as *const u32) as usize;
        }

        if lo < count {
            let tail_bytes = (count - lo) * 16;
            std::ptr::copy(hits.add(lo * 16), hits.add((lo + 1) * 16), tail_bytes);
        }
        *(query.add(0xc4) as *mut u32) = (count + 1) as u32;
        let slot = hits.add(lo * 16);
        *(slot as *mut *const u8) = item;
        *(slot.add(8) as *mut f32) = t;
    }
}

// ---------------------------------------------------------------------------
// `ENTITY_IsRenderableActive` (`+0x0086d80`, 526 B):
// Inlines 4 ECS handle-table lookups (`+0x4e681d0`, `+0x4e34680`, `+0x5162130`,
// `+0x4e2a2d0`) and replaces the 64-bit hardware `DIV %rbx` inside the child
// pool-index loop with `fast_div_u64`.

pub const ENTITY_IS_RENDERABLE_ACTIVE_RVA: usize = 0x0008_6d80;
pub const ENTITY_IS_RENDERABLE_ACTIVE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x59, 0x28,
    0x48, 0x85, 0xdb, 0x0f, 0x84, 0xda, 0x00, 0x00, 0x00, 0x0f, 0xb6, 0x41,
];

const ENTITY_CHECK_COMP_ACTIVE_FN_RVA: usize = 0x0503_85b0;
const ENTITY_CHECK_PACKED_ID_FN_RVA: usize = 0x04d9_d7a0;
const ENTITY_CHECK_FALLBACK_FN_RVA: usize = 0x052f_8e30;
const ENTITY_CHECK_VIS_EXTRA_FN_RVA: usize = 0x0045_2090;
const ENTITY_POOL_DESC_TABLE_RVA: usize = 0x0abb_e7c0;
const ENTITY_POOL_BITSET_TABLE_RVA: usize = 0x0ab7_5fb0;

pub extern "win64" fn recomp_entity_is_renderable_active(
    entity: *const u8,
    skip_extra: u8,
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0086d80..+0x0086f8d`.
    unsafe {
        let model = *(entity.add(0x28) as *const *const u8);
        if model.is_null() {
            return 0;
        }
        let ty = *entity.add(0x30);
        if ty == 2 {
            let handle = *(entity.add(0x9c) as *const u32);
            let c78 = ecs_lookup_by_sub_off::<0x78>(base, handle);
            if c78.is_null() || *(c78.add(0x304) as *const u32) == 0 || *c78.add(0x169) != 1 {
                return 0;
            }
            let c44 = ecs_lookup_by_sub_off::<0x44>(base, handle);
            if c44.is_null() {
                return 0;
            }
            let sub = *(c44.add(0x10) as *const *const u8);
            if sub.is_null() {
                return 0;
            }
            let check_comp: unsafe extern "win64" fn(*const u8) -> u8 =
                std::mem::transmute(base + ENTITY_CHECK_COMP_ACTIVE_FN_RVA);
            if check_comp(sub) == 0 {
                let fallback: unsafe extern "win64" fn(u32, u32, u8) -> u32 =
                    std::mem::transmute(base + ENTITY_CHECK_FALLBACK_FN_RVA);
                let ok = fallback(
                    *(model.add(0x854) as *const u32),
                    *(model.add(0xb14) as *const u16) as u32,
                    1,
                );
                if ok == 0 {
                    return 0;
                }
                if skip_extra != 0 {
                    return 1;
                }
            } else if skip_extra != 0 {
                return 1;
            }

            let vis_obj = *(entity.add(0x20) as *const *const u8);
            let vis_arg = *(vis_obj.add(0x2a0) as *const *const u8);
            let check_vis: unsafe extern "win64" fn(*const u8) -> u8 =
                std::mem::transmute(base + ENTITY_CHECK_VIS_EXTRA_FN_RVA);
            if check_vis(vis_arg) == 0 {
                return 1;
            }
            let c8 = ecs_lookup_fixed::<
                0x4_0000,
                0x0abb_dfe4,
                0x0abb_dff0,
                0x0abb_e000,
                0x8,
                0x80,
            >(base, handle);
            if c8.is_null() {
                return 0;
            }
            let inner = *(c8.add(0x30) as *const *const u8);
            if inner.is_null()
                || *(inner.add(0x408) as *const u32) == 0
                || *(inner.add(0x40c) as *const u32) == 0
            {
                return 0;
            }
            return 1;
        }

        if ty == 4 {
            if *model.add(0x138) == 0x11 && *model.add(0xa60) != 0 {
                return 0;
            }
            if (!*(entity.add(0xa4) as *const u32) & 0x7ffe) != 0 {
                let packed = *(entity.add(0xa0) as *const u32);
                let check_packed: unsafe extern "win64" fn(u32, u32) -> u8 =
                    std::mem::transmute(base + ENTITY_CHECK_PACKED_ID_FN_RVA);
                if check_packed(packed, packed >> 16) != 0 {
                    return 1;
                }
                if *(entity.add(0x80) as *const usize) == 0 {
                    return 1;
                }
                let c60 = ecs_lookup_by_sub_off::<0x60>(base, *(entity.add(0x9c) as *const u32));
                if c60.is_null() {
                    return 1;
                }
                if (*c60.add(0x59) & 4) == 0 {
                    return 0;
                }
                let any_ptr = *(c60.add(0x18) as *const u64)
                    | *(c60.add(0x10) as *const u64)
                    | *(c60.add(0x20) as *const u64);
                if any_ptr == 0 || (*c60.add(0x58) & 1) != 0 {
                    return 1;
                }
                let child_cnt = *(c60.add(0x3c) as *const u32) as usize;
                if child_cnt == 0 {
                    return 1;
                }
                let children = *(c60.add(0x40) as *const *const *const u8);
                let pool_descs = (base + ENTITY_POOL_DESC_TABLE_RVA) as *const *const u8;
                let pool_bits = (base + ENTITY_POOL_BITSET_TABLE_RVA) as *const u8;
                for i in 0..child_cnt {
                    let ch = *children.add(i);
                    if *(ch.add(0x28) as *const usize) == 0 {
                        let ch_ty = *ch.add(0x30) as usize;
                        let desc = *pool_descs.add(ch_ty);
                        let diff = (ch as u64).wrapping_sub(*(desc as *const u64));
                        let stride = *(desc.add(8) as *const u32) as u64;
                        let idx = fast_div_u64(diff, stride) as u32;
                        let bit_pos = idx.wrapping_shl(2);
                        let bits = *(pool_bits.add(ch_ty * 16) as *const *const u32);
                        let word = *bits.add((bit_pos >> 5) as usize);
                        if ((word >> (bit_pos & 31)) & 1) != 0 {
                            return 0;
                        }
                    }
                }
            }
        }
        1
    }
}

// ---------------------------------------------------------------------------
// `ANIM_UpdateClipGraphNode` (`+0x4e28db0`, 452 B):
// Inlines `+0x4e28f80` (`+0x58`) and `+0x4e28f90`/`+0x4e28fc0`'s fast bit-test
// rejection guards, eliminating two nested calls on the common no-event path.

pub const ANIM_UPDATE_CLIP_GRAPH_NODE_RVA: usize = 0x04e2_8db0;
pub const ANIM_UPDATE_CLIP_GRAPH_NODE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x80, 0xb9, 0xbd, 0x00, 0x00,
    0x00, 0x01, 0x48, 0x89, 0xce, 0x0f, 0x84, 0xce, 0x00, 0x00, 0x00, 0xc5,
];

const ANIM_GRAPH_RESET_FN_RVA: usize = 0x0002_d3d0;
const ANIM_GRAPH_SYNC_FN_RVA: usize = 0x04e2_9070;
const ANIM_GRAPH_FIND_EVENT_FN_RVA: usize = 0x04e2_8fc0;
const ANIM_GRAPH_APPLY_TRANS_FN_RVA: usize = 0x04ff_3790;
const ANIM_GRAPH_NOTIFY_FN_RVA: usize = 0x0517_71f0;
const ANIM_GRAPH_POOL_A_RVA: usize = 0x09fe_5f78;
const ANIM_GRAPH_POOL_B_RVA: usize = 0x09fe_64f0;

pub extern "win64" fn recomp_anim_update_clip_graph_node(
    node: *mut u8,
    dt_ctx: *const u8,
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e28db0..+0x4e28fc0`.
    unsafe {
        if *node.add(0xbd) == 1 {
            let reset: unsafe extern "win64" fn(*mut u8) =
                std::mem::transmute(base + ANIM_GRAPH_RESET_FN_RVA);
            reset(node.add(0x98));
            *node.add(0xbd) = 0;
        }

        let t_ptr = node.add(0xb4) as *mut f32;
        *t_ptr += *(dt_ctx.add(0x0c) as *const f32);

        let graph = *(node.add(0x48) as *const *const u8);
        let state_id = *(graph.add(0x638) as *const u64);
        let mut need_check = false;
        if state_id == u64::MAX || *(node.add(0x88) as *const u64) != state_id {
            let mut flag = 0u8;
            let sync: unsafe extern "win64" fn(*mut u8, *mut u8) -> u8 =
                std::mem::transmute(base + ANIM_GRAPH_SYNC_FN_RVA);
            if sync(node, &mut flag) != 0 {
                *(node.add(0x88) as *mut u64) = u64::MAX;
            } else {
                *(node.add(0x88) as *mut u64) = if flag == 1 { u64::MAX } else { state_id };
                if *node.add(0xba) == 0 && *node.add(0xbb) == 0 {
                    need_check = true;
                }
            }
        } else if *node.add(0xba) == 0 && *node.add(0xbb) == 0 {
            need_check = true;
        }

        if need_check {
            let def = *(node.add(0x50) as *const *const u8);
            let graph_now = *(node.add(0x48) as *const *const u8);
            let key = *(def.add(0x04) as *const u32);
            let slot_idx = *(graph_now.add(0x648) as *const u32) as usize;
            let ev_tbl = graph_now.add(0x650 + slot_idx * 48);

            // Fast inline of `+0x4e28fc0`'s two bitset guards (`bit 8` and `bit (key & 31)`).
            let m64 = *(ev_tbl.add(0x18) as *const u64);
            let m32 = *(ev_tbl.add(0x20) as *const u32);
            if ((m64 >> 8) & 1) != 0 && ((m32 >> (key & 31)) & 1) != 0 {
                let find_ev: unsafe extern "win64" fn(*const u8, u32, u8) -> *const u8 =
                    std::mem::transmute(base + ANIM_GRAPH_FIND_EVENT_FN_RVA);
                let ev = find_ev(ev_tbl, key, 8);
                if !ev.is_null() {
                    let target_hash = *(ev.add(0x10) as *const u32);
                    let cur_state = *(node.add(0x90) as *const *const u8);
                    if *(cur_state.add(0x04) as *const u32) != target_hash {
                        let entries = def.add(0x58); // inlined `+0x4e28f80`
                        let n_entries = *def.add(0x12) as usize;
                        for i in 0..n_entries {
                            let e_ptr = entries.add(i * 8);
                            if *(e_ptr as *const u32) == target_hash {
                                let rel = *(e_ptr.add(4) as *const i32) as isize;
                                let target_ptr = e_ptr.offset(4 + rel);
                                let apply_tr: unsafe extern "win64" fn(
                                    *mut u8,
                                    *const u8,
                                    u32,
                                ) -> *const u8 =
                                    std::mem::transmute(base + ANIM_GRAPH_APPLY_TRANS_FN_RVA);
                                let tr_res = apply_tr(node, target_ptr, 0);
                                *(node.add(0x88) as *mut u64) = u64::MAX;

                                let pool_a = *((base + ANIM_GRAPH_POOL_A_RVA) as *const usize);
                                let pool_b = *((base + ANIM_GRAPH_POOL_B_RVA) as *const usize);
                                let mut raw = *(node.add(0x18) as *const i32);
                                let mut depth = *node.add(0x15) as usize;
                                let mut cur =
                                    (if raw < 0 { pool_b } else { pool_a })
                                        .wrapping_add((raw as u32 & 0x7fff_ffff) as usize)
                                        as *const u8;
                                while depth != 0 {
                                    raw = *(cur.add(0x1c) as *const i32);
                                    cur = (if raw < 0 { pool_b } else { pool_a })
                                        .wrapping_add((raw as u32 & 0x7fff_ffff) as usize)
                                        as *const u8;
                                    depth -= 1;
                                }
                                let notify: unsafe extern "win64" fn(
                                    *mut u8,
                                    *const u8,
                                    *const u8,
                                    u8,
                                ) = std::mem::transmute(base + ANIM_GRAPH_NOTIFY_FN_RVA);
                                notify(node, cur, tr_res, 1);
                                break;
                            }
                        }
                    }
                }
            }
        }

        *(node.add(0xbb) as *mut u16) = 0;
        1
    }
}

// ---------------------------------------------------------------------------
// `VIS_CheckLodRangeAndSubmit` (`+0x48b4160`, 175 B):
// Inlines `+0x55d5190`'s fast range check and caches the resolved flags
// pointer instead of calling `+0x55d5190` twice on the same `entry[+8]`.

pub const VIS_CHECK_LOD_RANGE_AND_SUBMIT_RVA: usize = 0x048b_4160;
pub const VIS_CHECK_LOD_RANGE_AND_SUBMIT_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8b,
    0x41, 0x08, 0x4c, 0x89, 0xc7, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcb, 0x80,
];

const VIS_RESOLVE_FLAG_PTR_FN_RVA: usize = 0x055d_5190;
const VIS_FLAG_POOL_BASE_RVA: usize = 0x0abc_e178;
const VIS_LOOKUP_HASH_FN_RVA: usize = 0x03ef_80e0;
const VIS_SUBMIT_LOD_FN_RVA: usize = 0x04e7_02d0;

pub extern "win64" fn recomp_vis_check_lod_range_and_submit(
    ctx: *const u8,
    list: *mut u8,
    entry: *const u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x48b4160..+0x48b420e`.
    unsafe {
        let cfg = *(ctx.add(0x08) as *const *const u8);
        let in_range = if *cfg.add(0x05) != 0 || *entry.add(0x04) == 0 {
            let lod = *(*(ctx.add(0x10) as *const *const u8));
            lod >= *entry.add(0x06) && lod <= *entry.add(0x07)
        } else {
            false
        };

        let obj = *(entry.add(0x08) as *const *mut u8);
        let pool_base = *((base + VIS_FLAG_POOL_BASE_RVA) as *const usize);
        let flag_ptr = if (obj as usize).wrapping_sub(pool_base) > 0x1f_ffff {
            obj.add(8)
        } else {
            let resolve: unsafe extern "win64" fn(*mut u8) -> *mut u8 =
                std::mem::transmute(base + VIS_RESOLVE_FLAG_PTR_FN_RVA);
            resolve(obj)
        };

        let updated = (*flag_ptr & 0xfe) | u8::from(in_range);
        *flag_ptr = updated;

        let sub = *(entry.add(0x10) as *const *const u8);
        let lookup: unsafe extern "win64" fn(u32, *const u8, u32) -> *const u32 =
            std::mem::transmute(base + VIS_LOOKUP_HASH_FN_RVA);
        let hit = lookup(
            *(sub.add(0x28) as *const u32),
            *(sub.add(0x30) as *const *const u8),
            0x2252_19eb,
        );
        if hit.is_null() {
            return;
        }

        // Reuse `flag_ptr` (re-reading byte in case `lookup` mutated it).
        let f = *flag_ptr;
        let mask = if (f & 0x20) != 0 { 2u8 } else { 1u8 };
        if (f & mask) != 0 {
            let submit: unsafe extern "win64" fn(
                *mut u8,
                *mut u8,
                *const u8,
                *const u8,
                u32,
            ) = std::mem::transmute(base + VIS_SUBMIT_LOD_FN_RVA);
            submit(
                list,
                obj,
                *(ctx.add(0x18) as *const *const u8),
                *(ctx.add(0x20) as *const *const u8),
                *hit,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// `RENDER_AppendDrawItem` (`+0x4dd1ea0`, 280 B):
// Inlines `+0x4dd1fc0` (`base + idx * 0xa8`) and `+0x4dd1fd0` (16-byte pair
// append), eliminating two calls per draw item.

pub const RENDER_APPEND_DRAW_ITEM_RVA: usize = 0x04dd_1ea0;
pub const RENDER_APPEND_DRAW_ITEM_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x68,
    0x48, 0x8b, 0x84, 0x24, 0xe8, 0x00, 0x00, 0x00, 0x48, 0x89, 0xd6, 0x48,
];

const RENDER_INIT_DRAW_ITEM_FN_RVA: usize = 0x0001_3900;

pub extern "win64" fn recomp_render_append_draw_item(
    owner: *mut u8,
    pool: *const u8,
    arg3: *const u8,
    arg4: u32,
    arg5: u32,
    arg6: u8,
    arg7: u32,
    arg8: u8,
    arg9_idx2: *mut u32,
    arg10_idx1: *mut u32,
    arg11: u32,
    arg12: *const u8,
    arg13: *const u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4dd1ea0..+0x4dd1ffd`.
    unsafe {
        let idx1 = *arg10_idx1;
        *arg10_idx1 = idx1.wrapping_add(1);
        let item_base = *(pool.add(0x160) as *const *mut u8);
        let item = item_base.wrapping_add((idx1 as usize).wrapping_mul(0xa8));
        if !item.is_null() {
            let init_fn: unsafe extern "win64" fn(
                *mut u8,
                *mut u8,
                *mut u8,
                u32,
                u32,
                *const u8,
                *const u8,
                u32,
                u32,
                u8,
                u8,
                *const u8,
            ) = std::mem::transmute(base + RENDER_INIT_DRAW_ITEM_FN_RVA);
            init_fn(
                item,
                owner.add(0x220),
                owner,
                arg7,
                arg11,
                arg12,
                arg13,
                arg4,
                arg5,
                arg6,
                arg8,
                arg3,
            );
        }

        let slot = (*(owner.add(0x2b0) as *const AtomicU32)).fetch_add(1, AcqRel);
        if slot <= 0x16 {
            *(owner.add(0x160 + (slot as usize) * 8) as *mut *mut u8) = item;
        }

        if *(owner.add(0x14) as *const i16) >= 0 || (*owner.add(0x33c) & 4) != 0 {
            let idx2 = *arg9_idx2;
            *arg9_idx2 = idx2.wrapping_add(1);
            let pair_base = *(pool.add(0x158) as *const *mut *mut u8);
            if !pair_base.is_null() {
                let dst = pair_base.add((idx2 as usize) << 1);
                *dst = item;
                *dst.add(1) = *(owner.add(0x08) as *const *mut u8);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `ANIM_ComputeBlendThresholds` (`+0x5579ce0`, 319 B):
// Clean branchless SIMD threshold computation with devirtualized `+0x4e656e0`.

pub const ANIM_COMPUTE_BLEND_THRESHOLDS_RVA: usize = 0x0557_9ce0;
pub const ANIM_COMPUTE_BLEND_THRESHOLDS_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0xc5, 0xf8, 0x57, 0xc0, 0x31,
    0xdb, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0xc5, 0xf8, 0x29, 0x02, 0x48,
];

const ANIM_GET_SCALE_VFUNC_RVA: usize = 0x04e6_56e0;

pub extern "win64" fn recomp_anim_compute_blend_thresholds(
    obj: *const u8,
    out_a: *mut [f32; 4],
    out_b: *mut [f32; 4],
) -> u32 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x5579ce0..+0x5579e1c`.
    unsafe {
        let info = *(obj.add(0x08) as *const *const u8);
        let mut a = [0.0f32; 4];
        let mut count = 0u32;
        if *(info.add(0x50) as *const usize) != 0 {
            a[0] = *(info.add(0x70) as *const f32);
            if *(info.add(0x58) as *const usize) != 0 {
                a[1] = *(info.add(0x74) as *const f32);
                if *(info.add(0x60) as *const usize) == 0 {
                    count = 1;
                } else {
                    a[2] = *(info.add(0x78) as *const f32);
                    if *(info.add(0x68) as *const usize) == 0 {
                        count = 2;
                    } else {
                        a[3] = *(info.add(0x7c) as *const f32);
                        count = 3;
                    }
                }
            }
        }

        let vtbl = *(obj as *const *const usize);
        let vfn = *vtbl.add(0x180 / 8);
        let default_fn = base + ANIM_GET_SCALE_VFUNC_RVA;
        let scale: f32 = if vfn == default_fn {
            let f: unsafe extern "win64" fn(*const u8) -> f32 = std::mem::transmute(default_fn);
            f(obj)
        } else {
            let f: unsafe extern "win64" fn(*const u8) -> f32 = std::mem::transmute(vfn);
            f(obj)
        };

        a = [a[0] * scale, a[1] * scale, a[2] * scale, a[3] * scale];
        out_a.write(a);

        let cm1 = count.wrapping_sub(1);
        let cap0 = if cm1 == 0 { 20.0f32 } else { 5.0f32 };
        let cap1 = if cm1 == 1 { 20.0f32 } else { 5.0f32 };
        let cap2 = if cm1 == 2 { 20.0f32 } else { 5.0f32 };
        let b = [
            (0.5 * a[0]).min(cap0),
            (0.5 * (a[1] - a[0])).min(cap1),
            (0.5 * (a[2] - a[1])).min(cap2),
            -1.0f32,
        ];
        out_b.write(b);
        count
    }
}

// ---------------------------------------------------------------------------
// `BEZIER_PointAtDistance` (`+0x51c19d0`, 657 B):
// Inlines `+0x4e2cfb0` -> `+0x4e2cfe0` in Horner FMA form and uses scalar
// `sqrt` instead of `vhaddps` + `vrsqrtps` Newton-Raphson chains.

pub const BEZIER_POINT_AT_DISTANCE_RVA: usize = 0x051c_19d0;
pub const BEZIER_POINT_AT_DISTANCE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xe8, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24,
];

#[inline(always)]
unsafe fn bezier_finish_hit(
    p_prev: [f32; 4],
    p_cur: [f32; 4],
    rem: f32,
    seg_len: f32,
    t_prev: f32,
    dt: f32,
    out_pt: *mut [f32; 4],
    out_t: *mut [f32; 4],
) {
    const DIR_EPS: f32 = f32::from_bits(0x3727_c5ac); // 1e-5f32
    let seg = [
        p_cur[0] - p_prev[0],
        p_cur[1] - p_prev[1],
        p_cur[2] - p_prev[2],
        p_cur[3] - p_prev[3],
    ];
    let d2 = seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2];
    let pt = if DIR_EPS < d2 {
        let inv = rem / d2.sqrt();
        [
            inv.mul_add(seg[0], p_prev[0]),
            inv.mul_add(seg[1], p_prev[1]),
            inv.mul_add(seg[2], p_prev[2]),
            inv.mul_add(seg[3], p_prev[3]),
        ]
    } else {
        p_prev
    };
    unsafe {
        out_pt.write(pt);
        if !out_t.is_null() {
            let t_res = if seg_len != 0.0 {
                ((rem * dt) / seg_len + t_prev).max(0.0).min(1.0)
            } else {
                t_prev
            };
            out_t.write([t_res, t_res, t_res, t_res]);
        }
    }
}

pub extern "win64" fn recomp_bezier_point_at_distance(
    curve: *const u8,
    target_dist_ptr: *const [f32; 4],
    out_pt: *mut [f32; 4],
    out_t: *mut [f32; 4],
) -> u8 {
    const LEN_EPS: f32 = f32::from_bits(0x0080_0000);
    // SAFETY: verified instruction-by-instruction against `+0x51c19d0..+0x51c1c60`.
    unsafe {
        let steps = *curve.add(0x49) as usize;
        let degree = *curve.add(0x48) as usize;
        if steps == 0 {
            out_pt.write(*(curve.add((degree << 4).wrapping_sub(0x10)) as *const [f32; 4]));
            if !out_t.is_null() {
                out_t.write([1.0; 4]);
            }
            return 0;
        }

        let target_dist = (*target_dist_ptr)[0];
        let dt = 1.0f32 / (steps as f32);
        let mut p_prev = *(curve as *const [f32; 4]);
        let mut acc = 0.0f32;
        let mut t_prev = 0.0f32;

        if degree == 4 {
            let p0 = p_prev;
            let p1 = *(curve.add(0x10) as *const [f32; 4]);
            let p2 = *(curve.add(0x20) as *const [f32; 4]);
            let p3 = *(curve.add(0x30) as *const [f32; 4]);
            let c1 = [
                3.0 * (p1[0] - p0[0]),
                3.0 * (p1[1] - p0[1]),
                3.0 * (p1[2] - p0[2]),
                3.0 * (p1[3] - p0[3]),
            ];
            let c2 = [
                3.0 * (p0[0] - 2.0 * p1[0] + p2[0]),
                3.0 * (p0[1] - 2.0 * p1[1] + p2[1]),
                3.0 * (p0[2] - 2.0 * p1[2] + p2[2]),
                3.0 * (p0[3] - 2.0 * p1[3] + p2[3]),
            ];
            let c3 = [
                -p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0],
                -p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1],
                -p0[2] + 3.0 * p1[2] - 3.0 * p2[2] + p3[2],
                -p0[3] + 3.0 * p1[3] - 3.0 * p2[3] + p3[3],
            ];
            for _ in 0..steps {
                let t_next = t_prev + dt;
                let p_cur = [
                    c3[0].mul_add(t_next, c2[0]).mul_add(t_next, c1[0]).mul_add(t_next, p0[0]),
                    c3[1].mul_add(t_next, c2[1]).mul_add(t_next, c1[1]).mul_add(t_next, p0[1]),
                    c3[2].mul_add(t_next, c2[2]).mul_add(t_next, c1[2]).mul_add(t_next, p0[2]),
                    c3[3].mul_add(t_next, c2[3]).mul_add(t_next, c1[3]).mul_add(t_next, p0[3]),
                ];
                let dx = p_prev[0] - p_cur[0];
                let dy = p_prev[1] - p_cur[1];
                let dz = p_prev[2] - p_cur[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let seg_len = if LEN_EPS <= d2 { d2.sqrt() } else { 0.0 };
                let new_acc = acc + seg_len;
                if target_dist <= new_acc {
                    bezier_finish_hit(
                        p_prev,
                        p_cur,
                        target_dist - acc,
                        seg_len,
                        t_prev,
                        dt,
                        out_pt,
                        out_t,
                    );
                    return 1;
                }
                t_prev = t_next;
                acc = new_acc;
                p_prev = p_cur;
            }
        } else if degree == 3 {
            let p0 = p_prev;
            let p1 = *(curve.add(0x10) as *const [f32; 4]);
            let p2 = *(curve.add(0x20) as *const [f32; 4]);
            let c1 = [
                2.0 * (p1[0] - p0[0]),
                2.0 * (p1[1] - p0[1]),
                2.0 * (p1[2] - p0[2]),
                2.0 * (p1[3] - p0[3]),
            ];
            let c2 = [
                p0[0] - 2.0 * p1[0] + p2[0],
                p0[1] - 2.0 * p1[1] + p2[1],
                p0[2] - 2.0 * p1[2] + p2[2],
                p0[3] - 2.0 * p1[3] + p2[3],
            ];
            for _ in 0..steps {
                let t_next = t_prev + dt;
                let p_cur = [
                    c2[0].mul_add(t_next, c1[0]).mul_add(t_next, p0[0]),
                    c2[1].mul_add(t_next, c1[1]).mul_add(t_next, p0[1]),
                    c2[2].mul_add(t_next, c1[2]).mul_add(t_next, p0[2]),
                    c2[3].mul_add(t_next, c1[3]).mul_add(t_next, p0[3]),
                ];
                let dx = p_prev[0] - p_cur[0];
                let dy = p_prev[1] - p_cur[1];
                let dz = p_prev[2] - p_cur[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let seg_len = if LEN_EPS <= d2 { d2.sqrt() } else { 0.0 };
                let new_acc = acc + seg_len;
                if target_dist <= new_acc {
                    bezier_finish_hit(
                        p_prev,
                        p_cur,
                        target_dist - acc,
                        seg_len,
                        t_prev,
                        dt,
                        out_pt,
                        out_t,
                    );
                    return 1;
                }
                t_prev = t_next;
                acc = new_acc;
                p_prev = p_cur;
            }
        } else {
            let p_cur = [0.0f32; 4];
            for _ in 0..steps {
                let t_next = t_prev + dt;
                let dx = p_prev[0];
                let dy = p_prev[1];
                let dz = p_prev[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let seg_len = if LEN_EPS <= d2 { d2.sqrt() } else { 0.0 };
                let new_acc = acc + seg_len;
                if target_dist <= new_acc {
                    bezier_finish_hit(
                        p_prev,
                        p_cur,
                        target_dist - acc,
                        seg_len,
                        t_prev,
                        dt,
                        out_pt,
                        out_t,
                    );
                    return 1;
                }
                t_prev = t_next;
                acc = new_acc;
                p_prev = p_cur;
            }
        }

        out_pt.write(*(curve.add((degree << 4).wrapping_sub(0x10)) as *const [f32; 4]));
        if !out_t.is_null() {
            out_t.write([1.0; 4]);
        }
        0
    }
}

// ---------------------------------------------------------------------------
// `PHYS_ClassifyBoxOutcodeAndTest` (`+0x4835f10`, 518 B):
// Computes the 6-bit box outcode and lookup-table check FIRST, skipping all 8
// AABB corner blends and stack stores whenever the query fast-rejects.

pub const PHYS_CLASSIFY_BOX_OUTCODE_AND_TEST_RVA: usize = 0x0483_5f10;
pub const PHYS_CLASSIFY_BOX_OUTCODE_AND_TEST_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x81, 0xec, 0x18, 0x01, 0x00, 0x00, 0x4c, 0x8b, 0x94,
    0x24, 0x68, 0x01, 0x00, 0x00, 0x4c, 0x8b, 0x9c, 0x24, 0x70, 0x01, 0x00,
];

const PHYS_OUTCODE_TABLE_RVA: usize = 0x0668_0960;
#[cfg(not(target_arch = "x86_64"))]
const PHYS_BOX_TEST_INNER_FN_RVA: usize = 0x0483_4f00;

pub extern "win64" fn recomp_phys_classify_box_outcode_and_test(
    out_res: *mut [f32; 4],
    use_unit: u8,
    arg3: *const u8,
    arg4: *const [f32; 4],
    arg5_f32: f32,
    arg6: *const u8,
    arg7_pt: *const [f32; 4],
    arg8_bmin: *const [f32; 4],
    arg9_bmax: *const [f32; 4],
    arg10: *const [f32; 4],
    arg11: *const [f32; 4],
    arg12: *const [f32; 4],
) {
    const EPS: f32 = f32::from_bits(0x3a83_126f); // 0.001f32
    const NEG_EPS: f32 = f32::from_bits(0xba83_126f); // -0.001f32
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4835f10..+0x4836115`.
    unsafe {
        let pt = arg7_pt.read();
        let bmin = arg8_bmin.read();
        let bmax_raw = arg9_bmax.read();
        let bmax = [
            bmax_raw[0].max(bmin[0] + EPS),
            bmax_raw[1].max(bmin[1] + EPS),
            bmax_raw[2].max(bmin[2] + EPS),
            bmax_raw[3].max(bmin[3] + EPS),
        ];

        let outcode: u8 = if use_unit != 0 {
            let mut c = 0u8;
            if pt[0] < NEG_EPS { c |= 0x02; }
            if pt[1] < NEG_EPS { c |= 0x08; }
            if pt[2] < NEG_EPS { c |= 0x20; }
            if EPS < pt[0] { c |= 0x01; }
            if EPS < pt[1] { c |= 0x04; }
            if EPS < pt[2] { c |= 0x10; }
            c
        } else {
            let mut c = 0u8;
            if pt[0] < bmin[0] { c |= 0x01; }
            if pt[1] < bmin[1] { c |= 0x04; }
            if pt[2] < bmin[2] { c |= 0x10; }
            if bmax[0] < pt[0] { c |= 0x02; }
            if bmax[1] < pt[1] { c |= 0x08; }
            if bmax[2] < pt[2] { c |= 0x20; }
            c
        };

        if outcode > 0x2a {
            out_res.write([1.0; 4]);
            return;
        }
        let tbl_byte = *((base + PHYS_OUTCODE_TABLE_RVA) as *const u8).add((outcode as usize) * 17);
        if tbl_byte == 0 {
            out_res.write([1.0; 4]);
            return;
        }

        // Only materialize the 8 AABB corners when the outcode table actually requires inner testing.
        let corners: [[f32; 4]; 8] = [
            bmin,
            [bmax[0], bmin[1], bmin[2], bmin[3]],
            [bmax[0], bmax[1], bmin[2], bmin[3]],
            [bmin[0], bmax[1], bmin[2], bmin[3]],
            [bmin[0], bmin[1], bmax[2], bmin[3]],
            [bmax[0], bmin[1], bmax[2], bmin[3]],
            bmax,
            [bmin[0], bmax[1], bmax[2], bmin[3]],
        ];
        let v4 = arg4.read();
        let v10 = arg10.read();
        let v11 = arg11.read();
        let v12 = arg12.read();
        let code_u16 = ((tbl_byte as u16) << 8) | (outcode as u16);
        #[cfg(target_arch = "x86_64")]
        {
            occl_test_box_against_hiz_inner(
                base,
                out_res,
                arg3 as *const [f32; 4],
                &v4,
                arg5_f32,
                arg6,
                corners.as_ptr(),
                code_u16,
                &v10,
                &v11,
                &v12,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let inner: unsafe extern "win64" fn(
                *mut [f32; 4],
                *const u8,
                *const [f32; 4],
                f32,
                *const u8,
                *const [[f32; 4]; 8],
                u16,
                *const [f32; 4],
                *const [f32; 4],
                *const [f32; 4],
            ) = std::mem::transmute(base + PHYS_BOX_TEST_INNER_FN_RVA);
            inner(out_res, arg3, &v4, arg5_f32, arg6, &corners, code_u16, &v10, &v11, &v12);
        }
    }
}

// ---------------------------------------------------------------------------
// `GFX_CreateBufferSRV` (`+0x4d9dce0`, 463 B):
// Inlines both format-table lookup helpers (`+0x4d9deb0`, `+0x4d9f3c0`) and
// replaces the 64-bit hardware `DIV r64` with `fast_div_u64`.

pub const GFX_CREATE_BUFFER_SRV_RVA: usize = 0x04d9_dce0;
pub const GFX_CREATE_BUFFER_SRV_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48,
    0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0xc5, 0xfb, 0x12, 0x05, 0x86, 0xe3,
];

const GFX_DEVICE_PTR_RVA: usize = 0x0875_9d00;
const GFX_REMAP_BASE_RVA: usize = 0x09e1_dac0;
const GFX_REMAP_SIZE_RVA: usize = 0x09e1_dac8;
const GFX_REMAP_DEST_RVA: usize = 0x09e1_dad0;
const GFX_FMT_TABLE_A_RVA: usize = 0x061e_db9c;
const GFX_FMT_TABLE_B_RVA: usize = 0x061e_d5b8;

pub extern "win64" fn recomp_gfx_create_buffer_srv(
    ctx: *mut u8,
    slot_flags: u32,
    gpu_va: u64,
    byte_size: u64,
    stride: u64,
    fmt: u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4d9dce0..+0x4d9dec6`
    // and `+0x4d9f3c0..+0x4d9f3d6`.
    unsafe {
        let slot_idx = ((slot_flags & 0xffff) >> 2) as usize;
        let desc_entry = ctx.add(0x1fa20 + (slot_idx << 5));
        *(ctx.offset(-0x12740 + (slot_idx as isize) * 8) as *mut *mut u8) = desc_entry;

        // Build resource desc (`0x68(%rsp)`, 52 B) and SRV desc (`0x28(%rsp)`, 64 B).
        #[repr(C)]
        struct ResDesc {
            dim: u32,
            align: u64,
            width: u64,
            height_depth_mip: u64, // 0x0001_0001_0000_0001
            fmt_sample: [u32; 4],  // [0, 1, 0, 1]
            flags: u32,
        }
        #[repr(C)]
        struct SrvDesc {
            fmt: u32,
            view_dim: u32,
            mapping: u32,
            pad0: u32,
            first_elem: u64,
            num_elems: u32,
            struct_stride: u32,
            flags: u32,
            pad1: u32,
            gpu_addr: u64,
            fmt_extra: u32,
            pad2: [u32; 3],
        }

        let res_desc = ResDesc {
            dim: 1,
            align: 0,
            width: byte_size,
            height_depth_mip: 0x0001_0001_0000_0001,
            fmt_sample: [0, 1, 0, 1],
            flags: 0,
        };

        let num_elems: u32 = if stride != 0 {
            fast_div_u64(byte_size, stride) as u32
        } else {
            let bpp = if (fmt as i8) > 0 {
                *((base + GFX_FMT_TABLE_B_RVA) as *const u32)
                    .add((fmt.wrapping_sub(1)) as usize)
            } else {
                0
            };
            if bpp < 8 {
                1
            } else {
                fast_div_u64(byte_size, (bpp >> 3) as u64) as u32
            }
        };

        let remap_base = *((base + GFX_REMAP_BASE_RVA) as *const u64);
        let mapped_va = if gpu_va < remap_base {
            gpu_va
        } else {
            let remap_size = *((base + GFX_REMAP_SIZE_RVA) as *const u64);
            if gpu_va < remap_base.wrapping_add(remap_size) {
                gpu_va
                    .wrapping_sub(remap_base)
                    .wrapping_add(*((base + GFX_REMAP_DEST_RVA) as *const u64))
            } else {
                gpu_va
            }
        };

        let fmt_extra = if (fmt as i8) > 0 {
            *((base + GFX_FMT_TABLE_A_RVA) as *const u32).add((fmt.wrapping_sub(1)) as usize)
        } else {
            0
        };

        let srv_desc = SrvDesc {
            fmt: fmt as u32,
            view_dim: 1,
            mapping: 0x1688,
            pad0: 0,
            first_elem: 0,
            num_elems,
            struct_stride: stride as u32,
            flags: u32::from(stride == 0 && fmt == 0x27),
            pad1: 0,
            gpu_addr: mapped_va,
            fmt_extra,
            pad2: [0; 3],
        };

        let dev = *((base + GFX_DEVICE_PTR_RVA) as *const *const *const usize);
        let create_srv: unsafe extern "win64" fn(
            *const *const usize,
            *const ResDesc,
            *const SrvDesc,
            u64,
        ) = std::mem::transmute(*(*dev).add(0x230 / 8));
        create_srv(dev, &res_desc, &srv_desc, *(desc_entry.add(0x18) as *const u64));

        let mask_ptr = ctx.offset(-0x12760) as *mut u64;
        *mask_ptr |= 1u64 << (slot_flags & 3);
    }
}

// ---------------------------------------------------------------------------
// `ENTITY_IsStreamedOrLoaded` (`+0x4e9b250`, 169 B):
// Inlines all 4 ECS/flag helpers (`+0x4e59150`, `+0x4e591a0`, `+0x4db6340`,
// `+0x50449c0`) into a zero-push, zero-call leaf.

pub const ENTITY_IS_STREAMED_OR_LOADED_RVA: usize = 0x04e9_b250;
pub const ENTITY_IS_STREAMED_OR_LOADED_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x30, 0xf6, 0x81, 0xb0, 0x00, 0x00, 0x00, 0x01,
    0x40, 0xb6, 0x01, 0x75, 0x59, 0x0f, 0xb6, 0x41, 0x30, 0x83, 0xf8, 0x02,
];

pub extern "win64" fn recomp_entity_is_streamed_or_loaded(entity: *const u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e9b250..+0x4e9b2f8`,
    // `+0x4e59150`, `+0x4e591a0`, `+0x4db6340`, and `+0x50449c0`.
    unsafe {
        if (*entity.add(0xb0) & 1) != 0 {
            return 1;
        }
        let handle = *(entity.add(0x9c) as *const u32);
        match *entity.add(0x30) {
            2 => {
                let comp = ecs_lookup_fixed::<
                    0x4_0000,
                    0x0abb_dfe4,
                    0x0abb_dff0,
                    0x0abb_e000,
                    0xd,
                    0xd0,
                >(base, handle);
                if comp.is_null() || (*comp.add(0x6a0) & 0x0c) != 0 {
                    1
                } else {
                    *comp.add(0x6a4) & 1
                }
            }
            3 => {
                let comp = ecs_lookup_fixed::<
                    0x6_0000,
                    0x0abb_eecc,
                    0x0abb_eed8,
                    0x0abb_eee8,
                    0x12,
                    0x120,
                >(base, handle);
                if comp.is_null() {
                    1
                } else {
                    let w0 = *(comp.add(0x10) as *const u32);
                    let w1 = *(comp.add(0x14) as *const u32);
                    u8::from(((w0 & 2) | (w1 & 3)) != 0)
                }
            }
            4 => {
                let comp = ecs_lookup_fixed::<
                    0x8_0000,
                    0x0abb_e024,
                    0x0abb_e030,
                    0x0abb_e040,
                    0x6,
                    0x60,
                >(base, handle);
                if comp.is_null() {
                    1
                } else {
                    let w0 = *(comp.add(0x10) as *const u32);
                    let w1 = *(comp.add(0x14) as *const u32);
                    ((w0 | w1) & 1) as u8
                }
            }
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// `AI_CheckConditionAndDispatch` (`+0x21c39c0`, 142 B):
// Fast-path wrapper eliminating stack frame setup on the common up-to-date path.

pub const AI_CHECK_CONDITION_AND_DISPATCH_RVA: usize = 0x021c_39c0;
pub const AI_CHECK_CONDITION_AND_DISPATCH_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x39, 0x48, 0x89, 0xd6,
    0x8a, 0x87, 0x88, 0x01, 0x00, 0x00, 0xa8, 0x01, 0x75, 0x4b, 0x8a, 0x87,
];

const AI_COND_REBUILD_FN_RVA: usize = 0x0500_f790;

pub extern "win64" fn recomp_ai_check_condition_and_dispatch(
    owner_ptr: *const *mut u8,
    arg2: *const u8,
) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x21c39c0..+0x21c3a4d`.
    unsafe {
        let obj = *owner_ptr;
        if (*obj.add(0x188) & 1) == 0 && (*obj.add(0x194) & 1) == 0 {
            let ver_src = *(obj.add(0x158) as *const *const u8);
            if *(obj.add(0x17c) as *const u32) != *(ver_src.add(4) as *const u32) {
                let base = IMAGE_BASE.load(Relaxed);
                let rebuild: unsafe extern "win64" fn(*mut u8) =
                    std::mem::transmute(base + AI_COND_REBUILD_FN_RVA);
                rebuild(obj);
                let ver_now = *(obj.add(0x158) as *const *const u8);
                *(obj.add(0x17c) as *mut u32) = *(ver_now.add(4) as *const u32);
            }
            if *(obj.add(0x18c) as *const u16) == 0 && *(obj.add(0x174) as *const u32) == 0 {
                return 0;
            }
        }
        let cb_obj = *(obj.add(0x148) as *const *mut u8);
        if cb_obj.is_null() {
            return 1;
        }
        let f: unsafe extern "win64" fn(*mut u8, *const u8) -> u8 =
            std::mem::transmute(*(cb_obj.add(0x50) as *const usize));
        let aligned = (((cb_obj as usize).wrapping_add(15)) & !15usize) as *mut u8;
        f(aligned, arg2)
    }
}

// ---------------------------------------------------------------------------
// `RAGE_GetComponentTarget` (`+0x4e258a0`, 65 B):
// Inlines `+0x4e258f0` -> `+0x4e25990`, `+0x4e25940`, and `+0x4e25a00` into a
// single zero-push, zero-call leaf.

pub const RAGE_GET_COMPONENT_TARGET_RVA: usize = 0x04e2_58a0;
pub const RAGE_GET_COMPONENT_TARGET_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x43, 0x00, 0x00,
    0x00, 0x48, 0x85, 0xc0, 0x74, 0x1e, 0x48, 0x8b, 0x88, 0x70, 0x01, 0x00,
];

pub extern "win64" fn recomp_rage_get_component_target(obj: *const u8) -> *const u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e258a0..+0x4e25a0c`.
    unsafe {
        let mut comp = std::ptr::null();
        if (*obj.add(0x30) & 0xfe) == 2 {
            let slot_ptr = ecs_lookup_by_sub_off::<0x61>(base, *(obj.add(0x9c) as *const u32));
            if !slot_ptr.is_null() {
                comp = *(slot_ptr.add(0x18) as *const *const u8);
            }
        }
        if comp.is_null() && (*obj.add(0xb0) & 0x10) != 0 {
            comp = *(obj.add(0x38) as *const *const u8);
        }

        if !comp.is_null() {
            let c170 = *(comp.add(0x170) as *const *const u8);
            let res = if c170.is_null() {
                *(comp.add(0x1a0) as *const *const u8)
            } else {
                let p = *(*(c170.add(0x100) as *const *const u8)).add(0x1a0).cast::<*const u8>();
                if !p.is_null() {
                    p
                } else {
                    let mut alt = *(c170.add(0x468) as *const *const u8);
                    if alt.is_null() {
                        alt = *(c170.add(0x4a0) as *const *const u8);
                    }
                    if !alt.is_null() {
                        *(*(alt.add(0x100) as *const *const u8)).add(0x1a0).cast::<*const u8>()
                    } else {
                        std::ptr::null()
                    }
                }
            };
            if !res.is_null() {
                return res;
            }
        }

        let fallback = *(obj.add(0xf0) as *const *const u8);
        if fallback.is_null() {
            std::ptr::null()
        } else {
            *(fallback.add(0x10) as *const *const u8)
        }
    }
}

// ---------------------------------------------------------------------------
// `STREAM_ResolveAndTrackAsset` (`+0x0037b90`, 582 B):
// Inlines `+0x4d9ed20` (called twice) and `+0x4e51f40` (`div/mod 503` bitset
// test at `mgr+0x68`), and adds `spin_loop()` to the CAS tracker loop.

pub const STREAM_RESOLVE_AND_TRACK_ASSET_RVA: usize = 0x0003_7b90;
pub const STREAM_RESOLVE_AND_TRACK_ASSET_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38, 0x48, 0x8d, 0x74, 0x24, 0x34, 0x48, 0x89, 0xd3,
];

const STREAM_RESOLVE_GET_HANDLE_FN_RVA: usize = 0x0556_5e70;
const STREAM_RESOLVE_CHECK_LOADED_FN_RVA: usize = 0x04da_2360;
const STREAM_RESOLVE_GET_ASSET_FN_RVA: usize = 0x0556_5ee0;
const STREAM_RESOLVE_GET_STORE_FN_RVA: usize = 0x04e9_1330;
const STREAM_RESOLVE_HASH_FN_RVA: usize = 0x055c_eb20;
const STREAM_RESOLVE_LOOKUP_FN_RVA: usize = 0x0086_55b0;
const STREAM_RESOLVE_GET_KEY_FN_RVA: usize = 0x044b_b3b0;
const STREAM_RESOLVE_VALIDATE_FN_RVA: usize = 0x0046_84a0;
const STREAM_RESOLVE_TOUCH_FN_RVA: usize = 0x04d9_ed60;
const STREAM_REJECT_BITS_1_RVA: usize = 0x0842_0a30;
const STREAM_REJECT_BITS_2_RVA: usize = 0x0842_0970;
const STREAM_TRACK_ENABLED_RVA: usize = 0x0842_0878;
const STREAM_TRACK_CAP_RVA: usize = 0x0842_0880;
const STREAM_TRACK_CNT_RVA: usize = 0x0842_0884;
const STREAM_TRACK_BUF_RVA: usize = 0x0842_0888;

#[inline(always)]
fn stream_resolve_bucket(b83: u8, b84: u8) -> u32 {
    let low = b84 & 7;
    if b83 == 0xfd && low == 3 {
        2
    } else {
        low as u32
    }
}

pub extern "win64" fn recomp_stream_resolve_and_track_asset(
    obj: *const u8,
    out_ok: *mut u8,
) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0037b90..+0x0037dd5`,
    // `+0x4d9ed20`, and `+0x4e51f40`.
    unsafe {
        *out_ok = 0;
        let mut handle = 0u32;
        let get_handle: unsafe extern "win64" fn(*const u8, *mut u32) =
            std::mem::transmute(base + STREAM_RESOLVE_GET_HANDLE_FN_RVA);
        get_handle(obj, &mut handle);
        let masked_h = handle & 0x0fff_ffff;
        if masked_h == 0x0fff_ffff {
            return std::ptr::null_mut();
        }

        let bucket = stream_resolve_bucket(*obj.add(0x83), *obj.add(0x84));
        let raw_idx = *(obj.add(0x78) as *const u32);
        if bucket == 1 || bucket == 2 {
            let masked_idx = raw_idx & 0x3f_ffff;
            let bit_idx = if masked_idx == 0x3f_ffff { u32::MAX } else { masked_idx };
            let bits_rva = if bucket == 1 { STREAM_REJECT_BITS_1_RVA } else { STREAM_REJECT_BITS_2_RVA };
            let bits = *((base + bits_rva) as *const *const u32);
            let word = *bits.add((bit_idx >> 5) as usize);
            if ((word >> (bit_idx & 31)) & 1) != 0 {
                return std::ptr::null_mut();
            }
        }

        *out_ok = 1;
        // Inlined `+0x4e51f40` (handle is guaranteed != 0x0fff_ffff here).
        let mgr = *((base + STREAM_HANDLE_MGR_PTR_RVA) as *const *const u8);
        let q = ((masked_h as u64).wrapping_mul(0x1049_49cd) >> 37) as u32;
        let mod503 = masked_h.wrapping_sub(q.wrapping_mul(0x1f7));
        let bits68 = *(mgr.add(0x68 + (mod503 as usize) * 160) as *const *const u32);
        if ((*bits68.add((q >> 5) as usize) >> (q & 31)) & 1) == 0 {
            return std::ptr::null_mut();
        }

        let mut handle_copy = handle;
        let check_loaded: unsafe extern "win64" fn(*mut u32) -> u8 =
            std::mem::transmute(base + STREAM_RESOLVE_CHECK_LOADED_FN_RVA);
        if check_loaded(&mut handle_copy) == 0 {
            return std::ptr::null_mut();
        }

        let mut store_slot: *const u8 = std::ptr::null();
        let get_asset: unsafe extern "win64" fn(*const u8, *mut *const u8) -> *mut u8 =
            std::mem::transmute(base + STREAM_RESOLVE_GET_ASSET_FN_RVA);
        let asset = get_asset(obj, &mut store_slot);
        if asset.is_null() || (*obj.add(0x84) & 8) == 0 {
            return std::ptr::null_mut();
        }

        let mut flags12 = *(asset.add(0x12) as *const u16);
        if (flags12 & 6) == 4 {
            let get_store: unsafe extern "win64" fn(*const u8) -> *const u8 =
                std::mem::transmute(base + STREAM_RESOLVE_GET_STORE_FN_RVA);
            let st = get_store(obj);
            let hash_fn: unsafe extern "win64" fn(*const u8, u32) -> u32 =
                std::mem::transmute(base + STREAM_RESOLVE_HASH_FN_RVA);
            let h = hash_fn(*(asset.add(0x18) as *const *const u8), 0);
            let lookup: unsafe extern "win64" fn(*const u8, u32) -> *const u8 =
                std::mem::transmute(base + STREAM_RESOLVE_LOOKUP_FN_RVA);
            let found = lookup(st, h);
            let get_key: unsafe extern "win64" fn(*const u8) -> u64 =
                std::mem::transmute(base + STREAM_RESOLVE_GET_KEY_FN_RVA);
            let mut b_flag = 0u8;
            let mut state_bits = 0u16;
            if get_key(found) == *(asset.add(0x40) as *const u64) {
                let validate: unsafe extern "win64" fn(*const u8, *mut u8) -> u8 =
                    std::mem::transmute(base + STREAM_RESOLVE_VALIDATE_FN_RVA);
                let ok = validate(*(asset.add(0x20) as *const *const u8), &mut b_flag);
                state_bits = ((ok as u16) << 1) | (b_flag as u16);
            }
            flags12 = (flags12 & !7u16) | state_bits;
            *(asset.add(0x12) as *mut u16) = flags12;
        }

        if (flags12 & 6) == 2 {
            let touch: unsafe extern "win64" fn(u32, u32) =
                std::mem::transmute(base + STREAM_RESOLVE_TOUCH_FN_RVA);
            touch(*(store_slot.add(8) as *const u32), raw_idx);
            if *((base + STREAM_TRACK_ENABLED_RVA) as *const u8) == 1 {
                let cap = *((base + STREAM_TRACK_CAP_RVA) as *const u32);
                let cnt = &*((base + STREAM_TRACK_CNT_RVA) as *const AtomicU32);
                let mut cur = cnt.load(Relaxed);
                loop {
                    if cur == cap {
                        return asset;
                    }
                    match cnt.compare_exchange_weak(cur, cur.wrapping_add(1), AcqRel, Relaxed) {
                        Ok(_) => {
                            let buf = *((base + STREAM_TRACK_BUF_RVA) as *const *mut u32);
                            *buf.add(cur as usize) = handle;
                            return asset;
                        }
                        Err(actual) => {
                            cur = actual;
                            core::hint::spin_loop();
                        }
                    }
                }
            }
            return asset;
        }

        *out_ok = 0;
        let bucket2 = stream_resolve_bucket(*obj.add(0x83), *obj.add(0x84));
        if bucket2 == 1 || bucket2 == 2 {
            let raw_idx2 = *(obj.add(0x78) as *const u32) & 0x3f_ffff;
            let bit_idx = if raw_idx2 == 0x3f_ffff { u32::MAX } else { raw_idx2 };
            let bits_rva =
                if bucket2 == 1 { STREAM_REJECT_BITS_1_RVA } else { STREAM_REJECT_BITS_2_RVA };
            let bits = *((base + bits_rva) as *const *const AtomicU32);
            (*bits.add((bit_idx >> 5) as usize)).fetch_or(1u32 << (bit_idx & 31), AcqRel);
        }
        std::ptr::null_mut()
    }
}

// ---------------------------------------------------------------------------
// `LIGHT_SubmitVisibleCoronas` (`+0x0091790`, 585 B):
// Inlines `+0x55c0500` (`x & 0x3f`, called twice per iteration) and
// `+0x55c0510` (`(x >> 6) & 0x3f`), eliminating 2-3 calls per corona.

pub const LIGHT_SUBMIT_VISIBLE_CORONAS_RVA: usize = 0x0009_1790;
pub const LIGHT_SUBMIT_VISIBLE_CORONAS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00, 0xc5, 0x79, 0x7f, 0x94, 0x24,
];

const LIGHT_CORONA_ENABLED_FN_RVA: usize = 0x035d_2a30;
const LIGHT_GET_TIME_FN_RVA: usize = 0x0557_8a60;
const LIGHT_EVAL_ANIM_FN_RVA: usize = 0x04da_3280;
const LIGHT_SUBMIT_ITEM_FN_RVA: usize = 0x04db_7bf0;
const LIGHT_SEED_GLOBAL_RVA: usize = 0x0ab5_cdc4;
const LIGHT_DEFAULT_COLOR_RVA: usize = 0x09f3_61c8;
const LIGHT_PALETTE_TABLE_RVA: usize = 0x08d3_ba18;

pub extern "win64" fn recomp_light_submit_visible_coronas(
    owner: *const u8,
    matrix_ptr: *const [u32; 4],
    group_idx: u16,
    dst_list: *mut u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0091790..+0x00919d8`,
    // `+0x55c0500`, and `+0x55c0510`.
    unsafe {
        let enabled: unsafe extern "win64" fn() -> u8 =
            std::mem::transmute(base + LIGHT_CORONA_ENABLED_FN_RVA);
        if enabled() == 0 {
            return;
        }
        let get_time: unsafe extern "win64" fn() -> u32 =
            std::mem::transmute(base + LIGHT_GET_TIME_FN_RVA);
        let cur_time = get_time();

        let groups = *(owner.add(0x08) as *const *const u8);
        let grp = groups.add((group_idx as usize) * 0x70);
        let mut count = *(grp.add(0x34) as *const u32) as usize;
        if count == 0 {
            return;
        }

        let seed = *((base + LIGHT_SEED_GLOBAL_RVA) as *const u32);
        let default_col_ptr = (base + LIGHT_DEFAULT_COLOR_RVA) as *const u32;
        let palette_base = (base + LIGHT_PALETTE_TABLE_RVA) as *const u8;
        let eval_anim: unsafe extern "win64" fn(u32, u32, u32, *mut f32, *mut u32) =
            std::mem::transmute(base + LIGHT_EVAL_ANIM_FN_RVA);
        let submit: unsafe extern "win64" fn(*mut u8, *const [u32; 4], u32, u32, *const u8) =
            std::mem::transmute(base + LIGHT_SUBMIT_ITEM_FN_RVA);
        const INV_255: f32 = f32::from_bits(0x3b80_8081);

        let mut i = 0usize;
        while i < count {
            let ids = *(grp.add(0x38) as *const *const i32);
            let raw_id = *ids.add(i);
            let base_idx = (*(grp.add(0x2c) as *const u32)).wrapping_add(i as u32) as usize;
            let data_ptr = (*(owner.add(0x28) as *const *const u8)).add(base_idx * 28);

            if raw_id >= 0 {
                let id_u = raw_id as u32;
                let low6 = id_u & 0x3f;
                let mid6 = (id_u >> 6) & 0x3f;
                let grp_id = *(grp.add(0x28) as *const u32);
                let mut intensity = 1.0f32;
                let mut col = 0u32;
                eval_anim(
                    grp_id,
                    seed.wrapping_add(grp_id).wrapping_add(mid6),
                    cur_time,
                    &mut intensity,
                    &mut col,
                );
                if col == *default_col_ptr {
                    let p = palette_base.add((low6 as usize) * 3);
                    let lo16 = std::ptr::read_unaligned(p.add(8) as *const u16) as u32;
                    let b2 = *p.add(10) as u32;
                    col = 0xff00_0000 | (b2 << 16) | lo16;
                }
                let scale = intensity * INV_255;
                let r = (((col & 0xff) as f32) * scale * 255.0 + 0.5).max(0.0).min(255.0) as u32;
                let g = ((((col >> 8) & 0xff) as f32) * scale * 255.0 + 0.5)
                    .max(0.0)
                    .min(255.0) as u32;
                let b = ((((col >> 16) & 0xff) as f32) * scale * 255.0 + 0.5)
                    .max(0.0)
                    .min(255.0) as u32;
                let rgb = r | (g << 8) | (b << 16);
                if rgb != 0 {
                    let packed = rgb | ((id_u << 12) & 0x0700_0000);
                    let mat_copy = matrix_ptr.read();
                    submit(dst_list, &mat_copy, packed, low6, data_ptr);
                    count = *(grp.add(0x34) as *const u32) as usize;
                }
            } else {
                let packed = 0x00ff_ffff | (((raw_id as u32) << 12) & 0x0700_0000);
                let mat_copy = matrix_ptr.read();
                submit(dst_list, &mat_copy, packed, 0x40, data_ptr);
                count = *(grp.add(0x34) as *const u32) as usize;
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// `HASH_LookupSwissTableLocked` (`+0x0134770`, 382 B):
// Inlines both `+0x5037ab0` thread-index TLS loads (`tls[+0x418]`) into a
// single load and uses clean SSE2 SwissTable control-byte probing.

pub const HASH_LOOKUP_SWISS_TABLE_LOCKED_RVA: usize = 0x0013_4770;
pub const HASH_LOOKUP_SWISS_TABLE_LOCKED_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd6,
    0x48, 0x89, 0xcf, 0xe8, 0x2c, 0x33, 0xf0, 0x04, 0x89, 0xc3, 0x4c, 0x8d,
];

const SWISS_GET_TID_FN_RVA: usize = 0x0503_7ab0;
const SWISS_STRIPE_LOCKS_RVA: usize = 0x0856_f200;
const SWISS_GROUP_COUNT_RVA: usize = 0x0856_f1a0;
const SWISS_GROUPS_PTR_RVA: usize = 0x0856_f1a8;
const SWISS_TOUCH_CTX_RVA: usize = 0x0856_f1c0;
const SWISS_TOUCH_FN_RVA: usize = 0x055b_e030;
const SWISS_EXTRA_ARR_RVA: usize = 0x0857_0210;
const SWISS_VALID_BITS_RVA: usize = 0x0856_f1d0;
const SWISS_VALUE_ARR_RVA: usize = 0x0857_0220;

pub extern "win64" fn recomp_hash_lookup_swiss_table_locked(
    key: u64,
    out_meta: *mut *const u8,
) -> *const u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0134770..+0x01348ed`
    // and `+0x5037ab0`.
    unsafe {
        let tls = super::sync::current_title_tls_block();
        let mut tid = *(tls.add(0x418) as *const i32);
        if tid == -1 {
            let init_tid: unsafe extern "win64" fn() -> i32 =
                std::mem::transmute(base + SWISS_GET_TID_FN_RVA);
            tid = init_tid();
        }
        let stripe_idx = (tid as u32 & 0x3f) as usize;
        let lock = &*((base + SWISS_STRIPE_LOCKS_RVA + (stripe_idx << 6)) as *const std::sync::atomic::AtomicI32);
        let owner_val = tid.wrapping_add(1);
        let mut cur = lock.load(Relaxed);
        if cur != owner_val {
            loop {
                if cur <= 0
                    && lock
                        .compare_exchange_weak(cur, cur.wrapping_sub(1), AcqRel, Relaxed)
                        .is_ok()
                {
                    lock.fetch_add(1, AcqRel);
                    break;
                }
                core::hint::spin_loop();
                cur = lock.load(Relaxed);
            }
        }

        let n_groups = *((base + SWISS_GROUP_COUNT_RVA) as *const u32);
        if n_groups == 0 {
            return std::ptr::null();
        }

        // MurmurHash3 64-bit finalizer
        let mut h = key ^ (key >> 33);
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^= h >> 33;

        let tag = (h as u8) & 0x7f;
        let mask = n_groups.wrapping_sub(1);
        let mut grp_idx = ((h as u32) >> 7) & mask;
        let groups = *((base + SWISS_GROUPS_PTR_RVA) as *const *const u8);

        let found_val: i32 = 'probe: loop {
            let grp = groups.add((grp_idx as usize) * 0x110);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            let (mut match_mask, has_empty) = {
                use core::arch::x86_64::*;
                let ctrl = _mm_loadu_si128(grp as *const __m128i);
                let vtag = _mm_set1_epi8(tag as i8);
                let mm = _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, vtag)) as u32;
                // `vpsignb(ctrl, ctrl)` leaves negative bytes (0x80..0xff) positive except 0x80!
                // Wait: original `vpsignb %xmm1, %xmm1, %xmm1; vpmovmskb` tests ONLY byte == 0x80 (empty sentinel)!
                let empty = _mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, _mm_set1_epi8(-128i8))) as u32;
                (mm, empty != 0)
            };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
            let (mut match_mask, has_empty) = {
                let mut mm = 0u32;
                let mut empty = false;
                for j in 0..16usize {
                    let b = *grp.add(j);
                    if b == tag {
                        mm |= 1u32 << j;
                    } else if b == 0x80 {
                        empty = true;
                    }
                }
                (mm, empty)
            };

            while match_mask != 0 {
                let slot = match_mask.trailing_zeros() as usize;
                let entry = grp.add(0x10 + (slot << 4));
                if *(entry as *const u64) == key {
                    break 'probe *(entry.add(8) as *const i32);
                }
                match_mask &= match_mask - 1;
            }
            if has_empty {
                return std::ptr::null();
            }
            grp_idx = grp_idx.wrapping_add(1) & mask;
        };

        let touch_ctx = *((base + SWISS_TOUCH_CTX_RVA) as *const *mut u8);
        let touch: unsafe extern "win64" fn(*mut u8, i32) =
            std::mem::transmute(base + SWISS_TOUCH_FN_RVA);
        touch(touch_ctx, found_val);

        let idx = found_val as isize;
        if !out_meta.is_null() {
            let extra = *((base + SWISS_EXTRA_ARR_RVA) as *const *const u8);
            *out_meta = extra.offset(idx * 48);
        }
        let valid_bits = *((base + SWISS_VALID_BITS_RVA) as *const *const u32);
        let word = *valid_bits.add(((found_val as u32) >> 5) as usize);
        if ((word >> (found_val as u32 & 31)) & 1) == 0 {
            return std::ptr::null();
        }
        let vals = *((base + SWISS_VALUE_ARR_RVA) as *const *const *const u8);
        *vals.offset(idx)
    }
}

// ---------------------------------------------------------------------------
// `VIS_CachedPairCheck` (`+0x4e6e550`, 213 B):
// Zero-stack fast-path return on the ~85% cache-hit path and inline zero-fill
// on dirty cache reset.

pub const VIS_CACHED_PAIR_CHECK_RVA: usize = 0x04e6_e550;
pub const VIS_CACHED_PAIR_CHECK_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x0f, 0xb7, 0x7a,
    0x0a, 0x48, 0x81, 0xff, 0xff, 0xff, 0x00, 0x00, 0x74, 0x72, 0x80, 0xb9,
];

const VIS_PAIR_EVAL_FN_RVA: usize = 0x04e6_e630;

pub extern "win64" fn recomp_vis_cached_pair_check(
    cache: *mut u8,
    item: *const u8,
    ctx: *const u8,
) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x4e6e550..+0x4e6e624`.
    unsafe {
        let id = *(item.add(0x0a) as *const u16);
        if id != 0xffff {
            if *cache.add(0x8d1) != 1 {
                let word_idx = (id as usize) >> 5;
                let bit_shift = ((id as u32) & 31) << 1;
                let w = *(cache.add(word_idx * 8) as *const u64);
                if ((w >> bit_shift) & 1) != 0 {
                    return ((w >> (bit_shift + 1)) & 1) as u8;
                }
            } else {
                std::ptr::write_bytes(cache, 0, 0x8d0);
                *cache.add(0x8d1) = 0;
            }
            let base = IMAGE_BASE.load(Relaxed);
            let eval: unsafe extern "win64" fn(*const u8, *const u8) -> u8 =
                std::mem::transmute(base + VIS_PAIR_EVAL_FN_RVA);
            let res = eval(item, ctx);
            if *cache.add(0x8d0) == 1 {
                let word_idx = (id as usize) >> 5;
                let bit_shift = ((id as u32) & 31) << 1;
                let wp = cache.add(word_idx * 8) as *mut u64;
                let mut w = *wp;
                w |= 1u64 << bit_shift;
                if (res & 1) != 0 {
                    w |= 1u64 << (bit_shift + 1);
                } else {
                    w &= !(1u64 << (bit_shift + 1));
                }
                *wp = w;
            }
            return res;
        }
        let base = IMAGE_BASE.load(Relaxed);
        let eval: unsafe extern "win64" fn(*const u8, *const u8) -> u8 =
            std::mem::transmute(base + VIS_PAIR_EVAL_FN_RVA);
        eval(item, ctx)
    }
}

// ---------------------------------------------------------------------------
// `VIS_UpdateEntityBoundsAndTest` (`+0x50f6a30`, 180 B):
// Eliminates callee-saved `xmm6`/`xmm7` stack saves and performs clean 64-byte
// copy + 3-lane AABB containment check.

pub const VIS_UPDATE_ENTITY_BOUNDS_AND_TEST_RVA: usize = 0x050f_6a30;
pub const VIS_UPDATE_ENTITY_BOUNDS_AND_TEST_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0xc5, 0xf8, 0x29, 0x7c, 0x24,
    0x30, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20, 0x48, 0x89, 0xd6, 0x48, 0x8b,
];

const VIS_GET_BOUNDS_TAG_FN_RVA: usize = 0x0023_4570;

pub extern "win64" fn recomp_vis_update_entity_bounds_and_test(
    mgr: *const u8,
    entity: *const u8,
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x50f6a30..+0x50f6ae3`.
    unsafe {
        let sub = *(entity.add(0x88) as *const *const u8);
        let slots = *(mgr.add(0x68) as *const *mut u8);
        let b0 = *(entity.add(0xb0) as *const [f32; 4]);
        let b1 = *(entity.add(0xc0) as *const [f32; 4]);
        let slot_off = (*(sub.add(0x10) as *const u16) as usize) * 80;

        let get_tag: unsafe extern "win64" fn(*const u8, *const u8) -> u64 =
            std::mem::transmute(base + VIS_GET_BOUNDS_TAG_FN_RVA);
        let tag = get_tag(mgr, sub);

        let dst = slots.add(slot_off);
        *(dst.add(0x10) as *mut [f32; 4]) = b0;
        *(dst.add(0x20) as *mut [f32; 4]) = b1;
        *(dst.add(0x30) as *mut [f32; 4]) = *(entity.add(0xd0) as *const [f32; 4]);
        *(dst.add(0x40) as *mut [f32; 4]) = *(entity.add(0xe0) as *const [f32; 4]);

        if *(dst.add(0x08) as *const u64) != tag {
            return 1;
        }
        let parent = *(dst as *const *const [f32; 4]);
        let pmin = parent.read();
        if !(pmin[0] <= b0[0] && pmin[1] <= b0[1] && pmin[2] <= b0[2]) {
            return 1;
        }
        let pmax = parent.add(1).read();
        u8::from(!(b1[0] <= pmax[0] && b1[1] <= pmax[1] && b1[2] <= pmax[2]))
    }
}

// ---------------------------------------------------------------------------
// `PHYS_BvhPairOverlapDfs` (`+0x4e993b0`, 458 B):
// Eliminates the unconditional `__chkstk(0x8000)` 32 KiB stack probe (8 page
// probes per call!) using a 128-pair stack buffer with `Vec` overflow fallback,
// plus a 1-instruction `vmovmskps` AABB overlap test.

pub const PHYS_BVH_PAIR_OVERLAP_DFS_RVA: usize = 0x04e9_93b0;
pub const PHYS_BVH_PAIR_OVERLAP_DFS_PROLOGUE: &[u8] = &[
    0x55, 0x56, 0x57, 0x53, 0x50, 0x48, 0x89, 0xe5, 0x48, 0x85, 0xc9, 0x0f,
    0x84, 0x52, 0x01, 0x00, 0x00, 0x48, 0x85, 0xd2, 0x0f, 0x84, 0x49, 0x01,
];

const PHYS_BVH_LEAF_CB_FN_RVA: usize = 0x04e9_9580;

#[inline(always)]
unsafe fn aabb_overlaps_3d(a: *const u8, b: *const u8) -> bool {
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            let amin = _mm_loadu_ps(a as *const f32);
            let amax = _mm_loadu_ps(a.add(0x10) as *const f32);
            let bmin = _mm_loadu_ps(b as *const f32);
            let bmax = _mm_loadu_ps(b.add(0x10) as *const f32);
            let ok = _mm_and_ps(_mm_cmple_ps(amin, bmax), _mm_cmple_ps(bmin, amax));
            (_mm_movemask_ps(ok) & 0x7) == 0x7
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            let amin = *(a as *const [f32; 4]);
            let amax = *(a.add(0x10) as *const [f32; 4]);
            let bmin = *(b as *const [f32; 4]);
            let bmax = *(b.add(0x10) as *const [f32; 4]);
            amin[0] <= bmax[0]
                && bmin[0] <= amax[0]
                && amin[1] <= bmax[1]
                && bmin[1] <= amax[1]
                && amin[2] <= bmax[2]
                && bmin[2] <= amax[2]
        }
    }
}

#[inline(always)]
unsafe fn phys_bvh_pair_overlap_dfs_inner(
    root_a: *const u8,
    root_b: *const u8,
    cb_ctx: *mut u8,
    leaf_cb: unsafe extern "win64" fn(*mut u8, *const u8, *const u8),
) {
    if root_a.is_null() || root_b.is_null() {
        return;
    }
    let mut small = [(std::ptr::null::<u8>(), std::ptr::null::<u8>()); 128];
    let mut sp = 1usize;
    small[0] = (root_a, root_b);
    let mut overflow: Vec<(*const u8, *const u8)> = Vec::new();
    let mut use_vec = false;

    macro_rules! push_pair {
        ($a:expr, $b:expr) => {{
            if !use_vec {
                if sp < small.len() {
                    small[sp] = ($a, $b);
                    sp += 1;
                } else {
                    overflow.reserve(256);
                    overflow.extend_from_slice(&small[..sp]);
                    overflow.push(($a, $b));
                    use_vec = true;
                }
            } else {
                overflow.push(($a, $b));
            }
        }};
    }

    unsafe {
        loop {
            let (a, b) = if !use_vec {
                if sp == 0 {
                    break;
                }
                sp -= 1;
                small[sp]
            } else if let Some(pair) = overflow.pop() {
                pair
            } else {
                break;
            };

            if *a.add(0x28) == 0 && *b.add(0x28) != 1 {
                continue;
            }
            if a == b {
                let left = *(a.add(0x30) as *const *const u8);
                let right = *(a.add(0x38) as *const *const u8);
                if right.is_null() {
                    leaf_cb(cb_ctx, left, left);
                } else {
                    push_pair!(left, left);
                    push_pair!(right, right);
                    push_pair!(left, right);
                }
                continue;
            }

            if !aabb_overlaps_3d(a, b) {
                continue;
            }
            let a_r = *(a.add(0x38) as *const *const u8);
            let b_r = *(b.add(0x38) as *const *const u8);
            match (a_r.is_null(), b_r.is_null()) {
                (true, true) => {
                    leaf_cb(
                        cb_ctx,
                        *(a.add(0x30) as *const *const u8),
                        *(b.add(0x30) as *const *const u8),
                    );
                }
                (true, false) => {
                    let b_l = *(b.add(0x30) as *const *const u8);
                    push_pair!(a, b_l);
                    push_pair!(a, b_r);
                }
                (false, true) => {
                    let a_l = *(a.add(0x30) as *const *const u8);
                    push_pair!(a_l, b);
                    push_pair!(a_r, b);
                }
                (false, false) => {
                    let a_l = *(a.add(0x30) as *const *const u8);
                    let b_l = *(b.add(0x30) as *const *const u8);
                    push_pair!(a_l, b_l);
                    push_pair!(a_r, b_l);
                    push_pair!(a_l, b_r);
                    push_pair!(a_r, b_r);
                }
            }
        }
    }
}

pub extern "win64" fn recomp_phys_bvh_pair_overlap_dfs(
    root_a: *const u8,
    root_b: *const u8,
    cb_ctx: *mut u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4e993b0..+0x4e99579`.
    unsafe {
        let leaf_cb: unsafe extern "win64" fn(*mut u8, *const u8, *const u8) =
            std::mem::transmute(base + PHYS_BVH_LEAF_CB_FN_RVA);
        phys_bvh_pair_overlap_dfs_inner(root_a, root_b, cb_ctx, leaf_cb);
    }
}

// ---------------------------------------------------------------------------
// `VIS_TestAabbAgainstTlsFrustum4` (`+0x4f37260`, 340 B):
// Collapses two `gs:[0x58]` TLS reloads into one and computes the 4-plane
// p-vertex/n-vertex test with volatile XMM registers only (eliminating all
// 6 callee-saved `xmm6..xmm11` spills and `sub $0x80, %rsp`).

pub const VIS_TEST_AABB_AGAINST_TLS_FRUSTUM4_RVA: usize = 0x04f3_7260;
pub const VIS_TEST_AABB_AGAINST_TLS_FRUSTUM4_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x81, 0xec, 0x80, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x5c,
    0x24, 0x70, 0xc5, 0x78, 0x29, 0x54, 0x24, 0x60, 0xc5, 0x78, 0x29, 0x4c,
];

const VIS_TLS_LAZY_INIT_RVA: usize = 0x055d_b994;

#[inline(always)]
unsafe fn test_aabb_against_frustum4(aabb: *const f32, planes: *const f32) -> u32 {
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
        {
            use core::arch::x86_64::*;
            let zero = _mm_setzero_ps();
            let mut p_sum = _mm_loadu_ps(planes.add(12));
            let mut n_sum = p_sum;

            // X axis
            let nx = _mm_loadu_ps(planes);
            let mx = _mm_cmplt_ps(nx, zero);
            let minx = _mm_set1_ps(*aabb);
            let maxx = _mm_set1_ps(*aabb.add(4));
            let px = _mm_blendv_ps(maxx, minx, mx);
            let qx = _mm_blendv_ps(minx, maxx, mx);
            p_sum = _mm_add_ps(p_sum, _mm_mul_ps(px, nx));
            n_sum = _mm_add_ps(n_sum, _mm_mul_ps(qx, nx));

            // Y axis
            let ny = _mm_loadu_ps(planes.add(4));
            let my = _mm_cmplt_ps(ny, zero);
            let miny = _mm_set1_ps(*aabb.add(1));
            let maxy = _mm_set1_ps(*aabb.add(5));
            let py = _mm_blendv_ps(maxy, miny, my);
            let qy = _mm_blendv_ps(miny, maxy, my);
            p_sum = _mm_add_ps(p_sum, _mm_mul_ps(py, ny));
            n_sum = _mm_add_ps(n_sum, _mm_mul_ps(qy, ny));

            // Z axis
            let nz = _mm_loadu_ps(planes.add(8));
            let mz = _mm_cmplt_ps(nz, zero);
            let minz = _mm_set1_ps(*aabb.add(2));
            let maxz = _mm_set1_ps(*aabb.add(6));
            let pz = _mm_blendv_ps(maxz, minz, mz);
            let qz = _mm_blendv_ps(minz, maxz, mz);
            p_sum = _mm_add_ps(p_sum, _mm_mul_ps(pz, nz));
            n_sum = _mm_add_ps(n_sum, _mm_mul_ps(qz, nz));

            let p_out = _mm_movemask_ps(_mm_cmplt_ps(p_sum, zero));
            let n_out = _mm_movemask_ps(_mm_cmplt_ps(n_sum, zero));
            u32::from(p_out == 0) + u32::from(n_out == 0)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse4.1")))]
        {
            let mut p_all = true;
            let mut n_all = true;
            for k in 0..4usize {
                let nx = *planes.add(k);
                let ny = *planes.add(4 + k);
                let nz = *planes.add(8 + k);
                let d = *planes.add(12 + k);
                let (px, qx) = if nx < 0.0 { (*aabb, *aabb.add(4)) } else { (*aabb.add(4), *aabb) };
                let (py, qy) = if ny < 0.0 { (*aabb.add(1), *aabb.add(5)) } else { (*aabb.add(5), *aabb.add(1)) };
                let (pz, qz) = if nz < 0.0 { (*aabb.add(2), *aabb.add(6)) } else { (*aabb.add(6), *aabb.add(2)) };
                if px * nx + py * ny + pz * nz + d < 0.0 {
                    p_all = false;
                }
                if qx * nx + qy * ny + qz * nz + d < 0.0 {
                    n_all = false;
                }
            }
            u32::from(p_all) + u32::from(n_all)
        }
    }
}

pub extern "win64" fn recomp_vis_test_aabb_against_tls_frustum4(aabb: *const f32) -> u32 {
    // SAFETY: verified instruction-by-instruction against `+0x4f37260..+0x4f373b3`.
    unsafe {
        let tls = super::sync::current_title_tls_block();
        if *tls.add(0x08) == 0 {
            let base = IMAGE_BASE.load(Relaxed);
            let init: unsafe extern "win64" fn() = std::mem::transmute(base + VIS_TLS_LAZY_INIT_RVA);
            init();
        }
        let frustum = *(tls.add(0x12b8) as *const *const u8);
        test_aabb_against_frustum4(aabb, frustum.add(0x510) as *const f32)
    }
}

// ---------------------------------------------------------------------------
// `RENDER_CollectEntityHandlesBatch` (`+0x35b7200`, 444 B):
// Replaces the 64-bit hardware `DIV %r11` inside the per-entity batch loop
// with `fast_div_u64`.

pub const RENDER_COLLECT_ENTITY_HANDLES_BATCH_RVA: usize = 0x035b_7200;
pub const RENDER_COLLECT_ENTITY_HANDLES_BATCH_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x48, 0x48, 0x39, 0xd1, 0x0f, 0x84, 0x92, 0x01, 0x00,
];

const RENDER_HANDLE_BUCKET_ALLOC_FN_RVA: usize = 0x0554_f7e0;

pub extern "win64" fn recomp_render_collect_entity_handles_batch(
    start: *const u8,
    end: *const u8,
) {
    if start == end {
        return;
    }
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x35b7200..+0x35b73bb`.
    unsafe {
        let pool_descs = (base + ENTITY_POOL_DESC_TABLE_RVA) as *const *const u8;
        let alloc_slot: unsafe extern "win64" fn(*mut [u64; 3], *const u32) =
            std::mem::transmute(base + RENDER_HANDLE_BUCKET_ALLOC_FN_RVA);

        let mut cur = start;
        let mut next_pf = start;
        while cur != end {
            #[cfg(target_arch = "x86_64")]
            if cur == next_pf {
                use core::arch::x86_64::*;
                let rem = ((end as usize).wrapping_sub(cur as usize) >> 5).saturating_sub(1);
                let step = rem.min(8);
                if rem > 0 {
                    let pf_cnt = rem.min(16);
                    for k in 0..pf_cnt {
                        let e = cur.add((k + 1) * 32);
                        if (*e.add(0x0c) & 1) != 0 {
                            let ent = *(e as *const *const u8);
                            let p28 = ent.add(0x28);
                            if pf_cnt - k > step {
                                _mm_prefetch(p28 as *const i8, _MM_HINT_NTA);
                            } else {
                                let sub = *(p28 as *const *const u8);
                                _mm_prefetch(sub.add(0x340) as *const i8, _MM_HINT_T0);
                            }
                        }
                    }
                }
                next_pf = cur.add(step * 32);
            }

            let ent = if (*cur.add(0x0c) & 1) != 0 {
                *(cur as *const *const u8)
            } else {
                std::ptr::null()
            };
            let sub = *(ent.add(0x28) as *const *mut u8);
            let flags = *(cur.add(0x10) as *const u64) >> 8;
            *(sub.add(0x340) as *mut u64) |= flags;

            let pool_ty = ((*(cur.add(0x18) as *const u64) >> 33) & 0xf) as usize;
            let desc = *pool_descs.add(pool_ty);
            let diff = (ent as u64).wrapping_sub(*(desc as *const u64));
            let stride = *(desc.add(8) as *const u32) as u64;
            let idx = (fast_div_u64(diff, stride) as u32) & 0x1_ffff;
            let gen_arr = *(desc.add(0x28) as *const *const u32);
            let generation = *gen_arr.add(idx as usize);

            let prev_cnt = *(sub.add(0x358) as *const u32);
            let mut extra_val = 0u32;
            if pool_ty == 0xc {
                let p110 = *(ent.add(0x110) as *const *const u8);
                let add_v = if !p110.is_null() {
                    *(p110.add(0x98) as *const u16) as u32
                } else {
                    0
                };
                extra_val = *(sub.add(0x364) as *const u32);
                *(sub.add(0x364) as *mut u32) = extra_val.wrapping_add(add_v);
            }
            if prev_cnt == 0 {
                let p360 = sub.add(0x360) as *mut u32;
                *p360 = (*p360 & 0x8000_0000) | idx;
            }
            *(sub.add(0x358) as *mut u32) = prev_cnt.wrapping_add(1);

            let packed_handle = ((generation << 5) & 0xffc0_0000) | ((pool_ty as u32) << 17) | idx;
            let mut res = [0u64; 3];
            alloc_slot(&mut res, &packed_handle);
            let ok_byte = (res[2] & 0xff) as u8;
            if ok_byte == 1 {
                let slot_id = (res[1] >> 32) as u32;
                let grp_off = ((slot_id >> 4) as usize) * 144;
                let sub_idx = (slot_id & 0xf) as usize;
                let dst = (res[0] as *mut u8).add(grp_off + 0x10 + sub_idx * 8) as *mut u32;
                *dst = packed_handle;
                *dst.add(1) = (extra_val << 16) | (prev_cnt & 0xffff);
            }

            cur = cur.add(32);
        }
    }
}

// ---------------------------------------------------------------------------
// `LIGHT_BuildClusteredLightGrid3D` (`+0x550c7c0`, 2,721 B):
// Populates the 30×30×15 (13,500-cell, 20 B/cell = 270,000 B) clustered light
// grid and uploads both the active light array and 3D cluster grid to GPU
// buffers. The original function spends ~93% of its time in a scalar 7-point
// spotlight cone evaluation loop (`+0x550ce70..+0x550cf44`) that runs 4×
// `vhaddps`, reloads loop-invariant light direction/cone constants per voxel,
// and executes 66 `__chkstk` probes for the 270 KB grid on every frame.
//
// Here we keep the 270 KB grid in a reusable thread-local buffer, hoist all
// per-light constants out of the 3D voxel loop, and evaluate all 7 voxel
// sample points simultaneously in a single 8-lane AVX2+FMA pass (`__m256`)
// while preserving bit-exact early-out (`w > 0.8`) and priority-eviction
// semantics.

pub const LIGHT_BUILD_CLUSTERED_LIGHT_GRID_3D_RVA: usize = 0x0550_c7c0;
pub const LIGHT_BUILD_CLUSTERED_LIGHT_GRID_3D_PROLOGUE: &[u8] = &[
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
    0x48, 0x81, 0xec, 0x68, 0x02, 0x00, 0x00, 0x48, 0x8d, 0xac, 0x24, 0x80,
];

const LIGHT_GRID_GET_CAM_POS_RVA: usize = 0x04f2_b0e0;
const LIGHT_GRID_BUF_A_GLOBAL_RVA: usize = 0x0852_7c28;
const LIGHT_GRID_BUF_B_GLOBAL_RVA: usize = 0x0852_7c30;
const LIGHT_GRID_MAP_FN_RVA: usize = 0x04db_7900;
const LIGHT_GRID_UNMAP_FN_RVA: usize = 0x04e8_abd0;
const LIGHT_GRID_SUB_IDX_FN_RVA: usize = 0x04e6_cf90;
const LIGHT_GRID_SUBMIT_FN_RVA: usize = 0x04db_ce00;
const LIGHT_GRID_TAG_LIMIT_RVA: usize = 0x0a94_3ab8;

const LIGHT_GRID_CELLS: usize = 30 * 30 * 15; // 13,500
const LIGHT_GRID_U32S: usize = LIGHT_GRID_CELLS * 5; // 67,500 u32s = 270,000 B = 0x41eb0
const LIGHT_GRID_BYTES: usize = LIGHT_GRID_U32S * 4;
const LIGHT_GRID_INV_31: f32 = f32::from_bits(0x3d04_2108); // 1.0 / 31.0 (`0x14615c530`)

const _: () = assert!(LIGHT_GRID_BYTES == 0x41eb0);

#[repr(C, align(16))]
struct LightGridMapDesc {
    ptr: *mut u8,
    size_a: u32,
    size_b: u32,
    pad: [u8; 0x2c],
    flag: u8,
    tail: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<LightGridMapDesc>() == 0x40);

impl LightGridMapDesc {
    #[inline(always)]
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            size_a: 0,
            size_b: 0,
            pad: [0u8; 0x2c],
            flag: 1,
            tail: [0u8; 3],
        }
    }
}

struct LightGridScratch(std::cell::UnsafeCell<Option<Box<[u32; LIGHT_GRID_U32S]>>>);

impl LightGridScratch {
    const fn new() -> Self {
        Self(std::cell::UnsafeCell::new(None))
    }

    #[inline(always)]
    unsafe fn zeroed_mut(&self) -> &mut [u32; LIGHT_GRID_U32S] {
        // SAFETY: thread-local, never re-entered (`LIGHT_BuildClusteredLightGrid3D`
        // does not call back into itself).
        unsafe {
            let slot = &mut *self.0.get();
            let buf = slot.get_or_insert_with(|| {
                vec![0u32; LIGHT_GRID_U32S]
                    .into_boxed_slice()
                    .try_into()
                    .unwrap_or_else(|_| unreachable!())
            });
            std::ptr::write_bytes(buf.as_mut_ptr(), 0, LIGHT_GRID_U32S);
            buf
        }
    }
}

thread_local! {
    static LIGHT_GRID_SCRATCH: LightGridScratch = const { LightGridScratch::new() };
}

/// Scalar reference implementation of the 7-point voxel spotlight falloff loop
/// (`+0x550ce70..+0x550cf44`), matching every constant and the `> 0.8` early-out.
#[inline(always)]
fn eval_voxel_7pt_scalar(
    bx: f32,
    by: f32,
    bz: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    cone_off: f32,
    cone_scale: f32,
) -> f32 {
    const OFFSETS: [[f32; 3]; 7] = [
        [-8.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [0.0, -8.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 8.0, 0.0],
        [0.0, 0.0, -8.0],
        [0.0, 0.0, 8.0],
    ];
    let mut best = 0.0f32;
    for off in OFFSETS {
        let dx = bx + off[0];
        let dy = by + off[1];
        let dz = bz + off[2];
        let len_sq = dx * dx + dy * dy + dz * dz;
        let dot = if len_sq > 0.0 {
            let inv_len = len_sq.sqrt().recip();
            (dx * dir_x + dy * dir_y + dz * dir_z) * inv_len
        } else {
            0.0
        };
        let d = dot.clamp(0.0, 1.0);
        let u = ((d - cone_off) * cone_scale).clamp(0.0, 1.0);
        let u2 = u * u;
        let p = (u2 * u2) * ((-2.0f32).mul_add(u2, 3.0));
        let w = (u - p).mul_add(u2, p);
        if w > best {
            best = w;
        }
        if best > 0.8f32 {
            break;
        }
    }
    best
}

/// 8-wide AVX2+FMA evaluation of all 7 voxel sample points simultaneously.
/// Matches the exact `> 0.8` early-out: if lane `k` is the first lane with
/// `w[k] > 0.8`, every earlier lane `0..k` was `<= 0.8 < w[k]`, so the scalar
/// loop's broken `best` is guaranteed to equal `w[k]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_voxel_7pt_avx2(
    bx: f32,
    by: f32,
    bz: f32,
    v_dir_x: core::arch::x86_64::__m256,
    v_dir_y: core::arch::x86_64::__m256,
    v_dir_z: core::arch::x86_64::__m256,
    v_cone_off: core::arch::x86_64::__m256,
    v_cone_scale: core::arch::x86_64::__m256,
    v_off_x: core::arch::x86_64::__m256,
    v_off_y: core::arch::x86_64::__m256,
    v_off_z: core::arch::x86_64::__m256,
) -> f32 {
    use core::arch::x86_64::*;
    let dx = _mm256_add_ps(_mm256_set1_ps(bx), v_off_x);
    let dy = _mm256_add_ps(_mm256_set1_ps(by), v_off_y);
    let dz = _mm256_add_ps(_mm256_set1_ps(bz), v_off_z);

    let len_sq = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
    let r = _mm256_rsqrt_ps(len_sq);
    // One Newton-Raphson refinement step matching `+0x550ce97..+0x550ceb2`.
    let inv_len = _mm256_mul_ps(
        r,
        _mm256_fnmadd_ps(
            _mm256_mul_ps(_mm256_set1_ps(0.5), len_sq),
            _mm256_mul_ps(r, r),
            _mm256_set1_ps(1.5),
        ),
    );

    let raw_dot = _mm256_fmadd_ps(
        dz,
        v_dir_z,
        _mm256_fmadd_ps(dy, v_dir_y, _mm256_mul_ps(dx, v_dir_x)),
    );
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let valid = _mm256_cmp_ps::<_CMP_GT_OQ>(len_sq, v_zero);
    let dot = _mm256_and_ps(valid, _mm256_mul_ps(raw_dot, inv_len));

    let d = _mm256_min_ps(_mm256_max_ps(dot, v_zero), v_one);
    let u_raw = _mm256_mul_ps(_mm256_sub_ps(d, v_cone_off), v_cone_scale);
    let u = _mm256_min_ps(_mm256_max_ps(u_raw, v_zero), v_one);

    let u2 = _mm256_mul_ps(u, u);
    let u4 = _mm256_mul_ps(u2, u2);
    let s = _mm256_fmadd_ps(_mm256_set1_ps(-2.0), u2, _mm256_set1_ps(3.0));
    let p = _mm256_mul_ps(u4, s);
    let w = _mm256_fmadd_ps(_mm256_sub_ps(u, p), u2, p);

    let gt_08 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(w, _mm256_set1_ps(0.8))) & 0x7f;
    if gt_08 != 0 {
        let mut arr = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), w) };
        return arr[gt_08.trailing_zeros() as usize];
    }

    // Mask out unused lane 7 (index 7) before horizontal max across lanes 0..=6.
    let lane_mask = _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, -1, -1, -1, -1, 0));
    let w_masked = _mm256_and_ps(w, lane_mask);
    let hi = _mm256_extractf128_ps::<1>(w_masked);
    let lo = _mm256_castps256_ps128(w_masked);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
    _mm_cvtss_f32(m1)
}

#[inline(always)]
unsafe fn light_grid_insert_cell(
    cell: *mut u32,
    best_w: f32,
    light_id_bits: u32,
) {
    // SAFETY: `cell` points to 5 valid `u32` words `[packed0..packed3, count]`.
    unsafe {
        let count = *cell.add(4);
        let slots = cell as *mut u16;
        if count < 8 {
            let entry = ((((best_w * 31.0) as i32) as u32) << 11).wrapping_add(light_id_bits);
            *slots.add(count as usize) = entry as u16;
            *cell.add(4) = count + 1;
        } else {
            let n = (count as usize).min(8);
            let mut min_q = u32::MAX;
            let mut min_slot = 0usize;
            for j in 0..n {
                let q = u32::from(*slots.add(j) >> 11);
                if q < min_q {
                    min_q = q;
                    min_slot = j;
                }
            }
            if best_w > (min_q as f32) * LIGHT_GRID_INV_31 {
                let entry = ((((best_w * 31.0) as i32) as u32) << 11).wrapping_add(light_id_bits);
                *slots.add(min_slot) = entry as u16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn light_grid_rasterize_light_avx2(
    grid: *mut u32,
    lx: f32,
    ly: f32,
    lz: f32,
    cx: i32,
    cy: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
    z_min: i32,
    z_max: i32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    cone_off: f32,
    cone_scale: f32,
    light_id_bits: u32,
) {
    use core::arch::x86_64::*;
    let v_dir_x = _mm256_set1_ps(dir_x);
    let v_dir_y = _mm256_set1_ps(dir_y);
    let v_dir_z = _mm256_set1_ps(dir_z);
    let v_cone_off = _mm256_set1_ps(cone_off);
    let v_cone_scale = _mm256_set1_ps(cone_scale);
    let v_off_x = _mm256_setr_ps(-8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let v_off_y = _mm256_setr_ps(0.0, 0.0, -8.0, 0.0, 8.0, 0.0, 0.0, 0.0);
    let v_off_z = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 0.0, -8.0, 8.0, 0.0);

    for x in x_min..=x_max {
        let vx = ((x - 15) as f32).mul_add(16.0, -8.0);
        let bx = vx - lx;
        let is_cx = x == cx;
        for y in y_min..=y_max {
            let vy = ((y - 15) as f32).mul_add(16.0, -8.0);
            let by = vy - ly;
            let is_center_xy = is_cx && (y == cy);
            let cell_xy = (y * 30 + x) as usize;
            if is_center_xy {
                for z in z_min..=z_max {
                    let cell_idx = (z as usize) * 900 + cell_xy;
                    unsafe { light_grid_insert_cell(grid.add(cell_idx * 5), 1.0, light_id_bits) };
                }
            } else {
                for z in z_min..=z_max {
                    let vz = ((z - 1) as f32).mul_add(16.0, -8.0);
                    let bz = vz - lz;
                    let best_w = unsafe {
                        eval_voxel_7pt_avx2(
                            bx,
                            by,
                            bz,
                            v_dir_x,
                            v_dir_y,
                            v_dir_z,
                            v_cone_off,
                            v_cone_scale,
                            v_off_x,
                            v_off_y,
                            v_off_z,
                        )
                    };
                    if best_w != 0.0 {
                        let cell_idx = (z as usize) * 900 + cell_xy;
                        unsafe {
                            light_grid_insert_cell(grid.add(cell_idx * 5), best_w, light_id_bits)
                        };
                    }
                }
            }
        }
    }
}

#[inline(never)]
unsafe fn light_grid_rasterize_light_scalar(
    grid: *mut u32,
    lx: f32,
    ly: f32,
    lz: f32,
    cx: i32,
    cy: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
    z_min: i32,
    z_max: i32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    cone_off: f32,
    cone_scale: f32,
    light_id_bits: u32,
) {
    for x in x_min..=x_max {
        let vx = ((x - 15) as f32).mul_add(16.0, -8.0);
        let bx = vx - lx;
        let is_cx = x == cx;
        for y in y_min..=y_max {
            let vy = ((y - 15) as f32).mul_add(16.0, -8.0);
            let by = vy - ly;
            let is_center_xy = is_cx && (y == cy);
            let cell_xy = (y * 30 + x) as usize;
            if is_center_xy {
                for z in z_min..=z_max {
                    let cell_idx = (z as usize) * 900 + cell_xy;
                    unsafe { light_grid_insert_cell(grid.add(cell_idx * 5), 1.0, light_id_bits) };
                }
            } else {
                for z in z_min..=z_max {
                    let vz = ((z - 1) as f32).mul_add(16.0, -8.0);
                    let bz = vz - lz;
                    let best_w = eval_voxel_7pt_scalar(
                        bx, by, bz, dir_x, dir_y, dir_z, cone_off, cone_scale,
                    );
                    if best_w != 0.0 {
                        let cell_idx = (z as usize) * 900 + cell_xy;
                        unsafe {
                            light_grid_insert_cell(grid.add(cell_idx * 5), best_w, light_id_bits)
                        };
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn light_grid_submit_if_needed(
    base: usize,
    buf_global_rva: usize,
    tls_ctx: *mut u8,
) {
    unsafe {
        let buf = *(base.wrapping_add(buf_global_rva) as *const *const *const u8);
        let get_sub_idx: unsafe extern "win64" fn(*const *const u8) -> u32 =
            std::mem::transmute(base + LIGHT_GRID_SUB_IDX_FN_RVA);
        let idx = get_sub_idx(buf) as usize;
        let res = *buf.add(idx);
        if !res.is_null() {
            let tag = (*(res.add(0x12) as *const u16)).wrapping_sub(1);
            let limit = *(base.wrapping_add(LIGHT_GRID_TAG_LIMIT_RVA) as *const u16);
            if tag < limit {
                *tls_ctx.add(0x121a4) = 1;
                let sub_desc: [u8; 6] = [0xff; 6];
                let submit: unsafe extern "win64" fn(*mut u8, u32, *const u8, *const u8, u16) =
                    std::mem::transmute(base + LIGHT_GRID_SUBMIT_FN_RVA);
                submit(tls_ctx, 0, res, sub_desc.as_ptr(), 0x103);
            }
        }
    }
}

pub extern "win64" fn recomp_light_build_clustered_light_grid_3d(mgr: *const u8) {
    // SAFETY: verified instruction-by-instruction against `+0x550c7c0..+0x550d260`.
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let tls = super::sync::current_title_tls_block();
        if *tls.add(0x08) == 0 {
            let init: unsafe extern "win64" fn() = std::mem::transmute(base + VIS_TLS_LAZY_INIT_RVA);
            init();
        }
        let tls_ctx = *(tls.add(0x12a8) as *const *mut u8);

        LIGHT_GRID_SCRATCH.with(|scratch| {
            let grid = scratch.zeroed_mut();

            let mut cam = [0.0f32; 4];
            let get_cam_pos: unsafe extern "win64" fn(*mut [f32; 4]) =
                std::mem::transmute(base + LIGHT_GRID_GET_CAM_POS_RVA);
            get_cam_pos(&mut cam);

            let buf_a = *(base.wrapping_add(LIGHT_GRID_BUF_A_GLOBAL_RVA) as *const *const *const u8);
            let map_fn: unsafe extern "win64" fn(*const *const u8, *mut LightGridMapDesc) -> u8 =
                std::mem::transmute(base + LIGHT_GRID_MAP_FN_RVA);
            let unmap_fn: unsafe extern "win64" fn(*mut LightGridMapDesc) =
                std::mem::transmute(base + LIGHT_GRID_UNMAP_FN_RVA);

            let mut map_a = LightGridMapDesc::new();
            if map_fn(buf_a, &mut map_a) == 0 {
                return;
            }
            let inner_a = *buf_a;
            let size_a = u32::from(*(inner_a.add(0x0c) as *const u16) & 0xfff)
                .wrapping_mul(*(inner_a.add(0x08) as *const u32));
            map_a.size_a = size_a;
            map_a.size_b = size_a;

            let num_lights = *(mgr.add(0x1204) as *const u32) as usize;
            if num_lights > 0 {
                let cam_x = cam[0];
                let cam_y = cam[1];
                let cam_z = cam[2];

                let grid_ox = (cam_x * 0.0625f32).trunc().mul_add(-16.0, cam_x) - 8.0;
                let grid_oy = (cam_y * 0.0625f32).trunc().mul_add(-16.0, cam_y - 8.0);

                // Exact inverse boundary extents matching `+0x550c9b7..+0x550ca33`:
                // denom = [239 + 1/15, 239 + 1/15, 111 + 1/7]
                const INV_DENOM_XY: f32 = 1.0 / (239.0 + 1.0 / 15.0);
                const INV_DENOM_Z: f32 = 1.0 / (111.0 + 1.0 / 7.0);
                const INV_FADE_WIDTH: f32 = 10.0;

                let lights_ptr = *(mgr.add(0x1208) as *const *mut u8);
                let aabb_ptr = *(mgr.add(0x1218) as *const *const [f32; 4]);
                let map_a_ptr = map_a.ptr;

                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                let use_avx2 = true;
                #[cfg(all(
                    target_arch = "x86_64",
                    not(all(target_feature = "avx2", target_feature = "fma"))
                ))]
                let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

                let mut out_count = 0u32;
                let mut i = 0usize;
                while i < (*(mgr.add(0x1204) as *const u32) as usize) {
                    let light = lights_ptr.add(i * 0x5c);
                    let lx = *(light as *const f32) + grid_ox;
                    let ly = *(light.add(0x04) as *const f32) + grid_oy;
                    let lz = *(light.add(0x08) as *const f32) + cam_z;

                    let gx = (lx * 0.0625f32).ceil() as i32;
                    let gy = (ly * 0.0625f32).ceil() as i32;
                    let cx = gx.wrapping_add(15);
                    let cy = gy.wrapping_add(15);
                    if (cx as u32) < 30 && (cy as u32) < 30 {
                        let gz = (lz * 0.0625f32).ceil() as i32;
                        let cz = gz.wrapping_add(1);
                        if (cz as u32) < 15 {
                            let bmin = *aabb_ptr.add(i * 2);
                            let bmax = *aabb_ptr.add(i * 2 + 1);
                            let fx = (((0.5 * (bmin[0] - bmax[0])
                                - (0.5 * (bmin[0] + bmax[0])).abs())
                            .mul_add(INV_DENOM_XY, 1.0))
                                * INV_FADE_WIDTH)
                                .clamp(0.0, 1.0);
                            let fy = (((0.5 * (bmin[1] - bmax[1])
                                - (0.5 * (bmin[1] + bmax[1])).abs())
                            .mul_add(INV_DENOM_XY, 1.0))
                                * INV_FADE_WIDTH)
                                .clamp(0.0, 1.0);
                            let fz = (((0.5 * (bmin[2] - bmax[2])
                                - (0.5 * (bmin[2] + bmax[2])).abs())
                            .mul_add(INV_DENOM_Z, 1.0))
                                * INV_FADE_WIDTH)
                                .clamp(0.0, 1.0);

                            let intensity_ptr = light.add(0x38) as *mut f32;
                            let new_intensity = (*intensity_ptr) * (fx * fy * fz);
                            *intensity_ptr = new_intensity;
                            if new_intensity != 0.0 {
                                std::ptr::copy_nonoverlapping(
                                    light,
                                    map_a_ptr.add((out_count as usize) * 0x5c),
                                    0x5c,
                                );
                                let r_cells = (*(light.add(0x0c) as *const f32) * 0.0625f32).ceil() as i32;
                                let x_min = (cx - r_cells).max(0);
                                let x_max = (cx + r_cells).min(29);
                                let y_min = (cy - r_cells).max(0);
                                let y_max = (cy + r_cells).min(29);
                                let z_min = (cz - r_cells).max(0);
                                let z_max = (cz + r_cells).min(14);
                                if x_min <= x_max && y_min <= y_max && z_min <= z_max {
                                    let dir_x = *(light.add(0x10) as *const f32);
                                    let dir_y = *(light.add(0x14) as *const f32);
                                    let dir_z = *(light.add(0x18) as *const f32);
                                    let cone_off = *(light.add(0x2c) as *const f32);
                                    let cone_scale = *(light.add(0x34) as *const f32);
                                    let light_id_bits = out_count & 0x7ff;

                                    #[cfg(target_arch = "x86_64")]
                                    if use_avx2 {
                                        light_grid_rasterize_light_avx2(
                                            grid.as_mut_ptr(),
                                            lx,
                                            ly,
                                            lz,
                                            cx,
                                            cy,
                                            x_min,
                                            x_max,
                                            y_min,
                                            y_max,
                                            z_min,
                                            z_max,
                                            dir_x,
                                            dir_y,
                                            dir_z,
                                            cone_off,
                                            cone_scale,
                                            light_id_bits,
                                        );
                                    } else {
                                        light_grid_rasterize_light_scalar(
                                            grid.as_mut_ptr(),
                                            lx,
                                            ly,
                                            lz,
                                            cx,
                                            cy,
                                            x_min,
                                            x_max,
                                            y_min,
                                            y_max,
                                            z_min,
                                            z_max,
                                            dir_x,
                                            dir_y,
                                            dir_z,
                                            cone_off,
                                            cone_scale,
                                            light_id_bits,
                                        );
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    light_grid_rasterize_light_scalar(
                                        grid.as_mut_ptr(),
                                        lx,
                                        ly,
                                        lz,
                                        cx,
                                        cy,
                                        x_min,
                                        x_max,
                                        y_min,
                                        y_max,
                                        z_min,
                                        z_max,
                                        dir_x,
                                        dir_y,
                                        dir_z,
                                        cone_off,
                                        cone_scale,
                                        light_id_bits,
                                    );
                                }
                                out_count = out_count.wrapping_add(1);
                            }
                        }
                    }
                    i += 1;
                }
            }

            unmap_fn(&mut map_a);
            light_grid_submit_if_needed(base, LIGHT_GRID_BUF_A_GLOBAL_RVA, tls_ctx);

            let buf_b = *(base.wrapping_add(LIGHT_GRID_BUF_B_GLOBAL_RVA) as *const *const *const u8);
            let mut map_b = LightGridMapDesc::new();
            if map_fn(buf_b, &mut map_b) == 0 {
                return;
            }
            let inner_b = *buf_b;
            let size_b = u32::from(*(inner_b.add(0x0c) as *const u16) & 0xfff)
                .wrapping_mul(*(inner_b.add(0x08) as *const u32));
            map_b.size_a = size_b;
            map_b.size_b = size_b;
            std::ptr::copy_nonoverlapping(
                grid.as_ptr() as *const u8,
                map_b.ptr,
                LIGHT_GRID_BYTES,
            );
            unmap_fn(&mut map_b);
            light_grid_submit_if_needed(base, LIGHT_GRID_BUF_B_GLOBAL_RVA, tls_ctx);
        });
    }
}

// ---------------------------------------------------------------------------
// `OCCL_TestPolyAgainstHiZ` (`+0x48355b0`, 2,385 B, pure leaf):
// Software Hi-Z occlusion tester against the 64×36 (2×2-pixel tile, 128×72)
// depth buffer using 6 half-space edge equations. Returns `[f32::MAX; 4]` if
// ANY covered pixel has `hiz < test_z`, else `[0.0; 4]`.
//
// The original inner X loop (`+0x4835c5a..+0x4835d01`) never early-exits on
// visible pixels, evaluates all 6 edge equations even when all 8 Hi-Z depths
// already occlude the tile pair, runs redundant `vpslld`/`vpsrad` shifts after
// `vcmpltps`, and serializes through `vextracti128 + vpor` every iteration.
//
// Here we test `hiz < test_z` masked by `x_mask` FIRST (`vptest`):
// - Fully occluded tile pairs skip all 6 edge comparisons in ~5 instructions.
// - The first visible pixel across any tile pair returns `[f32::MAX; 4]`
//   immediately instead of rasterizing the rest of the row.

pub const OCCL_TEST_POLY_AGAINST_HIZ_RVA: usize = 0x0483_55b0;
pub const OCCL_TEST_POLY_AGAINST_HIZ_PROLOGUE: &[u8] = &[
    0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x18, 0x08, 0x00, 0x00, 0x48,
    0x8d, 0xac, 0x24, 0x80, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbd, 0x80,
];

#[cfg(target_arch = "x86_64")]
struct LazyPolyEdges {
    thr: [core::arch::x86_64::__m256; 6],
    base_e0: [core::arch::x86_64::__m256; 6],
    step_x2: [core::arch::x86_64::__m256; 6],
    step_y: [core::arch::x86_64::__m256; 6],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn init_poly_edges_avx2(
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    x0_f: f32,
    y0_f: f32,
) -> LazyPolyEdges {
    use core::arch::x86_64::*;
    let ay = unsafe { *edges_a };
    let ax = unsafe { *edges_a.add(1) };
    let ac = unsafe { *edges_a.add(2) };
    let by = unsafe { *edges_b };
    let bx = unsafe { *edges_b.add(1) };
    let bc = unsafe { *edges_b.add(2) };

    let sy = [ay[0], ay[1], ay[2], by[0], by[1], by[2]];
    let sx = [ax[0], ax[1], ax[2], bx[0], bx[1], bx[2]];
    let sc = [ac[0], ac[1], ac[2], bc[0], bc[1], bc[2]];

    let px_pat = _mm256_setr_ps(0.0, 0.5, 0.0, 0.5, 1.0, 1.5, 1.0, 1.5);
    let py_pat = _mm256_setr_ps(0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5);

    let mut thr = [_mm256_setzero_ps(); 6];
    let mut base_e0 = [_mm256_setzero_ps(); 6];
    let mut step_x2 = [_mm256_setzero_ps(); 6];
    let mut step_y = [_mm256_setzero_ps(); 6];

    for k in 0..6 {
        let off_y = if sy[k] < 0.0 { 0.5f32 } else { 0.0f32 };
        let off_x = if sx[k] <= 0.0 { 0.5f32 } else { 0.0f32 };
        let t = sc[k] + sy[k] * y0_f - sx[k] * x0_f - sx[k] * off_x - sy[k] * off_y;
        thr[k] = _mm256_set1_ps(t);
        let vsx = _mm256_set1_ps(sx[k]);
        let vsy = _mm256_set1_ps(sy[k]);
        base_e0[k] = _mm256_fnmadd_ps(vsy, py_pat, _mm256_mul_ps(vsx, px_pat));
        step_x2[k] = _mm256_set1_ps(2.0 * sx[k]);
        step_y[k] = vsy;
    }

    LazyPolyEdges { thr, base_e0, step_x2, step_y }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_poly_pair_avx2(
    edges: &LazyPolyEdges,
    depth_x: core::arch::x86_64::__m256,
    pair_idx: usize,
    y_idx: usize,
) -> bool {
    use core::arch::x86_64::*;
    let vp = _mm256_set1_ps(pair_idx as f32);
    let vy = _mm256_set1_ps(y_idx as f32);
    let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[0], _mm256_fmadd_ps(vp, edges.step_x2[0], edges.base_e0[0])),
        edges.thr[0],
    );
    let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[1], _mm256_fmadd_ps(vp, edges.step_x2[1], edges.base_e0[1])),
        edges.thr[1],
    );
    let m2 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[2], _mm256_fmadd_ps(vp, edges.step_x2[2], edges.base_e0[2])),
        edges.thr[2],
    );
    let m3 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[3], _mm256_fmadd_ps(vp, edges.step_x2[3], edges.base_e0[3])),
        edges.thr[3],
    );
    let m4 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[4], _mm256_fmadd_ps(vp, edges.step_x2[4], edges.base_e0[4])),
        edges.thr[4],
    );
    let m5 = _mm256_cmp_ps::<_CMP_LT_OQ>(
        _mm256_fnmadd_ps(vy, edges.step_y[5], _mm256_fmadd_ps(vp, edges.step_x2[5], edges.base_e0[5])),
        edges.thr[5],
    );
    let vis = _mm256_and_ps(
        depth_x,
        _mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(_mm256_and_ps(m2, m3), _mm256_and_ps(m4, m5))),
    );
    _mm256_testz_ps(vis, vis) == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_poly_tail_avx2(
    edges: &LazyPolyEdges,
    depth_x: core::arch::x86_64::__m128,
    pair_idx: usize,
    y_idx: usize,
) -> bool {
    use core::arch::x86_64::*;
    let vp = _mm_set1_ps(pair_idx as f32);
    let vy = _mm_set1_ps(y_idx as f32);
    let m0 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[0]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[0]), _mm256_castps256_ps128(edges.base_e0[0])),
        ),
        _mm256_castps256_ps128(edges.thr[0]),
    );
    let m1 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[1]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[1]), _mm256_castps256_ps128(edges.base_e0[1])),
        ),
        _mm256_castps256_ps128(edges.thr[1]),
    );
    let m2 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[2]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[2]), _mm256_castps256_ps128(edges.base_e0[2])),
        ),
        _mm256_castps256_ps128(edges.thr[2]),
    );
    let m3 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[3]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[3]), _mm256_castps256_ps128(edges.base_e0[3])),
        ),
        _mm256_castps256_ps128(edges.thr[3]),
    );
    let m4 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[4]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[4]), _mm256_castps256_ps128(edges.base_e0[4])),
        ),
        _mm256_castps256_ps128(edges.thr[4]),
    );
    let m5 = _mm_cmplt_ps(
        _mm_fnmadd_ps(
            vy,
            _mm256_castps256_ps128(edges.step_y[5]),
            _mm_fmadd_ps(vp, _mm256_castps256_ps128(edges.step_x2[5]), _mm256_castps256_ps128(edges.base_e0[5])),
        ),
        _mm256_castps256_ps128(edges.thr[5]),
    );
    let vis = _mm_and_ps(
        depth_x,
        _mm_and_ps(_mm_and_ps(m0, m1), _mm_and_ps(_mm_and_ps(m2, m3), _mm_and_ps(m4, m5))),
    );
    _mm_testz_ps(vis, vis) == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_poly_pair_lazy_avx2(
    lazy_edges: &mut Option<LazyPolyEdges>,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    x0_f: f32,
    y0_f: f32,
    depth_x: core::arch::x86_64::__m256,
    pair_idx: usize,
    y_idx: usize,
) -> bool {
    let e = lazy_edges.get_or_insert_with(|| unsafe { init_poly_edges_avx2(edges_a, edges_b, x0_f, y0_f) });
    unsafe { eval_poly_pair_avx2(e, depth_x, pair_idx, y_idx) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_poly_quad_lazy_avx2(
    lazy_edges: &mut Option<LazyPolyEdges>,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    x0_f: f32,
    y0_f: f32,
    ca: core::arch::x86_64::__m256,
    cb: core::arch::x86_64::__m256,
    cc: core::arch::x86_64::__m256,
    cd: core::arch::x86_64::__m256,
    p: usize,
    y: usize,
) -> bool {
    use core::arch::x86_64::*;
    let e = lazy_edges.get_or_insert_with(|| unsafe { init_poly_edges_avx2(edges_a, edges_b, x0_f, y0_f) });
    if _mm256_testz_ps(ca, ca) == 0 && unsafe { eval_poly_pair_avx2(e, ca, p, y) } {
        return true;
    }
    if _mm256_testz_ps(cb, cb) == 0 && unsafe { eval_poly_pair_avx2(e, cb, p + 1, y) } {
        return true;
    }
    if _mm256_testz_ps(cc, cc) == 0 && unsafe { eval_poly_pair_avx2(e, cc, p + 2, y) } {
        return true;
    }
    _mm256_testz_ps(cd, cd) == 0 && unsafe { eval_poly_pair_avx2(e, cd, p + 3, y) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_poly_tail_lazy_avx2(
    lazy_edges: &mut Option<LazyPolyEdges>,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    x0_f: f32,
    y0_f: f32,
    depth_x: core::arch::x86_64::__m128,
    pair_idx: usize,
    y_idx: usize,
) -> bool {
    let e = lazy_edges.get_or_insert_with(|| unsafe { init_poly_edges_avx2(edges_a, edges_b, x0_f, y0_f) });
    unsafe { eval_poly_tail_avx2(e, depth_x, pair_idx, y_idx) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occl_test_poly_against_hiz_avx2(
    hiz_buf: *const u8,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    test_z_val: [f32; 4],
    bbox: [f32; 4],
) -> bool {
    use core::arch::x86_64::*;

    // Tile bounds: [trunc(b0), ceil(b1), trunc(b2), ceil(b3)] clamped to [0..64, 0..36].
    let x0_f = bbox[0].trunc().clamp(0.0, 64.0);
    let x1_f = bbox[1].ceil().clamp(0.0, 64.0);
    let y0_f = bbox[2].trunc().clamp(0.0, 36.0);
    let y1_f = bbox[3].ceil().clamp(0.0, 36.0);
    let x0 = x0_f as i32;
    let x1 = x1_f as i32;
    let y0 = y0_f as i32;
    let y1 = y1_f as i32;
    let nx = x1 - x0;
    let ny = y1 - y0;
    if nx <= 0 || ny <= 0 {
        return false;
    }

    // Half-tile pixel bounds matching `+0x4835652..+0x48356bd`.
    let px0 = 0.5 * (2.0 * bbox[0]).trunc();
    let py0 = 0.5 * (2.0 * bbox[2]).trunc();
    let px1 = 0.5 * (2.0 * bbox[1]).ceil();
    let py1 = 0.5 * (2.0 * bbox[3]).ceil();
    let cx = 0.5 * (px1 + px0);
    let cy = 0.5 * (py1 + py0);
    let hx = 0.5 * (px1 - px0);
    let hy = 0.5 * (py1 - py0);
    if !(hx >= 0.0) || !(hy >= 0.0) {
        return false;
    }

    let v_cx = _mm_set1_ps(cx);
    let v_hx = _mm_set1_ps(hx);
    let v_hy = _mm_set1_ps(hy);
    let v_abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let v_one = _mm_set1_ps(1.0);
    let v_qx = _mm_setr_ps(0.25, 0.75, 0.25, 0.75);
    let x_mask_at = |tile_x: f32| -> __m128 {
        let tx = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(tile_x), v_qx), v_cx);
        _mm_cmple_ps(_mm_and_ps(tx, v_abs), v_hx)
    };

    let pairs = (nx as usize) >> 1;
    let has_tail = (nx & 1) != 0;
    // Only the very first pair (tiles 0..=1), the very last pair (if even width >= 4),
    // and the odd tail tile can have partial X coverage masks; every interior pair
    // `1..interior_end` has 100% coverage and needs zero X-mask loads or ANDs.
    let m_pair0 = if pairs > 0 {
        _mm256_set_m128(x_mask_at(x0_f + 1.0), x_mask_at(x0_f))
    } else {
        _mm256_setzero_ps()
    };
    let has_last_pair = !has_tail && pairs >= 2;
    let interior_end = if has_last_pair { pairs - 1 } else { pairs };
    let m_pair_last = if has_last_pair {
        _mm256_set_m128(x_mask_at(x0_f + (nx - 1) as f32), x_mask_at(x0_f + (nx - 2) as f32))
    } else {
        _mm256_setzero_ps()
    };
    let m_tail = if has_tail {
        x_mask_at(x0_f + (nx - 1) as f32)
    } else {
        _mm_setzero_ps()
    };

    // Exact 4-lane `test_z` broadcast matching `+0x4835b9b` (`vinsertf128`).
    let v_test_z_128 = unsafe { _mm_loadu_ps(test_z_val.as_ptr()) };
    let v_test_z = _mm256_set_m128(v_test_z_128, v_test_z_128);
    let mut ty = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(y0_f), _mm_setr_ps(0.25, 0.25, 0.75, 0.75)), _mm_set1_ps(cy));

    let mut row_ptr = unsafe { hiz_buf.add(((y0 as usize) << 10) + ((x0 as usize) << 4)) };
    // Lazily load and prepare the 6 half-space edge equations ONLY on the first
    // tile that actually passes Hi-Z depth (`hiz < test_z`), so fully-occluded
    // polygons never load `edges_a`/`edges_b` or step 6 YMM vectors per row.
    let mut lazy_edges: Option<LazyPolyEdges> = None;

    for y in 0..(ny as usize) {
        let y_hit = _mm_cmple_ps(_mm_and_ps(ty, v_abs), v_hy);
        if _mm_testz_ps(y_hit, y_hit) == 0 {
            if pairs > 0 {
                let h0 = unsafe { _mm256_loadu_ps(row_ptr as *const f32) };
                let depth_x = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(h0, v_test_z), m_pair0);
                if _mm256_testz_ps(depth_x, depth_x) == 0
                    && unsafe { eval_poly_pair_lazy_avx2(&mut lazy_edges, edges_a, edges_b, x0_f, y0_f, depth_x, 0, y) }
                {
                    return true;
                }

                // Interior full-coverage pairs: unrolled 4 pairs (32 pixels = 2 cache lines)
                // per branch with cold edge evaluation outlined to keep the scan loop tiny.
                let mut p = 1usize;
                while p + 3 < interior_end {
                    let off = p << 5;
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(off) as *const f32) };
                    let hb = unsafe { _mm256_loadu_ps(row_ptr.add(off + 32) as *const f32) };
                    let hc = unsafe { _mm256_loadu_ps(row_ptr.add(off + 64) as *const f32) };
                    let hd = unsafe { _mm256_loadu_ps(row_ptr.add(off + 96) as *const f32) };
                    let ca = _mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z);
                    let cb = _mm256_cmp_ps::<_CMP_LT_OQ>(hb, v_test_z);
                    let cc = _mm256_cmp_ps::<_CMP_LT_OQ>(hc, v_test_z);
                    let cd = _mm256_cmp_ps::<_CMP_LT_OQ>(hd, v_test_z);
                    let any = _mm256_or_ps(_mm256_or_ps(ca, cb), _mm256_or_ps(cc, cd));
                    if _mm256_testz_ps(any, any) == 0
                        && unsafe {
                            eval_poly_quad_lazy_avx2(&mut lazy_edges, edges_a, edges_b, x0_f, y0_f, ca, cb, cc, cd, p, y)
                        }
                    {
                        return true;
                    }
                    p += 4;
                }
                while p < interior_end {
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(p << 5) as *const f32) };
                    let ca = _mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z);
                    if _mm256_testz_ps(ca, ca) == 0
                        && unsafe { eval_poly_pair_lazy_avx2(&mut lazy_edges, edges_a, edges_b, x0_f, y0_f, ca, p, y) }
                    {
                        return true;
                    }
                    p += 1;
                }

                if has_last_pair {
                    let lp = pairs - 1;
                    let hl = unsafe { _mm256_loadu_ps(row_ptr.add(lp << 5) as *const f32) };
                    let depth_x = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(hl, v_test_z), m_pair_last);
                    if _mm256_testz_ps(depth_x, depth_x) == 0
                        && unsafe { eval_poly_pair_lazy_avx2(&mut lazy_edges, edges_a, edges_b, x0_f, y0_f, depth_x, lp, y) }
                    {
                        return true;
                    }
                }
            }

            if has_tail {
                let hiz = unsafe { _mm_loadu_ps(row_ptr.add(pairs << 5) as *const f32) };
                let depth_x = _mm_and_ps(_mm_cmplt_ps(hiz, v_test_z_128), m_tail);
                if _mm_testz_ps(depth_x, depth_x) == 0
                    && unsafe { eval_poly_tail_lazy_avx2(&mut lazy_edges, edges_a, edges_b, x0_f, y0_f, depth_x, pairs, y) }
                {
                    return true;
                }
            }
        }

        row_ptr = unsafe { row_ptr.add(0x400) };
        ty = _mm_add_ps(ty, v_one);
    }

    false
}

fn occl_test_poly_against_hiz_scalar(
    hiz_buf: *const u8,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    test_z_val: [f32; 4],
    bbox: [f32; 4],
) -> bool {
    let x0_f = bbox[0].trunc().clamp(0.0, 64.0);
    let x1_f = bbox[1].ceil().clamp(0.0, 64.0);
    let y0_f = bbox[2].trunc().clamp(0.0, 36.0);
    let y1_f = bbox[3].ceil().clamp(0.0, 36.0);
    let x0 = x0_f as i32;
    let x1 = x1_f as i32;
    let y0 = y0_f as i32;
    let y1 = y1_f as i32;
    if x1 <= x0 || y1 <= y0 {
        return false;
    }

    let px0 = 0.5 * (2.0 * bbox[0]).trunc();
    let py0 = 0.5 * (2.0 * bbox[2]).trunc();
    let px1 = 0.5 * (2.0 * bbox[1]).ceil();
    let py1 = 0.5 * (2.0 * bbox[3]).ceil();
    let cx = 0.5 * (px1 + px0);
    let cy = 0.5 * (py1 + py0);
    let hx = 0.5 * (px1 - px0);
    let hy = 0.5 * (py1 - py0);

    let (ay, ax, ac, by, bx, bc) = unsafe {
        (
            *edges_a,
            *edges_a.add(1),
            *edges_a.add(2),
            *edges_b,
            *edges_b.add(1),
            *edges_b.add(2),
        )
    };
    let sy = [ay[0], ay[1], ay[2], by[0], by[1], by[2]];
    let sx = [ax[0], ax[1], ax[2], bx[0], bx[1], bx[2]];
    let sc = [ac[0], ac[1], ac[2], bc[0], bc[1], bc[2]];
    let mut thr = [0.0f32; 6];
    for k in 0..6 {
        let off_y = if sy[k] < 0.0 { 0.5f32 } else { 0.0f32 };
        let off_x = if sx[k] <= 0.0 { 0.5f32 } else { 0.0f32 };
        thr[k] = sc[k] + sy[k] * y0_f - sx[k] * x0_f - sx[k] * off_x - sy[k] * off_y;
    }

    const DX: [f32; 4] = [0.0, 0.5, 0.0, 0.5];
    const DY: [f32; 4] = [0.0, 0.0, 0.5, 0.5];
    const QX: [f32; 4] = [0.25, 0.75, 0.25, 0.75];
    const QY: [f32; 4] = [0.25, 0.25, 0.75, 0.75];

    for y in 0..(y1 - y0) {
        let mut any_y = false;
        for lane in 0..4 {
            if (y0_f + (y as f32) + QY[lane] - cy).abs() <= hy {
                any_y = true;
            }
        }
        if !any_y {
            continue;
        }
        let row = unsafe { hiz_buf.add((((y0 + y) as usize) << 10) + ((x0 as usize) << 4)) };
        for x in 0..(x1 - x0) {
            let hiz = unsafe { *(row.add((x as usize) << 4) as *const [f32; 4]) };
            for lane in 0..4 {
                if (x0_f + (x as f32) + QX[lane] - cx).abs() > hx {
                    continue;
                }
                if !(hiz[lane] < test_z_val[lane]) {
                    continue;
                }
                let mut inside = true;
                for k in 0..6 {
                    let v = sx[k] * ((x as f32) + DX[lane]) - sy[k] * ((y as f32) + DY[lane]);
                    if !(v < thr[k]) {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    return true;
                }
            }
        }
    }
    false
}

pub extern "win64" fn recomp_occl_test_poly_against_hiz(
    out_vis: *mut [f32; 4],
    hiz_buf: *const u8,
    edges_a: *const [f32; 4],
    edges_b: *const [f32; 4],
    test_z: *const [f32; 4],
    bbox: *const [f32; 4],
) {
    // SAFETY: verified instruction-by-instruction against `+0x48355b0..+0x4835f00`.
    unsafe {
        let tz = *test_z;
        let bb = *bbox;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        let visible = occl_test_poly_against_hiz_avx2(hiz_buf, edges_a, edges_b, tz, bb);
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "fma"))
        ))]
        let visible = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            occl_test_poly_against_hiz_avx2(hiz_buf, edges_a, edges_b, tz, bb)
        } else {
            occl_test_poly_against_hiz_scalar(hiz_buf, edges_a, edges_b, tz, bb)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let visible = occl_test_poly_against_hiz_scalar(hiz_buf, edges_a, edges_b, tz, bb);

        out_vis.write(if visible { [f32::MAX; 4] } else { [0.0f32; 4] });
    }
}

// ---------------------------------------------------------------------------
// `OCCL_TestBoxAgainstHiZ` (`+0x4834f00`, 1,708 B):
// Projects an AABB silhouette (`OCCL_ProjectBoxSilhouette`), checks viewport &
// near-plane early accept, probes silhouette vertices against Hi-Z (`+0x55d3e10`),
// checks polygon-vs-bbox area ratio (`+0x55d3d30`), and dispatches to either:
//   - Path A: fast 2D Hi-Z box scan (replaced here with immediate early-exit
//     and 16-pixel cache-line interior scans, eliminating the original's
//     no-early-exit scan, per-tile `abs(tx) <= hx` recomputation, and stack spills).
//   - Path B: 6-edge polygon Hi-Z test (`occl_test_poly_against_hiz_avx2`, called
//     directly without Win64 trampoline/XMM6..15 save-restore overhead).

pub const OCCL_TEST_BOX_AGAINST_HIZ_RVA: usize = 0x0483_4f00;
pub const OCCL_TEST_BOX_AGAINST_HIZ_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x20, 0x03, 0x00, 0x00, 0xc5, 0x78,
    0x29, 0xbc, 0x24, 0x10, 0x03, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24,
];

/// Inline replacement for `+0x55d3e10`: probes each projected silhouette vertex
/// against the 64x36 Hi-Z depth buffer (`hiz < test_z`). Returns `true` on first
/// visible vertex.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn occl_probe_silhouette_verts_hiz_avx2(
    test_z: core::arch::x86_64::__m128,
    verts: *const [f32; 4],
    count: usize,
    hiz_buf: *const u8,
) -> bool {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let max_xy = _mm_setr_epi32(63, 35, 63, 35);
    // Pack `[x0, y0, x1, y1]` (`x <= 63, y <= 35`) via `vpackssdw + vpmaddwd`
    // into `[x0*16 + y0*1024, x1*16 + y1*1024]` and move both byte offsets in
    // one 64-bit `vmovq` instead of four `vpextrd` + shifts + ORs.
    let stride_16 = _mm_set1_epi32((1024 << 16) | 16);
    let mut i = 0usize;
    while i + 1 < count {
        // SAFETY: `i + 1 < count` within caller's `out_verts` buffer.
        unsafe {
            let v0 = _mm_loadu_ps(verts.add(i).cast());
            let v1 = _mm_loadu_ps(verts.add(i + 1).cast());
            let pair = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(v0), _mm_castps_pd(v1)));
            let iv = _mm_min_epi32(_mm_max_epi32(_mm_cvttps_epi32(pair), zero), max_xy);
            let offs = _mm_cvtsi128_si64(_mm_madd_epi16(_mm_packs_epi32(iv, iv), stride_16)) as u64;
            let h0 = _mm_loadu_ps(hiz_buf.add((offs as u32) as usize).cast());
            let c0 = _mm_cmplt_ps(h0, test_z);
            if _mm_testz_ps(c0, c0) == 0 {
                return true;
            }
            let h1 = _mm_loadu_ps(hiz_buf.add((offs >> 32) as usize).cast());
            let c1 = _mm_cmplt_ps(h1, test_z);
            if _mm_testz_ps(c1, c1) == 0 {
                return true;
            }
        }
        i += 2;
    }
    if i < count {
        unsafe {
            let v0 = _mm_loadu_ps(verts.add(i).cast());
            let iv = _mm_min_epi32(_mm_max_epi32(_mm_cvttps_epi32(v0), zero), max_xy);
            let off0 = _mm_cvtsi128_si32(_mm_madd_epi16(_mm_packs_epi32(iv, iv), stride_16)) as usize;
            let h0 = _mm_loadu_ps(hiz_buf.add(off0).cast());
            let c0 = _mm_cmplt_ps(h0, test_z);
            if _mm_testz_ps(c0, c0) == 0 {
                return true;
            }
        }
    }
    false
}

/// Inline replacement for `+0x55d3d30`: returns `true` when the projected
/// silhouette should use the tight AABB Hi-Z scan (Path A) rather than the
/// 6-edge polygon Hi-Z test (Path B).
#[inline]
fn occl_use_box_hiz_scan(verts: &[[f32; 4]], out_min: [f32; 4], out_max: [f32; 4]) -> bool {
    let n = verts.len();
    let mut acc = (verts[n - 1][0] - verts[0][0]) * (verts[n - 1][1] + verts[0][1]);
    for i in 0..(n - 1) {
        acc += (verts[i][0] - verts[i + 1][0]) * (verts[i][1] + verts[i + 1][1]);
    }
    let dx = out_max[0] - out_min[0];
    let dy = out_max[1] - out_min[1];
    if dx < 1.0 {
        return true;
    }
    let poly_area = -0.5 * acc;
    if poly_area < 4.0 {
        return true;
    }
    if dx * dy - poly_area < 3.0 {
        return true;
    }
    dy < 1.0
}

/// Fast early-exit Path A Hi-Z box scan matching `+0x4835153..+0x4835340`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occl_box_hiz_scan_avx2(
    hiz_buf: *const u8,
    out_min: [f32; 4],
    out_max: [f32; 4],
    test_z_128: core::arch::x86_64::__m128,
) -> bool {
    use core::arch::x86_64::*;

    let x0_f = (2.0 * (0.5 * out_min[0]).trunc()).clamp(0.0, 64.0);
    let x1_f = out_max[0].ceil().clamp(0.0, 64.0);
    let y0_f = (2.0 * (0.5 * out_min[1]).trunc()).clamp(0.0, 36.0);
    let y1_f = out_max[1].ceil().clamp(0.0, 36.0);
    let x0 = x0_f as i32;
    let x1 = x1_f as i32;
    let y0 = y0_f as i32;
    let y1 = y1_f as i32;
    let nx = x1 - x0;
    let ny = y1 - y0;
    if nx <= 0 || ny <= 0 {
        return false;
    }

    let cmin_x = out_min[0].clamp(0.0, 64.0);
    let cmin_y = out_min[1].clamp(0.0, 36.0);
    let cmax_x = out_max[0].clamp(0.0, 64.0);
    let cmax_y = out_max[1].clamp(0.0, 36.0);
    let px0 = 0.5 * (2.0 * cmin_x - 0.25).trunc();
    let py0 = 0.5 * (2.0 * cmin_y - 0.25).trunc();
    let px1 = 0.5 * (2.0 * cmax_x + 0.25).ceil();
    let py1 = 0.5 * (2.0 * cmax_y + 0.25).ceil();
    let cx = 0.5 * (px1 + px0);
    let cy = 0.5 * (py1 + py0);
    let hx = 0.5 * (px1 - px0);
    let hy = 0.5 * (py1 - py0);
    if !(hx >= 0.0) || !(hy >= 0.0) {
        return false;
    }

    // Match the original's 2-tile X and 2-row Y stepping (`x0` and `y0` are even,
    // `x1 <= 64`, `y1 <= 36`, so `(x0 + pairs*2) <= 64` and `(y0 + ny_even) <= 36`).
    let pairs = ((nx as usize) + 1) >> 1;
    let ny_even = ((ny as usize) + 1) & !1;

    let v_cx = _mm_set1_ps(cx);
    let v_hx = _mm_set1_ps(hx);
    let v_hy = _mm_set1_ps(hy);
    let v_abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let v_one = _mm_set1_ps(1.0);
    let v_qx = _mm_setr_ps(0.0, 0.5, 0.0, 0.5);
    let x_mask_at = |tile_x: f32| -> __m128 {
        let tx = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(tile_x), v_qx), v_cx);
        _mm_cmple_ps(_mm_and_ps(tx, v_abs), v_hx)
    };

    let m_pair0 = _mm256_set_m128(x_mask_at(x0_f + 1.0), x_mask_at(x0_f));
    let has_last_pair = pairs >= 2;
    let interior_end = if has_last_pair { pairs - 1 } else { pairs };
    let m_pair_last = if has_last_pair {
        let last_tile = (pairs - 1) * 2;
        _mm256_set_m128(
            x_mask_at(x0_f + (last_tile + 1) as f32),
            x_mask_at(x0_f + last_tile as f32),
        )
    } else {
        _mm256_setzero_ps()
    };

    let v_test_z = _mm256_set_m128(test_z_128, test_z_128);
    let mut ty = _mm_sub_ps(_mm_add_ps(_mm_set1_ps(y0_f), _mm_setr_ps(0.0, 0.0, 0.5, 0.5)), _mm_set1_ps(cy));
    let mut row_ptr = unsafe { hiz_buf.add(((y0 as usize) << 10) + ((x0 as usize) << 4)) };

    for _y in 0..ny_even {
        let y_mask = _mm_cmple_ps(_mm_and_ps(ty, v_abs), v_hy);
        let y_bits = _mm_movemask_ps(y_mask);
        if y_bits != 0 {
            if y_bits == 0xF {
                // Full-coverage interior row: zero Y-masking needed.
                let h0 = unsafe { _mm256_loadu_ps(row_ptr as *const f32) };
                let c0 = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(h0, v_test_z), m_pair0);
                if _mm256_testz_ps(c0, c0) == 0 {
                    return true;
                }
                let mut p = 1usize;
                while p + 1 < interior_end {
                    let off = p << 5;
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(off) as *const f32) };
                    let hb = unsafe { _mm256_loadu_ps(row_ptr.add(off + 32) as *const f32) };
                    let ca = _mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z);
                    let cb = _mm256_cmp_ps::<_CMP_LT_OQ>(hb, v_test_z);
                    let both = _mm256_or_ps(ca, cb);
                    if _mm256_testz_ps(both, both) == 0 {
                        return true;
                    }
                    p += 2;
                }
                if p < interior_end {
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(p << 5) as *const f32) };
                    let ca = _mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z);
                    if _mm256_testz_ps(ca, ca) == 0 {
                        return true;
                    }
                }
                if has_last_pair {
                    let hl = unsafe { _mm256_loadu_ps(row_ptr.add((pairs - 1) << 5) as *const f32) };
                    let cl = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(hl, v_test_z), m_pair_last);
                    if _mm256_testz_ps(cl, cl) == 0 {
                        return true;
                    }
                }
            } else {
                // Partial top/bottom row: mask with `y_mask_256`.
                let ym = _mm256_set_m128(y_mask, y_mask);
                let h0 = unsafe { _mm256_loadu_ps(row_ptr as *const f32) };
                let c0 = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(h0, v_test_z), _mm256_and_ps(m_pair0, ym));
                if _mm256_testz_ps(c0, c0) == 0 {
                    return true;
                }
                let mut p = 1usize;
                while p + 1 < interior_end {
                    let off = p << 5;
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(off) as *const f32) };
                    let hb = unsafe { _mm256_loadu_ps(row_ptr.add(off + 32) as *const f32) };
                    let ca = _mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z);
                    let cb = _mm256_cmp_ps::<_CMP_LT_OQ>(hb, v_test_z);
                    let both = _mm256_and_ps(_mm256_or_ps(ca, cb), ym);
                    if _mm256_testz_ps(both, both) == 0 {
                        return true;
                    }
                    p += 2;
                }
                if p < interior_end {
                    let ha = unsafe { _mm256_loadu_ps(row_ptr.add(p << 5) as *const f32) };
                    let ca = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(ha, v_test_z), ym);
                    if _mm256_testz_ps(ca, ca) == 0 {
                        return true;
                    }
                }
                if has_last_pair {
                    let hl = unsafe { _mm256_loadu_ps(row_ptr.add((pairs - 1) << 5) as *const f32) };
                    let cl = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(hl, v_test_z), _mm256_and_ps(m_pair_last, ym));
                    if _mm256_testz_ps(cl, cl) == 0 {
                        return true;
                    }
                }
            }
        }
        row_ptr = unsafe { row_ptr.add(0x400) };
        ty = _mm_add_ps(ty, v_one);
    }

    false
}

/// Builds the two 3×4 half-space edge blocks `(edges_a, edges_b)` for Path B
/// matching `+0x48353bd..+0x48354c0`.
#[inline]
fn occl_build_poly_edges(verts: &[[f32; 4]], count: usize) -> ([[f32; 4]; 3], [[f32; 4]; 3]) {
    let n = count.min(11).max(3);
    let i3 = 3 % n;
    let i4 = 4 % n;
    let i5 = 5 % n;
    let i6 = 6 % n;
    let build_quad = |a: [f32; 4], b: [f32; 4], c: [f32; 4], d: [f32; 4]| -> [[f32; 4]; 3] {
        let xs = [a[0], b[0], c[0], d[0]];
        let ys = [a[1], b[1], c[1], d[1]];
        let dx = [xs[0] - xs[1], xs[1] - xs[2], xs[2] - xs[3], xs[3] - xs[0]];
        let dy = [ys[0] - ys[1], ys[1] - ys[2], ys[2] - ys[3], ys[3] - ys[0]];
        let eq_c = [
            xs[0] * dy[0] - ys[0] * dx[0],
            xs[1] * dy[1] - ys[1] * dx[1],
            xs[2] * dy[2] - ys[2] * dx[2],
            xs[3] * dy[3] - ys[3] * dx[3],
        ];
        [dx, dy, eq_c]
    };
    let edges_a = build_quad(verts[0], verts[1], verts[2], verts[i3]);
    let edges_b = build_quad(verts[i3], verts[i4], verts[i5], verts[i6]);
    (edges_a, edges_b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_test_box_against_hiz_avx2(
    base: usize,
    out_vis: *mut [f32; 4],
    mat: *const [f32; 4],
    depth_scale: *const [f32; 4],
    near_z: f32,
    hiz_buf: *const u8,
    box_verts: *const [f32; 4],
    packed_code: u16,
    near_bias: *const [f32; 4],
    screen_bounds: *const [f32; 4],
    z_threshold: *const [f32; 4],
) {
    use core::arch::x86_64::*;

    #[repr(C, align(16))]
    struct Aligned16<T>(T);

    let mut out_min = Aligned16([f32::MAX; 4]);
    let mut out_max = Aligned16([-f32::MAX; 4]);
    let mut out_min_z = Aligned16([f32::MAX; 4]);
    let mut out_verts = Aligned16(std::mem::MaybeUninit::<[[f32; 4]; 16]>::uninit());
    let mut out_count: i32 = 0;
    let ds_copy = Aligned16(unsafe { *depth_scale });

    let ok = unsafe {
        crate::spatial::occl_project_box_silhouette_direct(
            base,
            mat,
            box_verts,
            packed_code,
            &ds_copy.0,
            near_z,
            &mut out_min.0,
            &mut out_max.0,
            &mut out_min_z.0,
            out_verts.0.as_mut_ptr().cast::<[f32; 4]>(),
            &mut out_count,
        )
    };
    if ok == 0 {
        unsafe { out_vis.write([0.0f32; 4]) };
        return;
    }
    if out_count <= 0 {
        unsafe { out_vis.write([f32::MAX; 4]) };
        return;
    }

    // Viewport / screen-bounds check (`+0x4835013..+0x4835069`).
    let v_min = unsafe { _mm_load_ps(out_min.0.as_ptr()) };
    let v_max = unsafe { _mm_load_ps(out_max.0.as_ptr()) };
    let v_zero = _mm_setzero_ps();
    let v_clamp = _mm_setr_ps(64.0, 36.0, 64.0, 64.0);
    let cmin = _mm_min_ps(_mm_max_ps(v_min, v_zero), v_clamp);
    let cmax = _mm_min_ps(_mm_max_ps(v_max, v_zero), v_clamp);
    let sb = unsafe { _mm_loadu_ps(screen_bounds.cast()) };
    let sb_hi = _mm_shuffle_ps::<0xfe>(sb, sb);
    let oob = _mm_or_ps(_mm_cmplt_ps(cmin, sb), _mm_cmplt_ps(sb_hi, cmax));
    let oob_xy = _mm_castpd_ps(_mm_move_sd(_mm_setzero_pd(), _mm_castps_pd(oob)));
    if _mm_testz_ps(oob_xy, oob_xy) == 0 {
        unsafe { out_vis.write([1.0f32; 4]) };
        return;
    }

    // Near-plane / Z-threshold early accept (`+0x483506f..+0x483508b`).
    let v_min_z = unsafe { _mm_load_ps(out_min_z.0.as_ptr()) };
    let v_zt = unsafe { _mm_loadu_ps(z_threshold.cast()) };
    // `vcmpnltps` (`!(v_min_z < v_zt)`): if zero lanes pass, box is closer than threshold -> visible.
    let ge_mask = _mm_cmpge_ps(v_min_z, v_zt);
    let nlt_mask = _mm_or_ps(ge_mask, _mm_cmpunord_ps(v_min_z, v_zt));
    if _mm_movemask_ps(nlt_mask) == 0 {
        unsafe { out_vis.write([1.0f32; 4]) };
        return;
    }

    // Compute `test_z = rcp_nr1(max(FLT_MIN, out_min_z - *near_bias))` matching `+0x48350c2..+0x48350d6`.
    let v_bias = unsafe { _mm_loadu_ps(near_bias.cast()) };
    let v_eps = _mm_set1_ps(f32::from_bits(0x0080_0000));
    let v_one = _mm_set1_ps(1.0);
    let denom = _mm_max_ps(_mm_sub_ps(v_min_z, v_bias), v_eps);
    let r0 = _mm_rcp_ps(denom);
    let err = _mm_fmsub_ps(denom, r0, v_one);
    let v_test_z = _mm_fnmadd_ps(err, r0, r0);

    // Quick silhouette vertex probe against Hi-Z (`+0x55d3e10`).
    let count = (out_count as usize).min(16);
    let verts_ptr = out_verts.0.as_ptr().cast::<[f32; 4]>();
    if unsafe { occl_probe_silhouette_verts_hiz_avx2(v_test_z, verts_ptr, count, hiz_buf) } {
        unsafe { out_vis.write([1.0f32; 4]) };
        return;
    }

    // Decide between Path A (fast box scan) and Path B (6-edge poly Hi-Z test).
    // SAFETY: `occl_project_box_silhouette_direct` initialized `verts_ptr[0..count]`.
    let verts_slice = unsafe { std::slice::from_raw_parts(verts_ptr, count) };
    let visible = if occl_use_box_hiz_scan(verts_slice, out_min.0, out_max.0) {
        unsafe { occl_box_hiz_scan_avx2(hiz_buf, out_min.0, out_max.0, v_test_z) }
    } else {
        let (edges_a, edges_b) = occl_build_poly_edges(verts_slice, count);
        let mut tz_arr = [0.0f32; 4];
        unsafe { _mm_storeu_ps(tz_arr.as_mut_ptr(), v_test_z) };
        let bbox = [out_min.0[0], out_max.0[0], out_min.0[1], out_max.0[1]];
        unsafe { occl_test_poly_against_hiz_avx2(hiz_buf, edges_a.as_ptr(), edges_b.as_ptr(), tz_arr, bbox) }
    };
    unsafe { out_vis.write(if visible { [f32::MAX; 4] } else { [0.0f32; 4] }) };
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn occl_test_box_against_hiz_inner(
    base: usize,
    out_vis: *mut [f32; 4],
    mat: *const [f32; 4],
    depth_scale: *const [f32; 4],
    near_z: f32,
    hiz_buf: *const u8,
    box_verts: *const [f32; 4],
    packed_code: u16,
    near_bias: *const [f32; 4],
    screen_bounds: *const [f32; 4],
    z_threshold: *const [f32; 4],
) {
    // SAFETY: caller verifies AVX2+FMA / valid pointers (title requires AVX2+FMA).
    unsafe {
        occl_test_box_against_hiz_avx2(
            base,
            out_vis,
            mat,
            depth_scale,
            near_z,
            hiz_buf,
            box_verts,
            packed_code,
            near_bias,
            screen_bounds,
            z_threshold,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub extern "win64" fn recomp_occl_test_box_against_hiz(
    out_vis: *mut [f32; 4],
    mat: *const [f32; 4],
    depth_scale: *const [f32; 4],
    near_z: f32,
    hiz_buf: *const u8,
    box_verts: *const [f32; 4],
    packed_code: u16,
    near_bias: *const [f32; 4],
    screen_bounds: *const [f32; 4],
    z_threshold: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        occl_test_box_against_hiz_inner(
            base,
            out_vis,
            mat,
            depth_scale,
            near_z,
            hiz_buf,
            box_verts,
            packed_code,
            near_bias,
            screen_bounds,
            z_threshold,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (out_vis, mat, depth_scale, near_z, hiz_buf, box_verts, packed_code, near_bias, screen_bounds, z_threshold);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_cstring_bounded_handles_null_truncation_and_exact_fit() {
        let mut dst = [0x55u8; 8];
        let src = b"abcdef\0";
        let ptr = src.as_ptr();
        let ret = recomp_copy_cstring_bounded(dst.as_mut_ptr(), &ptr, 5);
        assert_eq!(ret, dst.as_mut_ptr());
        assert_eq!(&dst[..5], b"abcd\0");
        assert_eq!(dst[5], 0x55);

        let null_ptr: *const u8 = std::ptr::null();
        recomp_copy_cstring_bounded(dst.as_mut_ptr(), &null_ptr, 5);
        assert_eq!(dst[0], 0);

        dst[0] = 0x77;
        recomp_copy_cstring_bounded(dst.as_mut_ptr(), &ptr, 1);
        assert_eq!(dst[0], 0);
    }

    #[test]
    fn task_tree_dfs_traverses_linear_and_branching_trees_in_preorder() {
        let mut root = vec![0u8; 0x100];
        let mut c0 = vec![0u8; 0x100];
        let mut c1 = vec![0u8; 0x100];
        let mut gc0 = vec![0u8; 0x100];
        unsafe {
            // 11-bit signed task type stored in low 11 bits of `[node + 0xd0]`.
            (root.as_mut_ptr().add(0xd0) as *mut i32).write(10);
            (c0.as_mut_ptr().add(0xd0) as *mut i32).write(20);
            (c1.as_mut_ptr().add(0xd0) as *mut i32).write(30);
            // Negative 11-bit type (-5 = 0x7fb) with high garbage bits set.
            (gc0.as_mut_ptr().add(0xd0) as *mut i32).write((0x55 << 11) | 0x7fb);

            (root.as_mut_ptr().add(0x68) as *mut i32).write(2);
            (root.as_mut_ptr().add(0x20) as *mut *mut u8).write(c0.as_mut_ptr());
            (root.as_mut_ptr().add(0x28) as *mut *mut u8).write(c1.as_mut_ptr());

            (c0.as_mut_ptr().add(0x68) as *mut i32).write(1);
            (c0.as_mut_ptr().add(0x20) as *mut *mut u8).write(gc0.as_mut_ptr());
        }

        assert_eq!(recomp_ai_search_task_tree_dfs(10, root.as_mut_ptr()), root.as_mut_ptr());
        assert_eq!(recomp_ai_search_task_tree_dfs(20, root.as_mut_ptr()), c0.as_mut_ptr());
        assert_eq!(recomp_ai_search_task_tree_dfs(-5, root.as_mut_ptr()), gc0.as_mut_ptr());
        assert_eq!(recomp_ai_search_task_tree_dfs(30, root.as_mut_ptr()), c1.as_mut_ptr());
        assert_eq!(recomp_ai_search_task_tree_dfs(99, root.as_mut_ptr()), std::ptr::null_mut());
    }

    #[test]
    fn pool_get_handle_slot_ptr_checks_bitmap_and_reads_slot() {
        let mut pool = [0u8; 0x70];
        let mut bitmap = [0u8; 8];
        let mut storage = [0usize; 16];
        storage[10] = 0xdead_beef_cafe_1234;
        bitmap[10 >> 3] |= 1u8 << (10 & 7);
        unsafe {
            (pool.as_mut_ptr().add(0x38) as *mut usize).write(storage.as_ptr() as usize);
            (pool.as_mut_ptr().add(0x40) as *mut u32).write(std::mem::size_of::<usize>() as u32);
            (pool.as_mut_ptr().add(0x60) as *mut *const u8).write(bitmap.as_ptr());
        }
        // High bits above bit 21 are generation/tag bits masked off by `& 0x3fffff`.
        assert_eq!(
            recomp_pool_get_handle_slot_ptr(pool.as_ptr(), (0xab << 22) | 10),
            0xdead_beef_cafe_1234
        );
        // Unset bit returns 0.
        assert_eq!(recomp_pool_get_handle_slot_ptr(pool.as_ptr(), 11), 0);
    }

    #[test]
    fn fw_extension_list_get_filters_bitset_and_walks_nodes() {
        extern "win64" fn get_id_5(_: *mut u8) -> u32 {
            5
        }
        extern "win64" fn get_id_42(_: *mut u8) -> u32 {
            42
        }
        let vt5: [usize; 2] = [0, get_id_5 as *const () as usize];
        let vt42: [usize; 2] = [0, get_id_42 as *const () as usize];
        let mut ext5: [usize; 1] = [vt5.as_ptr() as usize];
        let mut ext42: [usize; 1] = [vt42.as_ptr() as usize];
        let node2: [usize; 2] = [ext42.as_mut_ptr() as usize, 0];
        let node1: [usize; 2] = [ext5.as_mut_ptr() as usize, node2.as_ptr() as usize];
        let mut list = [0u8; 16];
        unsafe {
            (list.as_mut_ptr() as *mut usize).write(node1.as_ptr() as usize);
            (list.as_mut_ptr().add(8) as *mut u64).write((1u64 << 5) | (1u64 << 42));
        }
        assert_eq!(recomp_fw_extension_list_get(list.as_ptr(), 5), ext5.as_mut_ptr() as *mut u8);
        assert_eq!(recomp_fw_extension_list_get(list.as_ptr(), 42), ext42.as_mut_ptr() as *mut u8);
        assert_eq!(recomp_fw_extension_list_get(list.as_ptr(), 7), std::ptr::null_mut());
        assert_eq!(recomp_fw_extension_list_get(list.as_ptr(), 0x3e), std::ptr::null_mut());
    }

    #[test]
    fn five_plane_bitset_update_respects_plane_guards_and_flag_masks() {
        let mut elem = vec![0u8; 0x780];
        let guards = [0b001u64, 0b010, 0b100, 0b011, 0b101];
        unsafe {
            // Plane mask enables planes 0, 1, 3 (bits 0 and 1 set).
            update_five_plane_bitset_mask(elem.as_mut_ptr(), 67, 0, 1, 0b011, guards.as_ptr());
            let bit = 1u64 << 3;
            for p in 0..5usize {
                let w0 = (elem.as_ptr().add(p * 0x180 + 8) as *const u64).read();
                let w1 = (elem.as_ptr().add(p * 0x180 + 0x48) as *const u64).read();
                let w3 = (elem.as_ptr().add(p * 0x180 + 0xc8) as *const u64).read();
                if p == 0 || p == 1 || p == 3 {
                    assert_eq!(w0, bit);
                    assert_eq!(w1, bit); // flag_a = 0 -> sets bit
                    assert_eq!(w3, 0);   // flag_b = 1 -> clears bit
                } else {
                    assert_eq!(w0, 0);
                }
            }
        }
    }

    #[test]
    fn bezier_arc_length_matches_bernstein_reference() {
        let p0 = [0.0f32, 0.0, 0.0, 0.0];
        let p1 = [1.0f32, 2.5, -0.5, 0.0];
        let p2 = [3.0f32, -1.0, 2.0, 0.0];
        let p3 = [4.0f32, 1.5, 1.0, 0.0];
        let bernstein = |t: f32| -> [f32; 3] {
            let u = 1.0 - t;
            let b0 = u * u * u;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            let b3 = t * t * t;
            [
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            ]
        };
        let mut curve = [0u8; 0x50];
        unsafe {
            (curve.as_mut_ptr() as *mut [f32; 4]).write(p0);
            (curve.as_mut_ptr().add(0x10) as *mut [f32; 4]).write(p1);
            (curve.as_mut_ptr().add(0x20) as *mut [f32; 4]).write(p2);
            (curve.as_mut_ptr().add(0x30) as *mut [f32; 4]).write(p3);
            curve[0x48] = 4;
        }
        let t0 = [0.1f32; 4];
        let t1 = [0.9f32; 4];
        for steps in [0u8, 1, 3, 8, 15, 24] {
            curve[0x49] = steps;
            let mut out = [99.0f32; 4];
            recomp_bezier_compute_arc_length(curve.as_ptr(), &mut out, &t0, &t1);
            let mut expected = 0.0f32;
            if steps > 0 {
                let dt = (t1[0] - t0[0]) / (steps as f32);
                let mut prev = bernstein(t0[0]);
                for i in 1..=steps as usize {
                    let cur = bernstein(t0[0] + (i as f32) * dt);
                    let d = [prev[0] - cur[0], prev[1] - cur[1], prev[2] - cur[2]];
                    expected += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    prev = cur;
                }
            }
            assert!((out[0] - expected).abs() < 1e-4, "steps={steps}: got {} vs {expected}", out[0]);
            assert_eq!(out, [out[0]; 4]);
        }
    }

    #[test]
    fn vis_or_and_sparse_atomic_merge_match_scalar() {
        let n = 37usize;
        let src: Vec<u32> = (0..n).map(|i| if i % 3 == 0 { (i as u32).wrapping_mul(0x1001_0001) } else { 0 }).collect();
        let mut local = vec![0u32; n];
        let dst0: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0x0000_0001)).collect();
        let dst1: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0x8000_0000)).collect();
        unsafe {
            or_u32_words_fast(local.as_mut_ptr(), src.as_ptr(), n);
            atomic_or_sparse_pair(local.as_ptr(), dst0.as_ptr(), dst1.as_ptr(), n);
        }
        for i in 0..n {
            assert_eq!(local[i], src[i]);
            assert_eq!(dst0[i].load(Relaxed), src[i] | 0x0000_0001);
            assert_eq!(dst1[i].load(Relaxed), src[i] | 0x8000_0000);
        }
    }

    #[test]
    fn bezier_closest_point_finds_exact_projection_and_handles_aliasing() {
        // Straight line from (0,0,0) to (10,0,0) as a cubic Bezier.
        let pts = [
            [0.0f32, 0.0, 0.0, 1.0],
            [10.0 / 3.0, 0.0, 0.0, 1.0],
            [20.0 / 3.0, 0.0, 0.0, 1.0],
            [10.0, 0.0, 0.0, 1.0],
        ];
        let q = [3.5f32, 2.0, -1.0, 0.0];
        let mut out_t = [0.0f32; 4];
        let mut out_p = [0.0f32; 4];
        recomp_bezier_closest_point(&mut out_t, pts.as_ptr(), 4, 16, &q, &mut out_p);
        assert!((out_t[0] - 0.35).abs() < 1e-4, "got t={}", out_t[0]);
        assert_eq!(out_t, [out_t[0]; 4]);
        assert!((out_p[0] - 3.5).abs() < 1e-4);
        assert!(out_p[1].abs() < 1e-4);
        assert!(out_p[2].abs() < 1e-4);

        // Quadratic curve + steps <= 0 fast exit.
        let mut zero_t = [9.0f32; 4];
        recomp_bezier_closest_point(&mut zero_t, pts.as_ptr(), 3, 0, std::ptr::null(), std::ptr::null_mut());
        assert_eq!(zero_t, [0.0; 4]);
    }

    #[test]
    fn bitset_shift_or_mask_matches_scalar_reference() {
        let n = 23usize;
        let src: Vec<u32> = (0..n).map(|i| 0xa5a5_0001u32.wrapping_mul((i + 1) as u32)).collect();
        let mask: Vec<u32> = (0..n).map(|i| if i % 2 == 0 { 0x0f0f_f0f0 } else { 0xffff_ffff }).collect();

        for shift in [0u32, 1, 13, 31, 32, 33, 64, 99, 736, 800] {
            for use_mask in [false, true] {
                for use_dst in [false, true] {
                    let mut dst_fast = vec![0x1111_0000u32; n];
                    let mut dst_ref = dst_fast.clone();
                    let m_ptr = if use_mask { mask.as_ptr() } else { std::ptr::null() };
                    let d_ptr = if use_dst { dst_fast.as_mut_ptr() } else { std::ptr::null_mut() };

                    let got = recomp_bitset_shift_or_mask(n as u32, src.as_ptr(), shift, m_ptr, d_ptr);

                    let w_off = (shift >> 5) as usize;
                    let b_shl = shift & 31;
                    let mut exp_any = 0u8;
                    for i in 0..n {
                        let mut v = if i >= w_off { src[i - w_off] << b_shl } else { 0 };
                        if b_shl != 0 && i > w_off {
                            v |= src[i - w_off - 1] >> (32 - b_shl);
                        }
                        if use_mask {
                            v &= mask[i];
                        }
                        if v != 0 {
                            exp_any = 1;
                        }
                        if use_dst {
                            dst_ref[i] |= v;
                        }
                    }
                    assert_eq!(got, exp_any, "shift={shift} mask={use_mask} dst={use_dst}");
                    if use_dst {
                        assert_eq!(dst_fast, dst_ref, "shift={shift} mask={use_mask}");
                    }
                }
            }
        }
    }

    #[test]
    fn rage_dual_binary_search_u32_searches_12b_and_32b_tables() {
        let mut buf = vec![0u8; 512];
        // Table 1 at offset 0x40 (3 entries of 12B: keys 10, 20, 30)
        // Table 2 at offset 0x80 (3 entries of 32B: keys 15, 25, 35)
        unsafe {
            let base = buf.as_mut_ptr();
            (base.add(0x14) as *mut u32).write(3 | 0x8000_0000);
            (base.add(0x18) as *mut usize).write(0x40 - 0x18);
            for (i, k) in [10u32, 20, 30].iter().enumerate() {
                (base.add(0x40 + i * 12) as *mut u32).write(*k);
            }
            (base.add(0x24) as *mut u32).write(3);
            (base.add(0x28) as *mut usize).write(0x80 - 0x28);
            for (i, k) in [15u32, 25, 35].iter().enumerate() {
                (base.add(0x80 + i * 32) as *mut u32).write(*k);
            }

            assert_eq!(recomp_rage_dual_binary_search_u32(base, 20), base.add(0x40 + 12));
            assert_eq!(recomp_rage_dual_binary_search_u32(base, 35), base.add(0x80 + 64));
            assert_eq!(recomp_rage_dual_binary_search_u32(base, 22), std::ptr::null());
        }
    }

    #[test]
    fn rage_accumulate_draw_stats_updates_all_buckets() {
        let mut stats = vec![0u8; 0x3000];
        let mut item = [0u8; 0x20];
        unsafe {
            (item.as_mut_ptr().add(0x10) as *mut u16).write(3);
            (item.as_mut_ptr().add(0x12) as *mut u16).write(5);
            item[0x16] = 2;
            item[0x17] = 1;
            item[0x18] = 0x08; // bit 3 set -> a << 16, bit 4 clear -> b << 12
            (item.as_mut_ptr().add(0x1a) as *mut u16).write(4 << 5); // sub=4 (0x80 <= 0x9f)

            recomp_rage_accumulate_draw_stats(stats.as_mut_ptr(), item.as_ptr());

            let a = 3u64 << 16;
            let b = 5u64 << 12;
            assert_eq!(*(stats.as_ptr().add(0x08) as *const u64), 1);
            assert_eq!(*(stats.as_ptr().add(0x18) as *const u64), a);
            assert_eq!(*(stats.as_ptr().add(0x20) as *const u64), b);
            assert_eq!(*(stats.as_ptr().add(0x28) as *const u64), 1);
            let sub_ptr = stats.as_ptr().add(0x24f0 + 4 * 24) as *const u64;
            assert_eq!((*sub_ptr, *sub_ptr.add(1), *sub_ptr.add(2)), (1, a, b));
            let bkt = stats.as_ptr().add(0x30 + 192) as *const u64;
            assert_eq!((*bkt, *bkt.add(1), *bkt.add(2)), (1, a, b));
            let bkt_sub = stats.as_ptr().add(0x30 + 192 + 0x18 + 4 * 24) as *const u64;
            assert_eq!((*bkt_sub, *bkt_sub.add(1), *bkt_sub.add(2)), (1, a, b));
            let p16 = stats.as_ptr().add(0x2598 + 2 * 24) as *const u64;
            assert_eq!((*p16, *p16.add(1), *p16.add(2)), (1, a, b));
        }
    }

    #[test]
    fn anim_gather_scatter_and_copy_frame_channels_match_spec() {
        let src: Vec<u32> = (100..132).collect();
        let mut dst = vec![0u32; 32];
        // 1 vec4 group (4 pairs) + 1 scalar group (4 pairs)
        let map: [u16; 18] = [
            1, 0, 4, 4, 8, 8, 12, 12, 0, // vec4
            1, 16, 20, 17, 21, 18, 22, 19, 23, // scalar
        ];
        recomp_anim_gather_scatter_copy(dst.as_mut_ptr(), src.as_ptr(), map.as_ptr(), 128, 0, 0);
        assert_eq!(&dst[4..8], &src[0..4]);
        assert_eq!(&dst[0..4], &src[12..16]);
        assert_eq!(&dst[20..24], &src[16..20]);
        assert_eq!(dst[28], 0xffff_ffff);

        // Two-pointer channel merge: 16B (kind 0), 8B (kind 3), 4B (kind 4), skipped sentinel (-1).
        let src_data: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 0xffff_ffff, 9, 10, 11, 12];
        let mut dst_data: [u32; 12] = [0; 12];
        let mut s_descs = [0u8; 48];
        let mut d_descs = [0u8; 48];
        let write_desc = |buf: &mut [u8], idx: usize, key: u64, kind: u8, off: u16| {
            let p = idx * 12;
            buf[p..p + 8].copy_from_slice(&key.to_le_bytes());
            buf[p + 8] = kind;
            buf[p + 10..p + 12].copy_from_slice(&off.to_le_bytes());
        };
        write_desc(&mut s_descs, 0, 10, 0, 0);
        write_desc(&mut s_descs, 1, 20, 3, 4);
        write_desc(&mut s_descs, 2, 30, 4, 6);
        write_desc(&mut s_descs, 3, 40, 4, 7); // sentinel 0xffff_ffff -> skipped

        write_desc(&mut d_descs, 0, 10, 0, 0);
        write_desc(&mut d_descs, 1, 20, 3, 4);
        write_desc(&mut d_descs, 2, 30, 4, 6);
        write_desc(&mut d_descs, 3, 40, 4, 7);

        let mut s_hdr = [0u8; 0x40];
        let mut d_hdr = [0u8; 0x40];
        let mut s_obj = [0u8; 0x30];
        let mut d_obj = [0u8; 0x30];
        unsafe {
            (s_hdr.as_mut_ptr() as *mut *const u8).write(s_descs.as_ptr());
            (s_hdr.as_mut_ptr().add(0x30) as *mut i32).write(4);
            (d_hdr.as_mut_ptr() as *mut *const u8).write(d_descs.as_ptr());
            (d_hdr.as_mut_ptr().add(0x30) as *mut i32).write(4);
            (s_obj.as_mut_ptr() as *mut *const u32).write(src_data.as_ptr());
            (s_obj.as_mut_ptr().add(8) as *mut *const u8).write(s_hdr.as_ptr());
            (s_obj.as_mut_ptr().add(0x28) as *mut u64).write(1);
            (d_obj.as_mut_ptr() as *mut *mut u32).write(dst_data.as_mut_ptr());
            (d_obj.as_mut_ptr().add(8) as *mut *const u8).write(d_hdr.as_ptr());
            (d_obj.as_mut_ptr().add(0x28) as *mut u64).write(2);
            recomp_anim_copy_frame_channels(d_obj.as_ptr(), s_obj.as_ptr(), std::ptr::null());
        }
        assert_eq!(&dst_data[0..7], &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(dst_data[7], 0);
    }

    #[test]
    fn anim_check_bones_match_pose_checks_all_four_conditions() {
        let mut pose_buf = vec![0u8; 0x200];
        let mut group = vec![0u8; 0x80];
        let mut src_bones = vec![0u8; 0xa0];
        let mut ctx = vec![0u8; 0x200];
        unsafe {
            // 2 bones: bone 0 active (flag 0), bone 1 inactive (flag 0xffff).
            let rot = [0.0f32, 0.0, 0.0, 1.0];
            let trans = [1.0f32, 2.0, 3.0, 0.0];
            let scale = [1.0f32, 1.0, 1.0, 0.0];
            (pose_buf.as_mut_ptr() as *mut [f32; 4]).write(rot);
            (pose_buf.as_mut_ptr().add(0x10) as *mut [f32; 4]).write(trans);
            (pose_buf.as_mut_ptr().add(0x20) as *mut [f32; 4]).write(scale);
            (src_bones.as_mut_ptr() as *mut [f32; 4]).write(rot);
            (src_bones.as_mut_ptr().add(0x10) as *mut [f32; 4]).write(trans);
            (src_bones.as_mut_ptr().add(0x20) as *mut [f32; 4]).write(scale);

            // slot_off = 1 * 96 = 0x60; flags at +0x90; bit_word_off = 2 -> bits at +0x98
            (pose_buf.as_mut_ptr().add(0x90) as *mut u16).write(0);
            (pose_buf.as_mut_ptr().add(0x92) as *mut u16).write(0xffff);
            (pose_buf.as_mut_ptr().add(0x98) as *mut u32).write(0);

            (group.as_mut_ptr().add(0x28) as *mut *const u8).write(src_bones.as_ptr());
            (group.as_mut_ptr().add(0x6c) as *mut u16).write(2);

            (ctx.as_mut_ptr() as *mut *const u8).write(pose_buf.as_ptr());
            (ctx.as_mut_ptr().add(0x14) as *mut u32).write(1);
            (ctx.as_mut_ptr().add(0x18) as *mut *const u8).write(group.as_ptr());
            (ctx.as_mut_ptr().add(0x1d4) as *mut i32).write(2);
            (ctx.as_mut_ptr().add(0x1d8) as *mut i32).write(1);

            assert_eq!(recomp_anim_check_bones_match_pose(ctx.as_ptr()), 2);

            // Setting bit 0 must return 1.
            (pose_buf.as_mut_ptr().add(0x98) as *mut u32).write(1);
            assert_eq!(recomp_anim_check_bones_match_pose(ctx.as_ptr()), 1);
            (pose_buf.as_mut_ptr().add(0x98) as *mut u32).write(0);

            // Perturbing quaternion w lane beyond eps must return 1 (4-lane check!).
            (src_bones.as_mut_ptr().add(12) as *mut f32).write(1.01);
            assert_eq!(recomp_anim_check_bones_match_pose(ctx.as_ptr()), 1);
            (src_bones.as_mut_ptr().add(12) as *mut f32).write(1.0);

            // bit_word_off > 0x40 returns 0.
            (ctx.as_mut_ptr().add(0x1d4) as *mut i32).write(0x41);
            assert_eq!(recomp_anim_check_bones_match_pose(ctx.as_ptr()), 0);
        }
    }

    #[test]
    fn bezier_point_at_distance_interpolates_and_clamps() {
        // Straight cubic along X from 0 to 10.
        let mut curve = [0u8; 0x50];
        unsafe {
            (curve.as_mut_ptr() as *mut [f32; 4]).write([0.0, 0.0, 0.0, 1.0]);
            (curve.as_mut_ptr().add(0x10) as *mut [f32; 4]).write([10.0 / 3.0, 0.0, 0.0, 1.0]);
            (curve.as_mut_ptr().add(0x20) as *mut [f32; 4]).write([20.0 / 3.0, 0.0, 0.0, 1.0]);
            (curve.as_mut_ptr().add(0x30) as *mut [f32; 4]).write([10.0, 0.0, 0.0, 1.0]);
            curve[0x48] = 4;
            curve[0x49] = 16;
        }
        let mut out_p = [0.0f32; 4];
        let mut out_t = [0.0f32; 4];
        let hit = recomp_bezier_point_at_distance(curve.as_ptr(), &[3.5; 4], &mut out_p, &mut out_t);
        assert_eq!(hit, 1);
        assert!((out_p[0] - 3.5).abs() < 1e-4);
        assert!((out_t[0] - 0.35).abs() < 1e-4);

        let miss = recomp_bezier_point_at_distance(curve.as_ptr(), &[25.0; 4], &mut out_p, &mut out_t);
        assert_eq!(miss, 0);
        assert!((out_p[0] - 10.0).abs() < 1e-4);
        assert_eq!(out_t, [1.0; 4]);
    }

    #[test]
    fn spatial_test_shape_and_insert_sorted_maintains_sorted_hits() {
        let mut query = vec![0u8; 0x2100];
        let mut hits_buf = vec![0u8; 16 * 8];
        // Ray from (0,0,0) to (10,0,0) -> type 1, max_t = 1.0
        unsafe {
            let q = query.as_mut_ptr();
            (q as *mut [f32; 4]).write([0.0, 0.0, 0.0, 0.0]);
            (q.add(0x10) as *mut [f32; 4]).write([10.0, 0.0, 0.0, 0.0]);
            (q.add(0x80) as *mut u32).write(1);
            (q.add(0xc0) as *mut u32).write(8);
            (q.add(0xc4) as *mut u32).write(0);
            (q.add(0xc8) as *mut *mut u8).write(hits_buf.as_mut_ptr());
            (q.add(0x20d0) as *mut [f32; 4]).write([1.0; 4]);

            // Item A: box [5, 7] -> hits at t = 0.5
            let mut item_a = vec![0u8; 0x40];
            (item_a.as_mut_ptr() as *mut [f32; 4]).write([5.0, -1.0, -1.0, 0.0]);
            (item_a.as_mut_ptr().add(0x10) as *mut [f32; 4]).write([7.0, 1.0, 1.0, 0.0]);
            (item_a.as_mut_ptr().add(0x30) as *mut *const u8).write(item_a.as_ptr());
            (item_a.as_mut_ptr().add(0x38) as *mut *const u8).write(item_a.as_ptr());

            // Item B: box [2, 4] -> hits at t = 0.2 (inserted BEFORE A!)
            let mut item_b = vec![0u8; 0x40];
            (item_b.as_mut_ptr() as *mut [f32; 4]).write([2.0, -1.0, -1.0, 0.0]);
            (item_b.as_mut_ptr().add(0x10) as *mut [f32; 4]).write([4.0, 1.0, 1.0, 0.0]);
            (item_b.as_mut_ptr().add(0x30) as *mut *const u8).write(item_b.as_ptr());
            (item_b.as_mut_ptr().add(0x38) as *mut *const u8).write(item_b.as_ptr());

            // Item C: miss (y in [5, 6])
            let mut item_c = vec![0u8; 0x40];
            (item_c.as_mut_ptr() as *mut [f32; 4]).write([2.0, 5.0, -1.0, 0.0]);
            (item_c.as_mut_ptr().add(0x10) as *mut [f32; 4]).write([4.0, 6.0, 1.0, 0.0]);

            recomp_spatial_test_shape_and_insert_sorted(item_a.as_ptr(), q);
            recomp_spatial_test_shape_and_insert_sorted(item_b.as_ptr(), q);
            recomp_spatial_test_shape_and_insert_sorted(item_c.as_ptr(), q);

            assert_eq!(*(q.add(0xc4) as *const u32), 2);
            assert_eq!(*(hits_buf.as_ptr() as *const *const u8), item_b.as_ptr());
            assert!((*(hits_buf.as_ptr().add(8) as *const f32) - 0.2).abs() < 1e-4);
            assert_eq!(*(hits_buf.as_ptr().add(16) as *const *const u8), item_a.as_ptr());
            assert!((*(hits_buf.as_ptr().add(24) as *const f32) - 0.5).abs() < 1e-4);
        }
    }

    #[test]
    fn vis_cached_pair_check_and_frustum4_and_bvh_dfs_match_spec() {
        // Frustum4: 4 planes x >= 0, -x + 10 >= 0, y >= 0, -y + 10 >= 0
        let planes: [f32; 16] = [
            1.0, -1.0, 0.0, 0.0, // nx
            0.0, 0.0, 1.0, -1.0, // ny
            0.0, 0.0, 0.0, 0.0,  // nz
            0.0, 10.0, 0.0, 10.0, // d
        ];
        unsafe {
            // Fully inside [1..2, 1..2, 0..1] -> 2
            let inside = [1.0f32, 1.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0];
            assert_eq!(test_aabb_against_frustum4(inside.as_ptr(), planes.as_ptr()), 2);
            // Intersecting [-1..2, 1..2, 0..1] -> 1
            let cross = [-1.0f32, 1.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0];
            assert_eq!(test_aabb_against_frustum4(cross.as_ptr(), planes.as_ptr()), 1);
            // Completely outside [-5..-1, 1..2, 0..1] -> 0
            let outside = [-5.0f32, 1.0, 0.0, 0.0, -1.0, 2.0, 1.0, 0.0];
            assert_eq!(test_aabb_against_frustum4(outside.as_ptr(), planes.as_ptr()), 0);
        }

        // VIS_CachedPairCheck cache-hit fast path
        let mut cache = vec![0u8; 0x8e0];
        let mut item = [0u8; 0x10];
        unsafe {
            (item.as_mut_ptr().add(0x0a) as *mut u16).write(37); // word 1, bit shift 10
            (cache.as_mut_ptr().add(8) as *mut u64).write((1u64 << 10) | (1u64 << 11));
            assert_eq!(recomp_vis_cached_pair_check(cache.as_mut_ptr(), item.as_ptr(), std::ptr::null()), 1);
            (cache.as_mut_ptr().add(8) as *mut u64).write(1u64 << 10);
            assert_eq!(recomp_vis_cached_pair_check(cache.as_mut_ptr(), item.as_ptr(), std::ptr::null()), 0);
        }

        // BVH pair overlap DFS
        extern "win64" fn count_leaf(ctx: *mut u8, _a: *const u8, _b: *const u8) {
            unsafe { *(ctx as *mut u32) += 1; }
        }
        let mut leaf_a = [0u64; 8];
        let mut leaf_b = [0u64; 8];
        let mut leaf_c = [0u64; 8];
        let mut hits = 0u32;
        unsafe {
            let pa = leaf_a.as_mut_ptr() as *mut u8;
            let pb = leaf_b.as_mut_ptr() as *mut u8;
            let pc = leaf_c.as_mut_ptr() as *mut u8;
            (pa as *mut [f32; 4]).write([0.0, 0.0, 0.0, 0.0]);
            (pa.add(0x10) as *mut [f32; 4]).write([2.0, 2.0, 2.0, 0.0]);
            *pa.add(0x28) = 1;
            (pa.add(0x30) as *mut usize).write(1);

            (pb as *mut [f32; 4]).write([1.0, 1.0, 1.0, 0.0]);
            (pb.add(0x10) as *mut [f32; 4]).write([3.0, 3.0, 3.0, 0.0]);
            *pb.add(0x28) = 1;
            (pb.add(0x30) as *mut usize).write(2);

            (pc as *mut [f32; 4]).write([5.0, 5.0, 5.0, 0.0]);
            (pc.add(0x10) as *mut [f32; 4]).write([6.0, 6.0, 6.0, 0.0]);
            *pc.add(0x28) = 1;
            (pc.add(0x30) as *mut usize).write(3);

            phys_bvh_pair_overlap_dfs_inner(pa, pb, &mut hits as *mut u32 as *mut u8, count_leaf);
            assert_eq!(hits, 1);
            phys_bvh_pair_overlap_dfs_inner(pa, pc, &mut hits as *mut u32 as *mut u8, count_leaf);
            assert_eq!(hits, 1);
        }
    }

    #[test]
    fn clustered_light_grid_7pt_avx2_matches_scalar_and_priority_cell() {
        // Test 7-point AVX2 kernel against exact scalar reference across edge cases:
        // zero-distance point, inside cone (>0.8 early-out), partial cone, behind cone.
        let cases: &[(f32, f32, f32, f32, f32, f32, f32, f32)] = &[
            (12.0, 4.0, -3.0, 1.0, 0.0, 0.0, 0.2, 1.25),
            (8.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),    // s=0 hits zero-distance
            (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 2.0),    // s=3 hits zero-distance
            (-20.0, 5.0, 10.0, 1.0, 0.0, 0.0, 0.5, 2.0), // behind spotlight -> 0.0
            (16.0, 16.0, 4.0, 0.6, 0.8, 0.0, 0.1, 1.5),  // triggers >0.8 early-out
            (32.0, -12.0, 16.0, 0.57735, -0.57735, 0.57735, 0.4, 3.0),
        ];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn run_case(c: (f32, f32, f32, f32, f32, f32, f32, f32)) -> f32 {
                use core::arch::x86_64::*;
                let v_off_x = _mm256_setr_ps(-8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                let v_off_y = _mm256_setr_ps(0.0, 0.0, -8.0, 0.0, 8.0, 0.0, 0.0, 0.0);
                let v_off_z = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 0.0, -8.0, 8.0, 0.0);
                unsafe {
                    eval_voxel_7pt_avx2(
                        c.0,
                        c.1,
                        c.2,
                        _mm256_set1_ps(c.3),
                        _mm256_set1_ps(c.4),
                        _mm256_set1_ps(c.5),
                        _mm256_set1_ps(c.6),
                        _mm256_set1_ps(c.7),
                        v_off_x,
                        v_off_y,
                        v_off_z,
                    )
                }
            }
            for &c in cases {
                let s = eval_voxel_7pt_scalar(c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7);
                let v = unsafe { run_case(c) };
                assert!(
                    (s - v).abs() < 1e-4,
                    "7pt mismatch for {c:?}: scalar={s}, avx2={v}"
                );
            }
        }

        // Test 8-slot priority cell insertion and min-weight eviction.
        let mut cell = [0u32; 5];
        unsafe {
            for k in 0..8u32 {
                let w = ((k + 1) as f32) / 10.0; // 0.1 .. 0.8
                light_grid_insert_cell(cell.as_mut_ptr(), w, 100 + k);
            }
            assert_eq!(cell[4], 8);
            // Insert stronger light (1.0) -> must evict slot 0 (lowest weight 0.1).
            light_grid_insert_cell(cell.as_mut_ptr(), 1.0, 777);
            assert_eq!(cell[4], 8);
            let slots = cell.as_ptr() as *const u16;
            assert_eq!(*slots & 0x7ff, 777);
            assert_eq!(*slots >> 11, 31);
            // Insert weaker light (0.05) -> must not evict slot 1 (weight 0.2).
            light_grid_insert_cell(cell.as_mut_ptr(), 0.05, 999);
            for j in 0..8 {
                assert_ne!(*slots.add(j) & 0x7ff, 999);
            }
        }

        // Verify vectorized slab_test_aabb_t on hit, miss, and zero-direction rays.
        let bmin = [1.0, -1.0, -1.0, 0.0];
        let bmax = [3.0, 1.0, 1.0, 0.0];
        let hit = slab_test_aabb_t([0.0; 4], [1.0, 0.0, 0.0, 0.0], bmin, bmax, 10.0);
        assert!((hit - 1.0).abs() < 1e-6);
        let miss = slab_test_aabb_t([0.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], bmin, bmax, 10.0);
        assert!(miss < 0.0);
    }

    #[test]
    fn occl_test_poly_against_hiz_avx2_matches_scalar() {
        // 64x36 tiles * 16 bytes/tile = 36,864 bytes.
        let mut hiz = vec![0.5f32; 64 * 36 * 4];
        // Simple axis-aligned box edges inside [10..15, 5..9]:
        // Edge condition is `sx * px - sy * py < c`.
        // 0: x < 15 => sx=1, sy=0, c=15
        // 1: -x < -10 => sx=-1, sy=0, c=-10
        // 2: y < 9 => sx=0, sy=-1, c=9
        // 3: -y < -5 => sx=0, sy=1, c=-5
        // 4,5: always true (c = 1000)
        let edges_a = [[0.0, 0.0, -1.0, 0.0], [1.0, -1.0, 0.0, 0.0], [15.0, -10.0, 9.0, 0.0]];
        let edges_b = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [-5.0, 1000.0, 1000.0, 0.0]];

        let cases: &[([f32; 4], f32, bool)] = &[
            ([10.0, 15.0, 5.0, 9.0], 0.8, true),  // odd width (5 tiles), visible (0.5 < 0.8)
            ([10.0, 14.0, 5.0, 9.0], 0.8, true),  // even width (4 tiles), visible
            ([10.0, 15.0, 5.0, 9.0], 0.2, false), // occluded (0.5 >= 0.2)
            ([20.0, 25.0, 5.0, 9.0], 0.8, false), // outside polygon edges
            ([10.2, 14.8, 5.1, 8.9], 0.8, true),  // fractional bbox edges
        ];

        for &(bb, tz, expect) in cases {
            let tz4 = [tz; 4];
            let s = occl_test_poly_against_hiz_scalar(
                hiz.as_ptr() as *const u8,
                edges_a.as_ptr(),
                edges_b.as_ptr(),
                tz4,
                bb,
            );
            assert_eq!(s, expect, "scalar failed for bb={bb:?} tz={tz}");
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let v = unsafe {
                    occl_test_poly_against_hiz_avx2(
                        hiz.as_ptr() as *const u8,
                        edges_a.as_ptr(),
                        edges_b.as_ptr(),
                        tz4,
                        bb,
                    )
                };
                assert_eq!(v, s, "avx2 mismatch for bb={bb:?} tz={tz}");
            }
        }

        // Single visible pixel in the odd tail tile (x=14, y=8) while rest are occluded (1.0).
        hiz.fill(1.0);
        hiz[(8 * 64 + 14) * 4 + 2] = 0.1;
        let bb = [10.0, 15.0, 5.0, 9.0];
        let s = occl_test_poly_against_hiz_scalar(
            hiz.as_ptr() as *const u8,
            edges_a.as_ptr(),
            edges_b.as_ptr(),
            [0.5; 4],
            bb,
        );
        assert!(s);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let v = unsafe {
                occl_test_poly_against_hiz_avx2(
                    hiz.as_ptr() as *const u8,
                    edges_a.as_ptr(),
                    edges_b.as_ptr(),
                    [0.5; 4],
                    bb,
                )
            };
            assert_eq!(v, s);
        }

        // Non-uniform 4-lane `test_z` and wide/narrow/clamped random boxes.
        let mut seed = 0xfeed_face_cafe_beefu64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let next_f = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            lo + ((next_u32(s) & 0xffff) as f32 / 65535.0) * (hi - lo)
        };
        for _ in 0..400 {
            hiz.fill(0.9);
            for _ in 0..8 {
                let idx = (next_u32(&mut seed) as usize) % (64 * 36 * 4);
                hiz[idx] = next_f(&mut seed, 0.0, 1.0);
            }
            let x0 = next_f(&mut seed, -2.0, 62.0);
            let x1 = x0 + next_f(&mut seed, 0.1, 20.0);
            let y0 = next_f(&mut seed, -2.0, 34.0);
            let y1 = y0 + next_f(&mut seed, 0.1, 14.0);
            let bb = [x0, x1, y0, y1];
            let tz4 = [
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
            ];
            let s = occl_test_poly_against_hiz_scalar(
                hiz.as_ptr() as *const u8,
                edges_a.as_ptr(),
                edges_b.as_ptr(),
                tz4,
                bb,
            );
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let v = unsafe {
                    occl_test_poly_against_hiz_avx2(
                        hiz.as_ptr() as *const u8,
                        edges_a.as_ptr(),
                        edges_b.as_ptr(),
                        tz4,
                        bb,
                    )
                };
                assert_eq!(v, s, "fuzz mismatch for bb={bb:?} tz4={tz4:?}");
            }
        }
    }

    #[test]
    fn occl_test_box_hiz_scan_and_helpers_match_reference() {
        // Exact scalar reference of `+0x4835153..+0x4835340` (Path A).
        fn box_scan_ref(hiz: &[f32], out_min: [f32; 4], out_max: [f32; 4], tz: [f32; 4]) -> bool {
            let x0 = (2.0 * (0.5 * out_min[0]).trunc()).clamp(0.0, 64.0) as i32;
            let x1 = out_max[0].ceil().clamp(0.0, 64.0) as i32;
            let y0 = (2.0 * (0.5 * out_min[1]).trunc()).clamp(0.0, 36.0) as i32;
            let y1 = out_max[1].ceil().clamp(0.0, 36.0) as i32;
            let nx = x1 - x0;
            let ny = y1 - y0;
            if nx <= 0 || ny <= 0 {
                return false;
            }
            let px0 = 0.5 * (2.0 * out_min[0].clamp(0.0, 64.0) - 0.25).trunc();
            let py0 = 0.5 * (2.0 * out_min[1].clamp(0.0, 36.0) - 0.25).trunc();
            let px1 = 0.5 * (2.0 * out_max[0].clamp(0.0, 64.0) + 0.25).ceil();
            let py1 = 0.5 * (2.0 * out_max[1].clamp(0.0, 36.0) + 0.25).ceil();
            let cx = 0.5 * (px1 + px0);
            let cy = 0.5 * (py1 + py0);
            let hx = 0.5 * (px1 - px0);
            let hy = 0.5 * (py1 - py0);
            const QX: [f32; 4] = [0.0, 0.5, 0.0, 0.5];
            const QY: [f32; 4] = [0.0, 0.0, 0.5, 0.5];
            let pairs = ((nx as usize) + 1) >> 1;
            let ny_even = ((ny as usize) + 1) & !1;
            for y in 0..ny_even {
                for x in 0..(pairs * 2) {
                    let tile = ((y0 as usize) + y) * 64 + (x0 as usize) + x;
                    for lane in 0..4 {
                        let tx = (x0 as f32) + (x as f32) + QX[lane] - cx;
                        let ty = (y0 as f32) + (y as f32) + QY[lane] - cy;
                        if tx.abs() <= hx && ty.abs() <= hy && hiz[tile * 4 + lane] < tz[lane] {
                            return true;
                        }
                    }
                }
            }
            false
        }

        // Verify 32-byte aligned Hi-Z buffer for `_mm256_load_ps`.
        #[repr(C, align(32))]
        struct AlignedHiz([f32; 64 * 36 * 4]);
        let mut hiz = Box::new(AlignedHiz([0.9f32; 64 * 36 * 4]));

        let mut seed = 0x1234_5678_9abc_def0u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let next_f = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            lo + ((next_u32(s) & 0xffff) as f32 / 65535.0) * (hi - lo)
        };

        for _ in 0..500 {
            hiz.0.fill(0.9);
            for _ in 0..10 {
                let idx = (next_u32(&mut seed) as usize) % (64 * 36 * 4);
                hiz.0[idx] = next_f(&mut seed, 0.0, 1.0);
            }
            let x0 = next_f(&mut seed, -1.0, 62.0);
            let x1 = x0 + next_f(&mut seed, 0.05, 18.0);
            let y0 = next_f(&mut seed, -1.0, 34.0);
            let y1 = y0 + next_f(&mut seed, 0.05, 12.0);
            let out_min = [x0, y0, 0.0, 0.0];
            let out_max = [x1, y1, 0.0, 0.0];
            let tz = [
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
                next_f(&mut seed, 0.1, 0.9),
            ];
            let expected = box_scan_ref(&hiz.0, out_min, out_max, tz);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let got = unsafe {
                    let vtz = core::arch::x86_64::_mm_loadu_ps(tz.as_ptr());
                    occl_box_hiz_scan_avx2(hiz.0.as_ptr() as *const u8, out_min, out_max, vtz)
                };
                assert_eq!(got, expected, "box_scan mismatch min={out_min:?} max={out_max:?}");
            }
        }

        // Verify area-ratio threshold (`+0x55d3d30`): CW square [10..20, 10..20] has area 100 (wasted 0 < 3 => true),
        // thin diamond inside [10..20, 10..20] has area 50 (wasted 50 >= 3 => false).
        let sq = [[10.0, 10.0, 0.0, 0.0], [10.0, 20.0, 0.0, 0.0], [20.0, 20.0, 0.0, 0.0], [20.0, 10.0, 0.0, 0.0]];
        assert!(occl_use_box_hiz_scan(&sq, [10.0, 10.0, 0.0, 0.0], [20.0, 20.0, 0.0, 0.0]));
        let diamond = [[15.0, 10.0, 0.0, 0.0], [10.0, 15.0, 0.0, 0.0], [15.0, 20.0, 0.0, 0.0], [20.0, 15.0, 0.0, 0.0]];
        assert!(!occl_use_box_hiz_scan(&diamond, [10.0, 10.0, 0.0, 0.0], [20.0, 20.0, 0.0, 0.0]));

        // Verify vertex probe (`+0x55d3e10`): hit on odd trailing vertex.
        hiz.0.fill(1.0);
        hiz.0[(15 * 64 + 20) * 4 + 1] = 0.2;
        let tri = [[1.0, 1.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0], [20.7, 15.4, 0.0, 0.0]];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let hit = unsafe {
                let vtz = core::arch::x86_64::_mm_set1_ps(0.5);
                occl_probe_silhouette_verts_hiz_avx2(vtz, tri.as_ptr(), 3, hiz.0.as_ptr() as *const u8)
            };
            assert!(hit);
        }
    }
}
