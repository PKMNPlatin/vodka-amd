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
    Ordering::{AcqRel, Relaxed},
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
}
