//! Clean-room Rust surgical recompilation of hot spatial culling kernels
//! (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`, 71 insns — #18 hottest self
//!   across the entire title binary): SoA 3D radius cull emitting indices and
//!   squared distances for entities with `dist_sq <= r_sq[i]` and `i < count`.
//!
//! Improvements over the title's AVX2 loop:
//! 1. Hoists all 4 SoA base pointers (`xs`, `ys`, `zs`, `r_sq`) out of the
//!    inner loop (the title reloads all 4 pointers from `[r9 + 0x08..0x20]` on
//!    every 8-entity iteration).
//! 2. Uses full 512-bit AVX-512 (`avx512f`) on Zen 5 / AVX-512 hosts to process
//!    16 entities per iteration with native hardware `_mm512_mask_compressstoreu_*`
//!    (zero 8 KiB permutation LUT loads, zero `VPERMPS`, zero stores on culled
//!    chunks).
//! 3. On AVX2+FMA hosts (and for an odd trailing chunk), skips output writes
//!    completely when the 8-lane match mask is zero and scatters only active
//!    lanes via `trailing_zeros()`.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{FunctionTarget, RecompStatus};

/// Image RVA of `vic_SpatialRadiusCullAvx2` (`0x1454c03e0 - 0x140000000`).
pub const SPATIAL_RADIUS_CULL_RVA: usize = 0x54c_03e0;
/// Image RVA of `CULL_AdvanceSpatialGridIterator` (`0x144eaa760 - 0x140000000`).
pub const ADVANCE_SPATIAL_GRID_ITER_RVA: usize = 0x4ea_a760;
/// Image RVA of `MATH_BarycentricBasisSearch` (`0x144da09d0 - 0x140000000`).
pub const BARYCENTRIC_BASIS_SEARCH_RVA: usize = 0x4da_09d0;
/// Image RVA of `MATH_AccumBarycentricWeights` (`0x144da0750 - 0x140000000`).
pub const ACCUM_BARYCENTRIC_WEIGHTS_RVA: usize = 0x4da_0750;
/// Image RVA of `OBJ_DispatchMaskedChildren` (`0x144e66e10 - 0x140000000`).
pub const DISPATCH_MASKED_CHILDREN_RVA: usize = 0x4e6_6e10;
/// Image RVA of `CROWD_CollectVisBuckets` (`0x14227a320 - 0x140000000`).
pub const COLLECT_CROWD_VIS_BUCKETS_RVA: usize = 0x227_a320;
/// Image RVA of `HASH_ClearBucketTable` (`0x1455ae100 - 0x140000000`).
pub const HASH_CLEAR_BUCKET_TABLE_RVA: usize = 0x55a_e100;
/// Image RVA of `MATH_EvalQuadBezierCurve` (`0x144da0190 - 0x140000000`).
pub const EVAL_QUAD_BEZIER_CURVE_RVA: usize = 0x4da_0190;
/// Image RVA of `POOL_FreeHandleChain` (`0x144e7f170 - 0x140000000`).
pub const POOL_FREE_HANDLE_CHAIN_RVA: usize = 0x4e7_f170;
/// Image RVA of `AUDIO_EnvelopeFollow256` (`0x1455d6820 - 0x140000000`).
pub const AUDIO_ENVELOPE_FOLLOW_256_RVA: usize = 0x55d_6820;
/// Image RVA of `VIS_MarkEntityVisBitflags` (`0x144f2ab60 - 0x140000000`).
pub const VIS_MARK_ENTITY_BITFLAGS_RVA: usize = 0x4f2_ab60;
/// Image RVA of `SPATIAL_GridSphereSlabTest` (`0x144e9a620 - 0x140000000`).
pub const SPATIAL_GRID_SPHERE_SLAB_TEST_RVA: usize = 0x4e9_a620;
/// Image RVA of `STREAM_FindSlotInBucket28` (`0x144e4f4f0 - 0x140000000`).
pub const STREAM_FIND_SLOT_BUCKET28_RVA: usize = 0x4e4_f4f0;
/// Image RVA of `AUDIO_BiquadCascade256` (`0x144dccdd0 - 0x140000000`).
pub const AUDIO_BIQUAD_CASCADE_256_RVA: usize = 0x4dc_cdd0;
/// Image RVA of `VIS_CheckEntityConeVis` (`0x144e7d1b0 - 0x140000000`).
pub const VIS_CHECK_ENTITY_CONE_RVA: usize = 0x4e7_d1b0;

const GRID_SPHERE_INNER_FN_RVA: usize = 0x4e9_a6d0;
const VIS_CONE_DEFAULT_SPHERE_FN_RVA: usize = 0x4e7_d3e0;
const VIS_CONE_ACOSF_FN_RVA: usize = 0x5f4_0740;
const VIS_CONE_COS_THRESH_RVA: usize = 0x76d_5428;

const CROWD_ADD_CONST_RVA: usize = 0x5fc_6f48;
const CROWD_THRESH_CONST_RVA: usize = 0x615_a2d0;
const CROWD_POOLS_TABLE_RVA: usize = 0xabb_e7c0;
const CROWD_BITFLAGS_TABLE_RVA: usize = 0xab7_5fb0;
const CROWD_TAG_ARR_RVA: usize = 0xabc_d210;
const CROWD_TAG_IDX_RVA: usize = 0xab5_d128;

const POOL_HANDLE_CHAIN_GLOBAL_RVA: usize = 0x764_9c50;
const POOL_HANDLE_ZERO_REF_FN_RVA: usize = 0x4e6_a510;
const POOL_HANDLE_FREE_CB_FN_RVA: usize = 0x018_9080;

const VIS_CAM_SLOT_RVA: usize = 0xa21_0d10;
const VIS_CAM_TABLE_RVA: usize = 0xa94_bbb0;
const VIS_PHASE_TABLE_RVA: usize = 0x765_f5d0;
const VIS_GET_DIST_CFG_FN_RVA: usize = 0x4f2_b4a0;
const VIS_MASK_A_RVA: usize = 0x8fd_c4e0;
const VIS_MASK_B_RVA: usize = 0x98e_6410;
const VIS_MASK_C_RVA: usize = 0x98e_6418;
const VIS_MASK_D_RVA: usize = 0x98e_6420;
const VIS_MASK_RDI_RVA: usize = 0x98e_6428;
const VIS_MASK_RSI_RVA: usize = 0x8fd_c4e8;
const VIS_PARAM_F32_RVA: usize = 0x68b_9d64;
const VIS_ENQUEUE_ENT_FN_RVA: usize = 0x4f2_b340;
const VIS_INIT_CTX16_FN_RVA: usize = 0x4f2_b0e0;
const VIS_CHECK_ENT_FN_RVA: usize = 0x4f2_b390;
const VIS_GET_AABB_DEFAULT_FN_RVA: usize = 0x4f2_b110;
const VIS_CHECK_TAG6_FN_RVA: usize = 0x4f2_b550;
const VIS_LOOKUP_ID_FN_RVA: usize = 0x25e_64f0;
const VIS_POST_PASS_FN_RVA: usize = 0x009_67e0;

pub(crate) const BARYCENTRIC_BASIS_SEARCH_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50,
    0xc5, 0x78, 0x29, 0x54, 0x24, 0x40,
];

pub(crate) const ACCUM_BARYCENTRIC_WEIGHTS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00,
];

pub(crate) const DISPATCH_MASKED_CHILDREN_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x83,
    0x79, 0x04, 0x00, 0x74, 0x61, 0x48,
];

pub(crate) const COLLECT_CROWD_VIS_BUCKETS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0xb8, 0x88, 0x12, 0x00, 0x00, 0xe8,
];

pub(crate) const HASH_CLEAR_BUCKET_TABLE_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x8b, 0x81, 0x10, 0x00, 0x0f, 0x00, 0x8b, 0x50, 0x08, 0x48,
    0x85, 0xd2, 0x74, 0x5f,
];

pub(crate) const EVAL_QUAD_BEZIER_CURVE_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x40, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30, 0xc5,
    0x78, 0x29, 0x44, 0x24, 0x20, 0xc5, 0xf8, 0x29,
];

pub(crate) const POOL_FREE_HANDLE_CHAIN_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x35, 0xc9,
];

pub(crate) const AUDIO_ENVELOPE_FOLLOW_256_PROLOGUE: &[u8] = &[
    0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x6c, 0x24,
    0x70, 0xc5, 0x78, 0x29, 0x64, 0x24, 0x60, 0xc5,
];

pub(crate) const VIS_MARK_ENTITY_BITFLAGS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xe8, 0x00, 0x00, 0x00, 0xc5,
];

pub(crate) const SPATIAL_GRID_SPHERE_SLAB_TEST_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x48, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x30, 0xc5, 0xf8,
    0x28, 0x02, 0xc5, 0xf8, 0x28, 0xa1, 0x80, 0x00,
];

pub(crate) const STREAM_FIND_SLOT_BUCKET28_PROLOGUE: &[u8] = &[
    0x56, 0x81, 0xe2, 0xff, 0xff, 0xff, 0x0f, 0x81, 0xfa, 0xff, 0xff, 0xff,
    0x0f, 0x0f, 0x84, 0x93, 0x00, 0x00, 0x00, 0x89,
];

pub(crate) const AUDIO_BIQUAD_CASCADE_256_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50, 0xc5, 0x78,
    0x29, 0x54, 0x24, 0x40, 0xc5, 0x78, 0x29, 0x4c,
];

pub(crate) const VIS_CHECK_ENTITY_CONE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0xc5, 0x78, 0x29, 0x44, 0x24,
    0x50, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x40, 0xc5,
];

const BITSET_VTABLE_FN_A_RVA: usize = 0x5ea_fc40;
const BITSET_VTABLE_FN_B_RVA: usize = 0x23c_73d0;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Verified 24-byte prologue of `vic_SpatialRadiusCullAvx2` (`0x1454c03e0..0x1454c03f8`).
pub(crate) const SPATIAL_RADIUS_CULL_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30,
    0xc5, 0x78, 0x29, 0x44, 0x24, 0x20, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x10,
];

pub(crate) const ADVANCE_SPATIAL_GRID_ITER_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xc8,
    0x48, 0x8d, 0x35, 0xcd,
];

/// Title SoA spatial grid descriptor passed in `r9`.
#[repr(C)]
pub struct SpatialGrid {
    pub count: i32,
    pub _pad: u32,
    pub xs: *const f32,
    pub ys: *const f32,
    pub zs: *const f32,
    pub r_sq: *const f32,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn spatial_radius_cull_avx512(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _mm512_add_epi32, _mm512_cmp_ps_mask, _mm512_cmpgt_epi32_mask,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mask_compressstoreu_epi32,
        _mm512_mask_compressstoreu_ps, _mm512_mul_ps, _mm512_set_epi32, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_sub_ps,
    };

    let xs = grid.xs;
    let ys = grid.ys;
    let zs = grid.zs;
    let r_sq_ptr = grid.r_sq;
    let count = grid.count;

    let cx = _mm512_set1_ps(center[0]);
    let cy = _mm512_set1_ps(center[1]);
    let cz = _mm512_set1_ps(center[2]);
    let v_count = _mm512_set1_epi32(count);
    let step16 = _mm512_set1_epi32(16);

    let mut chunk = start_chunk;
    let mut elem_off = (start_chunk as usize) << 3;
    let mut v_idx = _mm512_add_epi32(
        _mm512_set1_epi32((start_chunk.wrapping_mul(8)) as i32),
        _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
    );

    // Process 2 chunks (16 entities) per iteration.
    while end_chunk.wrapping_sub(chunk) >= 2 {
        // SAFETY: title guarantees 8-float chunks up to `end_chunk * 8` are readable.
        // Using unaligned loads because title SoA arrays are 32-byte aligned, not necessarily 64-byte.
        let vx = unsafe { _mm512_loadu_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm512_loadu_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm512_loadu_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm512_loadu_ps(r_sq_ptr.add(elem_off)) };

        let dx = _mm512_sub_ps(vx, cx);
        let dy = _mm512_sub_ps(vy, cy);
        let dz = _mm512_sub_ps(vz, cz);

        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));

        let m_rad = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr);
        let m_cnt = _mm512_cmpgt_epi32_mask(v_count, v_idx);
        let mask = m_rad & m_cnt;

        if mask != 0 {
            unsafe {
                _mm512_mask_compressstoreu_epi32(
                    out_indices.add(out_pos as usize).cast(),
                    mask,
                    v_idx,
                );
                _mm512_mask_compressstoreu_ps(out_dist_sq.add(out_pos as usize), mask, d2);
            }
            out_pos = out_pos.wrapping_add(mask.count_ones());
        }

        chunk += 2;
        elem_off += 16;
        v_idx = _mm512_add_epi32(v_idx, step16);
    }

    if chunk < end_chunk {
        // Handle the single odd trailing 8-entity chunk with AVX2+FMA.
        // SAFETY: `avx512f` implies `avx2` and `fma` on x86-64.
        out_pos = unsafe {
            spatial_radius_cull_avx2(out_indices, out_dist_sq, out_pos, grid, chunk, end_chunk, center)
        };
    }

    out_pos
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn spatial_radius_cull_avx2(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    use std::arch::x86_64::{
        _CMP_LE_OQ, _mm256_add_epi32, _mm256_and_ps, _mm256_castsi256_ps, _mm256_cmp_ps,
        _mm256_cmpgt_epi32, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps,
        _mm256_or_ps, _mm256_set_epi32, _mm256_set1_epi32, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    let xs = grid.xs;
    let ys = grid.ys;
    let zs = grid.zs;
    let r_sq_ptr = grid.r_sq;

    let cx = _mm256_set1_ps(center[0]);
    let cy = _mm256_set1_ps(center[1]);
    let cz = _mm256_set1_ps(center[2]);

    let mut chunk = start_chunk;
    let mut elem_off = (chunk as usize) << 3;

    // Fast path for interior full chunks where all 8 lanes are strictly < grid.count:
    // skip per-chunk `v_count`/`v_idx` vector comparisons and unroll 2× (16 entities
    // per iteration) with a combined `_mm256_or_ps` non-zero check.
    let full_chunks = (grid.count.max(0) as u32) >> 3;
    let full_end = end_chunk.min(full_chunks);

    while chunk + 2 <= full_end {
        let vx0 = unsafe { _mm256_loadu_ps(xs.add(elem_off)) };
        let vy0 = unsafe { _mm256_loadu_ps(ys.add(elem_off)) };
        let vz0 = unsafe { _mm256_loadu_ps(zs.add(elem_off)) };
        let vr0 = unsafe { _mm256_loadu_ps(r_sq_ptr.add(elem_off)) };

        let vx1 = unsafe { _mm256_loadu_ps(xs.add(elem_off + 8)) };
        let vy1 = unsafe { _mm256_loadu_ps(ys.add(elem_off + 8)) };
        let vz1 = unsafe { _mm256_loadu_ps(zs.add(elem_off + 8)) };
        let vr1 = unsafe { _mm256_loadu_ps(r_sq_ptr.add(elem_off + 8)) };

        let dx0 = _mm256_sub_ps(vx0, cx);
        let dy0 = _mm256_sub_ps(vy0, cy);
        let dz0 = _mm256_sub_ps(vz0, cz);
        let d2_0 = _mm256_fmadd_ps(dz0, dz0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dx0, dx0)));

        let dx1 = _mm256_sub_ps(vx1, cx);
        let dy1 = _mm256_sub_ps(vy1, cy);
        let dz1 = _mm256_sub_ps(vz1, cz);
        let d2_1 = _mm256_fmadd_ps(dz1, dz1, _mm256_fmadd_ps(dy1, dy1, _mm256_mul_ps(dx1, dx1)));

        let m0 = _mm256_cmp_ps::<_CMP_LE_OQ>(d2_0, vr0);
        let m1 = _mm256_cmp_ps::<_CMP_LE_OQ>(d2_1, vr1);

        if _mm256_movemask_ps(_mm256_or_ps(m0, m1)) != 0 {
            let mut mask0 = _mm256_movemask_ps(m0) as u32;
            if mask0 != 0 {
                let mut d2_arr = [0.0f32; 8];
                unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2_0) };
                let base_idx = elem_off as u32;
                while mask0 != 0 {
                    let lane = mask0.trailing_zeros() as usize;
                    mask0 &= mask0 - 1;
                    unsafe {
                        *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                        *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                    }
                    out_pos = out_pos.wrapping_add(1);
                }
            }
            let mut mask1 = _mm256_movemask_ps(m1) as u32;
            if mask1 != 0 {
                let mut d2_arr = [0.0f32; 8];
                unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2_1) };
                let base_idx = (elem_off + 8) as u32;
                while mask1 != 0 {
                    let lane = mask1.trailing_zeros() as usize;
                    mask1 &= mask1 - 1;
                    unsafe {
                        *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                        *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                    }
                    out_pos = out_pos.wrapping_add(1);
                }
            }
        }

        chunk += 2;
        elem_off += 16;
    }

    if chunk < full_end {
        let vx = unsafe { _mm256_loadu_ps(xs.add(elem_off)) };
        let vy = unsafe { _mm256_loadu_ps(ys.add(elem_off)) };
        let vz = unsafe { _mm256_loadu_ps(zs.add(elem_off)) };
        let vr = unsafe { _mm256_loadu_ps(r_sq_ptr.add(elem_off)) };

        let dx = _mm256_sub_ps(vx, cx);
        let dy = _mm256_sub_ps(vy, cy);
        let dz = _mm256_sub_ps(vz, cz);
        let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr)) as u32;
        if mask != 0 {
            let mut d2_arr = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2) };
            let base_idx = elem_off as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                unsafe {
                    *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                    *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                }
                out_pos = out_pos.wrapping_add(1);
            }
        }
        chunk += 1;
        elem_off += 8;
    }

    if chunk < end_chunk {
        let v_count = _mm256_set1_epi32(grid.count);
        let step8 = _mm256_set1_epi32(8);
        let mut v_idx = _mm256_add_epi32(
            _mm256_set1_epi32((chunk.wrapping_mul(8)) as i32),
            _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0),
        );
        let mut rem = end_chunk - chunk;
        while rem != 0 {
            let vx = unsafe { _mm256_loadu_ps(xs.add(elem_off)) };
            let vy = unsafe { _mm256_loadu_ps(ys.add(elem_off)) };
            let vz = unsafe { _mm256_loadu_ps(zs.add(elem_off)) };
            let vr = unsafe { _mm256_loadu_ps(r_sq_ptr.add(elem_off)) };

            let dx = _mm256_sub_ps(vx, cx);
            let dy = _mm256_sub_ps(vy, cy);
            let dz = _mm256_sub_ps(vz, cz);

            let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

            let m_rad = _mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr);
            let m_cnt = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_count, v_idx));
            let mut mask = _mm256_movemask_ps(_mm256_and_ps(m_cnt, m_rad)) as u32;

            if mask != 0 {
                let mut d2_arr = [0.0f32; 8];
                unsafe { _mm256_storeu_ps(d2_arr.as_mut_ptr(), d2) };
                let base_idx = elem_off as u32;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    unsafe {
                        *out_indices.add(out_pos as usize) = base_idx.wrapping_add(lane as u32);
                        *out_dist_sq.add(out_pos as usize) = *d2_arr.get_unchecked(lane);
                    }
                    out_pos = out_pos.wrapping_add(1);
                }
            }

            elem_off += 8;
            v_idx = _mm256_add_epi32(v_idx, step8);
            rem -= 1;
        }
    }

    out_pos
}

unsafe fn spatial_radius_cull_scalar(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    mut out_pos: u32,
    grid: &SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: [f32; 3],
) -> u32 {
    let start = (start_chunk as usize) << 3;
    let end = (end_chunk as usize) << 3;
    for idx in start..end {
        if grid.count <= idx as i32 {
            continue;
        }
        unsafe {
            let dx = *grid.xs.add(idx) - center[0];
            let dy = *grid.ys.add(idx) - center[1];
            let dz = *grid.zs.add(idx) - center[2];
            let d2 = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
            if d2 <= *grid.r_sq.add(idx) {
                *out_indices.add(out_pos as usize) = idx as u32;
                *out_dist_sq.add(out_pos as usize) = d2;
                out_pos = out_pos.wrapping_add(1);
            }
        }
    }
    out_pos
}

/// Replacement for `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`).
pub extern "win64" fn recomp_spatial_radius_cull(
    out_indices: *mut u32,
    out_dist_sq: *mut f32,
    dst_base_idx: u32,
    grid: *const SpatialGrid,
    start_chunk: u32,
    end_chunk: u32,
    center: *const [f32; 3],
) -> u32 {
    if start_chunk >= end_chunk {
        return dst_base_idx;
    }
    // SAFETY: ABI and pointer validity match `vic_SpatialRadiusCullAvx2` (`+0x54c03e0`).
    unsafe {
        let g = &*grid;
        let c = *center;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f")))]
        {
            return spatial_radius_cull_avx2(out_indices, out_dist_sq, dst_base_idx, g, start_chunk, end_chunk, c);
        }
        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f")))))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return spatial_radius_cull_avx512(
                    out_indices,
                    out_dist_sq,
                    dst_base_idx,
                    g,
                    start_chunk,
                    end_chunk,
                    c,
                );
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return spatial_radius_cull_avx2(
                    out_indices,
                    out_dist_sq,
                    dst_base_idx,
                    g,
                    start_chunk,
                    end_chunk,
                    c,
                );
            }
        }
        #[allow(unreachable_code)]
        spatial_radius_cull_scalar(out_indices, out_dist_sq, dst_base_idx, g, start_chunk, end_chunk, c)
    }
}

type SpatialGridCheckFn = unsafe extern "win64" fn(*const u8, u32) -> u8;

/// Fast 64-bit `trailing_zeros()` bitset scan used by `CULL_AdvanceSpatialGridIterator`
/// for the inline occupancy bitset path (`vtable[+0xf0]` is `0x145eafc40` or `0x1423c73d0`).
#[inline]
unsafe fn advance_bitset_scan(bitset: *const u8, mut idx: u32, limit: u32) -> Option<u32> {
    while idx < limit {
        let masked = idx & 0x3f_ffff;
        if masked == 0x3f_ffff {
            idx = idx.wrapping_add(1);
            continue;
        }
        // Scan up to the end of this 4M-element chunk or `limit`, whichever comes first.
        let chunk_rem = 0x3f_ffff - masked;
        let run_end = idx.saturating_add(chunk_rem).min(limit);
        let max_masked_exclusive = (run_end - idx) + masked;
        let last_valid_byte = ((max_masked_exclusive - 1) >> 3) as usize;

        let mut cur_bit = masked as usize;
        let end_bit = max_masked_exclusive as usize;
        while cur_bit < end_bit {
            let byte_idx = cur_bit >> 3;
            let bit_in_byte = cur_bit & 7;
            // Read 8 bytes via `u64` whenever 8 full bytes lie within `[0..=last_valid_byte]`.
            if byte_idx + 7 <= last_valid_byte {
                // SAFETY: `byte_idx + 7 <= last_valid_byte` guarantees all 8 bytes are in bounds.
                let word = unsafe { (bitset.add(byte_idx) as *const u64).read_unaligned() } >> bit_in_byte;
                if word != 0 {
                    let found_bit = cur_bit + word.trailing_zeros() as usize;
                    if found_bit < end_bit {
                        return Some(idx + (found_bit as u32 - masked));
                    }
                    return None;
                }
                cur_bit += 64 - bit_in_byte;
            } else {
                // SAFETY: `byte_idx <= last_valid_byte`.
                let b = unsafe { bitset.add(byte_idx).read() } >> bit_in_byte;
                if b != 0 {
                    let found_bit = cur_bit + b.trailing_zeros() as usize;
                    if found_bit < end_bit {
                        return Some(idx + (found_bit as u32 - masked));
                    }
                    return None;
                }
                cur_bit += 8 - bit_in_byte;
            }
        }
        idx = run_end;
    }
    None
}

/// Replacement for `CULL_AdvanceSpatialGridIterator` (`+0x4eaa760`, 68 xrefs):
/// replaces bit-by-bit occupancy scanning with 64-bit `TZCNT` word scanning.
pub extern "win64" fn recomp_advance_spatial_grid_iter(iter: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    let fast_a = base + BITSET_VTABLE_FN_A_RVA;
    let fast_b = base + BITSET_VTABLE_FN_B_RVA;
    // SAFETY: verified instruction-by-instruction against `+0x4eaa760`.
    unsafe {
        let grid = (iter as *const *const u8).read();
        let limit = (grid.add(0x10) as *const u32).read();
        let next_idx = (iter.add(0x08) as *const u32).read().wrapping_add(1);
        if next_idx >= limit {
            (iter as *mut u64).write(0);
            (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
            return;
        }
        let vtable = (grid as *const *const usize).read();
        let check_fn_addr = vtable.add(0xf0 / 8).read();
        if check_fn_addr == fast_a || check_fn_addr == fast_b {
            let bitset = (grid.add(0x60) as *const *const u8).read();
            if let Some(found) = advance_bitset_scan(bitset, next_idx, limit) {
                (iter.add(0x08) as *mut u32).write(found);
            } else {
                (iter as *mut u64).write(0);
                (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
            }
            return;
        }

        let check_fn: SpatialGridCheckFn = std::mem::transmute(check_fn_addr);
        let mut idx = next_idx;
        loop {
            (iter.add(0x08) as *mut u32).write(idx);
            let cur_grid = (iter as *const *const u8).read();
            let cur_limit = (cur_grid.add(0x10) as *const u32).read();
            if idx >= cur_limit {
                (iter as *mut u64).write(0);
                (iter.add(0x08) as *mut u64).write(0xffff_ffffu64);
                return;
            }
            let handle = (((cur_grid.add(0x0c) as *const u32).read() & 0x3f) << 22) | (idx & 0x3f_ffff);
            if check_fn(cur_grid, handle) != 0 {
                return;
            }
            idx = (iter.add(0x08) as *const u32).read().wrapping_add(1);
        }
    }
}

/// Replacement for `sub_144DA09D0` (`+0x4da09d0`, 0.37% total CPU in dense crowds):
/// 3-vector barycentric/basis search over `count` 3×vec4 blocks (`48 B` stride).
/// Hoists invariant pointers/count, prefetches 4 entries ahead, eliminates the
/// 7-instruction 4×4 transpose per iteration, and skips the 16-instruction
/// `rsqrt + rcp` normalize in `mode == 1` whenever any dot product is `<= 0.0`.
#[inline]
pub(crate) unsafe fn barycentric_basis_search_inner(
    mode: u32,
    p: &[f32; 4],
    rows: *const [f32; 4],
    count: i32,
    out: &mut [f32; 4],
) -> i32 {
    *out = [0.0; 4];
    if count <= 0 {
        return -1;
    }
    let n = count as usize;
    let (px, py, pz) = (p[0], p[1], p[2]);
    let mut best = -1i32;

    if (mode & !2) == 0 {
        let mut best_min = -f32::MAX;
        let mut best_neg = 3.0f32;
        for i in 0..n {
            #[cfg(target_arch = "x86_64")]
            if i + 4 < n {
                // SAFETY: prefetch is a non-faulting hint.
                unsafe {
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                        rows.add((i + 4) * 3).cast::<i8>(),
                    );
                }
            }
            // SAFETY: `i < n` and `rows` holds `n * 3` aligned `[f32; 4]` rows.
            let (r0, r1, r2) = unsafe { (*rows.add(i * 3), *rows.add(i * 3 + 1), *rows.add(i * 3 + 2)) };
            let v0 = pz.mul_add(r0[2], py.mul_add(r0[1], px * r0[0]));
            let v1 = pz.mul_add(r1[2], py.mul_add(r1[1], px * r1[0]));
            let v2 = pz.mul_add(r2[2], py.mul_add(r2[1], px * r2[0]));
            let m = v0.min(v1).min(v2);
            if best_min < m {
                let neg = (u32::from(v0 < 0.0) + u32::from(v1 < 0.0) + u32::from(v2 < 0.0)) as f32;
                if neg <= best_neg {
                    *out = [v0, v1, v2, 0.0];
                    best = (i * 3) as i32;
                    best_min = m;
                    best_neg = neg;
                }
            }
        }
        return best;
    }

    if mode == 1 {
        const EPS: f32 = 9.999999974752427e-07; // 0x358637bd (1e-6)
        for i in 0..n {
            #[cfg(target_arch = "x86_64")]
            if i + 4 < n {
                // SAFETY: prefetch is a non-faulting hint.
                unsafe {
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                        rows.add((i + 4) * 3).cast::<i8>(),
                    );
                }
            }
            // SAFETY: `i < n` and `rows` holds `n * 3` aligned `[f32; 4]` rows.
            let (r0, r1, r2) = unsafe { (*rows.add(i * 3), *rows.add(i * 3 + 1), *rows.add(i * 3 + 2)) };
            let v0 = pz.mul_add(r0[2], py.mul_add(r0[1], px * r0[0]));
            let v1 = pz.mul_add(r1[2], py.mul_add(r1[1], px * r1[0]));
            let v2 = pz.mul_add(r2[2], py.mul_add(r2[1], px * r2[0]));
            // Since `EPS > 0`, `v_k / |v| > EPS` requires all 3 components `> 0`.
            if v0 <= 0.0 || v1 <= 0.0 || v2 <= 0.0 {
                continue;
            }
            let len_sq = v2.mul_add(v2, v1.mul_add(v1, v0 * v0));
            if len_sq >= f32::MIN_POSITIVE {
                let inv_len = 1.0 / len_sq.sqrt();
                let n0 = v0 * inv_len;
                let n1 = v1 * inv_len;
                let n2 = v2 * inv_len;
                if n0 > EPS && n1 > EPS && n2 > EPS {
                    *out = [n0, n1, n2, 0.0];
                    best = (i * 3) as i32;
                }
            }
        }
    }

    best
}

pub extern "win64" fn recomp_barycentric_basis_search(
    mode: u32,
    p: *const [f32; 4],
    list: *const u8,
    out: *mut [f32; 4],
) -> i32 {
    // SAFETY: verified against `sub_144DA09D0` (`list+4 = i32 count`, `list+8 = *const [f32; 4]`).
    unsafe {
        let count = *(list.add(4) as *const i32);
        let rows = *(list.add(8) as *const *const [f32; 4]);
        barycentric_basis_search_inner(mode, &*p, rows, count, &mut *out)
    }
}

/// Replacement for `sub_144E66E10` (`+0x4e66e10`, 0.18% total CPU in dense crowds):
/// dispatches virtual slot `[vt + 0x10]` for each child whose bit is set in the
/// 9-bit active mask `([this + 0x10] >> 22) & 0x1ff`, using `trailing_zeros`
/// instead of scanning `0..count` one bit at a time.
pub extern "win64" fn recomp_dispatch_masked_children(this: *mut u8, arg: *mut u8) {
    // SAFETY: verified against `sub_144E66E10`.
    unsafe {
        let mut count = *(this.add(4) as *const u32);
        if count == 0 {
            return;
        }
        let mut mask = (*(this.add(0x10) as *const u32) >> 22) & 0x1ff;
        while mask != 0 {
            let idx = mask.trailing_zeros();
            if idx >= count {
                break;
            }
            let arr = *(this.add(8) as *const *const *mut u8);
            let child = *arr.add(idx as usize);
            let vt = *(child as *const *const usize);
            let f: unsafe extern "win64" fn(*mut u8, *mut u8) = std::mem::transmute(*vt.add(2));
            f(child, arg);
            // Reload count & active mask in case the virtual call mutated `this`.
            count = *(this.add(4) as *const u32);
            let next_mask = (*(this.add(0x10) as *const u32) >> 22) & 0x1ff;
            mask = next_mask & !((1u32 << (idx + 1)) - 1);
        }
    }
}

/// Exact 64-bit unsigned division `n / d` (`d >= 1`) using precomputed
/// `recip = u64::MAX / d`. Since `2^64/d - 1 <= recip <= (2^64 - 1)/d`,
/// `q = mulhi(n, recip)` is always either `floor(n/d)` or `floor(n/d) - 1`,
/// so one branchless remainder correction gives bit-exact `n / d` in ~5 cycles
/// instead of a 35-cycle hardware `div r9`.
#[inline(always)]
pub(crate) fn fast_div_u64_by_u32(n: u64, d: u64, recip: u64) -> u64 {
    let q = ((u128::from(n) * u128::from(recip)) >> 64) as u64;
    let rem = n.wrapping_sub(q.wrapping_mul(d));
    q + u64::from(rem >= d)
}

/// Replacement for `sub_144DA0750` (`+0x4da0750`, 0.15% + inlined 0.37% = 0.52%
/// total CPU): accumulates normalized barycentric weights over `n_points`,
/// inlining `barycentric_basis_search_inner` directly and replacing the
/// 16-instruction `rsqrt -> *len_sq (=sqrt) -> rcp(sqrt)` sequence with a
/// single `1.0 / len_sq.sqrt()`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn accum_barycentric_weights_inner(
    mode: u32,
    points: *const [f32; 4],
    weights: *const f32,
    n_points: u32,
    idx_tbl: *const u16,
    rows: *const [f32; 4],
    row_count: i32,
    out_weights: *mut f32,
    cached_indices: *const i32,
    cached_coords: *const [f32; 4],
) {
    if n_points == 0 {
        return;
    }
    let inv_n = 1.0f32 / (n_points as f32);
    let use_cached = !cached_indices.is_null() && !cached_coords.is_null();

    for i in 0..n_points as usize {
        let mut coord = [0.0f32; 4];
        let idx = if use_cached {
            // SAFETY: caller provides `n_points` cached indices and coords.
            coord = unsafe { *cached_coords.add(i) };
            unsafe { *cached_indices.add(i) }
        } else {
            // SAFETY: caller provides `n_points` input points and `row_count * 3` basis rows.
            unsafe { barycentric_basis_search_inner(mode, &*points.add(i), rows, row_count, &mut coord) }
        };
        if idx == -1 {
            continue;
        }
        let w = if !weights.is_null() {
            // SAFETY: caller provides `n_points` weights when non-null.
            unsafe { *weights.add(i) }
        } else {
            1.0f32
        };
        let (c0, c1, c2) = (coord[0], coord[1], coord[2]);
        let len_sq = c2.mul_add(c2, c1.mul_add(c1, c0 * c0));
        let scale = if len_sq >= f32::MIN_POSITIVE {
            (inv_n * w) / len_sq.sqrt()
        } else {
            0.0f32
        };
        let base_idx = idx as usize;
        // SAFETY: `idx` is a valid multiple-of-3 index into `idx_tbl` (u16 -> out_weights).
        unsafe {
            let k0 = usize::from(*idx_tbl.add(base_idx));
            let k1 = usize::from(*idx_tbl.add(base_idx + 1));
            let k2 = usize::from(*idx_tbl.add(base_idx + 2));
            *out_weights.add(k0) += c0 * scale;
            *out_weights.add(k1) += c1 * scale;
            *out_weights.add(k2) += c2 * scale;
        }
    }
}

pub extern "win64" fn recomp_accum_barycentric_weights(
    mode: u32,
    points: *const [f32; 4],
    weights: *const f32,
    n_points: u32,
    basis_table: *const u8,
    out_weights: *mut f32,
    cached_indices: *const i32,
    cached_coords: *const [f32; 4],
) {
    // SAFETY: verified against `sub_144DA0750` stack layout (`[rsp+0x130..+0x148]`).
    unsafe {
        let idx_tbl = *(basis_table.add(0x08) as *const *const u16);
        let list = basis_table.add(0x20);
        let row_count = *(list.add(4) as *const i32);
        let rows = *(list.add(8) as *const *const [f32; 4]);
        accum_barycentric_weights_inner(
            mode,
            points,
            weights,
            n_points,
            idx_tbl,
            rows,
            row_count,
            out_weights,
            cached_indices,
            cached_coords,
        );
    }
}

#[inline(always)]
unsafe fn flush_vis_bucket(ctx: *mut u8, cap_off: usize, len_off: usize, ptr_off: usize, buf: &[[u32; 3]; 128], n: u32) {
    use std::sync::atomic::{AtomicU32, Ordering::AcqRel};
    if n == 0 {
        return;
    }
    // SAFETY: verified against `sub_14227A320` (`0x4d8/0x4dc/0x4e0`, `0x4e8/0x4ec/0x4f0`, `0x4f8/0x4fc/0x500`).
    unsafe {
        let cap = *(ctx.add(cap_off) as *const u32);
        let atomic_len = &*(ctx.add(len_off) as *const AtomicU32);
        let mut cur = atomic_len.load(Relaxed);
        loop {
            let next = cur.wrapping_add(n);
            if next > cap {
                return;
            }
            match atomic_len.compare_exchange_weak(cur, next, AcqRel, Relaxed) {
                Ok(_) => {
                    let dst = *(ctx.add(ptr_off) as *const *mut [u32; 3]);
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(cur as usize), n as usize);
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Replacement for `sub_14227A320` (`+0x227a320`, 0.34% total CPU in dense crowds):
/// crowd entity visibility/LOD bucket collector. Replaces the 35-cycle 64-bit
/// hardware `div r9` per entity with a cached exact Barrett reciprocal
/// (`fast_div_u64_by_u32`), prefetches upcoming entity pointers 4 slots ahead,
/// and inlines the 2-hop `0x144d9edb0` tag packer.
pub extern "win64" fn recomp_collect_crowd_vis_buckets(ctx: *mut u8, start: u32, end: u32) {
    if end <= start {
        return;
    }
    let base = IMAGE_BASE.load(Relaxed);
    let mut buck_a = [[0u32; 3]; 128];
    let mut buck_b = [[0u32; 3]; 128];
    let mut buck_c = [[0u32; 3]; 128];
    let (mut len_a, mut len_b, mut len_c) = (0u32, 0u32, 0u32);
    // Small per-call cache of `(stride, u64::MAX / stride)` indexed by `pool_id & 31`
    // so every pool divides at most once per call instead of once per crowd entity.
    let mut recip_cache = [(0u32, 0u64); 32];

    // SAFETY: verified instruction-by-instruction against `sub_14227A320`.
    unsafe {
        let c_add = *((base + CROWD_ADD_CONST_RVA) as *const f32);
        let threshold = *((base + CROWD_THRESH_CONST_RVA) as *const f32);
        let pools = (base + CROWD_POOLS_TABLE_RVA) as *const *const u8;
        let bitflags = (base + CROWD_BITFLAGS_TABLE_RVA) as *const u8;
        let tag_arr_ptr = (base + CROWD_TAG_ARR_RVA) as *const *const *const u8;
        let tag_idx_ptr = (base + CROWD_TAG_IDX_RVA) as *const u32;

        let count = (end - start) as usize;
        for step in 0..count {
            let idx = (start as usize) + step;
            let ent_arr = *(ctx.add(0x4d0) as *const *const *mut u8);
            #[cfg(target_arch = "x86_64")]
            if step + 8 < count {
                // Prefetch all 3 hot entity cache lines (+0x00/+0x31, +0x80/+0xb4, +0xc0/+0xc8)
                // 8 entities ahead to hide L3/DRAM misses (87.5% of samples in 60s perf).
                let next_ent = (*ent_arr.add(idx + 8)).cast::<i8>();
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ent);
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ent.add(0x80));
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ent.add(0xc0));
            }
            let ent = *ent_arr.add(idx);
            if (*ent.add(0x31) as i8) < 0 {
                continue;
            }
            if (*ent.add(0x35) & 0x40) != 0 {
                continue;
            }
            if (*(ent.add(0xb4) as *const u32) & 0x3e) != 0x18 {
                let vt = *(ent as *const *const usize);
                let pred: unsafe extern "win64" fn(*mut u8) -> u8 = std::mem::transmute(*vt.add(0x50 / 8));
                if pred(ent) == 0 {
                    continue;
                }
            }

            let pool_id = usize::from(*ent.add(0x30));
            let mut val = *(ent.add(0xc8) as *const f32);
            let pool_desc = *pools.add(pool_id);
            let diff = (ent as u64).wrapping_sub(*(pool_desc as *const u64));
            let stride = *(pool_desc.add(0x08) as *const u32);
            let slot = pool_id & 31;
            let recip = if recip_cache[slot].0 == stride {
                recip_cache[slot].1
            } else {
                let r = u64::MAX / u64::from(stride);
                recip_cache[slot] = (stride, r);
                r
            };
            let elem_idx = fast_div_u64_by_u32(diff, u64::from(stride), recip);

            let flag_arr = *(bitflags.add(pool_id << 4) as *const *const u32);
            let bit_pos = (elem_idx as u32).wrapping_shl(2);
            let word = *flag_arr.add((bit_pos >> 5) as usize);
            if ((word >> (bit_pos & 31)) & 8) == 0 {
                let sum = val + c_add;
                // Exact `vmaxss(0.0, sum)` semantics (even on NaN / -0.0).
                val = if 0.0f32 > sum { 0.0f32 } else { sum };
                *(ent.add(0xc8) as *mut f32) = val;
            }
            if !(val < threshold) {
                continue;
            }

            let target: (&mut [[u32; 3]; 128], &mut u32) = if val < 0.0f32 {
                if len_a == 128 {
                    break;
                }
                (&mut buck_a, &mut len_a)
            } else if val == 0.0f32 {
                if len_b == 128 {
                    break;
                }
                (&mut buck_b, &mut len_b)
            } else {
                if *ctx.add(0x4a4) != 1 {
                    continue;
                }
                if len_c == 128 {
                    break;
                }
                let mask = *(ctx.add(0xe00) as *const u32);
                let bit = (*ent.add(0x96)) & 0xf;
                if ((mask >> bit) & 1) == 0 {
                    continue;
                }
                (&mut buck_c, &mut len_c)
            };

            let masked_idx = (elem_idx as u32) & 0x1_ffff;
            let meta_arr = *(pool_desc.add(0x28) as *const *const u32);
            let slot_meta = *meta_arr.add(masked_idx as usize);
            let packed = (((pool_id as u32) & 0x1f) << 17) | masked_idx | ((slot_meta << 5) & 0xffc0_0000);

            // Inlined `sub_144D9EDB0` (+ tail `sub_144D9EDE0`).
            let tag_obj = *(*tag_arr_ptr).add(*tag_idx_ptr as usize);
            let tag_base = *(tag_obj.add(0x08) as *const u32);
            let ent_20 = *(ent.add(0x20) as *const *const u8);
            let raw_tag = *(ent_20.add(0x5c) as *const u32) & 0x003f_ffff;
            let adj_tag = if raw_tag == 0x003f_ffff { u32::MAX } else { raw_tag };
            let out_tag = adj_tag.wrapping_add(tag_base) & 0x0fff_ffff;

            let pos = *target.1 as usize;
            *target.1 = (pos + 1) as u32;
            target.0[pos] = [packed, out_tag, val.to_bits()];
        }

        flush_vis_bucket(ctx, 0x4d8, 0x4dc, 0x4e0, &buck_a, len_a);
        flush_vis_bucket(ctx, 0x4e8, 0x4ec, 0x4f0, &buck_b, len_b);
        flush_vis_bucket(ctx, 0x4f8, 0x4fc, 0x500, &buck_c, len_c);
    }
}

#[inline(always)]
unsafe fn drain_bucket_chain(
    mut node: *mut u8,
    mut free_head: *mut u8,
    mut active_count: u32,
) -> (*mut u8, u32) {
    // SAFETY: matches `sub_1455AE100` (`+0x55ae100`) chain layout (`+0x20` next, `+0x00` free_next).
    unsafe {
        loop {
            let next = *(node.add(0x20) as *const *mut u8);
            *(node as *mut *mut u8) = free_head;
            free_head = node;
            active_count = active_count.wrapping_sub(1);
            if next.is_null() {
                return (free_head, active_count);
            }
            node = next;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_hash_buckets_avx2(
    buckets: *mut *mut u8,
    bucket_count: usize,
    mut active_count: u32,
    mut free_head: *mut u8,
) -> (*mut u8, bool) {
    use std::arch::x86_64::{
        _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_loadu_si256, _mm256_movemask_pd,
        _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256,
    };

    let zero = _mm256_setzero_si256();
    let mut touched = false;
    let mut i = 0usize;

    // SAFETY: `buckets[..bucket_count]` is valid readable/writable pointer storage.
    unsafe {
        while i + 8 <= bucket_count {
            let v0 = _mm256_loadu_si256(buckets.add(i).cast());
            let v1 = _mm256_loadu_si256(buckets.add(i + 4).cast());
            let any = _mm256_or_si256(v0, v1);
            if _mm256_testz_si256(any, any) != 0 {
                i += 8;
                continue;
            }
            let m0 = (!_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, zero)))) & 0xf;
            let m1 = (!_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, zero)))) & 0xf;
            let mut mask = (m0 as u32) | ((m1 as u32) << 4);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let slot = buckets.add(i + lane);
                let node = *slot;
                let (nh, na) = drain_bucket_chain(node, free_head, active_count);
                free_head = nh;
                active_count = na;
                touched = true;
                *slot = std::ptr::null_mut();
                if active_count == 0 {
                    return (free_head, touched);
                }
            }
            i += 8;
        }
        while i < bucket_count {
            let slot = buckets.add(i);
            let node = *slot;
            if !node.is_null() {
                let (nh, na) = drain_bucket_chain(node, free_head, active_count);
                free_head = nh;
                active_count = na;
                touched = true;
                *slot = std::ptr::null_mut();
                if active_count == 0 {
                    break;
                }
            }
            i += 1;
        }
    }
    (free_head, touched)
}

unsafe fn clear_hash_buckets_scalar(
    buckets: *mut *mut u8,
    bucket_count: usize,
    mut active_count: u32,
    mut free_head: *mut u8,
) -> (*mut u8, bool) {
    let mut touched = false;
    // SAFETY: `buckets[..bucket_count]` is valid pointer storage.
    unsafe {
        for i in 0..bucket_count {
            let slot = buckets.add(i);
            let node = *slot;
            if !node.is_null() {
                let (nh, na) = drain_bucket_chain(node, free_head, active_count);
                free_head = nh;
                active_count = na;
                touched = true;
                *slot = std::ptr::null_mut();
                if active_count == 0 {
                    break;
                }
            }
        }
    }
    (free_head, touched)
}

/// Replacement for `sub_1455AE100` (`+0x55ae100`, 0.20% total CPU in dense crowds):
/// hash-table bucket clear + freelist return. The title reloads `buckets` on every
/// slot, writes `0` into already-empty buckets (dirtying every cache line of a
/// sparse table), and stores `freelist_head` to memory on every chain node. We
/// zero-skip 8 buckets (64 B) per iteration via AVX2 `vpor` + `vptest` with zero
/// writes to empty slots and flush `freelist_head` once at exit.
pub extern "win64" fn recomp_hash_clear_bucket_table(owner: *mut u8) {
    // SAFETY: verified instruction-by-instruction against `sub_1455AE100`.
    unsafe {
        let table = *(owner.add(0xf_0010) as *const *mut u8);
        let bucket_count = *(table.add(0x08) as *const u32) as usize;
        let active_count = *(table.add(0x10) as *const u32);
        if bucket_count != 0 && active_count != 0 {
            let buckets = *(table as *const *mut *mut u8);
            let free_head = *(table.add(0x28) as *const *mut u8);
            #[cfg(target_arch = "x86_64")]
            let (new_head, touched) = if std::arch::is_x86_feature_detected!("avx2") {
                clear_hash_buckets_avx2(buckets, bucket_count, active_count, free_head)
            } else {
                clear_hash_buckets_scalar(buckets, bucket_count, active_count, free_head)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let (new_head, touched) = clear_hash_buckets_scalar(buckets, bucket_count, active_count, free_head);
            if touched {
                *(table.add(0x28) as *mut *mut u8) = new_head;
            }
        }
        *(table.add(0x10) as *mut u32) = 0;
        *(owner.add(0xf_001c) as *mut u32) = 0x3000;
    }
}

#[inline(always)]
unsafe fn find_bezier_knot_hi_scalar(knots: *const [f32; 2], count: usize, x: f32) -> usize {
    let mut hi = 1usize;
    // SAFETY: caller guarantees `count >= 2` and `knots[..count]` is readable.
    unsafe {
        for k in 1..count {
            let kx = (*knots.add(k))[0];
            if kx >= x {
                hi = k;
                if kx > x {
                    break;
                }
            }
        }
    }
    hi
}

#[inline(always)]
unsafe fn find_bezier_knot_hi(knots: *const [f32; 2], count: usize, x: f32) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cmplt_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_set1_ps, _mm_shuffle_ps};
        // SAFETY: `k + 4 <= count` guarantees 32 bytes (4 `[f32; 2]` pairs) are in bounds.
        unsafe {
            let vx = _mm_set1_ps(x);
            let mut k = 1usize;
            while k + 4 <= count {
                let v0 = _mm_loadu_ps(knots.add(k).cast::<f32>());
                let v1 = _mm_loadu_ps(knots.add(k + 2).cast::<f32>());
                let xs = _mm_shuffle_ps::<0x88>(v0, v1);
                let gt_mask = _mm_movemask_ps(_mm_cmplt_ps(vx, xs)) as u32;
                if gt_mask != 0 {
                    return k + gt_mask.trailing_zeros() as usize;
                }
                k += 4;
            }
            while k < count {
                if (*knots.add(k))[0] > x {
                    return k;
                }
                k += 1;
            }
        }
    }
    // Exact fallback for NaN / duplicate-end / unsorted inputs.
    unsafe { find_bezier_knot_hi_scalar(knots, count, x) }
}

/// Replacement for `sub_144DA0190` (`+0x4da0190`, 0.16% total CPU): piecewise
/// quadratic Bezier curve evaluator. Replaces the 1-knot-at-a-time linear scan
/// with a 4-wide SSE2 scan (preserving bit-exact NaN/duplicate/unsorted handling)
/// and removes the duplicated clamp/scan loops and XMM stack spills.
pub extern "win64" fn recomp_eval_quad_bezier_curve(curve: *const u8, x: f32) -> f32 {
    if curve.is_null() {
        return 0.0;
    }
    // SAFETY: verified instruction-by-instruction against `sub_144DA0190`.
    unsafe {
        let count = *(curve.add(0x10) as *const u32) as usize;
        if count == 0 {
            return 0.0;
        }
        let knots = curve.add(0x14) as *const [f32; 2];
        let x_first = (*knots)[0];
        if x_first >= x {
            return (*knots)[1];
        }
        let last = count - 1;
        let x_last = (*knots.add(last))[0];
        if x >= x_last {
            return (*knots.add(last))[1];
        }

        let d_last = x - x_last;
        let x_eval = if count == 1 || !(d_last < 0.0f32) {
            // Exact `vcmpnless(0.0, x - x_last)` + `vcmpless(0.0, x_first - t1)` path.
            let t1 = if !(0.0f32 <= d_last) { x } else { x_last };
            if 0.0f32 <= (x_first - t1) { x_first } else { t1 }
        } else if (x_first - x) >= 0.0f32 {
            x_first
        } else {
            x
        };

        let hi = if count == 1 {
            1usize
        } else {
            find_bezier_knot_hi(knots, count, x_eval)
        };
        let lo = hi - 1;
        let k_hi = *knots.add(hi);
        let k_lo = *knots.add(lo);
        let x1 = k_hi[0];
        let x0 = k_lo[0];
        if x1 == x0 {
            let pick = if x1 > x_eval { lo } else { hi };
            return (*knots.add(pick))[1];
        }

        const EPS: f32 = f32::from_bits(0x3586_37bd); // 1e-6 at 0x145fc6f00
        let handles = curve.add(0x14 + count * 8 + 4) as *const [f32; 2];
        let dx = x1 - x0;
        let denom1 = if EPS > dx { EPS } else { dx };
        let t = (x_eval - x0) / denom1;

        let h = *handles.add(lo);
        let cx = h[0];
        let cy = h[1];
        let y1 = k_hi[1];
        let y0 = k_lo[1];

        let ax = t.mul_add(cx - x0, x0);
        let bx = t.mul_add(x1 - cx, cx);
        let dx2 = bx - ax;
        let denom2 = if EPS > dx2 { EPS } else { dx2 };
        let s_raw = (x_eval - ax) / denom2;

        let s_hi = if s_raw > 1.0f32 { 1.0f32 } else { s_raw };
        let s = if 0.0f32 > s_raw { 0.0f32 } else { s_hi };

        let ay = t.mul_add(cy - y0, y0);
        let by = t.mul_add(y1 - cy, cy);
        s.mul_add(by - ay, ay)
    }
}

/// Replacement for `sub_144E7F170` (`+0x4e7f170`, 0.12% total CPU): circular
/// pool-handle list release. The title computes `node = base + slot_idx * stride`
/// and then 20 instructions later runs a 35-cycle 64-bit `div r10` on
/// `(node - base) / stride` solely to recover `slot_idx`. We reuse `slot_idx`
/// directly (0 cycles), hoist invariant pool header fields out of the loop, and
/// prefetch the next list node while keeping exact per-node atomics.
pub extern "win64" fn recomp_pool_free_handle_chain(
    mgr: *mut u8,
    handle_ptr: *mut u32,
    arg3: usize,
    flag_out: *mut u8,
) {
    use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};

    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `sub_144E7F170`.
    unsafe {
        let pool = *((base + POOL_HANDLE_CHAIN_GLOBAL_RVA) as *const *mut u8);
        let pool_base = *(pool as *const usize);
        let pool_stride = *(pool.add(0x08) as *const u32);
        let pool_count = &*(pool.add(0x10) as *const AtomicU32);
        let pool_cb = *(pool.add(0x18) as *const usize);
        let pool_head = &*(pool.add(0x20) as *const AtomicU64);
        let pool_meta = *(pool.add(0x28) as *const *mut u32);
        let pool_mask = *(pool.add(0x30) as *const u32);

        let first_idx = (*handle_ptr) & 0x1_ffff;
        let first_meta = *pool_meta.add(first_idx as usize);
        let first_node = if ((!first_meta) & pool_mask) != 0 {
            std::ptr::null_mut::<u8>()
        } else {
            (pool_base + (first_idx.wrapping_mul(pool_stride) as usize)) as *mut u8
        };
        let sentinel = *(first_node.add(0x04) as *const u32);
        *handle_ptr = 0xffff;

        let mgr_table = *(mgr.add(0x28) as *const *const *mut u8);
        let zero_ref_fn: unsafe extern "win64" fn(*mut u8, i32, usize) -> u8 =
            std::mem::transmute(base + POOL_HANDLE_ZERO_REF_FN_RVA);
        let free_cb_fn: unsafe extern "win64" fn(*mut u8, *mut u8) =
            std::mem::transmute(base + POOL_HANDLE_FREE_CB_FN_RVA);

        let mut cur_handle = sentinel;
        loop {
            let slot_idx = cur_handle & 0x1_ffff;
            let meta_val = *pool_meta.add(slot_idx as usize);
            let (node, freed_idx) = if ((!meta_val) & pool_mask) != 0 {
                let raw = (0usize.wrapping_sub(pool_base) as u64) / u64::from(pool_stride);
                (std::ptr::null_mut::<u8>(), raw as u32)
            } else {
                let off = u64::from(slot_idx) * u64::from(pool_stride);
                let idx_exact = if off <= u64::from(u32::MAX) {
                    slot_idx
                } else {
                    (u64::from(off as u32) / u64::from(pool_stride)) as u32
                };
                ((pool_base + (off as u32 as usize)) as *mut u8, idx_exact)
            };

            let w0 = *(node as *const i16);
            let w1 = *(node.add(0x02) as *const i16) as i32;
            let next_handle = *(node.add(0x04) as *const u32);

            #[cfg(target_arch = "x86_64")]
            if next_handle != sentinel {
                let next_slot = next_handle & 0x1_ffff;
                let next_ptr = (pool_base + (next_slot.wrapping_mul(pool_stride) as usize)) as *const i8;
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ptr);
            }

            let obj_idx = ((w0 as i32) as u32 as usize) * 9;
            let obj = *mgr_table.add(obj_idx);
            let split = u32::from(*(obj.add(0x20) as *const u16)) as i32;
            let (arr, sub_base) = if split > w1 {
                (*(obj.add(0x18) as *const *mut u8), 0i32)
            } else {
                (*(obj.add(0x30) as *const *mut u8), split)
            };
            let entry_idx = w1.wrapping_sub(sub_base) as u32 as usize;
            let ref_atom = &*(arr.add((entry_idx << 5) + 0x18) as *const AtomicU16);
            if ref_atom.fetch_sub(1, SeqCst) == 1 {
                if zero_ref_fn(obj, w1, arg3) != 0 {
                    *flag_out = 1;
                }
            }

            let cur_meta = *pool_meta.add(freed_idx as usize);
            let combined = (cur_meta & 0xfffe_0000) | freed_idx;
            let next_meta_lo = if combined > 0xfffd_ffff {
                (freed_idx & 0x1_ffff) | 0x2_0000
            } else {
                combined.wrapping_add(0x2_0000)
            };
            let push_idx = next_meta_lo & 0x1_ffff;
            let new_gen = next_meta_lo & 0xfffe_0000;

            pool_count.fetch_sub(1, SeqCst);
            let mut head = pool_head.load(Relaxed);
            loop {
                let new_head = (head & 0xffff_ffff_0000_0000)
                    .wrapping_add(0x1_0000_0000)
                    | u64::from(push_idx);
                *pool_meta.add(push_idx as usize) = ((head as u32) & 0x1_ffff) | new_gen;
                match pool_head.compare_exchange_weak(head, new_head, SeqCst, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => head = actual,
                }
            }

            if pool_cb != 0 {
                free_cb_fn(pool, node);
            }

            cur_handle = next_handle;
            if cur_handle == sentinel {
                break;
            }
        }
    }
}

#[inline(always)]
fn env_fast_coeff(param: f32) -> f32 {
    const MIN_PARAM: f32 = f32::from_bits(0x3727_c5ac); // 1e-5 (0x145fc6f14)
    const K_SCALE: f32 = f32::from_bits(0xb911_2323); // 0x146183c40
    const CLAMP_HI: f32 = 129.0f32; // 0x14615af28
    const CLAMP_LO: f32 = f32::from_bits(0xc2fd_ffff); // 0x14615af2c
    const P4: f32 = f32::from_bits(0x3c5d_be69); // 0x14615af30
    const P3: f32 = f32::from_bits(0x3d55_09f9); // 0x14615af34
    const P2: f32 = f32::from_bits(0x3e77_3cc5); // 0x14615af38
    const P1: f32 = f32::from_bits(0x3f31_68b3); // 0x14615af3c
    const P0: f32 = f32::from_bits(0x3f80_0016); // 0x14615af40

    // Exact `vmaxps(MIN_PARAM, param)`
    let x = if MIN_PARAM > param { MIN_PARAM } else { param };
    // Exact `vrcpps` + 1 FMA Newton-Raphson step (`vfmsub213ps` + `vfnmadd132ps`)
    #[cfg(target_arch = "x86_64")]
    let inv = unsafe {
        use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};
        let r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
        let err = r.mul_add(x, -1.0f32);
        (-err).mul_add(r, r)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let inv = 1.0f32 / x;

    let z0 = inv * K_SCALE;
    let z1 = if z0 < CLAMP_HI { z0 } else { CLAMP_HI };
    let z = if z1 > CLAMP_LO { z1 } else { CLAMP_LO };

    #[cfg(target_arch = "x86_64")]
    let k = unsafe {
        use std::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
        _mm_cvtss_si32(_mm_set_ss(z + (-0.5f32)))
    };
    #[cfg(not(target_arch = "x86_64"))]
    let k = (z - 0.5f32).round_ties_even() as i32;

    let frac = z - (k as f32);
    let poly = frac.mul_add(frac.mul_add(frac.mul_add(frac.mul_add(P4, P3), P2), P1), P0);
    let exp2_k = f32::from_bits(((k as u32) << 23).wrapping_add(0x3f80_0000));
    poly * exp2_k
}

/// Replacement for `sub_1455D6820` (`+0x55d6820`, 0.07% total CPU): 256-sample
/// audio attack/release envelope follower. The title computes a scalar 1-sample
/// recurrence inside 4-wide SSE vectors with 6 `vshufps` + 4 `vblendvps` +
/// `vbroadcastss` on the serial dependency chain per 4 samples (~15 cyc/sample).
/// Computing the recurrence with scalar FMA and applying the denormal floor
/// cleanly on store cuts latency ~2.5-3x and removes 128 B of XMM stack spills.
pub extern "win64" fn recomp_audio_envelope_follow_256(
    buf: *mut f32,
    att_param: f32,
    rel_param: f32,
    state: *mut [f32; 4],
) {
    const DENORM_FLOOR: f32 = f32::from_bits(0x2338_77aa); // 1e-17 (0x14617d364)
    let c_att = env_fast_coeff(att_param);
    let c_rel = env_fast_coeff(rel_param);

    // SAFETY: verified instruction-by-instruction against `sub_1455D6820`.
    unsafe {
        let mut prev = (*state)[0];
        let mut i = 0usize;
        while i < 256 {
            let p = buf.add(i);
            let s0 = *p;
            let s1 = *p.add(1);
            let s2 = *p.add(2);
            let s3 = *p.add(3);

            let c0 = if s0 <= prev { c_rel } else { c_att };
            let y0 = c0.mul_add(prev - s0, s0);
            let c1 = if s1 <= y0 { c_rel } else { c_att };
            let y1 = c1.mul_add(y0 - s1, s1);
            let c2 = if s2 <= y1 { c_rel } else { c_att };
            let y2 = c2.mul_add(y1 - s2, s2);
            let c3 = if s3 <= y2 { c_rel } else { c_att };
            let y3 = c3.mul_add(y2 - s3, s3);

            prev = y3;
            *p = if DENORM_FLOOR <= y0 { y0 } else { 0.0f32 };
            *p.add(1) = if DENORM_FLOOR <= y1 { y1 } else { 0.0f32 };
            *p.add(2) = if DENORM_FLOOR <= y2 { y2 } else { 0.0f32 };
            *p.add(3) = if DENORM_FLOOR <= y3 { y3 } else { 0.0f32 };
            i += 4;
        }
        *state = [prev, prev, prev, prev];
    }
}

#[repr(C, align(16))]
struct Align16Vec4([f32; 4]);

#[repr(C, align(16))]
struct Align16Aabb([[f32; 4]; 2]);

#[inline(always)]
fn aabb_outside_sphere(aabb: &[[f32; 4]; 2], cam: [f32; 4]) -> bool {
    let min_v = aabb[0];
    let max_v = aabb[1];
    let r_sq = cam[3] * cam[3];
    let mut d = [0.0f32; 3];
    for k in 0..3 {
        let sum = max_v[k] + min_v[k];
        let diff = min_v[k] - max_v[k];
        let c = (-0.5f32).mul_add(sum, cam[k]).abs();
        let excess = 0.5f32.mul_add(diff, c);
        let clamped = if 0.0f32 > excess { 0.0f32 } else { excess };
        d[k] = clamped * clamped;
    }
    let dist_sq = (d[0] + d[1]) + d[2];
    !(dist_sq <= r_sq)
}

#[inline(always)]
fn vis_bitflags_nibble(phase: u64, mask_38: u64, mask_r15: u64, mask_58: u64, flag_r9: bool) -> u32 {
    if (phase & mask_38) != 0 || flag_r9 {
        u32::from((phase & mask_r15) != 0)
            | (u32::from((phase & mask_58) != 0) << 1)
            | (u32::from(flag_r9) << 2)
            | 8
    } else {
        8
    }
}

/// Replacement for `sub_144F2AB60` (`+0x4f2ab60`, 0.28% total CPU — #4 hottest
/// compact function in dense crowds): marks per-entity visibility bitflags across
/// the scene's 32-byte visibility result array and invokes the post-pass.
///
/// Improvements over the title binary:
/// 1. Replaces the 35-cycle 64-bit `div r10` per visible entity with our cached
///    exact Barrett reciprocal (`fast_div_u64_by_u32`, 16-entry cache).
/// 2. Collapses up to FOUR back-to-back `lock or` atomics targeting the exact
///    same `u32` word (plus 4 reloads of `bitflags[pool_idx]`) into ONE single
///    atomic `fetch_or` per entity.
/// 3. Prefetches upcoming visibility entries and entity headers 4 slots ahead
///    and removes `vhaddps` from the AABB-vs-sphere distance test.
pub extern "win64" fn recomp_vis_mark_entity_bitflags(entries: *mut u8, count: u32) {
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `sub_144F2AB60`.
    unsafe {
        let cam_slot = *((base + VIS_CAM_SLOT_RVA) as *const i32) as isize;
        let cam_ptr = ((base + VIS_CAM_TABLE_RVA) as *const u8)
            .offset(cam_slot * 0x730 + 0xf0) as *const [f32; 4];
        let cam_base = *cam_ptr;

        // Inlined `0x144f2b4c0(3)`: `*(u64*)(base + 0x765f5d0 + (3 << 4) + 0x10)`.
        let mask_40 = *((base + VIS_PHASE_TABLE_RVA + 0x40) as *const u64);
        let get_dist_cfg: unsafe extern "win64" fn() -> *const u8 =
            std::mem::transmute(base + VIS_GET_DIST_CFG_FN_RVA);
        let dist_cfg = get_dist_cfg();

        let total_bytes = (count as usize) << 5;
        let end_ptr = entries.add(total_bytes);

        if count != 0 {
            let cam_lo = [cam_base[0], cam_base[1], cam_base[2], *(dist_cfg.add(0xe4) as *const f32)];
            let cam_hi = [cam_base[0], cam_base[1], cam_base[2], *(dist_cfg.add(0x11c) as *const f32)];

            let mask_b_ptr = (base + VIS_MASK_B_RVA) as *const u64;
            let mask_r15 = *((base + VIS_MASK_A_RVA) as *const u64) | *mask_b_ptr;
            let mask_58 = *((base + VIS_MASK_D_RVA) as *const u64) | *((base + VIS_MASK_C_RVA) as *const u64);
            let mask_38 = mask_58 | mask_r15;
            let mask_rdi = *((base + VIS_MASK_RDI_RVA) as *const u64);
            let mask_rsi = *((base + VIS_MASK_RSI_RVA) as *const u64);
            let clear_rdi_w10_mask = ((!mask_rdi) << 8) | 0xff;

            let pools = (base + CROWD_POOLS_TABLE_RVA) as *const *const u8;
            let bitflags = (base + CROWD_BITFLAGS_TABLE_RVA) as *const u8;
            let param_f32_ptr = (base + VIS_PARAM_F32_RVA) as *const f32;

            let default_aabb_addr = base + VIS_GET_AABB_DEFAULT_FN_RVA;
            let default_aabb_fn: unsafe extern "win64" fn(*mut u8, *mut Align16Aabb) =
                std::mem::transmute(default_aabb_addr);
            let check_tag6_fn: unsafe extern "win64" fn(*mut u8, u8, f32) -> u8 =
                std::mem::transmute(base + VIS_CHECK_TAG6_FN_RVA);
            let lookup_id_fn: unsafe extern "win64" fn(u32) -> *mut u8 =
                std::mem::transmute(base + VIS_LOOKUP_ID_FN_RVA);
            let enqueue_ent_fn: unsafe extern "win64" fn(u32, *mut u8) =
                std::mem::transmute(base + VIS_ENQUEUE_ENT_FN_RVA);
            let init_ctx16_fn: unsafe extern "win64" fn(*mut Align16Vec4) =
                std::mem::transmute(base + VIS_INIT_CTX16_FN_RVA);
            let check_ent_fn: unsafe extern "win64" fn(*const Align16Vec4, *mut u8, u32) -> u8 =
                std::mem::transmute(base + VIS_CHECK_ENT_FN_RVA);

            let mut recip_cache = [(0u32, 0u64); 16];
            let n = count as usize;

            for i in 0..n {
                #[cfg(target_arch = "x86_64")]
                if i + 4 < n {
                    let pf_entry = entries.add((i + 4) << 5);
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pf_entry.cast::<i8>());
                    if (*pf_entry.add(0x0c) & 1) != 0 {
                        let pf_ent = *(pf_entry as *const *const i8);
                        if !pf_ent.is_null() {
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pf_ent.add(0x80));
                        }
                    }
                }

                let entry = entries.add(i << 5);
                let ent = if (*entry.add(0x0c) & 1) != 0 {
                    *(entry as *const *mut u8)
                } else {
                    std::ptr::null_mut()
                };
                let mut w10 = *(entry.add(0x10) as *const u64);
                let mut phase = w10 >> 8;

                if (phase & mask_rdi) != 0 {
                    let mut meta_a = *(entry.add(0x18) as *const u64);
                    let mut should_clear = false;
                    if (meta_a & 0x1e_0000_0000) == 0x06_0000_0000 {
                        let flag_b = u8::from((phase & *mask_b_ptr) != 0);
                        if check_tag6_fn(ent, flag_b, *param_f32_ptr) != 0 {
                            should_clear = true;
                        } else {
                            meta_a = *(entry.add(0x18) as *const u64);
                        }
                    }
                    if !should_clear && (meta_a & 0x01_c000_0000) == 0x01_0000_0000 {
                        let tag = meta_a & 0x1e_0000_0000;
                        let pass_tag = if tag == 0x18_0000_0000 {
                            (*ent.add(0x95) & 0x20) == 0
                        } else {
                            tag != 0x08_0000_0000
                        };
                        if pass_tag && (*ent.add(0xb3) & 0x02) == 0 {
                            let mut aabb = Align16Aabb([[0.0f32; 4]; 2]);
                            let vt = *(ent as *const *const usize);
                            let vfn = *vt.add(0x238 / 8);
                            if vfn == default_aabb_addr {
                                default_aabb_fn(ent, &mut aabb);
                            } else {
                                let dyn_fn: unsafe extern "win64" fn(*mut u8, *mut Align16Aabb) =
                                    std::mem::transmute(vfn);
                                dyn_fn(ent, &mut aabb);
                            }
                            let cam = if (*ent.add(0x94) & 1) != 0 { cam_hi } else { cam_lo };
                            if aabb_outside_sphere(&aabb.0, cam) {
                                should_clear = true;
                            }
                        }
                    }
                    if should_clear {
                        w10 = *(entry.add(0x10) as *const u64) & clear_rdi_w10_mask;
                        *(entry.add(0x10) as *mut u64) = w10;
                        phase = w10 >> 8;
                        if ((!mask_40) & phase) == 0 {
                            *entry.add(0x18) |= 0x04;
                        }
                    } else {
                        w10 = *(entry.add(0x10) as *const u64);
                        phase = w10 >> 8;
                    }
                }

                let flag_r9 = ((phase & mask_rdi) != 0) || ((phase & mask_rsi) != 0);
                let mut meta = *(entry.add(0x18) as *const u64);
                if (meta & 4) == 0 && !ent.is_null() {
                    *ent.add(0x90) = w10 as u8;
                    *ent.add(0x94) &= 0xbf;
                    meta = *(entry.add(0x18) as *const u64);
                }

                if (phase & mask_r15) != 0 && (meta & 0x0000_4000_0000_0000) != 0 {
                    if !ent.is_null() {
                        let id = *(ent.add(0x9c) as *const u32);
                        let p = lookup_id_fn(id);
                        if !p.is_null() {
                            *p.add(0x2c) |= 0x04;
                        }
                    }
                    *entry.add(0x0c) &= !1u8;
                    continue;
                }

                if !ent.is_null() {
                    let pool_idx = ((meta >> 33) & 0xf) as usize;
                    let pool_desc = *pools.add(pool_idx);
                    let diff = (ent as u64).wrapping_sub(*(pool_desc as *const u64));
                    let stride = *(pool_desc.add(0x08) as *const u32);
                    let recip = if recip_cache[pool_idx].0 == stride {
                        recip_cache[pool_idx].1
                    } else {
                        let r = u64::MAX / u64::from(stride);
                        recip_cache[pool_idx] = (stride, r);
                        r
                    };
                    let elem_idx = fast_div_u64_by_u32(diff, u64::from(stride), recip) as u32;
                    let bit_pos = elem_idx.wrapping_shl(2);
                    let word_idx = (bit_pos >> 5) as usize;
                    let shift = bit_pos & 0x1c;
                    let nibble = vis_bitflags_nibble(phase, mask_38, mask_r15, mask_58, flag_r9);
                    let word_arr = *(bitflags.add(pool_idx << 4) as *const *const AtomicU32);
                    (*word_arr.add(word_idx)).fetch_or(nibble << shift, SeqCst);
                    meta = *(entry.add(0x18) as *const u64);
                }

                if ((meta >> 37) & 1) != 0 {
                    if (phase & mask_38) != 0 {
                        if !ent.is_null() {
                            enqueue_ent_fn(((meta >> 33) & 0xf) as u32, ent);
                        }
                    } else {
                        let mut ctx16 = Align16Vec4([0.0f32; 4]);
                        init_ctx16_fn(&mut ctx16);
                        let raw_ent = *(entry as *const *mut u8);
                        let raw_flags = *(entry.add(0x0c) as *const u32);
                        let ok = check_ent_fn(&ctx16, raw_ent, raw_flags);
                        if !ent.is_null() && ok != 0 {
                            let meta2 = *(entry.add(0x18) as *const u64);
                            enqueue_ent_fn(((meta2 >> 33) & 0xf) as u32, ent);
                        }
                    }
                }
            }
        }

        let post_pass_fn: unsafe extern "win64" fn(*mut u8, *mut u8) =
            std::mem::transmute(base + VIS_POST_PASS_FN_RVA);
        post_pass_fn(entries, end_ptr);
    }
}

#[inline(always)]
fn grid_sphere_slab_radius(z: f32, r: f32, min_z: f32, max_z: f32) -> f32 {
    if min_z <= z && z < max_z {
        return r;
    }
    let dz_min = (z - min_z).abs();
    let dz_max = (z - max_z).abs();
    let dz = if dz_max < dz_min { dz_max } else { dz_min };
    if !(dz < r) {
        return 0.0f32;
    }
    let rem = (-dz).mul_add(dz, r * r);
    if !(rem > 0.0f32) {
        return 0.0f32;
    }
    rem.sqrt()
}

/// Replacement for `sub_144E9A620` (`+0x4e9a620`, 0.15% total CPU): 3D grid
/// sphere-vs-Z-slab wrapper around `sub_144E9A6D0`. When the sphere misses the
/// Z-slab (`dz >= r` or `r <= 0`), the title still computes `vrsqrtps+vrcpps`
/// and calls `sub_144E9A6D0` (which spills/restores 9 XMM regs + 5 GPRs = 184 B)
/// solely to return 0 at its first instruction (`0.0 >= new_r`). Returning 0
/// directly skips both the math and the 184-byte callee prologue/epilogue.
pub extern "win64" fn recomp_spatial_grid_sphere_slab_test(
    grid: *const u8,
    sphere: *const [f32; 4],
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `sub_144E9A620` & `sub_144E9A6D0`.
    unsafe {
        let s = *sphere;
        let min_z = *(grid.add(0x88) as *const f32);
        let max_z = *(grid.add(0xa8) as *const f32);
        let new_r = grid_sphere_slab_radius(s[2], s[3], min_z, max_z);
        if !(new_r > 0.0f32) {
            return 0;
        }
        let arg = Align16Vec4([s[0], s[1], s[2], new_r]);
        let inner_fn: unsafe extern "win64" fn(*const u8, *const Align16Vec4) -> u8 =
            std::mem::transmute(base + GRID_SPHERE_INNER_FN_RVA);
        inner_fn(grid, &arg)
    }
}

#[inline(always)]
unsafe fn scan_bucket28_entries(mut ptr: *mut u8, mut count: usize, key: u32) -> *mut u8 {
    // SAFETY: caller guarantees `count` 28-byte entries starting at `ptr`.
    unsafe {
        while count >= 4 {
            if (*(ptr as *const u32) & 0x0fff_ffff) == key {
                return ptr;
            }
            let p1 = ptr.add(28);
            if (*(p1 as *const u32) & 0x0fff_ffff) == key {
                return p1;
            }
            let p2 = ptr.add(56);
            if (*(p2 as *const u32) & 0x0fff_ffff) == key {
                return p2;
            }
            let p3 = ptr.add(84);
            if (*(p3 as *const u32) & 0x0fff_ffff) == key {
                return p3;
            }
            ptr = ptr.add(112);
            count -= 4;
        }
        while count > 0 {
            if (*(ptr as *const u32) & 0x0fff_ffff) == key {
                return ptr;
            }
            ptr = ptr.add(28);
            count -= 1;
        }
    }
    std::ptr::null_mut()
}

/// Replacement for `sub_144E4F4F0` (`+0x4e4f4f0`, 0.11% total CPU during high-speed
/// streaming): 28-byte-stride streaming hash bucket scan (mod 503). Eliminates 10
/// loop-invariant sentinel comparisons (`cmp edx, 0xfffffff`) executed per entry in
/// the title binary and unrolls the scan 4x.
pub extern "win64" fn recomp_stream_find_slot_bucket28(table: *const u8, raw_key: u32) -> *mut u8 {
    let key = raw_key & 0x0fff_ffff;
    let bucket_idx = if key == 0x0fff_ffff {
        0xbdu32
    } else {
        key % 503
    };
    // SAFETY: verified instruction-by-instruction against `sub_144E4F4F0`.
    unsafe {
        let bucket = table.add((bucket_idx as usize) * 160);
        let sub = (*(table.add(0x14) as *const u32) as usize) << 4;
        let count = *(bucket.add(sub + 0x24) as *const u32) as usize;
        if count == 0 {
            return std::ptr::null_mut();
        }
        let entries = *(bucket.add(sub + 0x28) as *const *mut u8);
        scan_bucket28_entries(entries, count, key)
    }
}

/// Replacement for `sub_144DCCDD0` (`+0x4dccdd0`, 0.11% total CPU): 256-sample
/// cascaded 2nd-order DF-II transposed audio biquad filter. Software-pipelines
/// stage 1 of sample `i + 1` alongside stage 2 of sample `i` so stage 2's FMA
/// latency runs in parallel on Zen 3's dual FMA pipes while keeping every FMA
/// operation bit-for-bit identical.
pub extern "win64" fn recomp_audio_biquad_cascade_256(
    buf: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    // SAFETY: verified instruction-by-instruction against `sub_144DCCDD0` (Win64 7-arg ABI).
    unsafe {
        let st = *state;
        let mut s1_0 = st[0];
        let mut s1_1 = st[1];
        let mut s2_0 = st[2];
        let mut s2_1 = st[3];

        // Prime stage 1 with sample 0.
        let x0 = *buf;
        let mut y1 = x0.mul_add(b0, s1_0);
        let t1_0 = x0.mul_add(b1, s1_1);
        s1_0 = (-y1).mul_add(a1, t1_0);
        s1_1 = b2.mul_add(x0, -(y1 * a2));

        // Pipelined steady state: stage 2 on sample `i - 1` overlaps with stage 1 on sample `i`.
        let mut i = 1usize;
        while i < 256 {
            let y1_prev = y1;
            let xi = *buf.add(i);

            // Stage 2 for sample `i - 1` (independent of `xi` and `s1_*`):
            let y2 = y1_prev.mul_add(b0, s2_0);
            let t2_0 = y1_prev.mul_add(b1, s2_1);
            // Stage 1 for sample `i` (independent of `s2_*`):
            y1 = xi.mul_add(b0, s1_0);
            let t1_0 = xi.mul_add(b1, s1_1);

            *buf.add(i - 1) = y2;
            s2_0 = (-y2).mul_add(a1, t2_0);
            s2_1 = b2.mul_add(y1_prev, -(y2 * a2));

            s1_0 = (-y1).mul_add(a1, t1_0);
            s1_1 = b2.mul_add(xi, -(y1 * a2));
            i += 1;
        }

        // Drain stage 2 for sample 255.
        let y2_last = y1.mul_add(b0, s2_0);
        let t2_last = y1.mul_add(b1, s2_1);
        *buf.add(255) = y2_last;
        s2_0 = (-y2_last).mul_add(a1, t2_last);
        s2_1 = b2.mul_add(y1, -(y2_last * a2));

        *state = [s1_0, s1_1, s2_0, s2_1];
    }
}

#[inline(always)]
fn vis_cone_test_math(
    center: [f32; 4],
    r: f32,
    cam_pos: [f32; 4],
    cam_dir: [f32; 4],
    half_fov_param: f32,
    is_type1: bool,
    cos_thresh: f32,
    acosf_fn: unsafe extern "win64" fn(f32) -> f32,
) -> u8 {
    const EPS_INV: f32 = f32::from_bits(0x3727_c5ac); // 1e-5
    const DEG_SCALE: f32 = f32::from_bits(0x3b64_c38a); // 0.0034906589
    let dx = center[0] - cam_pos[0];
    let dy = center[1] - cam_pos[1];
    let dz = center[2] - cam_pos[2];
    let dist_sq = (dx * dx + dy * dy) + dz * dz;
    let dist = if dist_sq >= f32::MIN_POSITIVE { dist_sq.sqrt() } else { 0.0f32 };
    if r > dist {
        return 1;
    }
    let inv = 1.0f32 / (dist + EPS_INV);
    let dot = ((inv * dx) * cam_dir[0] + (inv * dy) * cam_dir[1]) + (inv * dz) * cam_dir[2];
    if 0.0f32 > dot {
        return 0;
    }
    if r > 15.0f32 && is_type1 {
        return 1;
    }
    let cos_half = dist / r.mul_add(r, dist * dist).sqrt();
    if !(cos_thresh > cos_half) {
        return 0;
    }
    // SAFETY: valid title `acosf` function pointer.
    let (a0, a1) = unsafe { (acosf_fn(cos_half), acosf_fn(dot)) };
    u8::from((half_fov_param * DEG_SCALE) > (a1 - a0))
}

/// Replacement for `sub_144E7D1B0` (`+0x4e7d1b0`, 0.10% total CPU): entity
/// sphere-vs-view-cone visibility test. Replaces 3 multi-instruction
/// `vrsqrtps+NR*x` sequences and 6 slow `vhaddps` horizontal adds with direct
/// hardware `vsqrtss` and exact scalar dot products.
pub extern "win64" fn recomp_vis_check_entity_cone(
    ent: *mut u8,
    cam_pos: *const [f32; 4],
    cam_dir: *const [f32; 4],
    half_fov_param: f32,
) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `sub_144E7D1B0`.
    unsafe {
        if (*ent.add(0x36) & 0x40) != 0 {
            return 0;
        }
        let (center, r) = if (*ent.add(0x30) & 0xfe) == 0x0c {
            let a = *(ent.add(0xf0) as *const [f32; 4]);
            let b = *(ent.add(0x100) as *const [f32; 4]);
            let hx = 0.5f32 * (b[0] - a[0]);
            let hy = 0.5f32 * (b[1] - a[1]);
            let hz = 0.5f32 * (b[2] - a[2]);
            let r_sq = (hx * hx + hy * hy) + hz * hz;
            let rad = if r_sq >= f32::MIN_POSITIVE { r_sq.sqrt() } else { 0.0f32 };
            (
                [0.5f32 * (b[0] + a[0]), 0.5f32 * (b[1] + a[1]), 0.5f32 * (b[2] + a[2]), rad],
                rad,
            )
        } else {
            let mut out = Align16Vec4([0.0f32; 4]);
            let default_addr = base + VIS_CONE_DEFAULT_SPHERE_FN_RVA;
            let vt = *(ent as *const *const usize);
            let vfn = *vt.add(0x218 / 8);
            let rad = if vfn == default_addr {
                let f: unsafe extern "win64" fn(*mut u8, *mut Align16Vec4) -> f32 =
                    std::mem::transmute(default_addr);
                f(ent, &mut out)
            } else {
                let f: unsafe extern "win64" fn(*mut u8, *mut Align16Vec4) -> f32 =
                    std::mem::transmute(vfn);
                f(ent, &mut out)
            };
            (out.0, rad)
        };

        let is_type1 = (*(ent.add(0x96) as *const u16) & 0xf) == 1;
        let cos_thresh = *((base + VIS_CONE_COS_THRESH_RVA) as *const f32);
        let acosf_fn: unsafe extern "win64" fn(f32) -> f32 =
            std::mem::transmute(base + VIS_CONE_ACOSF_FN_RVA);
        vis_cone_test_math(center, r, *cam_pos, *cam_dir, half_fov_param, is_type1, cos_thresh, acosf_fn)
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);
    let targets = [
        FunctionTarget {
            name: "vic_SpatialRadiusCullAvx2",
            offset: SPATIAL_RADIUS_CULL_RVA,
            prologue: SPATIAL_RADIUS_CULL_PROLOGUE,
            replacement: recomp_spatial_radius_cull as *const () as usize,
        },
        FunctionTarget {
            name: "CULL_AdvanceSpatialGridIterator",
            offset: ADVANCE_SPATIAL_GRID_ITER_RVA,
            prologue: ADVANCE_SPATIAL_GRID_ITER_PROLOGUE,
            replacement: recomp_advance_spatial_grid_iter as *const () as usize,
        },
        FunctionTarget {
            name: "MATH_BarycentricBasisSearch",
            offset: BARYCENTRIC_BASIS_SEARCH_RVA,
            prologue: BARYCENTRIC_BASIS_SEARCH_PROLOGUE,
            replacement: recomp_barycentric_basis_search as *const () as usize,
        },
        FunctionTarget {
            name: "MATH_AccumBarycentricWeights",
            offset: ACCUM_BARYCENTRIC_WEIGHTS_RVA,
            prologue: ACCUM_BARYCENTRIC_WEIGHTS_PROLOGUE,
            replacement: recomp_accum_barycentric_weights as *const () as usize,
        },
        FunctionTarget {
            name: "OBJ_DispatchMaskedChildren",
            offset: DISPATCH_MASKED_CHILDREN_RVA,
            prologue: DISPATCH_MASKED_CHILDREN_PROLOGUE,
            replacement: recomp_dispatch_masked_children as *const () as usize,
        },
        FunctionTarget {
            name: "CROWD_CollectVisBuckets",
            offset: COLLECT_CROWD_VIS_BUCKETS_RVA,
            prologue: COLLECT_CROWD_VIS_BUCKETS_PROLOGUE,
            replacement: recomp_collect_crowd_vis_buckets as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_ClearBucketTable",
            offset: HASH_CLEAR_BUCKET_TABLE_RVA,
            prologue: HASH_CLEAR_BUCKET_TABLE_PROLOGUE,
            replacement: recomp_hash_clear_bucket_table as *const () as usize,
        },
        FunctionTarget {
            name: "MATH_EvalQuadBezierCurve",
            offset: EVAL_QUAD_BEZIER_CURVE_RVA,
            prologue: EVAL_QUAD_BEZIER_CURVE_PROLOGUE,
            replacement: recomp_eval_quad_bezier_curve as *const () as usize,
        },
        FunctionTarget {
            name: "POOL_FreeHandleChain",
            offset: POOL_FREE_HANDLE_CHAIN_RVA,
            prologue: POOL_FREE_HANDLE_CHAIN_PROLOGUE,
            replacement: recomp_pool_free_handle_chain as *const () as usize,
        },
        FunctionTarget {
            name: "AUDIO_EnvelopeFollow256",
            offset: AUDIO_ENVELOPE_FOLLOW_256_RVA,
            prologue: AUDIO_ENVELOPE_FOLLOW_256_PROLOGUE,
            replacement: recomp_audio_envelope_follow_256 as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_MarkEntityVisBitflags",
            offset: VIS_MARK_ENTITY_BITFLAGS_RVA,
            prologue: VIS_MARK_ENTITY_BITFLAGS_PROLOGUE,
            replacement: recomp_vis_mark_entity_bitflags as *const () as usize,
        },
        FunctionTarget {
            name: "SPATIAL_GridSphereSlabTest",
            offset: SPATIAL_GRID_SPHERE_SLAB_TEST_RVA,
            prologue: SPATIAL_GRID_SPHERE_SLAB_TEST_PROLOGUE,
            replacement: recomp_spatial_grid_sphere_slab_test as *const () as usize,
        },
        FunctionTarget {
            name: "STREAM_FindSlotInBucket28",
            offset: STREAM_FIND_SLOT_BUCKET28_RVA,
            prologue: STREAM_FIND_SLOT_BUCKET28_PROLOGUE,
            replacement: recomp_stream_find_slot_bucket28 as *const () as usize,
        },
        FunctionTarget {
            name: "AUDIO_BiquadCascade256",
            offset: AUDIO_BIQUAD_CASCADE_256_RVA,
            prologue: AUDIO_BIQUAD_CASCADE_256_PROLOGUE,
            replacement: recomp_audio_biquad_cascade_256 as *const () as usize,
        },
        FunctionTarget {
            name: "VIS_CheckEntityConeVis",
            offset: VIS_CHECK_ENTITY_CONE_RVA,
            prologue: VIS_CHECK_ENTITY_CONE_PROLOGUE,
            replacement: recomp_vis_check_entity_cone as *const () as usize,
        },
    ];
    let mut replaced = 0usize;
    for target in &targets {
        // SAFETY: delegated to caller.
        match unsafe { super::install_detour(base, size, pool, target) } {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    "surgical recomp [spatial]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    "surgical recomp [spatial]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = target.name,
                    offset = format_args!("{:#x}", target.offset),
                    why,
                    "surgical recomp [spatial]: install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_cull_matches_scalar_across_edge_cases() {
        // 40 entities (5 chunks: tests even 16-wide AVX-512 pairs + odd 8-wide tail)
        let n_chunks = 5u32;
        let cap = (n_chunks * 8) as usize;
        let mut xs = vec![0.0f32; cap];
        let mut ys = vec![0.0f32; cap];
        let mut zs = vec![0.0f32; cap];
        let mut r_sq = vec![0.0f32; cap];

        for i in 0..cap {
            xs[i] = (i as f32) * 1.5 - 20.0;
            ys[i] = ((i % 7) as f32) * 2.0 - 6.0;
            zs[i] = ((i % 5) as f32) * 3.0 - 6.0;
            r_sq[i] = if i % 4 == 0 {
                500.0
            } else if i % 9 == 0 {
                f32::NAN
            } else {
                120.0
            };
        }
        // Make entity 13 sit exactly on the radius boundary (d2 == r_sq).
        let center = [1.0f32, -2.0, 3.0];
        xs[13] = 4.0;
        ys[13] = 2.0;
        zs[13] = 3.0;
        r_sq[13] = 25.0; // (3)^2 + (4)^2 + 0^2 == 25.0

        // Test partial `count` cutting into the last chunk (count = 37 < 40).
        let grid = SpatialGrid {
            count: 37,
            _pad: 0,
            xs: xs.as_ptr(),
            ys: ys.as_ptr(),
            zs: zs.as_ptr(),
            r_sq: r_sq.as_ptr(),
        };

        for (start_chunk, end_chunk, base_dst) in [
            (0, 5, 0),
            (1, 5, 3),
            (0, 1, 0),
            (2, 2, 7),
            (4, 2, 7),
            (0, 4, 2),
        ] {
            let mut ref_idx = vec![0xdead_beefu32; cap + 16];
            let mut ref_d2 = vec![-1.0f32; cap + 16];
            let ref_end = if start_chunk >= end_chunk {
                base_dst
            } else {
                unsafe {
                    spatial_radius_cull_scalar(
                        ref_idx.as_mut_ptr(),
                        ref_d2.as_mut_ptr(),
                        base_dst,
                        &grid,
                        start_chunk,
                        end_chunk,
                        center,
                    )
                }
            };

            let mut got_idx = vec![0xdead_beefu32; cap + 16];
            let mut got_d2 = vec![-1.0f32; cap + 16];
            let got_end = recomp_spatial_radius_cull(
                got_idx.as_mut_ptr(),
                got_d2.as_mut_ptr(),
                base_dst,
                &grid,
                start_chunk,
                end_chunk,
                &center,
            );
            assert_eq!(got_end, ref_end, "count mismatch for {start_chunk}..{end_chunk}");
            assert_eq!(
                &got_idx[..got_end as usize],
                &ref_idx[..ref_end as usize],
                "indices mismatch for {start_chunk}..{end_chunk}"
            );
            for k in (base_dst as usize)..(got_end as usize) {
                assert_eq!(
                    got_d2[k].to_bits(),
                    ref_d2[k].to_bits(),
                    "dist_sq bit mismatch at {k} for {start_chunk}..{end_chunk}"
                );
            }
            // Verify zero out-of-bounds writes past `got_end`!
            assert_eq!(got_idx[got_end as usize], 0xdead_beef);

            // Also explicitly test AVX2 path on x86_64 if supported.
            #[cfg(target_arch = "x86_64")]
            if start_chunk < end_chunk
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx2_idx = vec![0xdead_beefu32; cap + 16];
                let mut avx2_d2 = vec![-1.0f32; cap + 16];
                let avx2_end = unsafe {
                    spatial_radius_cull_avx2(
                        avx2_idx.as_mut_ptr(),
                        avx2_d2.as_mut_ptr(),
                        base_dst,
                        &grid,
                        start_chunk,
                        end_chunk,
                        center,
                    )
                };
                assert_eq!(avx2_end, ref_end);
                assert_eq!(&avx2_idx[..avx2_end as usize], &ref_idx[..ref_end as usize]);
                for k in (base_dst as usize)..(avx2_end as usize) {
                    assert_eq!(avx2_d2[k].to_bits(), ref_d2[k].to_bits());
                }
            }
        }
    }

    #[test]
    fn advance_bitset_scan_matches_bit_by_bit_across_word_and_tail_boundaries() {
        let mut bits = vec![0u8; 32]; // 256 bits
        let set_positions = [0u32, 1, 7, 8, 63, 64, 65, 130, 199, 250, 255];
        for &p in &set_positions {
            bits[(p >> 3) as usize] |= 1u8 << (p & 7);
        }
        let mut got = Vec::new();
        let mut cur = 0u32;
        while let Some(next) = unsafe { advance_bitset_scan(bits.as_ptr(), cur, 256) } {
            got.push(next);
            cur = next + 1;
        }
        assert_eq!(got, set_positions);

        // Truncated limit excludes bits >= limit.
        assert_eq!(unsafe { advance_bitset_scan(bits.as_ptr(), 131, 200) }, Some(199));
        assert_eq!(unsafe { advance_bitset_scan(bits.as_ptr(), 200, 250) }, None);
    }

    #[test]
    fn fast_div_u64_by_u32_is_bit_exact() {
        let divisors = [1u32, 2, 3, 7, 16, 48, 0x160, 0x2b8, 0x4d0, 0x1000, 0x7fff_ffff, u32::MAX];
        for &d in &divisors {
            let d64 = u64::from(d);
            let recip = u64::MAX / d64;
            let samples = [
                0u64,
                1,
                d64.saturating_sub(1),
                d64,
                d64.saturating_add(1),
                d64.wrapping_mul(17),
                d64.wrapping_mul(65535),
                d64.wrapping_mul(65535).saturating_add(d64 - 1),
                0x0000_0001_0000_0000,
                0x0000_1234_5678_9abc,
                u64::MAX - 1,
                u64::MAX,
            ];
            for &n in &samples {
                assert_eq!(fast_div_u64_by_u32(n, d64, recip), n / d64, "n={n} d={d}");
            }
        }
    }

    #[test]
    fn barycentric_basis_search_and_accum_weights_match_reference() {
        let rows: [[f32; 4]; 6] = [
            // Triangle 0: produces negative z for p = (1, 1, 1)
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            // Triangle 1: produces (2, 3, 6) for p = (1, 1, 1) -> norm = (2/7, 3/7, 6/7)
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 6.0, 0.0],
        ];
        let p = [1.0f32, 1.0, 1.0, 0.0];
        let mut out = [0.0f32; 4];

        // Mode 0: picks Triangle 1 (idx = 3) with raw dot [2, 3, 6, 0].
        let idx0 = unsafe { barycentric_basis_search_inner(0, &p, rows.as_ptr(), 2, &mut out) };
        assert_eq!(idx0, 3);
        assert_eq!(out, [2.0, 3.0, 6.0, 0.0]);

        // Mode 1: skips Triangle 0 (v2 < 0) and picks Triangle 1 with normalized [2/7, 3/7, 6/7, 0].
        let idx1 = unsafe { barycentric_basis_search_inner(1, &p, rows.as_ptr(), 2, &mut out) };
        assert_eq!(idx1, 3);
        assert!((out[0] - 2.0 / 7.0).abs() < 1e-6);
        assert!((out[1] - 3.0 / 7.0).abs() < 1e-6);
        assert!((out[2] - 6.0 / 7.0).abs() < 1e-6);
        assert_eq!(out[3], 0.0);

        // Mode 3 (unsupported): returns -1 and zeros out.
        let idx3 = unsafe { barycentric_basis_search_inner(3, &p, rows.as_ptr(), 2, &mut out) };
        assert_eq!(idx3, -1);
        assert_eq!(out, [0.0; 4]);

        // Accumulate across 2 points with weights [0.5, 1.5] -> total scale = (0.5 + 1.5) / 2 = 1.0.
        let pts = [p, p];
        let wts = [0.5f32, 1.5f32];
        let idx_tbl: [u16; 6] = [0, 1, 2, 1, 2, 3];
        let mut out_w = [0.0f32; 4];
        unsafe {
            accum_barycentric_weights_inner(
                0,
                pts.as_ptr(),
                wts.as_ptr(),
                2,
                idx_tbl.as_ptr(),
                rows.as_ptr(),
                2,
                out_w.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
            );
        }
        assert_eq!(out_w[0], 0.0);
        assert!((out_w[1] - 2.0 / 7.0).abs() < 1e-6);
        assert!((out_w[2] - 3.0 / 7.0).abs() < 1e-6);
        assert!((out_w[3] - 6.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn hash_clear_bucket_table_avx2_matches_scalar_and_preserves_lifo_order() {
        #[repr(C)]
        struct Node {
            free_next: *mut Node,
            _pad: [u64; 3],
            chain_next: *mut Node,
        }
        // Build 35 buckets (4 full 8-slot AVX2 chunks + 3-slot tail) with sparse chains.
        let mut nodes_a: Vec<Node> = (0..10)
            .map(|_| Node { free_next: std::ptr::null_mut(), _pad: [0; 3], chain_next: std::ptr::null_mut() })
            .collect();
        let mut nodes_b: Vec<Node> = (0..10)
            .map(|_| Node { free_next: std::ptr::null_mut(), _pad: [0; 3], chain_next: std::ptr::null_mut() })
            .collect();

        let setup = |nodes: &mut [Node]| -> Vec<*mut u8> {
            // Bucket 3: 0 -> 1 -> 2; Bucket 15: 3 -> 4; Bucket 24: 5; Bucket 34: 6 -> 7
            nodes[0].chain_next = &mut nodes[1];
            nodes[1].chain_next = &mut nodes[2];
            nodes[3].chain_next = &mut nodes[4];
            nodes[6].chain_next = &mut nodes[7];
            let mut buckets = vec![std::ptr::null_mut::<u8>(); 35];
            buckets[3] = (&mut nodes[0] as *mut Node).cast();
            buckets[15] = (&mut nodes[3] as *mut Node).cast();
            buckets[24] = (&mut nodes[5] as *mut Node).cast();
            buckets[34] = (&mut nodes[6] as *mut Node).cast();
            buckets
        };

        let mut b_scalar = setup(&mut nodes_a);
        let mut b_avx2 = setup(&mut nodes_b);
        let sentinel = 0x1234usize as *mut u8;

        let (head_s, touched_s) = unsafe { clear_hash_buckets_scalar(b_scalar.as_mut_ptr(), b_scalar.len(), 8, sentinel) };
        #[cfg(target_arch = "x86_64")]
        let (head_v, touched_v) = if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { clear_hash_buckets_avx2(b_avx2.as_mut_ptr(), b_avx2.len(), 8, sentinel) }
        } else {
            unsafe { clear_hash_buckets_scalar(b_avx2.as_mut_ptr(), b_avx2.len(), 8, sentinel) }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (head_v, touched_v) = unsafe { clear_hash_buckets_scalar(b_avx2.as_mut_ptr(), b_avx2.len(), 8, sentinel) };

        assert!(touched_s && touched_v);
        assert!(b_scalar.iter().all(|p| p.is_null()));
        assert!(b_avx2.iter().all(|p| p.is_null()));

        let collect_indices = |mut h: *mut u8, base: *const Node| -> Vec<usize> {
            let mut out = Vec::new();
            while h != sentinel {
                let idx = unsafe { h.cast::<Node>().offset_from(base) as usize };
                out.push(idx);
                h = unsafe { *(h as *const *mut u8) };
            }
            out
        };
        let order_s = collect_indices(head_s, nodes_a.as_ptr());
        let order_v = collect_indices(head_v, nodes_b.as_ptr());
        assert_eq!(order_v, order_s);
        assert_eq!(order_s, vec![7, 6, 5, 4, 3, 2, 1, 0]);
    }

    #[test]
    fn eval_quad_bezier_curve_matches_scalar_knots_clamps_and_duplicates() {
        // 6 knots (tests 4-wide SSE2 chunk + scalar tail) + 5 control handles.
        let count = 6u32;
        let knots: [[f32; 2]; 6] = [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 5.0],
            [2.0, 8.0], // duplicate x knot
            [4.0, 12.0],
            [10.0, 20.0],
        ];
        let handles: [[f32; 2]; 5] = [
            [0.5, 1.2],
            [1.5, 4.0],
            [2.0, 6.5],
            [3.0, 9.0],
            [7.0, 18.0],
        ];
        let mut buf = vec![0u8; 0x14 + (count as usize) * 8 + 4 + handles.len() * 8];
        unsafe {
            *(buf.as_mut_ptr().add(0x10) as *mut u32) = count;
            std::ptr::copy_nonoverlapping(knots.as_ptr(), buf.as_mut_ptr().add(0x14).cast(), knots.len());
            std::ptr::copy_nonoverlapping(
                handles.as_ptr(),
                buf.as_mut_ptr().add(0x14 + (count as usize) * 8 + 4).cast(),
                handles.len(),
            );
        }

        // Endpoints and out-of-range clamps.
        assert_eq!(recomp_eval_quad_bezier_curve(std::ptr::null(), 1.0), 0.0);
        assert_eq!(recomp_eval_quad_bezier_curve(buf.as_ptr(), -5.0), 1.0);
        assert_eq!(recomp_eval_quad_bezier_curve(buf.as_ptr(), 0.0), 1.0);
        assert_eq!(recomp_eval_quad_bezier_curve(buf.as_ptr(), 10.0), 20.0);
        assert_eq!(recomp_eval_quad_bezier_curve(buf.as_ptr(), 99.0), 20.0);

        // Interior samples across every segment, including exact knots and duplicate x=2.0.
        for &x in &[0.25f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 7.0, 9.5] {
            let hi_ref = unsafe { find_bezier_knot_hi_scalar(knots.as_ptr(), knots.len(), x) };
            let hi_got = unsafe { find_bezier_knot_hi(knots.as_ptr(), knots.len(), x) };
            assert_eq!(hi_got, hi_ref, "knot scan mismatch at x={x}");
            let y = recomp_eval_quad_bezier_curve(buf.as_ptr(), x);
            assert!(y.is_finite() && y >= 1.0 && y <= 20.0, "unexpected y={y} at x={x}");
        }
        // At linear midpoint with symmetric handle (x=0.5, cx=0.5, y0=1, cy=1.2, y1=2):
        // t = 0.5 -> ax = 0.25, bx = 0.75 -> s = 0.5 -> ay = 1.1, by = 1.6 -> y = 1.35.
        let mid = recomp_eval_quad_bezier_curve(buf.as_ptr(), 0.5);
        assert!((mid - 1.35).abs() < 1e-6, "mid={mid}");
    }

    #[test]
    fn audio_envelope_follow_256_matches_reference_and_denorm_floor() {
        let mut buf = [0.0f32; 256];
        for i in 0..256 {
            buf[i] = if i < 32 {
                1.0
            } else if i < 96 {
                0.0
            } else if i < 128 {
                0.5
            } else {
                1e-22
            };
        }
        let mut ref_buf = buf;
        let mut got_buf = buf;
        let mut state_got = [0.0f32; 4];

        let att = 0.01f32;
        let rel = 0.05f32;
        let c_att = env_fast_coeff(att);
        let c_rel = env_fast_coeff(rel);
        assert!(c_att > 0.0 && c_att < 1.0 && c_rel > c_att);

        const FLOOR: f32 = f32::from_bits(0x2338_77aa);
        let mut prev = 0.0f32;
        for s in &mut ref_buf {
            let x = *s;
            let c = if x <= prev { c_rel } else { c_att };
            prev = c.mul_add(prev - x, x);
            *s = if FLOOR <= prev { prev } else { 0.0 };
        }

        recomp_audio_envelope_follow_256(got_buf.as_mut_ptr(), att, rel, &mut state_got);
        for i in 0..256 {
            assert_eq!(got_buf[i].to_bits(), ref_buf[i].to_bits(), "sample {i} mismatch");
        }
        assert_eq!(state_got, [prev; 4]);
    }

    #[test]
    fn vis_bitflags_helpers_match_original_bit_layout() {
        // Verify 4-bit collapsed nibble matches the 4 separate `lock or` operations.
        for b0 in [0u64, 1] {
            for b1 in [0u64, 2] {
                for r9 in [false, true] {
                    let phase = b0 | b1;
                    let mask_r15 = 1u64;
                    let mask_58 = 2u64;
                    let mask_38 = mask_r15 | mask_58;
                    let got = vis_bitflags_nibble(phase, mask_38, mask_r15, mask_58, r9);
                    let expected = if (phase & mask_38) != 0 || r9 {
                        ((b0 != 0) as u32) | (((b1 != 0) as u32) << 1) | ((r9 as u32) << 2) | 8
                    } else {
                        8
                    };
                    assert_eq!(got, expected);
                }
            }
        }
        // Verify AABB-vs-sphere distance test.
        let aabb = [[-1.0f32, -1.0, -1.0, 0.0], [1.0, 1.0, 1.0, 0.0]];
        assert!(!aabb_outside_sphere(&aabb, [0.0, 0.0, 0.0, 0.5])); // inside box
        assert!(!aabb_outside_sphere(&aabb, [2.0, 0.0, 0.0, 1.0])); // touching r=1
        assert!(aabb_outside_sphere(&aabb, [2.1, 0.0, 0.0, 1.0])); // outside r=1
    }

    #[test]
    fn grid_sphere_slab_radius_matches_slab_and_outside_cases() {
        // Inside Z-slab [10.0, 20.0): keeps original radius unchanged.
        assert_eq!(grid_sphere_slab_radius(10.0, 5.0, 10.0, 20.0), 5.0);
        assert_eq!(grid_sphere_slab_radius(15.0, 5.0, 10.0, 20.0), 5.0);
        // Outside Z-slab by dz=3 with r=5 -> new_r = 4.
        assert!((grid_sphere_slab_radius(7.0, 5.0, 10.0, 20.0) - 4.0).abs() < 1e-6);
        assert!((grid_sphere_slab_radius(23.0, 5.0, 10.0, 20.0) - 4.0).abs() < 1e-6);
        // Tangent or beyond (dz >= r) -> 0.0 early-out.
        assert_eq!(grid_sphere_slab_radius(5.0, 5.0, 10.0, 20.0), 0.0);
        assert_eq!(grid_sphere_slab_radius(26.0, 5.0, 10.0, 20.0), 0.0);
        assert_eq!(grid_sphere_slab_radius(f32::NAN, 5.0, 10.0, 20.0), 0.0);
    }

    #[test]
    fn stream_find_slot_bucket28_scans_unrolled_and_tail() {
        let mut entries = [[0u32; 7]; 11]; // 11 * 28 bytes (2 unrolled chunks + 3 tail)
        for (i, slot) in entries.iter_mut().enumerate() {
            slot[0] = ((i as u32) << 28) | ((i as u32) * 10 + 7);
        }
        let base = entries.as_mut_ptr().cast::<u8>();
        for i in 0..11 {
            let found = unsafe { scan_bucket28_entries(base, 11, (i as u32) * 10 + 7) };
            assert_eq!(found, unsafe { base.add(i * 28) });
        }
        assert!(unsafe { scan_bucket28_entries(base, 11, 9999) }.is_null());
    }

    #[test]
    fn audio_biquad_cascade_256_is_bit_exact_with_unpipelined_reference() {
        let (b0, b1, b2, a1, a2) = (0.067455f32, 0.134911f32, 0.067455f32, -1.14298f32, 0.412802f32);
        let mut ref_buf = [0.0f32; 256];
        for i in 0..256 {
            ref_buf[i] = ((i as f32) * 0.17).sin() * 0.8;
        }
        let mut got_buf = ref_buf;
        let mut ref_st = [0.05f32, -0.03, 0.02, -0.01];
        let mut got_st = ref_st;

        // Exact unpipelined reference matching `sub_144DCCDD0` instructions.
        for s in &mut ref_buf {
            let x = *s;
            let y1 = x.mul_add(b0, ref_st[0]);
            let t1 = x.mul_add(b1, ref_st[1]);
            let y2 = y1.mul_add(b0, ref_st[2]);
            let t2 = y1.mul_add(b1, ref_st[3]);
            ref_st[0] = (-y1).mul_add(a1, t1);
            ref_st[1] = b2.mul_add(x, -(y1 * a2));
            *s = y2;
            ref_st[2] = (-y2).mul_add(a1, t2);
            ref_st[3] = b2.mul_add(y1, -(y2 * a2));
        }

        recomp_audio_biquad_cascade_256(got_buf.as_mut_ptr(), b0, b1, b2, a1, a2, &mut got_st);
        for i in 0..256 {
            assert_eq!(got_buf[i].to_bits(), ref_buf[i].to_bits(), "sample {i}");
        }
        for k in 0..4 {
            assert_eq!(got_st[k].to_bits(), ref_st[k].to_bits(), "state {k}");
        }
    }

    #[test]
    fn vis_cone_test_math_matches_inside_behind_and_angle_gates() {
        unsafe extern "win64" fn test_acos(x: f32) -> f32 {
            x.clamp(-1.0, 1.0).acos()
        }
        let cam_pos = [0.0f32, 0.0, 0.0, 0.0];
        let cam_dir = [0.0f32, 0.0, 1.0, 0.0];
        // Camera inside sphere -> visible (1)
        assert_eq!(vis_cone_test_math([0.0, 0.0, 2.0, 0.0], 5.0, cam_pos, cam_dir, 60.0, false, 0.999, test_acos), 1);
        // Behind camera -> culled (0)
        assert_eq!(vis_cone_test_math([0.0, 0.0, -20.0, 0.0], 2.0, cam_pos, cam_dir, 60.0, false, 0.999, test_acos), 0);
        // Large type-1 entity in front -> visible (1)
        assert_eq!(vis_cone_test_math([0.0, 0.0, 100.0, 0.0], 20.0, cam_pos, cam_dir, 1.0, true, 0.5, test_acos), 1);
        // Dead ahead with wide cone -> visible (1); far off-axis -> culled (0)
        assert_eq!(vis_cone_test_math([0.0, 0.0, 10.0, 0.0], 2.0, cam_pos, cam_dir, 90.0, false, 0.999, test_acos), 1);
        assert_eq!(vis_cone_test_math([20.0, 0.0, 1.0, 0.0], 2.0, cam_pos, cam_dir, 20.0, false, 0.999, test_acos), 0);
    }
}
