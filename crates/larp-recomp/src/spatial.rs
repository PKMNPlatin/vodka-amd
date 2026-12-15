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
/// Image RVA of `OBJ_DispatchMaskedChildren` (`0x144e66e10 - 0x140000000`).
pub const DISPATCH_MASKED_CHILDREN_RVA: usize = 0x4e6_6e10;

pub(crate) const BARYCENTRIC_BASIS_SEARCH_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50,
    0xc5, 0x78, 0x29, 0x54, 0x24, 0x40,
];

pub(crate) const DISPATCH_MASKED_CHILDREN_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x83,
    0x79, 0x04, 0x00, 0x74, 0x61, 0x48,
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
            name: "OBJ_DispatchMaskedChildren",
            offset: DISPATCH_MASKED_CHILDREN_RVA,
            prologue: DISPATCH_MASKED_CHILDREN_PROLOGUE,
            replacement: recomp_dispatch_masked_children as *const () as usize,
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
}
