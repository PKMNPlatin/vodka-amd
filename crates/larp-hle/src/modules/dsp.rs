//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Supported convolutions run on dedicated workers by default.
//!
//! Mono convolutions of 1024-frame blocks are computed on the CPU ([`conv`]):
//! the only streams the title activates (one wet-only convolution on each
//! channel of its two reverb submixes; four 256-frame mixer blocks make one
//! command, gains 1 and 1). The impulse response is
//! the title's wave asset as stored, in the coprocessor's own layout:
//! 2048-float partitions of interleaved complex bins (a last partition
//! starting with the word 0xFFFFACE1 is a marker, not response), convolved
//! with a ring of the input blocks' spectra. The title's code computes no
//! transform, so the layout is read off the assets, not off the code.
// shortcut: stereo and 512-frame convolutions, and the other block
// transforms, are not computed (the title activates none); their outputs
// are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::apu::workers::{Pool, Workers};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<UnsafeCell<Status>>,
    id: u32,
    asynchronous: bool,
    blocks: Blocks,
    /// A mono convolution of 1024-frame blocks, computed here ([`conv`]);
    /// `None` for every other stream, whose output is silence.
    conv: Mutex<Option<conv::Convolver>>,
}

const MAX_IN_FLIGHT: u32 = 2;
static LATE: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);

/// The mixer must let the worker run when both slots are occupied. Share
/// the buffer pool's lock so checking capacity and parking cannot miss a
/// completion. The worker never holds this lock while convolving.
#[derive(Default)]
struct Blocks {
    state: Mutex<BlockState>,
    completed: Condvar,
}

#[derive(Default)]
struct BlockState {
    in_flight: u32,
    waiters: u32,
    spare: Option<Vec<f32>>,
}

impl Blocks {
    fn reserve(&self, copy: bool, ticket: u32) -> Option<Vec<f32>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let full = state.in_flight >= MAX_IN_FLIGHT;
        if full {
            state.waiters += 1;
            state = self
                .completed
                .wait_while(state, |s| s.in_flight >= MAX_IN_FLIGHT)
                .unwrap_or_else(|e| e.into_inner());
            state.waiters -= 1;
        }
        let late = state.in_flight != 0;
        state.in_flight += 1;
        let input = copy.then(|| state.spare.take().unwrap_or_default());
        drop(state);
        if full && FULL.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                "audio DSP: a block waited for room, {MAX_IN_FLIGHT} of its stream's blocks still in flight (said once)"
            );
        }
        if late && LATE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::debug!(
                ticket,
                "audio DSP: block reserved while previous block still running"
            );
        }
        input
    }

    /// Last access to the stream. Notify under the lock so teardown cannot
    /// free the condition variable before this worker has finished using it.
    fn complete(&self, input: Option<Vec<f32>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.spare.is_none() {
            state.spare = input;
        }
        state.in_flight -= 1;
        if state.waiters != 0 {
            self.completed.notify_all();
        }
    }

    fn drain(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.in_flight == 0 {
            return;
        }
        state.waiters += 1;
        let (mut state, timeout) = self
            .completed
            .wait_timeout_while(state, Duration::from_secs(5), |s| s.in_flight != 0)
            .unwrap_or_else(|e| e.into_inner());
        if timeout.timed_out() {
            let left = state.in_flight;
            drop(state);
            tracing::error!(
                left,
                "audio DSP: deactivate still waiting after 5 s for worker threads to drain"
            );
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state = self
                .completed
                .wait_while(guard, |s| s.in_flight != 0)
                .unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }
}

fn asynchronous() -> bool {
    super::apu::asynchronous()
}

pub(crate) fn wait_until_none(count: &AtomicU32, what: &str) {
    let since = std::time::Instant::now();
    let mut said = false;
    while count.load(Ordering::Acquire) != 0 {
        if !said && since.elapsed() > std::time::Duration::from_secs(5) {
            said = true;
            tracing::error!(what, left = count.load(Ordering::Relaxed), "audio: still waiting after 5 s for worker threads to drain");
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

struct Job {
    stream: *const Stream,
    input: Option<Vec<f32>>,
    title_input: *const f32,
    gains: [f32; 2],
    output: *mut f32,
    ticket: u32,
}

// SAFETY: stream outlives its blocks (deactivation drains `in_flight`), and
// `output` is the title's buffer for this block.
unsafe impl Send for Job {}

fn workers() -> &'static Workers<Job> {
    static WORKERS: OnceLock<Workers<Job>> = OnceLock::new();
    WORKERS.get_or_init(|| Workers::new(Pool::Dsp, run))
}

/// CPU convolution of mono 1024-frame blocks with a partitioned
/// frequency-domain impulse response.
pub mod conv {
    use std::sync::OnceLock;

    /// Frames in one block.
    pub const BLOCK: usize = 1024;
    /// The transform's size, and the floats in one impulse response
    /// partition (bins 0..1024, interleaved re/im).
    const N: usize = 2 * BLOCK;
    /// The first word of a trailing partition that is not response.
    const MARKER: u32 = 0xFFFF_ACE1;

    /// Half-size complex FFT length used to compute the 2048-point real FFT
    /// and Hermitian-symmetric IFFT at half the butterfly and cache cost.
    const M: usize = BLOCK;
    const M_LOG2: u32 = M.trailing_zeros();
    const IFFT_SCALE: f32 = 2.0 / N as f32;
    /// Stride in floats of one packed 8-bin-interleaved `(re[8], im[8])`
    /// partition: `2048 + 16 = 2064` floats (`8256` bytes, coprime to 4096 B
    /// so consecutive partitions never alias onto the same L1D cache set).
    const PART_STRIDE: usize = 2 * BLOCK + 16;

    struct FftPlan {
        bit_rev: [u16; M],
        fwd_re: Vec<f32>,
        fwd_im: Vec<f32>,
        inv_re: Vec<f32>,
        inv_im: Vec<f32>,
        r_cos: [f32; M],
        r_sin: [f32; M],
    }

    static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

    fn fft_plan() -> &'static FftPlan {
        FFT_PLAN.get_or_init(|| {
            let mut bit_rev = [0; M];
            let shift = u16::BITS - M_LOG2;
            for i in 0..M {
                bit_rev[i] = (i as u16).reverse_bits() >> shift;
            }
            let mut fwd_re = Vec::with_capacity(M - 1);
            let mut fwd_im = Vec::with_capacity(M - 1);
            let mut inv_re = Vec::with_capacity(M - 1);
            let mut inv_im = Vec::with_capacity(M - 1);
            for stage in 0..M_LOG2 {
                let half = 1usize << stage;
                let len = (half << 1) as f64;
                for k in 0..half {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                    let (sin, cos) = angle.sin_cos();
                    let (c, s) = (cos as f32, sin as f32);
                    fwd_re.push(c);
                    fwd_im.push(-s);
                    inv_re.push(c);
                    inv_im.push(s);
                }
            }
            let mut r_cos = [0.0f32; M];
            let mut r_sin = [0.0f32; M];
            for k in 0..M {
                let (sin, cos) = (std::f64::consts::PI * (k as f64) / (M as f64)).sin_cos();
                r_cos[k] = cos as f32;
                r_sin[k] = sin as f32;
            }
            FftPlan {
                bit_rev,
                fwd_re,
                fwd_im,
                inv_re,
                inv_im,
                r_cos,
                r_sin,
            }
        })
    }

    #[inline(always)]
    fn fft_butterfly_block(
        are: &mut [f32],
        aim: &mut [f32],
        bre: &mut [f32],
        bim: &mut [f32],
        wr: &[f32],
        wi: &[f32],
    ) {
        let len = are
            .len()
            .min(aim.len())
            .min(bre.len())
            .min(bim.len())
            .min(wr.len())
            .min(wi.len());
        let are = &mut are[..len];
        let aim = &mut aim[..len];
        let bre = &mut bre[..len];
        let bim = &mut bim[..len];
        let wr = &wr[..len];
        let wi = &wi[..len];
        for k in 0..len {
            let (ar, ai) = (are[k], aim[k]);
            let (br, bi) = (bre[k], bim[k]);
            let (cr, ci) = (wr[k], wi[k]);
            let tr = br * cr - bi * ci;
            let ti = br * ci + bi * cr;
            are[k] = ar + tr;
            aim[k] = ai + ti;
            bre[k] = ar - tr;
            bim[k] = ai - ti;
        }
    }

    /// In-place 1024-point radix-2 DIT FFT over split real/imaginary arrays
    /// (unnormalized for both forward and inverse).
    fn fft_half(plan: &FftPlan, re: &mut [f32; M], im: &mut [f32; M], inverse: bool) {
        for i in 0..M {
            let j = plan.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (plan.inv_re.as_slice(), plan.inv_im.as_slice())
        } else {
            (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
        };
        // Stage 0 (half = 1): twiddle is (1.0, 0.0).
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        // Stage 1 (half = 2): two butterflies per 4-element block.
        let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
            let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
            let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
            rc[0] = a0r + t0r;
            ic[0] = a0i + t0i;
            rc[2] = a0r - t0r;
            ic[2] = a0i - t0i;
            rc[1] = a1r + t1r;
            ic[1] = a1i + t1i;
            rc[3] = a1r - t1r;
            ic[3] = a1i - t1i;
        }
        for stage in 2..M_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw_re[(half - 1)..(half - 1 + half)];
            let wi = &tw_im[(half - 1)..(half - 1 + half)];
            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                fft_butterfly_block(are, aim, bre, bim, wr, wi);
            }
        }
    }

    pub struct Convolver {
        /// Packed 8-bin-interleaved `(re[8], im[8])` partitions padded to
        /// [`PART_STRIDE`] floats each to eliminate 4 KiB L1D set aliasing.
        ir: Vec<f32>,
        ring: Vec<f32>,
        ir_nonzero: Vec<bool>,
        ring_nonzero: Vec<bool>,
        active_ring: usize,
        active_pairs: Vec<(usize, usize)>,
        num_partitions: usize,
        ring_head: usize,
        fft_re: Box<[f32; M]>,
        fft_im: Box<[f32; M]>,
        acc_re: Box<[f32; M]>,
        acc_im: Box<[f32; M]>,
    }

    impl Convolver {
        /// From the title's impulse response, excluding its trailing marker.
        pub fn new(ir_slice: &[f32]) -> Option<Self> {
            let mut num_partitions = ir_slice.len() / N;
            if num_partitions > 0 && ir_slice[(num_partitions - 1) * N].to_bits() == MARKER {
                num_partitions -= 1;
            }
            if num_partitions == 0 {
                return None;
            }
            let mut ir = vec![0.0f32; num_partitions * PART_STRIDE];
            let mut ir_nonzero = vec![false; num_partitions];
            for p in 0..num_partitions {
                let part = &ir_slice[p * N..(p + 1) * N];
                let dst = &mut ir[p * PART_STRIDE..p * PART_STRIDE + 2 * BLOCK];
                let mut nz = false;
                for chunk in 0..(BLOCK / 8) {
                    let b0 = chunk * 8;
                    let out0 = chunk * 16;
                    for lane in 0..8 {
                        let re = part[2 * (b0 + lane)];
                        let im = part[2 * (b0 + lane) + 1];
                        if re != 0.0 || im != 0.0 {
                            nz = true;
                        }
                        dst[out0 + lane] = re;
                        dst[out0 + 8 + lane] = im;
                    }
                }
                ir_nonzero[p] = nz;
            }
            Some(Self {
                ir,
                ring: vec![0.0; num_partitions * PART_STRIDE],
                ir_nonzero,
                ring_nonzero: vec![false; num_partitions],
                active_ring: 0,
                active_pairs: Vec::with_capacity(num_partitions),
                num_partitions,
                ring_head: 0,
                fft_re: Box::new([0.0; M]),
                fft_im: Box::new([0.0; M]),
                acc_re: Box::new([0.0; M]),
                acc_im: Box::new([0.0; M]),
            })
        }

        pub fn process(&mut self, input: &[f32; BLOCK], gains: [f32; 2], output: &mut [f32]) {
            let plan = fft_plan();
            // Pack 1024 real samples (zero-padded to 2048) into 512 complex
            // even/odd samples + 512 zero samples for a 1024-point real FFT.
            // A single NaN or infinity would contaminate every bin and stay
            // in the ring for the entire response (LarpCity #5132).
            let mut nz_bits = 0u32;
            for n in 0..(BLOCK / 2) {
                let e = input[2 * n];
                let o = input[2 * n + 1];
                let ef = if e.is_finite() { e } else { 0.0 };
                let of = if o.is_finite() { o } else { 0.0 };
                nz_bits |= (ef.to_bits() | of.to_bits()) & 0x7fff_ffff;
                self.fft_re[n] = ef;
                self.fft_im[n] = of;
            }
            let input_nonzero = nz_bits != 0;
            let head = self.ring_head;
            let was_nonzero = self.ring_nonzero[head];
            self.ring_nonzero[head] = input_nonzero;
            if input_nonzero && !was_nonzero {
                self.active_ring += 1;
            } else if !input_nonzero && was_nonzero {
                self.active_ring -= 1;
            }

            if input_nonzero {
                self.fft_re[BLOCK / 2..].fill(0.0);
                self.fft_im[BLOCK / 2..].fill(0.0);

                fft_half(plan, &mut self.fft_re, &mut self.fft_im, false);

                // Unpack positive-frequency bins `X[0..1024]` into `acc_re`/`acc_im`
                // temporarily, then store packed 8-bin `(re[8], im[8])` lines into
                // the current ring slot.
                self.acc_re[0] = self.fft_re[0] + self.fft_im[0];
                self.acc_im[0] = 0.0;
                for k in 1..M {
                    let (zr, zi) = (self.fft_re[k], self.fft_im[k]);
                    let (mr, mi) = (self.fft_re[M - k], self.fft_im[M - k]);
                    let er = 0.5 * (zr + mr);
                    let ei = 0.5 * (zi - mi);
                    let or = 0.5 * (zi + mi);
                    let oi = 0.5 * (mr - zr);
                    let c = plan.r_cos[k];
                    let s = plan.r_sin[k];
                    self.acc_re[k] = er + c * or + s * oi;
                    self.acc_im[k] = ei + c * oi - s * or;
                }

                let dst = &mut self.ring[head * PART_STRIDE..head * PART_STRIDE + 2 * BLOCK];
                for chunk in 0..(BLOCK / 8) {
                    let b0 = chunk * 8;
                    let d0 = chunk * 16;
                    dst[d0..d0 + 8].copy_from_slice(&self.acc_re[b0..b0 + 8]);
                    dst[d0 + 8..d0 + 16].copy_from_slice(&self.acc_im[b0..b0 + 8]);
                }
            }

            self.ring_head = if head + 1 == self.num_partitions {
                0
            } else {
                head + 1
            };

            if self.active_ring == 0 || (gains[0] == 0.0 && gains[1] == 0.0) {
                output[..BLOCK].fill(0.0);
                return;
            }

            self.active_pairs.clear();
            let mut r_idx = head;
            for p in 0..=head {
                if self.ring_nonzero[r_idx] && self.ir_nonzero[p] {
                    self.active_pairs.push((r_idx, p));
                }
                r_idx = r_idx.wrapping_sub(1);
            }
            let mut r_idx2 = self.num_partitions - 1;
            for p in (head + 1)..self.num_partitions {
                if self.ring_nonzero[r_idx2] && self.ir_nonzero[p] {
                    self.active_pairs.push((r_idx2, p));
                }
                r_idx2 = r_idx2.wrapping_sub(1);
            }
            if self.active_pairs.is_empty() {
                output[..BLOCK].fill(0.0);
                return;
            }

            accumulate_packed(
                &mut self.acc_re,
                &mut self.acc_im,
                &self.ring,
                &self.ir,
                &self.active_pairs,
            );

            // Pack Hermitian spectrum `Y[0..1024]` (`Y[1024] = 0`) into a
            // 1024-point complex IFFT producing `2M * y[2n]` in `fft_re[n]`
            // and `2M * y[2n+1]` in `fft_im[n]`.
            self.fft_re[0] = self.acc_re[0];
            self.fft_im[0] = self.acc_re[0];
            for k in 1..M {
                let (yr, yi) = (self.acc_re[k], self.acc_im[k]);
                let (mr, mi) = (self.acc_re[M - k], -self.acc_im[M - k]);
                let sr = yr + mr;
                let si = yi + mi;
                let dr = yr - mr;
                let di = yi - mi;
                let c = plan.r_cos[k];
                let s = plan.r_sin[k];
                self.fft_re[k] = sr - s * dr - c * di;
                self.fft_im[k] = si + c * dr - s * di;
            }

            fft_half(plan, &mut self.fft_re, &mut self.fft_im, true);

            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (BLOCK as f32);
            for j in 0..(BLOCK / 2) {
                let n = (BLOCK / 2) + j;
                let i0 = 2 * j;
                let i1 = i0 + 1;
                output[i0] = self.fft_re[n] * IFFT_SCALE * (gain_start + gain_step * (i0 as f32));
                output[i1] = self.fft_im[n] * IFFT_SCALE * (gain_start + gain_step * (i1 as f32));
            }
        }
    }

    #[inline]
    fn accumulate_packed(
        acc_re: &mut [f32; BLOCK],
        acc_im: &mut [f32; BLOCK],
        ring: &[f32],
        ir: &[f32],
        active_pairs: &[(usize, usize)],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
            let has_avx2_fma = true;
            #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
            let has_avx2_fma = {
                static DETECTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
                match DETECTED.load(std::sync::atomic::Ordering::Relaxed) {
                    2 => true,
                    1 => false,
                    _ => {
                        let ok = std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("fma");
                        DETECTED.store(if ok { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                        ok
                    }
                }
            };
            if has_avx2_fma {
                // SAFETY: AVX2 + FMA feature presence verified at compile or runtime.
                unsafe {
                    accumulate_packed_avx2_fma(acc_re, acc_im, ring, ir, active_pairs);
                }
                return;
            }
        }
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        for &(r_part, i_part) in active_pairs {
            let r = &ring[r_part * PART_STRIDE..r_part * PART_STRIDE + 2 * BLOCK];
            let i = &ir[i_part * PART_STRIDE..i_part * PART_STRIDE + 2 * BLOCK];
            for chunk in 0..(BLOCK / 8) {
                let b0 = chunk * 8;
                let o0 = chunk * 16;
                for lane in 0..8 {
                    let (xr, xi) = (r[o0 + lane], r[o0 + 8 + lane]);
                    let (ir_v, ii_v) = (i[o0 + lane], i[o0 + 8 + lane]);
                    acc_re[b0 + lane] += xr * ir_v - xi * ii_v;
                    acc_im[b0 + lane] += xr * ii_v + xi * ir_v;
                }
            }
        }
    }

    /// AVX2+FMA 4-partition sequential-streaming complex MAC over padded
    /// 8-bin-interleaved partitions. Streaming partitions sequentially keeps
    /// the 8 KiB `acc_re`/`acc_im` arrays hot in L1D while engaging the CPU's
    /// L1/L2 stream prefetcher instead of striding 8,256 B across page
    /// boundaries on every inner step (measured 1.25-1.32x faster hot, ~2x cold).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accumulate_packed_avx2_fma(
        acc_re: &mut [f32; BLOCK],
        acc_im: &mut [f32; BLOCK],
        ring: &[f32],
        ir: &[f32],
        active_pairs: &[(usize, usize)],
    ) {
        use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};
        const _: () = assert!(BLOCK % 8 == 0);
        let max_parts = ring.len().min(ir.len()) / PART_STRIDE;
        for &(rp, ip) in active_pairs {
            assert!(rp < max_parts && ip < max_parts);
        }
        let acc_re_p = acc_re.as_mut_ptr();
        let acc_im_p = acc_im.as_mut_ptr();
        let ring_p = ring.as_ptr();
        let ir_p = ir.as_ptr();

        macro_rules! mac_pair {
            ($ar:ident, $ai:ident, $rp:expr, $ip:expr, $off:expr) => {{
                let xr = _mm256_loadu_ps($rp.add($off));
                let xi = _mm256_loadu_ps($rp.add($off + 8));
                let ir_v = _mm256_loadu_ps($ip.add($off));
                let ii_v = _mm256_loadu_ps($ip.add($off + 8));
                $ar = _mm256_fmadd_ps(xr, ir_v, $ar);
                $ar = _mm256_fnmadd_ps(xi, ii_v, $ar);
                $ai = _mm256_fmadd_ps(xr, ii_v, $ai);
                $ai = _mm256_fmadd_ps(xi, ir_v, $ai);
            }};
        }

        let n = active_pairs.len();
        let mut idx = 0usize;
        let mut first = true;
        while idx + 4 <= n {
            // SAFETY: every `(rp, ip)` checked `< max_parts` above; `off + 16 <= 2 * BLOCK < PART_STRIDE`.
            unsafe {
                let (rp0, ip0) = *active_pairs.get_unchecked(idx);
                let (rp1, ip1) = *active_pairs.get_unchecked(idx + 1);
                let (rp2, ip2) = *active_pairs.get_unchecked(idx + 2);
                let (rp3, ip3) = *active_pairs.get_unchecked(idx + 3);
                let (r0, i0) = (ring_p.add(rp0 * PART_STRIDE), ir_p.add(ip0 * PART_STRIDE));
                let (r1, i1) = (ring_p.add(rp1 * PART_STRIDE), ir_p.add(ip1 * PART_STRIDE));
                let (r2, i2) = (ring_p.add(rp2 * PART_STRIDE), ir_p.add(ip2 * PART_STRIDE));
                let (r3, i3) = (ring_p.add(rp3 * PART_STRIDE), ir_p.add(ip3 * PART_STRIDE));
                let mut b = 0usize;
                if first {
                    while b < BLOCK {
                        let off = b * 2;
                        let mut ar = _mm256_setzero_ps();
                        let mut ai = _mm256_setzero_ps();
                        mac_pair!(ar, ai, r0, i0, off);
                        mac_pair!(ar, ai, r1, i1, off);
                        mac_pair!(ar, ai, r2, i2, off);
                        mac_pair!(ar, ai, r3, i3, off);
                        _mm256_storeu_ps(acc_re_p.add(b), ar);
                        _mm256_storeu_ps(acc_im_p.add(b), ai);
                        b += 8;
                    }
                    first = false;
                } else {
                    while b < BLOCK {
                        let off = b * 2;
                        let mut ar = _mm256_loadu_ps(acc_re_p.add(b));
                        let mut ai = _mm256_loadu_ps(acc_im_p.add(b));
                        mac_pair!(ar, ai, r0, i0, off);
                        mac_pair!(ar, ai, r1, i1, off);
                        mac_pair!(ar, ai, r2, i2, off);
                        mac_pair!(ar, ai, r3, i3, off);
                        _mm256_storeu_ps(acc_re_p.add(b), ar);
                        _mm256_storeu_ps(acc_im_p.add(b), ai);
                        b += 8;
                    }
                }
            }
            idx += 4;
        }
        while idx < n {
            // SAFETY: same bounds invariant as the 4-partition loop above.
            unsafe {
                let (rp0, ip0) = *active_pairs.get_unchecked(idx);
                let (r0, i0) = (ring_p.add(rp0 * PART_STRIDE), ir_p.add(ip0 * PART_STRIDE));
                let mut b = 0usize;
                while b < BLOCK {
                    let off = b * 2;
                    let (mut ar, mut ai) = if first {
                        (_mm256_setzero_ps(), _mm256_setzero_ps())
                    } else {
                        (_mm256_loadu_ps(acc_re_p.add(b)), _mm256_loadu_ps(acc_im_p.add(b)))
                    };
                    mac_pair!(ar, ai, r0, i0, off);
                    _mm256_storeu_ps(acc_re_p.add(b), ar);
                    _mm256_storeu_ps(acc_im_p.add(b), ai);
                    b += 8;
                }
            }
            first = false;
            idx += 1;
        }
    }

    #[cfg(test)]
    #[test]
    fn convolution_keeps_partition_order_as_ring_wraps() {
        let weights = [0.5, 0.25, -0.125];
        let mut ir = vec![0.0; N * (weights.len() + 1)];
        for (i, &weight) in weights.iter().enumerate() {
            ir[i * N] = weight;
        }
        ir[weights.len() * N] = f32::from_bits(MARKER);
        let mut convolver = Convolver::new(&ir).unwrap();
        let inputs = [1.0, 3.0, -2.0, 0.0, 5.0, -4.0, 0.5, 1.0];
        let mut output = [0.0; BLOCK];
        for (i, &value) in inputs.iter().enumerate() {
            convolver.process(&[value; BLOCK], [0.5, 1.0], &mut output);
            let expected: f32 = weights
                .iter()
                .zip(inputs[..=i].iter().rev())
                .map(|(w, x)| w * x)
                .sum();
            for (j, &sample) in output.iter().enumerate() {
                let gain = 0.5 + 0.5 * j as f32 / BLOCK as f32;
                assert!(
                    (sample - expected * gain).abs() < 1e-5,
                    "block {i}, sample {j}"
                );
            }
        }
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected once.
    let active = *unsafe { &*dsp }.active.lock().unwrap_or_else(|e| e.into_inner());
    if active != 0 {
        tracing::warn!(active, "audio DSP: disconnected with streams still active; keeping connection alive for them");
        return S_OK;
    }
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let conv = if kind == CONVOLUTION && channels == 1 && frames == conv::BLOCK as u32 {
        let (ir, ir_floats) = (desc.ir, desc.ir_floats);
        // SAFETY: the title's impulse response, `ir_floats` floats, read
        // (copied) here at activation as the hardware takes it.
        let ir = (!ir.is_null() && ir_floats != 0)
            .then(|| unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) });
        ir.and_then(conv::Convolver::new)
    } else {
        None
    };
    static IDS: AtomicU32 = AtomicU32::new(0);
    let async_mode = conv.is_some() && asynchronous();
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        id: IDS.fetch_add(1, Ordering::Relaxed),
        asynchronous: async_mode,
        blocks: Blocks::default(),
        conv: Mutex::new(conv),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(new.status.get().cast_const());
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // Wait for any in-flight worker block before freeing the stream.
    // SAFETY: made by `XDspActivate`, not yet deactivated.
    unsafe { &(*stream).blocks }.drain();
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Submits one block: mono 1024-frame convolution runs asynchronously on
/// high-priority DSP workers (`LARP_AUDIO_ASYNC`, default on) off the title's
/// mixer thread; other modes write silence and complete at once.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (s, command) = unsafe { (&*stream, &*command) };
    let status = s.status.get();
    // SAFETY: only the submitting thread writes `submitted`.
    let next = unsafe { std::ptr::read_volatile(&raw const (*status).submitted) }.wrapping_add(1);
    let input = if s.asynchronous {
        let copy = !command.output.is_null() && !command.input.is_null();
        s.blocks.reserve(copy, next).map(|mut block| {
            // SAFETY: mono 1024-frame convolution input block.
            let raw = unsafe { std::slice::from_raw_parts(command.input, conv::BLOCK) };
            block.clear();
            block.extend_from_slice(raw);
            block
        })
    } else {
        None
    };
    let job = Job {
        stream: s,
        input,
        title_input: command.input,
        gains: command.gains,
        output: command.output,
        ticket: next,
    };
    // SAFETY: the status block is read by title code on other threads.
    unsafe { std::ptr::write_volatile(&raw mut (*status).submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if s.asynchronous {
        if let Err(job) = workers().send(s.id as usize, job) {
            run(job);
        }
    } else {
        run(job);
    }
    S_OK
}

fn run(job: Job) {
    let Job { stream, input, title_input, gains, output, ticket } = job;
    // SAFETY: stream outlives its blocks (deactivation drains `in_flight`).
    let s = unsafe { &*stream };
    let mut result = S_OK;
    if !output.is_null() {
        let mut conv = s.conv.lock().unwrap_or_else(|e| e.into_inner());
        let inline;
        let given: Option<&[f32; conv::BLOCK]> = match input.as_deref() {
            Some(copied) => copied.try_into().ok(),
            None if !title_input.is_null() && conv.is_some() => {
                // The title can convolve in place. Finish reading its input
                // before borrowing any of the same samples for output.
                // SAFETY: synchronous submission keeps the full input block live.
                inline = unsafe { title_input.cast::<[f32; conv::BLOCK]>().read_unaligned() };
                Some(&inline)
            }
            None => None,
        };
        match (conv.as_mut(), given) {
            (Some(c), Some(in_arr)) => {
                // SAFETY: output holds one block and input is a private copy.
                let out_slice = unsafe { std::slice::from_raw_parts_mut(output, conv::BLOCK) };
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    c.process(in_arr, gains, out_slice);
                }));
                if ran.is_err() {
                    tracing::error!("audio DSP: convolution panicked; outputting silence and disabling stream reverb");
                    out_slice.fill(0.0);
                    *conv = None;
                    result = E_FAIL;
                }
            }
            _ => {
                let samples = (s.frames * s.channels) as usize;
                // SAFETY: title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }
    let status = s.status.get();
    // SAFETY: release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&raw mut (*status).result, result);
        fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*status).completed, ticket);
    }
    if s.asynchronous {
        s.blocks.complete(input);
    }
}

#[cfg(test)]
#[test]
fn full_stream_parks_until_one_completion_and_drains_after_the_last() {
    use std::sync::{Arc, mpsc};
    use std::time::Instant;

    const TIMEOUT: Duration = Duration::from_secs(2);
    let blocks = Arc::new(Blocks::default());
    let wait_for_park = |expected| {
        let start = Instant::now();
        loop {
            let state = blocks.state.lock().unwrap();
            assert_eq!(state.in_flight, expected);
            if state.waiters == 1 {
                break;
            }
            drop(state);
            assert!(start.elapsed() < TIMEOUT, "waiter did not park");
            std::thread::yield_now();
        }
    };

    let mut first = blocks.reserve(true, 1).unwrap();
    first.push(0.25);
    assert!(blocks.reserve(false, 2).is_none());
    let (sent, received) = mpsc::channel();
    let producer = Arc::clone(&blocks);
    let submit = std::thread::spawn(move || sent.send(producer.reserve(true, 3)).unwrap());
    wait_for_park(2);
    blocks.complete(Some(first));
    let third = received.recv_timeout(TIMEOUT).unwrap().unwrap();
    submit.join().unwrap();
    assert_eq!(third, [0.25]);
    assert_eq!(blocks.state.lock().unwrap().in_flight, 2);

    // A command without a copy still releases its slot. Teardown must wait
    // for the remaining command before the owner can reclaim the stream.
    blocks.complete(None);
    let (sent, received) = mpsc::channel();
    let owner = Arc::clone(&blocks);
    let deactivate = std::thread::spawn(move || {
        owner.drain();
        sent.send(()).unwrap();
    });
    wait_for_park(1);
    blocks.complete(Some(third));
    received.recv_timeout(TIMEOUT).unwrap();
    deactivate.join().unwrap();
    let state = blocks.state.lock().unwrap();
    assert_eq!((state.in_flight, state.waiters), (0, 0));
}

#[cfg(test)]
#[test]
fn in_place_convolution_silences_only_invalid_samples_across_blocks() {
    let mut dsp = Dsp {
        max_streams: 1,
        active: Mutex::new(0),
    };
    let mut ir = vec![0.0; 4 * conv::BLOCK];
    ir[0] = 0.75;
    ir[2 * conv::BLOCK] = -0.25;
    let mut reference = conv::Convolver::new(&ir).unwrap();
    let desc = StreamDesc {
        kind: CONVOLUTION,
        options: 0,
        frames: conv::BLOCK as u32,
        channels: 1,
        ir_floats: ir.len() as u32,
        ir: ir.as_ptr(),
    };
    let mut status = std::ptr::null();
    let mut stream = std::ptr::null_mut();
    assert_eq!(
        XDspActivate(&mut dsp, &desc, &mut status, &mut stream),
        S_OK
    );
    // Tests submit synchronously. Check the damaged block, its reverb tail
    // and the first block after the two-partition ring has wrapped.
    for block in 0..3 {
        let mut samples = [0.0; conv::BLOCK];
        if block == 0 {
            samples[23] = 1.0;
        }
        let gains = [0.5, 1.0];
        let mut expected = [0.0; conv::BLOCK];
        reference.process(&samples, gains, &mut expected);
        if block == 0 {
            samples[0] = f32::NAN;
            samples[99] = f32::INFINITY;
            samples[conv::BLOCK - 1] = f32::NEG_INFINITY;
        }
        let buffer = samples.as_mut_ptr();
        let command = Command {
            gains,
            input: buffer,
            output: buffer,
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        assert_eq!(ticket, block + 1);
        assert_eq!(samples, expected);
        assert_eq!(samples.iter().any(|&x| x != 0.0), block < 2);
    }
    assert_eq!(XDspDeactivate(stream), S_OK);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}
