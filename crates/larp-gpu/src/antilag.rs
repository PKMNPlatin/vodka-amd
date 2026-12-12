//! AMD Anti-Lag 2: the AMD driver's counterpart of NVIDIA's low latency mode,
//! driven from [`crate::reflex`]'s places. Part of AMD's display driver
//! (`amdxc64.dll`), so there is nothing to download.
//!
//! Interface ported from the Anti-Lag 2 SDK (`ffx_antilag2_dx12.h`):
//!
//! Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//! THE SOFTWARE.

use std::ffi::c_void;

use windows::core::{GUID, Interface};

/// `IAmdExtAntiLagApi`.
const ANTI_LAG_API: GUID = GUID::from_u128(0x44085fbe_e839_40c5_bf38_0ebc5ab4d0a6);

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;

/// `APIData_v1`: the mode.
#[repr(C)]
struct ModeData {
    size: u32,
    version: u32,
    mode: u32,
    control: *const u8,
    control_length: u32,
    maximum_fps: u32,
}

/// `APIData_v2`: frame generation's signals.
#[repr(C)]
struct FrameData {
    size: u32,
    version: u32,
    flags: u32,
    frame_index: u64,
    reserved: [u64; 19],
}

const _: () = assert!(size_of::<ModeData>() == 32 && size_of::<FrameData>() == 176);

const MODE_ON: u32 = 1;
const MODE_OFF: u32 = 2;

/// `APIData_v2::Flags` bits.
const SIGNAL_FRAME_TYPE: u32 = 1 << 2;
const INTERPOLATED: u32 = 1 << 3;
const SIGNAL_END_OF_FRAME: u32 = 1 << 5;

/// `IUnknown`'s three, then `UpdateAntiLagState`.
#[repr(C)]
struct Table {
    query_interface: usize,
    add_ref: usize,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    update: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
}

/// The driver's interface, kept for the process's life.
pub(crate) struct Api {
    interface: usize,
}

impl Api {
    fn update(&self, data: *mut c_void) -> i32 {
        let this = self.interface as *mut c_void;
        // SAFETY: a live COM object whose table starts as `Table`.
        unsafe { ((**this.cast::<*const Table>()).update)(this, data) }
    }

    fn release(&self) {
        let this = self.interface as *mut c_void;
        // SAFETY: as above; dropped once.
        unsafe { ((**this.cast::<*const Table>()).release)(this) };
    }

    /// Turns Anti-Lag 2 on or off; whether the driver took it.
    pub(crate) fn set(&self, on: bool) -> bool {
        let mut data = ModeData {
            size: size_of::<ModeData>() as u32,
            version: 1,
            mode: if on { MODE_ON } else { MODE_OFF },
            control: std::ptr::null(),
            control_length: 0,
            maximum_fps: 0,
        };
        self.update((&raw mut data).cast()) == S_OK
    }

    /// The driver's sleep before the frame reads its input.
    pub(crate) fn sleep(&self) -> bool {
        matches!(self.update(std::ptr::null_mut()), S_OK | S_FALSE)
    }

    /// The frame's rendering is submitted; its present follows.
    pub(crate) fn end_of_frame(&self) -> bool {
        self.signal(SIGNAL_END_OF_FRAME)
    }

    /// The present about to be made shows a generated picture or the title's.
    pub(crate) fn frame_type(&self, generated: bool) -> bool {
        self.signal(SIGNAL_FRAME_TYPE | if generated { INTERPOLATED } else { 0 })
    }

    fn signal(&self, flags: u32) -> bool {
        let mut data = FrameData {
            size: size_of::<FrameData>() as u32,
            version: 2,
            flags,
            frame_index: 0,
            reserved: [0; 19],
        };
        self.update((&raw mut data).cast()) == S_OK
    }
}

// SAFETY: the driver's object; the SDK calls it from the game's and the presenting threads.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// The driver's interface on the host device, off until [`Api::set`]; `Err` where the
/// driver is not AMD's or too old for Anti-Lag 2.
pub(crate) fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    let host = crate::host::host().ok_or("no host device")?;
    // SAFETY: a terminated name.
    let module = unsafe { GetModuleHandleA(c"amdxc64.dll".as_ptr().cast()) };
    if module.is_null() {
        return Err("no amdxc64.dll: the card's driver is not AMD's".into());
    }
    // SAFETY: a loaded module and a terminated name.
    let create = unsafe { GetProcAddress(module, c"AmdExtD3DCreateInterface".as_ptr().cast()) }
        .ok_or("amdxc64.dll has no AmdExtD3DCreateInterface")?;
    // SAFETY: the export's signature from the SDK.
    let create: unsafe extern "C" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32 =
        unsafe { std::mem::transmute(create) };
    let mut interface = std::ptr::null_mut();
    // SAFETY: the host device, an interface id and room for the object.
    let status = unsafe { create(host.device.as_raw(), &ANTI_LAG_API, &mut interface) };
    if status != S_OK || interface.is_null() {
        return Err(format!("the driver has no Anti-Lag 2 (status {status:#x}); a newer AMD driver may"));
    }
    let api = Api { interface: interface as usize };
    if !api.set(false) {
        api.release();
        return Err("the driver refused Anti-Lag 2's first state".into());
    }
    Ok(api)
}
