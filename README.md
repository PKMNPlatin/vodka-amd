# VODKA

**[💬 Join VODKA on Fluxer](https://fluxer.gg/KWtkSeP9)** · **[☕ Support on Ko-fi](https://ko-fi.com/skuza)**

VODKA (by **skuza**) is a high-performance standalone Windows x64 fork of `larp`, an Xbox Series compatibility layer. It runs the title from a copy you supply and focuses on pushing rendered frame rates, VRAM stability, and effortless PC setup.

**This repository and its release ZIP contain no original game files, game code, game assets, saves, caches, or proprietary SDK binaries.** Supply your own copy of the Xbox Series title. The project is independent of the game's developer and publisher. The layer uses replacement HLSL written by hand or adapted from the layer's own shader translation output. See `shaders/replace/README.md` in the source tree.

## Community & support

- Chat, help and news: [VODKA on Fluxer](https://fluxer.gg/KWtkSeP9)
- Support development: [Ko-fi](https://ko-fi.com/skuza)
- Mirror (code and releases, used by the launcher when GitHub is down): [git.gtahub.st/skuza/vodka](https://git.gtahub.st/skuza/vodka)

## Requirements

- **NVIDIA GeForce RTX** is the tested Windows configuration. **AMD Radeon RDNA 2 and newer** support is experimental (see [AMD Radeon (experimental)](#amd-radeon-experimental)). Start with FSR and leave NVIDIA features off. GPUs without mesh shaders may show missing objects. Intel graphics remain unverified.
- Selected Radeon RX 7000 cards (and RX 6000 under Linux Wine/RADV) enable the car glass shader by default. Native Windows RX 6000, RX 9000 and unrecognized Radeon devices skip it because some drivers hang or crash during compilation. Car windows may appear dark or flicker when it is skipped. Set `LARP_AMD_GLASS_PREPASS=0` before starting the launcher to disable the shader on other Radeon cards.
- Windows 10 or 11 x64 and an x86-64-v3 CPU with AVX2. For experimental Linux support, see the [Linux guide](linux/README.md).
- A Direct3D 12 GPU and driver with enhanced barriers, Shader Model 6.6, Resource Binding Tier 3 for direct descriptor indexing, and support for 32-lane waves. Hardware ray tracing requires DXR. The benchmark below used an RTX 3070 and the Series S preset. Other GPUs, drivers, and the Series X preset may behave differently. [Direct3D 12 descriptor indexing requirements](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_DynamicResources.html#device-capability).
- On Windows, Microsoft Direct3D 12 Agility SDK 1.620.2 beside the executable. The downloader also offers DLSS, FidelityFX, Streamline, and SDL3 for the features you use.

## Quick start

For a per-user Windows installation, download `VODKA-Setup.exe` and `SHA256SUMS.txt` from the same release. Compare the installer hash using `Get-FileHash -Algorithm SHA256 .\VODKA-Setup.exe` before running it. Choose a dedicated VODKA folder.

For a portable installation, download `vodka-win64.zip` and `SHA256SUMS.txt` from the same release. Compare the listed hash with the output of `Get-FileHash -Algorithm SHA256 .\vodka-win64.zip`, then extract the ZIP to a writable folder outside your game directory.

To keep launcher settings beside the executable, create an empty file named `vodka-portable.txt` next to `vodka-launcher.exe` before first launch. Existing saves and settings stay where they are.

New installations follow the Windows display language. Choose **Settings → Game & Paths → Launcher Language** to switch languages or return to **System Default**. This setting only changes the launcher. The game has its own text and subtitle setting.

With multiple controllers connected, Auto checks for duplicate input from remapping software. This can delay PlayStation buttons and triggers by about 16 ms. Two simultaneous button presses on different controllers can look like a duplicate.

If a PlayStation controller does not respond, install **SDL3** under **Runtimes** and choose **SDL** under **Settings → Controls → DualSense Controller → PlayStation input**. Restart the game. **Native** gives the controller priority and pauses other controllers while it reports input. **Auto** respects your existing environment overrides. Switching input modes keeps your saved trigger and vibration preferences.

If the mouse pointer stays visible while you use a controller, try setting `LARP_HIDE_PAD_CURSOR=1`. You can also edit `bindings.ini` during play. The game reloads saved changes automatically.

### GUI launcher

Keep `vodka-launcher.exe` beside `vodka.exe`. Start on **Play**, choose your game folder and install the recommended files under **Runtimes**. Use **Repair** for files that fail verification. Set graphics options on **Play** and remap keys in **Settings → Controls**. Changes save automatically. If the launcher reports a missing Microsoft Edge WebView2 Runtime, install or repair the Evergreen Runtime and reopen the launcher. The `vodka.exe` command line works without WebView2.

To watch the opening videos, turn off **Settings → Game & Paths → Skip Intro Movies** before starting the game.

**Go back to an older version** in **Settings → Game & Paths → Previous versions**. Select an eligible stable release from v0.4.15 onward, then confirm **Install and restart**. This changes the VODKA launcher and runtime together. Game files, saves and caches stay in place. Older launchers may ignore newer settings, so keep a copy of custom settings and shaders. Use **Check updates** to return to the latest release.

### First-person camera

First-person FOV requires the supported 1.0.2.1 game executable. Open **Settings → Graphics → First-person FOV** or use **F10 → Picture** in the game. Select **Default** to keep the original camera, or choose 70° to 120°. The number is the base horizontal angle on a 16:9 screen. Zoom and camera effects can change the visible angle. **F7** switches camera mode on supported builds.

### Linux launcher

For releases with `vodka-linux-x86_64.tar.gz`, extract the archive on a Linux filesystem and run `./vodka-launcher` from the extracted `vodka` directory. The desktop launcher uses Python 3.10+ and Tk. It can check your setup, prepare shaders and launch the Windows runtime through Proton with umu or an initialized Wine prefix. The Windows portable ZIP also includes the command-line helpers. See the [Linux guide](linux/README.md) for dependencies and known limitations. Linux support is experimental.

### Command line

Open PowerShell in the extracted folder. This example downloads the Direct3D runtime, DLSS, Streamline, MFG-Unlocker (for RTX 20/30/40 DLSS Frame Generation), FidelityFX, and SDL3. Use `-Components D3D12` for the Direct3D runtime alone. The downloader verifies pinned SHA-256 digests and saves upstream license terms beside them.

```powershell
.\scripts\get-runtimes.ps1 -Components D3D12,DLSS,Streamline,MFG,FSR,SDL3
$env:LARP_DLSS_PATH = Join-Path $PWD.Path 'dlss'
$env:LARP_STREAMLINE_DIR = Join-Path $PWD.Path 'streamline'
$env:LARP_MFG_UNLOCKER = Join-Path $PWD.Path 'mfg\MFGUnlocker.dll'
$env:LARP_FSR_PATH = Join-Path $PWD.Path 'fsr'
$env:LARP_RESOLUTION = '1920x1080'
$env:LARP_FRAME_RATE = '60'
.\vodka.exe run 'F:\Games\Xbox Series Title\game_scarlett_master.exe' --execute --console series-s
```

Run `.\vodka.exe config` to see the active data and cache paths. On Windows they default to `%LOCALAPPDATA%\larp\data` and `%LOCALAPPDATA%\larp\cache`. If a `data` or `cache` folder already exists beside `vodka.exe`, as in a portable installation, that folder is used instead, and the launcher picks it up on first run too. Set `LARP_DATA_DIR` and `LARP_CACHE_DIR` to use other locations outside the source checkout.

### Native DLSS Frame Generation on RTX 20/30/40/50 (Built-in MFG-Unlocker)

On NVIDIA RTX GPUs (including RTX 20/30/40 series), the launcher integrates [Universal MFG-Unlocker v1.7.3](https://github.com/dashdogy/MFG-Unlocker) directly alongside NVIDIA Streamline so you get **native DLSS Frame Generation (2×–4×) + NVIDIA Reflex** with much higher visual quality than FSR Frame Generation:

```ini
upscaler = dlss
upscaler_mode = quality
frame_generator = dlss
frame_generation = 2x
reflex = on
```

Game Default (TAAU) uses the game’s own upscaler. At 1920×1080 it renders at 1280×720. Existing `upscaler = off` settings keep this behavior.

`upscaler_mode` takes `native` (DLAA with DLSS), `ultra quality`, `quality`, `balanced`, `performance` or `ultra performance`.

For Series S DLAA, select an output resolution up to 2560×1440, then choose DLSS and Native / DLAA. Auto works if it selects DLSS. Native mode is experimental on Series S and falls back to Quality if the memory checks fail.

On either profile, DLSS at 1920×1080 uses 1920×1080 for DLAA, 1280×720 for Quality and 960×544 for Performance. Scaled modes round to whole 16-pixel tiles to keep reflection buffers aligned. The launcher shows the expected input size beside each mode. Press F9 to see the game’s actual render and output sizes. The separate DLSS model preset changes how DLSS processes the image.

Choose **Performance overlay size** in **Graphics** or **F10 → Picture** to resize the F9 panel from 75% to 200%. The panel shrinks to fit smaller windows. The default is 100%. An explicit `LARP_PANEL_SCALE` value such as `125%` overrides the saved size.

**XeSS frame generation** — Install **Intel XeSS** under **Runtimes**, set **Frame generation** to **2x**, then select **XeSS** as the **Frame generator** on NVIDIA or AMD. Restart the game. You can keep DLSS as your upscaler. This selects Intel’s swap chain and skips MFG Unlocker. It does not load a separate XeSS engine from an external SM86 pack.

FSR is also available for both upscaler and frame generator (`frame_generator = fsr`, `frame_generation = 2x`). `fsr_version` picks the FSR version for both: `auto` (default, the newest your GPU has), `fsr 4` (ML upscaling on Radeon RX 6000 and later and Ryzen AI processors; ML frame generation on RX 9000) or `fsr 3.1`. A version your GPU lacks falls back to auto; the change applies on the next launch. The benchmark figures below count native rendered frames with frame generation disabled.

### AMD Radeon (experimental)

VODKA carries upstream v0.7.0 Radeon support (`vodka-rdna` v1.2.3 reflection/RT/car-glass/SEH fixes) plus the `vodka-amd` performance stack from LarpCity's AMD builds and `freaky-larp` (`larp-xmem`), tested on AMD RDNA 2 (RX 6900 XT) under Linux/Proton/RADV as well as targeting native Windows AMD. Each fix turns itself on for the cards it is meant for, and its environment variable overrides that (`1` on, `0` off). Shader-level flags are part of the shader cache key, so changing one translates shaders again once.

- **View heap capped at 1,000,000 slots.** AMD cards take a bigger view heap than NVIDIA's, but the replacement shaders hard-code slots of the 1,000,000-slot heap, so on AMD they read the wrong views (scenes too dark, lights in the wrong places). `LARP_VIEW_HEAP=uncapped` or `LARP_UNCAPPED_VIEWS=1` brings the big heap back.
- **32-lane waves and 64-lane Wave64 fixes.** Four compute replacements declare `[WaveSize(32)]`, a shader that does not translate for AMD's 64-lane waves is retried with 32-lane forms instead of being dropped, masked 16-bit float wave sums lower via `waveActiveBallot`, the 32-lane interval scan rewrite is skipped on 64-lane waves, integer texture views are typed as `uint4` instead of `float4` bitcasts, and the four shadow-ray compute replacements reuse their pre-branch ballot and vectorized loads.
- **Host ray tracing & RADV/Wine stability.** The RT position-copy pass uses `RWStructuredBuffer` (`LARP_RT_COPY_SRV`) and keeps updatable acceleration structures whole under Wine so hardware ray tracing works on Proton/RADV; color render targets are excluded from the Wine AMD alias pool with RDNA 2 barrier and 4 GiB view guards; and `CS_FormulaOperation` caches workspace words in group memory to prevent stale typed UAV reads on RADV.
- **`LARP_NO_LIVE_QUADS` / `LARP_KILLS_GO_ON`** (Windows AMD): killed pixels leave at the kill (or go on past the kill on RDNA 3/4 via `LARP_KILLS_GO_ON`) instead of removing the device on AMD's Windows driver (`0x887A0006`).
- **`LARP_HEAP_FIRST_LANE`** (Windows AMD): uniform pixel-shader heap indices are read from the first lane (and preserved through the bitcode optimizer), avoiding another `amdxc64` device removal.
- **`LARP_COHERENT_VIEWS`** (AMD): compute shaders that hand data between threads across group barriers get globally coherent views, fixing torn NPC mouths (an RDNA work group spans two CUs with separate caches).
- **AMD FSR async compute, ReBAR, and GPU optimizations.** FSR frame generation runs on a dedicated async compute queue with double-buffered pictures (and three swapchain buffers under Wine); ReBAR `GPU_UPLOAD` direct VRAM writes (`LARP_REBAR_FED_HEAP`, `LARP_REBAR_BUFOBJ`, `LARP_REBAR_TAKEN`) bypass staging copies on supported GPUs; remaining small `copy_send` uploads coalesce onto the graphics queue (`LARP_COPY_ON_GRAPHICS`, default on Wine + ReBAR) to eliminate SDMA-to-GFX semaphore stalls; streamed geometry buffers commit whole in VRAM on GPUs with at least 14 GiB dedicated memory to eliminate `UpdateTileMappings` stalls; and AMD root signatures hoist user-data constants ahead of root views (`LARP_ROOT_CONSTANTS_FIRST`) while marking `SLOT_SHIFTS`/`SLOT_STRIDES` SRVs `DATA_STATIC_WHILE_SET_AT_EXECUTE`.
- **CPU, audio, and high-refresh optimizations.** `larp-recomp` (`LARP_RECOMP`) recompiles hot pure-CPU title functions in native Rust; `LARP_TEX_WORKERS` parallelizes texture detiling on below-normal background pools with coalesced macro-tile mip-tail strips; console affinity masks spread across physical cores first on symmetric CPUs (`LARP_CORES=spread`); XMA audio overlap and PCM packing are AVX2-vectorized; frame-rate caps up to 280 fps and unlimited are honored past the title's 60 fps startup clamp; and active `LARP_*`/`PROTON_*`/`RADV_*`/`VKD3D_*` environment variables and `LARP_RT_FAST_TRACE` mode are logged at startup (recommended on Linux/Proton: `PROTON_USE_NTSYNC=1 LARP_RT_FAST_TRACE=all`).
- **Close launcher on launch (opt-in toggle next to Play).** Disabled by default (`closeOnLaunch = false`). Checking **Close on launch** next to the **Play** button spawns `vodka.exe` detached with `stdout`/`stderr` redirected directly into `launcher.log` and immediately exits `vodka-launcher.exe`. This frees the background WebView2 (`msedgewebview2.exe`) CPU and GPU processes that otherwise consume up to ~40–45% of a CPU core and GPU queue time while playing (especially noticeable on Linux/Proton).

#### `vodka-amd` environment flags

| Flag | Default | Description |
|---|---|---|
| `LARP_ASYNC_COMPUTE` | `0` on Windows AMD, `1` on Linux Wine/RADV | True D3D12 async compute queue (disabled by default on native Windows AMD to avoid RDNA 4 `0x887A0006` device removals; safe and faster on Linux RADV). |
| `LARP_COPY_ON_GRAPHICS` | `1` on Wine + ReBAR | Coalesces remaining small `copy_send` uploads onto the graphics queue to eliminate SDMA-to-GFX semaphore stalls. |
| `LARP_COPYBACK_SCOPED_UAV` | `0` (off) | Uses per-resource UAV barriers on graphics-queue readback tails (keeping global `UAV(NULL)` on compute-queue submissions so culling UAVs stay synchronized). |
| `LARP_BARRIER_NO_COPY_SYNC` | `1` (on) | Preserves `LAYOUT_SHADER_RESOURCE` (DCC/HTILE) on normal shader-resource transitions and omits `SYNC_COPY`, using targeted `bracket_in_list` copy brackets in `dlssfg` and `texture::alias`. |
| `LARP_CORES` | `free` on Linux Wine/RADV (`fast` on Windows) | Console thread core-placement policy (`free` lets the Linux kernel scheduler balance AI and simulation threads across all cores; `fast`/`spread` pins to console masks). |
| `LARP_COALESCE_THIN_LISTS` | `10` on Linux Wine/RADV (`0` on Windows) | Merges up to `N` consecutive thin title command lists (`1` = `10` lists/host-list, `2..=32` sets group size, `0`/`off` disables) onto a single open host D3D12 command list to cut submit overhead. |
| `LARP_SWEEP_STALE_KEPT` | `1` (on) | Incrementally sweeps 1 of 64 standing descriptor-slot stripes per frame to null and retire views of destroyed resources sooner (`0`/`off` disables). |
| `LARP_SELECTIVE_SKIPS` | `1` (on) | Strips only `s_cbranch_execz` skips enclosing blocking cross-lane/LDS ops instead of dropping all per-lane skips in a shader (`0`/`off` disables). |
| `LARP_SCOPED_COPY_BARRIER` | `1` (on) | Replaces legacy global `UAV(NULL)` barriers before `CopyBufferRegion` with stage-scoped D3D12 Enhanced Barriers (`SYNC_ALL_SHADING \| SYNC_COPY → SYNC_COPY`) to avoid full L2 flushes. |
| `LARP_FAST_HEAP_TABLES` | `1` (on) | Caches view-heap `SLOT_SHIFTS` and `SLOT_STRIDES` table GPU addresses per `(list, bound heaps)` to skip repeated heap lookups on every draw call. |
| `LARP_RDNA_FLOAT` | `0x3f` on AMD RDNA (`0` elsewhere) | Emits `v_max_f32`/`v_min_f32`, `v_mul_legacy_f32`, `v_med3_f32` (with `Saturate` clamp and dynamic native `v_med3_f32`), `v_fract_f32`, hardware `legacyF32ToF16`, and NaN-safe exact float peepholes + non-strict `FMad` contraction without enabling NaN-unsafe `FAST_FP` (bitmask `0x1`..`0x3f`, `0`/`off` disables; NVIDIA unaffected). |
| `LARP_JOBPOOL_SCALE` | `4` | Scales the title's parallel-for frame task-graph batch-context pool (2–64×, `0`/`1`/`off` disables) to prevent pool starvation under heavy CPU load. |
| `LARP_JOIN_WAKE` | `0` (off) | Opt-in (`report`, `1`/`on`, or `all`): wakes sleeping title job workers when the main thread enters a task-graph join with queued work. |
| `LARP_DSTORAGE_MERGE` | `1` (on) | Merges contiguous DirectStorage file reads up to 4 MiB into a single disk read to cut streaming syscalls. |
| `LARP_DSTORAGE_HIT_DIRECT` | `1` (on) | Reads cached BCPack hits directly into transient mip destination buffers with in-place CRC verification instead of copying through scratch memory. |
| `LARP_RT_STATIC_COMPACT` | `1` (on) | Asynchronously compacts static prebuilt world BLASes into smaller slab leases to reduce ray-tracing VRAM usage. |
| `LARP_VOL_RAYMARCH_LOW` | `0` (off) | Lowers unexposed volumetric raymarch tier (`+0x5E4`) to `0` (2× coarser raymarch step while keeping volumetric fog/clouds enabled). |
| `LARP_ALPHA_TRANS_LOW` | `0` (off) | Sets `alpha_transmission` to `0.0` to reduce thin-surface transparency shading cost. |
| `LARP_ROOT_CONSTANTS_FIRST` | `1` on AMD | Hoists root user-data constants ahead of root views in AMD root signatures and marks `SLOT_SHIFTS`/`SLOT_STRIDES` static while executing. |
| `LARP_RT_UPDATE_EVERY` | `1` (off) | Staggers in-place BLAS `PERFORM_UPDATE` refits (skinned NPCs/vehicles) to every `N`th frame (`N >= 2`) while keeping new builds and TLAS transforms full-rate. |
| `LARP_RT_SKIP_SHADOW_FAR` | `0` (off) | Binds an empty TLAS to the far-field continuation view (`view 1`) in RT shadow shaders only, keeping GI and indoor reflections intact. |
| `LARP_RT_SKIP_ALPHA_FAR` | `0` (off) | Binds an empty TLAS to the outer/far structure (`view 0`) in `GatherAlphaVBuffer_WithFar`, keeping near-field fence/transparency RT intact. |
| `LARP_RT_SKIP_ALPHA` | `0` (off) | Binds an empty TLAS to all views of `GatherAlphaVBuffer*`, cutting alpha/fence V-buffer RT traversal while keeping opaque GI, reflections, and shadows intact. |
| `LARP_RT_PROBES_EVERY` | `1` (off) | Runs GI `ScreenProbes_TraceRays_*` dispatches every `N`th frame (`N >= 2`), letting the temporal GI accumulator reuse the previous frame's probe radiance. |
| `LARP_RT_VBUF_EVERY` | `1` (off) | Experimental: runs `RaytraceVBuffer_*` dispatches every `N`th frame (`N >= 2`); may flicker reflections if the title clears the V-buffer each frame. |
| `LARP_RT_CANDIDATE_CAP` | `0` (off) | Caps per-ray `Proceed()` candidate-loop iterations to `N` (`N >= 1`, e.g. `6`) in `RaytraceVBuffer` and `GatherAlphaVBuffer_WithFar` to limit RDNA 2 wave divergence on layered transparency. |
| `LARP_RT_FORCE_OPAQUE` | `0` (off) | Sets `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` on BLAS triangle geometries so queries skip per-candidate alpha-test `Proceed()` loops (foliage/fences cast fuller RT shadows). |
| `LARP_RT_SKIP_FAR` | `0` (off) | Binds an empty TLAS to `view 1` across all `_WithFar` shaders (not recommended indoors: can cause sky to reflect through interior floors). |

#### Measured impact (AMD RDNA 2 reference system)

Measured on an **AMD Ryzen 7 5800X3D + ASUS ROG Strix LC RX 6900 XT (16 GB, RDNA 2)** running Linux (CachyOS), Proton-GE, VKD3D-Proton, and system Mesa 26.3.2 RADV at **2560×1440, FSR 3.1 Balanced (`1488×832 → 2560×1440`), full hardware RT, native (no frame generation)**:

| Optimization | Before | After | Measured impact |
|---|---:|---:|---|
| **ReBAR `GPU_UPLOAD` + root constants + barrier/prep fixes** | `36–41 fps` (`7.2–9.1 ms` prep) | `41–45 fps` (`2.2–3.3 ms` prep) | **+3 to +6 FPS**, CPU `preparing` time **−4.0 to −5.0 ms/frame** (~60% faster). |
| **`LARP_COPY_ON_GRAPHICS=1`** | `35–40 fps` (`1.21 ms` SDMA wait, `6.5 ms` spikes) | `44–46 fps` (`0.00 ms` SDMA wait) | **+2 to +4 FPS**, eliminates SDMA `copy_queue` semaphore stalls and tightens p99. |
| **`LARP_ASYNC_COMPUTE=1` (Linux RADV default)** | `39–41 fps` (`32.9` p10) | `43–46 fps` (`37–42` p10) | **+3 to +5 FPS** in city driving on Linux RADV (native Windows AMD stays safe at default `0`). |
| **`LARP_RT_UPDATE_EVERY=2`** | `1.28 ms` BVH builds | `0.61 ms` BVH builds | **+0.8 to +1.2 FPS** (`~0.5–0.65 ms/frame` saved) with negligible visual impact. |
| **Opt-in RT flags (`SKIP_SHADOW_FAR`, `SKIP_ALPHA_FAR`)** | `27.5 fps` p10 lows (10k+ draws) | `32.8–34.6 fps` p10 lows (10k+ draws) | **+1 to +2 FPS** avg, **+5 to +7 FPS** 10% lows in dense city/fence scenes while keeping GI, reflections, and shadows intact. |
| **Close on launch toggle (launcher)** | ~45% CPU core + GPU used by WebView2 | `0%` background launcher load | Frees `msedgewebview2.exe` CPU/GPU overhead while `vodka.exe` runs detached. |
| **Combined total (native, 1440p Balanced, full RT)** | **`35–41 fps`** avg (`~27.5` p10 lows) | **`46–55 fps`** normal / **`42–45 fps`** city / **`37 fps`** (`33–35` p10) in 10k–14k draw crowds | **+7 to +14 FPS** uplift and much tighter lows (**75–105 fps** with FSR 3.1 2× FG in Gamescope). |

`fsr_version` (above) picks FSR 4 on Radeon cards that have it, and `reflex = on` drives AMD Anti-Lag 2 where NVIDIA Reflex is missing.

### PC Setup

The launcher's **PC Setup** page checks the usual causes of crashes and low frame rates: pagefile, NVIDIA shader cache profile, which GPU runs `vodka.exe` on PCs with two GPUs, hardware-accelerated GPU scheduling, driver version, game files, controller remappers, overlays, RAM and disk space, plus settings for your card's VRAM. **Apply all recommended** fixes them in one go (pagefile and GPU scheduling ask for administrator approval and a restart). Coming from LarpCity? The same page finds your LarpCity saves and imports them, backing up VODKA's own saves first.

### Mods

Open **Mods** in the launcher and select **Open folder**. Copy trusted `.dll` or `.asi` files directly into the `mods` folder beside `vodka.exe`. Return to the launcher to refresh the list. Mods can access your files and run code on your PC.

Close the game before switching mods on or off. The next launch uses the enabled files. Check **Console** for load errors. The optional extra folder is searched first. Duplicate names can be skipped, and ViceHook manages nearby ASI files.

**Native mods** and **VISE** are separate. Disabling native mods leaves VISE active. If VISE is installed, manage its loader, plugins and scripts in its own section. Luau scripts need `vise-luau.asi`. The launcher leaves conflicting files alone.

For command-line use, `LARP_MODS_DIR` adds a search folder and `LARP_NO_MODS=1` disables native mods. Native loading is based on LarpCity.

### Ultrawide (built-in VI-Ultrawide)

Turn on **Ultrawide** in the launcher's Graphics page (or set `LARP_ULTRAWIDE=1`) to play at your monitor's own resolution: 21:9, 32:9 or any other shape, with the HUD and menus laid out for it and the loading art fitted. It is [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) by **outcome**, built into `vodka.exe` (no `dxgi.dll` needed). Its options (a fixed `res_x`/`res_y` instead of the monitor's, `fov_scale`, `hud_scale`, `disable_upscaling`, ...) are in `ultrawide\uw-options.ini` beside `vodka.exe`, created on the first start with it on. Off by default; 16:9 players need nothing.

**Ultrawide and 16:10 monitors** — Choose **3440×1440** or a 16:10 size under **Resolution**, or set `LARP_RESOLUTION` to a preset such as `3440x1440`. These presets use VI-Ultrawide’s resolution, aspect ratio and UI fixes automatically, even with the Ultrawide toggle off. They ignore `uw-options.ini`. To return to a standard mode, turn off Ultrawide and choose Default or a 16:9 resolution.

### Native PC Keyboard & Mouse Controls

VODKA ships with native 1:1 raw mouse aiming, context-aware per-seat driving/boat/aircraft controls, surgical native RAGE actions (`H` headlights, `G` quick throw/detonate, `X` swap camera shoulder, `Ctrl` underwater dive, `RMB` drive-by aim without braking, scroll-wheel weapon switching, 0 ms minigame right-stick detection), PC keyboard key-cap / PlayStation button prompts, and a live in-game **`F10 → Controls`** editor (ported from `CNF-Mouse-Keyboard`, `Night6767/NativeKeyboardandMouse`, `Darner`, and `larpcity/larp`, GPL-3.0-or-later).

Keep your current controller scheme. With the default keyboard bindings, use **Shift** to run, **Space** to jump or use the handbrake, **Ctrl** to crouch or lean, **N** for the horn, and **Enter** to confirm menus. For automatic repeated taps, assign **Shift** to **Auto-Sprint Key** and choose **Tap A** under **Sprint Mode**. To mute controller feedback, set **Vibration & Haptics Strength** to **0** in the game's controller settings.

**Partial trigger pressure** — For a minigame that needs a steady trigger, hold **U** for LT or **O** for RT. Each starts at 50%. For a single-trigger prompt, a vehicle interaction, or a minigame that doesn't detect these keys, hold **Alt** as well (the default **RightStickMouse** modifier).

| Hold | Decrease | Increase |
| --- | --- | --- |
| **U** for LT | **7** | **8** |
| **O** for RT | **9** | **0** |

Use the top row of number keys. Release the number to keep that pressure, then release **U** or **O** to let go of the trigger. You can hold both triggers at different levels. For example, to steady engine RPM, hold **Alt + O**, tap **9** or **0** until the gauge is in range, then keep holding **Alt + O**. Existing key assignments take priority. In detected two-trigger minigames, the mouse buttons also raise pressure gradually while held and lower it on release.

**Aircraft** — With keyboard driving enabled, pilots use **W/S** for throttle, **Shift/Ctrl** for pitch, **Q/E** for yaw and **G** for landing gear. Throttle follows the forward and back bindings. Choose two non-conflicting pitch keys under **Vehicles & Aircraft** to keep those keys on throttle. If either direction has no usable key, forward and back control pitch instead.

- **Live hotkeys:** `F5` Force On-Foot toggle · `F6` cursor lock/unlock · `F7` First-Person View · `F8` cycle vehicle camera auto-center (`auto` 1.5 s / `off` / `on`) · `[` / `]` live AimSensitivity · `F9` performance HUD · `F10` settings & live Controls · `Alt+Enter` borderless fullscreen toggle.

### Post-Processing & Screen Effects

In **Settings → Graphics → Post-Processing & Screen Effects** (also in `settings.ini` and the in-game `F10` menu), you can toggle:

- **Motion Blur** (`motion_blur`) — camera and object motion blur.
- **Depth of Field** (`depth_of_field` / `LARP_DEPTH_OF_FIELD=0`) — *experimental*; disables depth-of-field blur so everything stays in focus.
- **Vignette** (`vignette` / `LARP_VIGNETTE=0`) — *experimental*; disables final-pass corner darkening (re-translates only the ~13 composite shaders on next launch).
- **Aim & Speed Vignette** (`aim_vignette` / `LARP_AIM_VIGNETTE=0`) — *experimental, build 1.0.2.1*; disables the extra dark vignette and exposure shift while aiming or driving fast.
- **Dark Screen Edges** (`dark_edges` / `LARP_DARK_EDGES=0`) — *experimental, partial*; disables the dark top/bottom/side screen gradients in both the composite and local-exposure grid.
- **Heat Haze** (`heat_haze` / `LARP_HEAT_HAZE=0`) — *experimental*; takes the built-in zero-heat-haze skip path in `PS_EarlyComposite_HeatHaze_*` and `CS_*ApplyDiffusionInScattering_HeatHaze`, removing heat shimmer distortion while keeping sky and atmospheric scattering intact.

All five shader/hook toggles default to **On** (leaving the title's look and full shader cache untouched until toggled off).

## Performance

Measured on an **RTX 3070 8 GB** + **Ryzen 5 7600 (6C/12T)**, Xbox Series S preset, **1920×1080**, **DLSS Quality (Preset K)**, **Hardware Ray Tracing ON**, **Native / Frame Generation OFF**, 8 subrender workers, warm caches:

### VODKA v0.4.0 vs LarpCity `v1.2.6-rc.2` (Back-to-Back Warm Runs, `-NoCardTimes`)

| Benchmark | **VODKA v0.4.0** | LarpCity `v1.2.6-rc.2` (`06c7b857`) | Gain |
| --- | ---: | ---: | ---: |
| **City — Median (120 s open world)** | **`30.4 fps`** (`33.0 ms`) | `25.4 fps` (`39.4 ms`) | **+19.7%** (`+5.0 fps` / `-6.4 ms`) |
| **City — Matched Draws (`8.4k–9.1k`)** | **`29.8 fps`** | `26.0 fps` | **+14.6%** (`+3.8 fps`) |
| **City — 1% Low (p99 frametime)** | **`23.4 fps`** (`42.8 ms`) | `20.4 fps` (`49.1 ms`) | **+14.7%** (`+3.0 fps`) |
| **City — CPU Frame Prep** | **`3.9 ms`** | `6.3 ms` | **-38.1%** (`-2.4 ms`) |
| **Prologue — Median (best of 2 `rc.2`)** | **`47.0 fps`** | `43.2 fps` | **+8.8%** (`+3.8 fps`) |
| **Prologue — 1% Low (p99 frametime)** | **`36.2 fps`** | `33.0 fps` | **+9.7%** (`+3.2 fps`) |
| **Prologue — Peak VRAM** | **`6,122 MB`** | `6,414 MB` | **-292 MB** |

### Deterministic Prologue Cutscene (Historical Progression, `-NoCardTimes`)

| Metric / Draw Band | Original `cnf` v2 (`ce75e9b`) | **VODKA v0.2.2** | **VODKA v0.3.0 (Fat LTO + PGO)** | Gain vs `cnf` v2 |
| --- | --- | --- | --- | --- |
| **Overall Median FPS** | `40.20 fps` (`25.60 ms`) | `49.70 fps` (`20.10 ms`) | **`49.70 fps`** (`20.10 ms`) | **+23.6%** (`-5.50 ms`) |
| **Overall Mean FPS** | `36.34 fps` | `45.59 fps` | **`47.11 fps`** | **+29.6%** |
| **500–2000 draws** (interior / close-ups) | `43.80 fps` (`23.90 ms`) | `52.50 fps` (`19.10 ms`) | **`55.20 fps`** (`18.10 ms`) | **+26.0%** (`-5.80 ms`) |
| **3000–4500 draws** (heavy outdoor / water) | `27.60 fps` (`36.20 ms`) | `35.90 fps` (`27.80 ms`) | **`38.60 fps`** | **+39.9%** |
| **4500–7000 draws** (peak complexity) | `31.50 fps` (`31.70 ms`) | `35.90 fps` (`27.80 ms`) | **`36.90 fps`** | **+17.1%** |
| **Time to World Entry** | `60.5 s` | `52.4 s` | **`42.4 s`** | **-29.9%** (`-18.1 s`) |
| **Peak VRAM** | `7511 MB` | `7428 MB` | **`6415 MB`** | **-1096 MB** |

### Apples-to-Apples Same-Path `v0.2.2` → `v0.3.0` Progression (`LARP_CARD_TIMES=1`, `-Fast`)

| Build (same binary path & warm cache) | Overall Median | Mean | 1% Low | CPU Prep Median | `500–2000` draws | `3000–4500` draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **VODKA v0.2.2** baseline | `38.70 fps` (`26.00 ms`) | `39.67 fps` | `25.40 fps` | `6.20 ms` | `49.50 fps` (`22.00 ms`) | `30.20 fps` |
| **VODKA v0.3.0 (Fat LTO + PGO)** | **`50.00 fps`** (`20.00 ms`) | **`47.14 fps`** | **`33.40 fps`** | **`3.00 ms`** | **`55.70 fps`** (`18.40 ms`) | **`37.60 fps`** |
| **Net `v0.3.0` Gain vs `v0.2.2`** | **+11.30 FPS (+29.2%)** | **+7.47 FPS** | **+8.00 FPS (+31.5%)** | **-3.20 ms (>2×)** | **+6.20 FPS (-3.60 ms)** | **+7.40 FPS (+24.5%)** |

### Open-World City Stress Test (`v0.3.0`, 15 s warmup + 120 s measurement, `-NoCardTimes`, 7000+ draws)

- **Overall:** **`33.00 fps` median** (`30.30 ms`), **`32.96 fps` mean**, **`48.4 s` world entry**, **`5867 MB` peak VRAM** (with NVIDIA DXCache trimmer reclaiming up to **~3.0 GB** of system RAM working set and `sendprep` gaining up to **1.29 ms/frame** of CPU/GPU overlap).
- **By draw band:** `3000–4500`: **`37.70 fps`** · `4500–7000`: **`33.10 fps`** · `7000+`: **`32.00 fps`** (`31.30 ms`).

In addition to Sprints 1–8 (which cut D3D12 command-list submissions from **152.5 to 78 lists/frame** and stripped >28,000 static DXIL instructions while keeping bit-exact unfused `SV_Position` invariance), `v0.3.0` adds Fat LTO + Prologue/City PGO (`x86-64-v3`), `RaytraceVBuffer` release-counter removal & `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` across 81 compute RT shaders, VRAM `LiveSlab` + `PREFER_FAST_TRACE` DXR acceleration, lock-free descriptor & region hot paths, 8 GB VRAM size-segregated heaps + `ownedslab` + `placeline`, split `sendprep` submissions, the complete **Gimzzy v3.0.0** audio-crackling and RAM/VRAM leak fix pack, and `larp-shader` exact mesh output counts & native f16/interp fixes. See the [changelog](CHANGELOG.md) for full details.

### Linux / Proton / RADV Lossless Optimization Pass (`1f680be..07ef416`)

Measured on an **RX 6900 XT 16 GB** + **Ryzen 7 5800X3D (8C/16T)**, **2560×1440 (WQHD)**, Proton GE + RADV + `ntsync`, `LARP_THIN_THREADS=2`, `LARP_COALESCE_THIN_LISTS=32`, `LARP_SUBRENDER_WORKERS=6`, Fat-LTO + dual-scene PGO (`-C target-cpu=znver3`), and `scripts/vodka-thp.c` (`libvodka_thp.so`):

| Benchmark / Metric | Baseline (`1f680be`) | Final (`07ef416` + PGO + THP) | Delta |
| --- | ---: | ---: | ---: |
| **`201-apt` Steady Avg** (6.5–6.8k draws, CPU-bound) | `43.10 fps` (`23.3 ms`) | **`45.19 fps`** (`48.04` in `[5.5k,6.5k)`) | **+2.09 fps (+4.8%)** |
| **`201-apt` CPU Prep / Submit-Ahead** | `2.60 ms` / `3.90 ms` | **`1.96 ms`** (`1.57–1.72` bins) / **`3.24 ms`** (`2.65–2.98` bins) | **-24.6% Prep / -16.9% SA** |
| **`201-apt` Frame Pacing (p95 / p99)** | `27.2 ms` / `29.9 ms` | **`26.34 ms`** / **`29.76 ms`** (`28.65 ms` in `[6.5k,7.2k)`) | **-0.86 ms p95 / -1.25 ms bin p99** |
| **`201-apt` iTLB Load Misses (12 s steady)** | `77.0M` | **`20.3M`** | **-73.6%** |
| **`gpu-native` WQHD Native** (GPU-bound sanity) | `47.80 fps` · Prep `1.20 ms` · SA `1.90 ms` | **`47.26 fps`** (`98.7%` GPU busy) · Prep **`0.82 ms`** · SA **`1.55 ms`** | **-31.7% Prep / -18.4% SA**, 0 dropped draws |

**Key lossless changes (`1f680be..07ef416`, 20 commits):**
- **Command-list submission & host overhead:** Default `LARP_DEFER_CLOSE=0` on AMD under Wine/Proton (`53e1d0f`), gate diagnostic `stale_read` `RwLock`/`BTreeMap` probes (`4e403ed`), box `draw::State` in `Recorded`/`Detached`/`SPARE_STATES` (`efbf21f`), close unexpectedly open `HostList`s before reset/release/submit (`5593a3d`), and inline `HostList::ensure_closed`'s `Closed` fast path with cold recovery (`07ef416`).
- **Descriptor & root-signature efficiency:** Share a single `VISIBILITY_ALL` `SLOT_TABLES` root table across multi-stage graphics pipelines (`d40d551`, cutting `SetGraphicsRootDescriptorTable` calls ~6.9×), remove dead stack/Vec zero-fills (`84db3a4`), emit AVX2 `vmovdqa`/`vmovdqu` descriptor loads (`4cbaa39`), and optimize `Built::refresh_shifts` (`ae04154`).
- **Cache-line layout & branchless prefetching:** Cache `HostPipeline` pointer in cache line 0 (`b2bbdd0`), precompute `BuiltPipeline` bind flags and pack hot `Stage` fields (`3269512`), inline 128-slot `TablePlan` bitsets into one 64 B cache line (`b756735`), cache `Plan::tables` on `Stage` (`043daa0`), and branchlessly prefetch `Stage`/`Plan::tables`/`Kept` views in `State::bind` (`afdf70a`).
- **Background stutter elimination:** Prevent in-world `DiskIndex::scan` directory storms on blob writes (`ff9cea9`) and skip the NVIDIA DXCache trimmer by default on non-NVIDIA GPUs and Wine (`024bf2a`).
- **RDNA 2 lossless shader tuning:** Verified RDNA 2 1440p `OptProfile`s for `a9a0b814`, `df4b2c77+d9fcb8a4`, and `da22b2ad+d4f7cbbb` (`9186480`), plus hoisted probe plane dot and fused `exp2`/`log2`/`tanh` math in `940c2635` and `2dc364df` (`e352301`).
- **Linux Wine/Proton THP promoter (`scripts/vodka-thp.c`):** One-shot `MADV_COLLAPSE` `LD_PRELOAD` helper (`8ed29bc`, Pass 2 RSS plateau raised to `8000 MB` in `be873eb`) cutting iTLB misses ~74% and promoting ~2.2–2.9 GiB of anonymous `.text` and world heaps to 2 MiB hugepages with zero gameplay overhead.

### Offline shader prewarming

To pre-translate shaders into the active `LARP_CACHE_DIR\shaders` cache before launching (also integrated into the GUI launcher):

```powershell
.\vodka.exe prepare-shaders 'F:\Games\Xbox Series Title' --pipelines
```

Choose **Settings → Advanced → Shader preparation**. **Full** is the launcher default. **Balanced** prepares compute shaders and graphics shaders used in previous draws. **Fast** translates shaders without preparing pipelines. On the command line, use `--prepare-mode full`, `--prepare-mode balanced` or `--prepare-mode fast`. The CLI defaults to Fast. The existing `--pipelines` flag selects Full and cannot be combined with `--prepare-mode`.

## Diagnosing long frames

For a repeatable GPU crash, enable **Settings → Advanced → GPU crash details** before launching again. This adds diagnostic overhead. Turn it off after collecting the log. Command-line users can set `LARP_D3D12_DRED=hw` for hardware breadcrumbs on supported devices.

Keep the shader cache when updating. The first launch can take longer while VODKA refreshes the pipeline manifest. It loads previously used pipelines and shadow casters while there is enough free RAM and Windows commit space.

The log reports frame intervals of 65 ms or more after startup. Search for `hitch: frame interval` and `DLSS frame generation: paused`. Times are in milliseconds. The preparation, wait and presentation counters can overlap, so adding them can overstate the delay.

Each hitch report shows the time and volume of data copied from the game's memory during preparation (`copies_ms`, `copies_mb`). `copyback_ms` measures time spent comparing and copying results back, and `copyback_mb` counts the data that changed. Both pairs measure activity between consecutive presents. Worker activity can cross frame boundaries, so compare several reports from the same view before attributing a slowdown to copying or streaming.

Optional environment variables for troubleshooting are listed below. Restart the game after changing one.

| Variable | Effect |
| --- | --- |
| `LARP_HITCH_MS=100` | Log frames of 100 ms or longer. Set to `0` to disable these reports. |
| `LARP_HOST_RAM_FLOOR_MB=768` | Skip new optional GPU copies when free system memory drops below 768 MiB. Off by default. Host copies may take more memory and run slower. |
| `LARP_THIN_PRIORITY=normal` | Restore the previous translator thread priority and Windows power policy. |
| `LARP_BG_ECORES=0` | Disable background efficiency-core placement on hybrid CPUs. |
| `LARP_IN_WORLD_PIPELINE_WORKERS=2` | Limit pipeline workers after startup to two, capped by the startup worker count. |
| `LARP_LAZY_PIPELINES=1` | Skip replay of the full pipeline list. Compute, bake, cull and previously used graphics pipelines still load at startup. Leave Lazy Pipeline Compilation off for the smoothest first visit to a scene. |
| `LARP_PIPELINE_BANNER=startup` | Show compilation progress only during startup. The launcher's hide option still takes precedence. |
| `LARP_KEEP_GRAPHICS_PIPELINES=base` | Keep extra base pipelines in RAM. `all` adds quad variants. Both can increase startup time and memory use. Extra retention stops below 4 GiB of physical or commit headroom. Leave unset for selective preloading. |
| `LARP_RR_PREWARM_SR=0` | Skip early creation of the fallback upscaler on high-memory GPUs. |
| `LARP_DLSS_KEEP_SR=0` | Release Super Resolution while Ray Reconstruction is active to conserve VRAM. A transition can take longer. |

Scheduling, pipeline retention and long-frame diagnostics incorporate work from [recompdev/Tequila v0.1.0](https://github.com/recompdev/tequila/tree/b1bafc74a939a183e36f98b175cb277c15a50b1f) under the GNU GPL.

## Build from source

Install Rust via rustup, Visual Studio Build Tools with the C++ x64 workload and Windows SDK, and an x64 DirectX Shader Compiler. This checkout specifies its Rust toolchain in `rust-toolchain.toml`. Set `DXC` to select a specific compiler. The launcher also needs Node.js 24, pnpm 11 and WebView2. Install NSIS for the Windows installer.

Run checks from the repository root in PowerShell. The launcher check installs the locked dependencies and builds the web UI before compiling the Tauri tests. These checks do not require game files.

```powershell
.\scripts\check.ps1                   # Runtime and launcher
.\scripts\check.ps1 -Scope Runtime    # Runtime only
.\scripts\check.ps1 -Scope Launcher   # Launcher only
.\scripts\tests\build-release.ps1     # Temporary packaging fixtures
```

Keep `shader-replace` beside `vodka.exe` when moving a build. If you use a custom Cargo target directory, build with that directory selected to stage the matching shaders. You can also point `LARP_SHADER_REPLACE` to an existing compiled shader folder.

Keep Cargo build outputs separate for each checkout. Sharing a target directory between checkouts can reuse stale binaries. Cargo's registry cache can still be shared. Replacement shaders compile with up to four DXC workers. Use `cargo build -j 1` to compile them serially.

To package a clean checkout, run the release script. For a local test build with uncommitted changes, pass `-AllowDirty`.

```powershell
.\scripts\build-release.ps1
```

The script builds `vodka.exe` with `-C target-cpu=x86-64-v3` and bundles it with `vodka-launcher.exe` and the replacement shaders. It writes the portable folder, ZIP, installer and checksums under `dist\`. Use `-SkipInstaller` for a portable build. This also removes any previous installer from `dist\`. Use `-TargetDir` for a dedicated Cargo output directory or `-SkipBuild` to repackage an existing compatible release build. Extract the resulting ZIP outside the checkout and follow the quick start.

On Linux, `scripts/build-release.sh` makes the same folder, ZIP and checksums with [cargo-xwin](https://github.com/rust-cross/cargo-xwin) (its first build downloads Microsoft's CRT and Windows SDK and accepts their license). Install `cargo-xwin`, `directx-shader-compiler` (dxc), pnpm, zip and unzip; it takes the same options (`--target-dir`, `--skip-build`, `--allow-dirty`).

For a launcher build, install Node.js, pnpm, and WebView2. In `launcher\`, run `pnpm install` and `pnpm tauri build`. The packager bundles the launcher as `vodka-launcher.exe` when available.

## License and credits

VODKA is licensed under **GPL-3.0-or-later**. Third-party source retains its upstream notices. Publish each binary release alongside equivalent access to the complete corresponding source for that exact build at no additional charge, including its build scripts, shader sources, and launcher sources when applicable. See [LICENSE](LICENSE) and [GPLv3 section 6](https://www.gnu.org/licenses/gpl-3.0.html#section6).

- **VIctory**, by Marvisak and contributors, provides the original Xbox Series compatibility layer. [VIctory](https://github.com/Marvisak/VIctory).
- **XCL**, by ivall and contributors, served as a reference for title behavior. The resulting fixes were written in VIctory's code. [XCL](https://github.com/ivall/xcl).
- **[@frizzynero](https://github.com/nerofrizzy)** (GitHub nerofrizzy) contributed the ideas and implementation behind the shader cache write fallback and opt-in sun-shadow tile packing adapted from [Whiskey v0.1.1](https://github.com/nerofrizzy/Whiskey/releases/tag/v0.1.1).
- **[oVolkra](https://github.com/skuza-oss/vodka/pull/991)** corrected the layout of 3D texture mip levels across depth blocks in VODKA and [LarpCity](https://github.com/larpcity/larp/pull/4123).
- **[wh0am-i](https://github.com/skuza-oss/vodka/pull/1314)** contributed the design for retaining warm pipeline lists across configurations.
- **[borxR](https://github.com/skuza-oss/vodka/pull/1324)** contributed save read size checks.
- **[YCX81](https://github.com/skuza-oss/vodka/pull/1327)** contributed launcher diagnostics for fatal missing imports.
- **[CreativeNa](https://github.com/skuza-oss/vodka/issues/1323)** reported a compiler compatibility problem in two replacement shaders.
- **[VGLALALA](https://github.com/VGLALALA/vodka-rdna/pull/63)** identified five pixel shaders for the optional Radeon discard workaround.
- **[geektechniquestudios](https://github.com/larpcity/larp/pull/2998)** developed the fog tile bounds fix, ported to VODKA by **[rinsrevenge](https://github.com/skuza-oss/vodka/pull/404)**.
- **Darner**, by TrustNo1 and contributors, provided mouse and keyboard bindings, 1:1 mouse look, map and menu hooks, and post-processing shader/hook strips (`depth_of_field`, `vignette`, `aim_vignette`, `dark_edges`, originally by way of VIda and ZiZc3's VI-Patch) ported from `v2026.12.04.01`. Darner also provided the benchmark baseline. [Darner](https://git.gtahub.st/TrustNo1/Darner).
- **larp (CNF build)** and its contributors provided the direct source base for this fork. [CNF-larp-GTA-6](https://github.com/roystonfernz21/CNF-larp-GTA-6).
- **Community Enhanced larp** (`gamingwithhomie/larp`) and its contributors provided several ported correctness, stability, performance, and screen-effect toggles (save recovery, indirect-record validation, BC7 dictionary decoding, GPU buffer sync/readback, `Wait32BitValueX` mask, Chapter 1 hang fix, upload deduplication, VRAM/RT/query optimizations, and PR #591 screen-effect wiring). [gamingwithhomie/larp](https://github.com/gamingwithhomie/larp).
- **VI-Ultrawide**, by outcome, provides ultrawide and any-resolution support with a scaled HUD (v0.1.9, built in as `crates/larp-ultrawide`). [outcome/VI-Ultrawide](https://github.com/outcome/VI-Ultrawide).
- **Universal MFG-Unlocker** (`dashdogy/MFG-Unlocker`), downloaded on demand with pinned SHA-256 verification by the launcher and `scripts/get-runtimes.ps1`, unlocks native Streamline DLSS Frame Generation on RTX 20/30/40 GPUs. [dashdogy/MFG-Unlocker](https://github.com/dashdogy/MFG-Unlocker).
- **OceanDrive**, by SpaYco and contributors (GPL-3.0), provided async depth-tested geometry / depth-only / shadow / quad-mask PSO compilation, slow PSO stall diagnostics, Series S native TAAU upscaler fallback, and automatic NVIDIA shader-heap profile setup. [OceanDrive](https://oceanport.site/SpaYco/OceanDrive).
- **Upstream `larpcity/larp`** contributors (GPL-3.0-or-later) provided dozens of ported CPU/GPU/DXR/shader/correctness improvements integrated across `v0.3.0`–`v0.5.5` (including `#930`, `#1017`, `#1092`, `#1127`, `#1140`, `#1400`, `#1403`, `#1418`, `#1432`, `#1436`, `#1437`, `#1444`, `#1447`, `#1459`, `#1465`, `#1477`, `#1526`, `#1549`, `#1585`, `#1640`, `#1679`, `#1684`, `#1700`, `#1712`, `#1713`, `#1716`, `#1717`, `#1719`, `#1735`, `#1755`, `#1769`, `#1774`, `#1818`, `#1820`, `#1837`, `#1860`, `#1864`, `#1874`, `#1965`, `#2458`, `#3096`, `#3121`, `#3145`, `#3251`, `#3531`, `#4448` by mythical, `#5399` by Baichuan, `#1260` lock-free `titleviews::shown`, `#5664` atomic `HeapPass` claim, `#6491` off-lock staged view retirement, and `#6276` off-lock `ownedslab` heap drop). [larpcity/larp](https://github.com/larpcity/larp).
- **`cgz12345/vodka-legacy`** (`4e7fcc0`, GPL-3.0-or-later) and **`VGLALALA/vodka-rdna`** (`5b8061e`, via `MrEikka/jaxe` & `VictoryX-dev/Revive#106`, GPL-3.0-or-later) provided the `write_ranges` binary-search submission index and opt-in `LARP_JOIN_WAKE` task-graph worker wakeup hook.
- **Tequila** (`recompdev/tequila`, v0.2.0, GPL-3.0-or-later) provided the `LARP_MIP_HEAP_INDEX` binary-search sparse-heap index (`mips/maintenance.rs`) and `LARP_DSTORAGE_PREFETCH` sequential `PrefetchVirtualMemory` read-ahead (`dstorage/prefetch.rs`). [recompdev/tequila](https://github.com/recompdev/tequila).
- **LarpCity's AMD builds** (`larpcity/larp`, `release/amd-*` branches, GPL-3.0-or-later) provided the [AMD fixes](#amd-radeon-experimental): the view heap cap, the `[WaveSize(32)]` pins and 32-lane retry, and `LARP_COHERENT_VIEWS` (`#1119`, which LarpCity took from `blueoutpost/CNF-Larp-linux-amd`) by gamingwithhomie; `LARP_NO_LIVE_QUADS` by gamingwithhomie and LarpCity contributors; `LARP_HEAP_FIRST_LANE` by dana (`#151`, `#636`); and `LARP_LOOP_EXIT` / `LARP_JOIN_EDGES` by ambrosia-works. [larpcity/larp](https://github.com/larpcity/larp).
- **`freaky-larp` / `larp-xmem`** (`DekompileDisDih` and contributors, GPL-3.0-or-later) provided the Wine/RADV AMD fixes and performance ports: host ray-tracing `RWStructuredBuffer` / `LARP_RT_COPY_SRV` and whole updatable structures under Wine, Wine AMD color-RT alias exclusion and RDNA 2 barrier/view guards, `CS_FormulaOperation` groupshared workspace caching, Wave64 masked `f16` ballot sums, shadow-ray pre-branch ballot and vectorized loads, `uint4` integer texture views, async-compute FSR frame generation with double-buffered pictures and three Wine swapchain buffers, `larp-recomp` surgical native Rust title CPU recompilation (`LARP_RECOMP`), `LARP_JOBPOOL_SCALE` task-graph batch-context scaling, `LARP_DSTORAGE_MERGE` contiguous file read merging, `LARP_SCOPED_COPY_BARRIER` enhanced copy barriers, `LARP_COALESCE_THIN_LISTS` thin command-list coalescing, ReBAR `GPU_UPLOAD` direct VRAM writes (`LARP_REBAR_FED_HEAP`, `LARP_REBAR_BUFOBJ`, `LARP_REBAR_TAKEN`), multi-threaded texture detile pool (`LARP_TEX_WORKERS`), D3D12MA TLSF placement fast-reject (VMA `#343`), and `v_mbcnt` / bitmask `emit_indices` shader lowering optimizations. [freaky-larp](https://gitlab.com/freaky-larp-group/freaky-larp).
- **GIMZZY** (`GimzzyLarpSrcV3.0.0`, GPL-3.0-or-later) provided the audio crackling fix suite (MMCSS `"Pro Audio"` + `THREAD_PRIORITY_TIME_CRITICAL`, x86_64 MXCSR FTZ+DAZ denormal flushing, 60 ms XMA decoded-ahead lead buffer, pooled XMA/Opus buffers, non-blocking refill, 50 ms dry-hold), RAM/VRAM leak & settle-hitch cures (`drivercache` NVIDIA DXCache working-set trimmer, `sweepfree`, `cardwait`, placed-view shape ring & descriptor normalization), GPU overlap/RT improvements (`sendprep`, `placeline`, `cullfirst`, `LARP_RT_FAST_TRACE`), and `larp-shader` passes (`meshexact`, `interphigh`, `f16native`).
- **DropItLikeItsHot** (`RicerBoy/DropItLikeItsHot`, GPL-3.0-or-later), **MiniXS** (`Androtim/MiniXS`, GPL-3.0-or-later, including RDNA float lowering from `wizard369op/wizardslop`), and **Boxon** (`CaullenOmdahl/Boxon`, GPL-3.0-or-later) provided `LARP_FILLED_LEVELS` (`#764`), the `descriptor::remake` / `with_host_or_pending` fixes (`#469`/`#471`), 64-way address-striped `watch.rs` + 4 KiB dirty tracking + 2 MiB `cold_skip` + hybrid `frame.rs` spin-sleep + dynamic MMCSS `"Games"` worker boost (`MiniXS #482`), `LARP_RDNA_FLOAT` native RDNA float lowering, `LARP_DSTORAGE_HIT_DIRECT` direct BCPack cache reads, AVX2 non-temporal WC mip readbacks (`#6555` / `owsware`), `Looked` unnumbered descriptor-lookup memoization (`#635`), incremental standing-slot VRAM sweeps (`LARP_SWEEP_STALE_KEPT`, `#695`), `LARP_SELECTIVE_SKIPS`, and `DirectConstant` static table CBV → root SRV promotion (`larpcity/larp#3458`, `RiceDee/larp`, `MiniXS#684`).
- **AMER** (`MorizBrasco/amer`, GPL-3.0) provided the lossless VRAM reduction ports (deferred depth-UAV colour twin allocation, accelerated idle shadow and sparse chunk reclamation under pressure, and async static BLAS compaction via `LARP_RT_STATIC_COMPACT`), `LAYOUT_SHADER_RESOURCE` (DCC/HTILE) barrier preservation with targeted copy brackets (`LARP_BARRIER_NO_COPY_SYNC`), frame-generation pacer smoothing (`75/25` EMA, `1.5 ms` spin-tail, triple-buffered swapchain), per-list view-heap table caching (`LARP_FAST_HEAP_TABLES`), and opt-in `LARP_VOL_RAYMARCH_LOW` / `LARP_ALPHA_TRANS_LOW` overrides. [AMER](https://github.com/MorizBrasco/amer).
