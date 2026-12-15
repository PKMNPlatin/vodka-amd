/// Replacements that shipped broken on all GPUs and are no longer shipped.
/// A launcher update only adds and overwrites files, so their `.dxil` can still
/// be in an installed folder; skipping them by name keeps the translation in
/// use. Take a name out of this list when a fixed replacement comes back.
const RETIRED: &[&str] = &[
    // Issue #16: vertex explosions on palms, plants and ground cover (v0.4.6–v0.4.8).
    "adc5c689b0552cc2.mesh",
    "89a622617919c92a.mesh",
    "a6a6702e5c2a8ba9.mesh",
    "b7a81f5b96f4ca93.mesh",
    // Orphaned foliage pixel replacements paired with the retired mesh shaders above.
    "64ea0f3428db6a24.pixel",
    "6539386abadf88c7.pixel",
    // #663, #675: the 0.6.0 local light march leaves bright blocks in nightclub fog.
    "6697dff15287e544.compute",
];

/// Hand-written graphics-stage replacements retired only because their
/// constant-row user-data cbuffer reads bypass the #2811 NVIDIA USER_ZERO fix
/// (black objects, flickering, and tree model swapping on NVIDIA; issues #109,
/// #123, #31, #63, #80). Non-NVIDIA hosts never emit USER_ZERO, so these stay
/// active on AMD RADV (pixel stages also stay off when `heap_first_lane` is
/// active on Windows AMD `amdxc64`).
#[allow(dead_code)]
const RETIRED_NVIDIA_USER_ZERO: &[&str] = &[
    "43e24028d4a1faef.pixel",
    "43fc2af1f70920f1.pixel",
    "456f02b52910aabc.pixel",
    "2d0cace65bc05bb2.pixel",
    "e732a8b4bea4c0dd.vertex",
    "1d7b30217b395cd8.vertex",
    "23f70fe3863757dc.vertex",
    "25ebc92075b62822.vertex",
    "72c739b61097456d.vertex",
    "f841ad74ec6e7367.mesh",
    "5bd95fdec765c0d6.mesh",
];
