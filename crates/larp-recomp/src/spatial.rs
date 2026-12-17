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
/// Image RVA of `GFX_UploadDynamicSrvBuffer` (`0x144d9f200 - 0x140000000`).
pub const GFX_UPLOAD_DYNAMIC_SRV_RVA: usize = 0x4d9_f200;
/// Image RVA of `ANIM_UpdateSingleBoneWorldTransform` (`0x144da4e20 - 0x140000000`).
pub const ANIM_UPDATE_SINGLE_BONE_WORLD_RVA: usize = 0x4da_4e20;
/// Image RVA of `ANIM_ComputeBoneDeltaQuatTransform` (`0x144da50b0 - 0x140000000`).
pub const ANIM_COMPUTE_BONE_DELTA_QTS_RVA: usize = 0x4da_50b0;
/// Image RVA of `ANIM_UpdateBoneChainTransforms` (`0x144da5740 - 0x140000000`).
pub const ANIM_UPDATE_BONE_CHAIN_RVA: usize = 0x4da_5740;
/// Image RVA of `ANIM_ComposeRelativeBoneQuatTransform` (`0x144da5ae0 - 0x140000000`).
pub const ANIM_COMPOSE_RELATIVE_BONE_QTS_RVA: usize = 0x4da_5ae0;
/// Image RVA of `OCCL_BinRasterTriangle` (`0x144de98b0 - 0x140000000`).
pub const OCCL_BIN_RASTER_TRIANGLE_RVA: usize = 0x4de_98b0;
/// Image RVA of `JOB_WorkStealEntityVFuncLoop` (`0x144eea9a0 - 0x140000000`).
pub const JOB_WORK_STEAL_ENTITY_VFUNC_RVA: usize = 0x4ee_a9a0;
/// Image RVA of `ANIM_DecompressQuantizedChannels` (`0x144f3c8c0 - 0x140000000`).
pub const ANIM_DECOMPRESS_QUANTIZED_CHANNELS_RVA: usize = 0x4f3_c8c0;
/// Image RVA of `ANIM_PushCommandSlot` (`0x144da2d90 - 0x140000000`).
pub const ANIM_PUSH_COMMAND_SLOT_RVA: usize = 0x4da_2d90;
/// Image RVA of `ANIM_BuildBoneSkinningMatrices` (`0x14534dba0 - 0x140000000`).
pub const ANIM_BUILD_BONE_SKINNING_MATRICES_RVA: usize = 0x534_dba0;
/// Image RVA of `ANIM_EvaluateMotionTree` (`0x140110ed0 - 0x140000000`).
pub const ANIM_EVALUATE_MOTION_TREE_RVA: usize = 0x011_0ed0;
/// Image RVA of `ANIM_InitMotionTreeNodeFrameData` (`0x144da2720 - 0x140000000`).
pub const ANIM_INIT_MT_NODE_FRAME_DATA_RVA: usize = 0x4da_2720;
/// Image RVA of `ANIM_AllocMotionTreeFrameData` (`0x144da2740 - 0x140000000`).
pub const ANIM_ALLOC_MT_FRAME_DATA_RVA: usize = 0x4da_2740;
/// Image RVA of `ANIM_LookupBoneChannelParams` (`0x144da33f0 - 0x140000000`).
pub const ANIM_LOOKUP_BONE_CHANNEL_PARAMS_RVA: usize = 0x4da_33f0;
/// Image RVA of `ANIM_ResetCommandBuffer` (`0x144dd1b90 - 0x140000000`).
pub const ANIM_RESET_COMMAND_BUFFER_RVA: usize = 0x4dd_1b90;
/// Image RVA of `AUDIO_VectorBiquad256` (`0x144dcd7d0 - 0x140000000`).
pub const AUDIO_VECTOR_BIQUAD_256_RVA: usize = 0x4dc_d7d0;
/// Image RVA of `ANIM_BuildBoneSkinningMatricesEx` (`0x144e333f0 - 0x140000000`).
pub const ANIM_BUILD_BONE_SKINNING_MATRICES_EX_RVA: usize = 0x4e3_33f0;
/// Image RVA of `TASK_PropagateConflictGraph` (`0x144e53ef0 - 0x140000000`).
pub const TASK_PROPAGATE_CONFLICT_GRAPH_RVA: usize = 0x4e5_3ef0;
/// Image RVA of `TASK_ReleaseConflictBitSliced7` (`0x144e53ad0 - 0x140000000`).
pub const TASK_RELEASE_CONFLICT_BITSLICED7_RVA: usize = 0x4e5_3ad0;

const ANIM_RESERVE_COMMAND_SLOT_FN_RVA: usize = 0x4da_2e30;
const ANIM_MT_POOL0_RVA: usize = 0x9fe_5f78;
const ANIM_MT_POOL1_RVA: usize = 0x9fe_64f0;
const ANIM_MT_EVAL_WEIGHTS_FN_RVA: usize = 0x4e4_8ed0;
const ANIM_MT_NODE26_PRE_FN_RVA: usize = 0x000_5030;
const ANIM_MT_NODE26_POST_FN_RVA: usize = 0x000_60a0;
const ANIM_MT_POST_FINALIZE_FN_RVA: usize = 0x4da_6fa0;
const ANIM_MT_CHUNK_ALLOC_FN_RVA: usize = 0x4dd_5cf0;
const ANIM_MT_TLS_LOCK_GLOBAL_RVA: usize = 0x9e4_6720;
const ANIM_MT_TLS_TABLE_BASE_RVA: usize = 0x9e4_6518;
const ANIM_MT_TLS_COUNT_RVA: usize = 0x9e4_651c;
const ANIM_MT_CS_LOCK_FN_RVA: usize = 0x000_4b40;
const ANIM_MT_CS_UNLOCK_FN_RVA: usize = 0x4d9_dab0;
const ANIM_BONE_CHAN_COUNT_RVA: usize = 0x752_89ac;
const ANIM_BONE_CHAN_TBL_RVA: usize = 0x752_89b0;
const ANIM_BONE_CHAN_BASE0_RVA: usize = 0x752_89a0;
const ANIM_CMD_FREE_HEAD_FN_RVA: usize = 0x4dd_1c20;
const ANIM_CMD_CLEANUP_SLOT_FN_RVA: usize = 0x4dd_1ca0;
const ANIM_FIND_ATTACH_GROUP_FN_RVA: usize = 0x4ec_90d0;
const ANIM_EVAL_BONE_MAT4_FALLBACK_FN_RVA: usize = 0x4ec_0a70;
const TASK_NOTIFY_SPECIAL_FN_RVA: usize = 0x003_f890;
const TASK_FLAG2_INIT_FN_RVA: usize = 0x4e5_3760;
const TASK_FLAG2_EXEC_FN_RVA: usize = 0x005_60b0;
const TASK_FLAG2_DONE_FN_RVA: usize = 0x4e5_47d0;

const GFX_RING_ALLOC_FN_RVA: usize = 0x4d9_f3e0;
const GFX_BIND_RING_SRV_FN_RVA: usize = 0x000_4430;
const GFX_GPU_VA_BASE_RVA: usize = 0x9e1_dac0;
const GFX_GPU_VA_SIZE_RVA: usize = 0x9e1_dac8;
const GFX_GPU_VA_MAP_RVA: usize = 0x9e1_dad0;
const GFX_D3D12_DEVICE_RVA: usize = 0x875_9d00;

const OCCL_SMALL_TRI_COVERAGE_FN_RVA: usize = 0x4de_9f00;

const JOB_WS_PARAM_U32_RVA: usize = 0x77a_e494;
const JOB_WS_ENTRIES_PTR_RVA: usize = 0x77a_e168;
const JOB_WS_FAST_FN_A_RVA: usize = 0x007_92d0;
const JOB_WS_FAST_FN_B_RVA: usize = 0x008_eee0;
const JOB_WS_FAST_FN_C_RVA: usize = 0x4ee_aa70;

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

pub(crate) const GFX_UPLOAD_DYNAMIC_SRV_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec,
    0x98, 0x00,
];

pub(crate) const ANIM_UPDATE_SINGLE_BONE_WORLD_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec,
    0xd8, 0x00, 0x00, 0x00,
];

pub(crate) const ANIM_COMPUTE_BONE_DELTA_QTS_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00, 0xc5,
    0x78, 0x29, 0xbc, 0x24,
];

pub(crate) const ANIM_UPDATE_BONE_CHAIN_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81,
];

pub(crate) const ANIM_COMPOSE_RELATIVE_BONE_QTS_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29,
    0xbc, 0x24,
];

pub(crate) const OCCL_BIN_RASTER_TRIANGLE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x81, 0xec, 0x38, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29,
    0xbc, 0x24,
];

pub(crate) const JOB_WORK_STEAL_ENTITY_VFUNC_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
    0x28, 0xb8,
];

pub(crate) const ANIM_DECOMPRESS_QUANTIZED_CHANNELS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83,
];

pub(crate) const ANIM_PUSH_COMMAND_SLOT_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x41, 0x80, 0xc1,
    0x10, 0x89, 0xd7, 0x44,
];

pub(crate) const ANIM_BUILD_BONE_SKINNING_MATRICES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xd8,
];

pub(crate) const ANIM_EVALUATE_MOTION_TREE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x78,
];

pub(crate) const ANIM_INIT_MT_NODE_FRAME_DATA_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x13, 0x00, 0x00,
    0x00, 0x48, 0x89, 0x46,
];

/// Stops at 6 bytes right before `mov rax, gs:[0x58]` at `+0x4da2746` so
/// prologue verification passes both before and after `tls::redirect`.
pub(crate) const ANIM_ALLOC_MT_FRAME_DATA_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28,
];

pub(crate) const ANIM_LOOKUP_BONE_CHANNEL_PARAMS_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x4c, 0x8b, 0x5c, 0x24, 0x58, 0x48,
    0x8b, 0x44, 0x24, 0x50,
];

pub(crate) const ANIM_RESET_COMMAND_BUFFER_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x48, 0x8b,
    0x09, 0xe8, 0x7e, 0x00,
];

pub(crate) const AUDIO_VECTOR_BIQUAD_256_PROLOGUE: &[u8] = &[
    0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x05, 0x00, 0x00, 0x48,
    0x8d, 0xac, 0x24, 0x80,
];

pub(crate) const ANIM_BUILD_BONE_SKINNING_MATRICES_EX_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xf8,
];

pub(crate) const TASK_PROPAGATE_CONFLICT_GRAPH_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xc8,
];

pub(crate) const TASK_RELEASE_CONFLICT_BITSLICED7_PROLOGUE: &[u8] = &[
    0x48, 0x0f, 0xbf, 0xc2, 0x48, 0xc7, 0xc2, 0xe0, 0xfd, 0xff, 0xff, 0x89,
    0xc0, 0x48, 0x69, 0xc0,
];

const BITSET_VTABLE_FN_A_RVA: usize = 0x5ea_fc40;
const BITSET_VTABLE_FN_B_RVA: usize = 0x23c_73d0;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static MT_TLS_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);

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
        let mut ent_arr = *(ctx.add(0x4d0) as *const *const *mut u8);
        #[cfg(target_arch = "x86_64")]
        {
            // Keep outstanding prefetches <= 16 cache lines (8 entities × 2 lines)
            // so we stay inside Zen 3's 22-entry L1D fill buffer while giving
            // L3/DRAM misses on +0x31 and +0xb4 extra latency hiding.
            const PREFETCH_AHEAD: usize = 8;
            let prime = count.min(PREFETCH_AHEAD);
            for p in 0..prime {
                let pe = (*ent_arr.add((start as usize) + p)).cast::<i8>();
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pe);
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pe.add(0x80));
            }
        }
        for step in 0..count {
            let idx = (start as usize) + step;
            #[cfg(target_arch = "x86_64")]
            if step + 8 < count {
                // Only prefetch the two filter-critical lines (+0x00/+0x31, +0x80/+0xb4)
                // 8 entities ahead; +0xc8 is only read for entities passing all filters.
                let next_ent = (*ent_arr.add(idx + 8)).cast::<i8>();
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ent);
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(next_ent.add(0x80));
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
                let ok = pred(ent);
                ent_arr = *(ctx.add(0x4d0) as *const *const *mut u8);
                if ok == 0 {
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

// ============================================================================
// Batch 4 — 3-minute 2.17M-sample dense-crowd simulation & graphics kernels
// ============================================================================

/// Helper for `GFX_UploadDynamicSrvBuffer`: builds the 52-byte D3D12 resource
/// desc and 64-byte Scarlett extended SRV desc using the compile-time constants
/// for format `0x27` (`32 bits / 8 = 4` bytes/elem -> `size >> 2`, format-id
/// `22`), eliminating two `.rdata` table-lookup calls and a 64-bit `div rcx`
/// that accounted for 49.5% of the function's samples.
#[inline(always)]
fn build_dynamic_srv_descs(byte_size: usize, gpu_va: u64) -> ([u32; 13], [u32; 16]) {
    let w_lo = byte_size as u32;
    let w_hi = (byte_size as u64 >> 32) as u32;
    // D3D12_RESOURCE_DESC (52 bytes): Dimension=1 (BUFFER), Alignment=0, Width=byte_size,
    // Height=1, DepthOrArraySize=1, MipLevels=1, Format=0, SampleDesc=(1,0), Layout=1, Flags=0.
    let res_desc: [u32; 13] = [
        1,
        0,
        0,
        0,
        w_lo,
        w_hi,
        1,
        0x0001_0001,
        0,
        1,
        0,
        1,
        0,
    ];
    // Scarlett extended SRV desc (64 bytes): Format=0x27, ViewDimension=1,
    // Shader4ComponentMapping=0x1688, FirstElement=0, NumElements=byte_size/4,
    // StructureByteStride=0, Flags=1, GpuVA=gpu_va, FormatId=22 (0x16).
    let srv_desc: [u32; 16] = [
        0x27,
        1,
        0x1688,
        0,
        0,
        0,
        (byte_size >> 2) as u32,
        0,
        1,
        0,
        gpu_va as u32,
        (gpu_va >> 32) as u32,
        22,
        0,
        0,
        0,
    ];
    (res_desc, srv_desc)
}

/// Replacement for `GFX_UploadDynamicSrvBuffer` (`+0x4d9f200`, 434 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_gfx_upload_dynamic_srv_buffer(
    ctx_plus: *mut u8,
    slot_idx: usize,
    src_ptr: *const u8,
    byte_size: usize,
) -> *mut u8 {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let ctx = ctx_plus.sub(0x12780);

        let ring_alloc: unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8 =
            std::mem::transmute(base + GFX_RING_ALLOC_FN_RVA);
        let dst = ring_alloc(ctx, byte_size as u32, 16);

        if byte_size == 0x80 {
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};
                let s = src_ptr as *const std::arch::x86_64::__m256i;
                let d = dst as *mut std::arch::x86_64::__m256i;
                let v0 = _mm256_loadu_si256(s);
                let v1 = _mm256_loadu_si256(s.add(1));
                let v2 = _mm256_loadu_si256(s.add(2));
                let v3 = _mm256_loadu_si256(s.add(3));
                _mm256_storeu_si256(d.add(3), v3);
                _mm256_storeu_si256(d.add(2), v2);
                _mm256_storeu_si256(d.add(1), v1);
                _mm256_storeu_si256(d, v0);
            }
            #[cfg(not(target_arch = "x86_64"))]
            std::ptr::copy_nonoverlapping(src_ptr, dst, 0x80);
        } else {
            std::ptr::copy_nonoverlapping(src_ptr, dst, byte_size);
        }

        let bind_srv: unsafe extern "win64" fn(*mut u8, usize, *mut u8, u64) =
            std::mem::transmute(base + GFX_BIND_RING_SRV_FN_RVA);
        bind_srv(ctx, slot_idx, dst, 0);

        let base_va = *((base + GFX_GPU_VA_BASE_RVA) as *const usize);
        let dst_addr = dst as usize;
        let gpu_va = if base_va <= dst_addr {
            let size_va = *((base + GFX_GPU_VA_SIZE_RVA) as *const usize);
            if dst_addr < base_va.wrapping_add(size_va) {
                let map_base = *((base + GFX_GPU_VA_MAP_RVA) as *const usize);
                dst_addr.wrapping_sub(base_va).wrapping_add(map_base) as u64
            } else {
                dst_addr as u64
            }
        } else {
            dst_addr as u64
        };

        let (res_desc, srv_desc) = build_dynamic_srv_descs(byte_size, gpu_va);
        let slot_ptr = ctx_plus.add((slot_idx << 5) + 0x1fa20);
        let dest_handle = *(slot_ptr.add(0x18) as *const u64);

        let device = *((base + GFX_D3D12_DEVICE_RVA) as *const *mut u8);
        let vtable = *(device as *const *const usize);
        let create_srv: unsafe extern "win64" fn(*mut u8, *const u32, *const u32, u64) =
            std::mem::transmute(*vtable.add(0x230 / 8));
        create_srv(device, res_desc.as_ptr(), srv_desc.as_ptr(), dest_handle);

        slot_ptr
    }
}

// ----------------------------------------------------------------------------
// Animation skeleton transform cluster (`+0x4da5740`, `+0x4da5ae0`,
// `+0x4da4e20`, `+0x4da50b0` — 0.923% combined CPU in dense crowds).
// ----------------------------------------------------------------------------

/// Packed quaternion + translation + scale transform (48 bytes, 16-byte aligned).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Qts {
    q: [f32; 4],
    t: [f32; 4],
    s: [f32; 4],
}

impl Qts {
    const IDENTITY: Self = Self {
        q: [0.0, 0.0, 0.0, 1.0],
        t: [0.0, 0.0, 0.0, 0.0],
        s: [1.0, 1.0, 1.0, 1.0],
    };
}

/// Hamilton quaternion product `a * b` (`[x, y, z, w]`) — scalar reference / non-x86 fallback.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

/// Rotates 3D vector `v` by unit quaternion `q` — scalar reference / non-x86 fallback.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
fn quat_rotate_vec(q: [f32; 4], v: [f32; 4]) -> [f32; 4] {
    let cx = 2.0 * (q[1] * v[2] - q[2] * v[1]);
    let cy = 2.0 * (q[2] * v[0] - q[0] * v[2]);
    let cz = 2.0 * (q[0] * v[1] - q[1] * v[0]);
    [
        v[0] + q[3] * cx + (q[1] * cz - q[2] * cy),
        v[1] + q[3] * cy + (q[2] * cx - q[0] * cz),
        v[2] + q[3] * cz + (q[0] * cy - q[1] * cx),
        v[3],
    ]
}

/// Composes `parent * local` in QTS representation — scalar reference / non-x86 fallback.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
fn compose_qts(parent: Qts, local: Qts) -> Qts {
    let scaled_t = [
        parent.s[0] * local.t[0],
        parent.s[1] * local.t[1],
        parent.s[2] * local.t[2],
        parent.s[3] * local.t[3],
    ];
    let rot_t = quat_rotate_vec(parent.q, scaled_t);
    let out_t = [
        rot_t[0] + parent.t[0],
        rot_t[1] + parent.t[1],
        rot_t[2] + parent.t[2],
        rot_t[3] + parent.t[3],
    ];
    let out_s = [
        parent.s[0] * local.s[0],
        parent.s[1] * local.s[1],
        parent.s[2] * local.s[2],
        parent.s[3] * local.s[3],
    ];
    let out_q = quat_mul(parent.q, local.q);
    Qts { q: out_q, t: out_t, s: out_s }
}

/// Native `__m128` QTS transform keeping all 3 vectors in XMM registers so
/// LLVM emits packed AVX+FMA `compose_qts` with zero scalarization or stack spills.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct QtsSimd {
    q: std::arch::x86_64::__m128,
    t: std::arch::x86_64::__m128,
    s: std::arch::x86_64::__m128,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn qts_identity_simd() -> QtsSimd {
    use std::arch::x86_64::{_mm_set_ps, _mm_set1_ps, _mm_setzero_ps};
    QtsSimd {
        q: _mm_set_ps(1.0, 0.0, 0.0, 0.0),
        t: _mm_setzero_ps(),
        s: _mm_set1_ps(1.0),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn load_qts_simd(ptr: *const u8) -> QtsSimd {
    use std::arch::x86_64::_mm_loadu_ps;
    unsafe {
        let p = ptr as *const f32;
        QtsSimd { q: _mm_loadu_ps(p), t: _mm_loadu_ps(p.add(4)), s: _mm_loadu_ps(p.add(8)) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn store_qts_simd(ptr: *mut u8, v: QtsSimd) {
    use std::arch::x86_64::_mm_storeu_ps;
    unsafe {
        let p = ptr as *mut f32;
        _mm_storeu_ps(p, v.q);
        _mm_storeu_ps(p.add(4), v.t);
        _mm_storeu_ps(p.add(8), v.s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn stream_store_qts_simd(ptr: *mut u8, v: QtsSimd) {
    use std::arch::x86_64::_mm_stream_ps;
    unsafe {
        let p = ptr as *mut f32;
        _mm_stream_ps(p, v.q);
        _mm_stream_ps(p.add(4), v.t);
        _mm_stream_ps(p.add(8), v.s);
    }
}

/// Packed AVX+FMA `compose_qts(parent, local)` matching `+0x4da5879`,
/// `+0x4da5eb4`, and `+0x4da4ef5` with zero scalar FP ops or stack spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn compose_qts_simd(parent: QtsSimd, local: QtsSimd) -> QtsSimd {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_blend_ps, _mm_castpd_ps, _mm_castps_pd, _mm_fmadd_ps, _mm_fnmadd_ps,
        _mm_mul_ps, _mm_set1_ps, _mm_shuffle_pd, _mm_shuffle_ps, _mm_xor_ps,
    };
    let pq = parent.q;
    let ps = parent.s;
    let lq = local.q;

    let v = _mm_mul_ps(ps, local.t);
    let out_s = _mm_mul_ps(ps, local.s);

    // Quaternion vector rotation: `v + parent.t + 2*pq.w*(pq.xyz x v) + pq.xyz x (2*(pq.xyz x v))`
    let q_yzx = _mm_shuffle_ps::<0xc9>(pq, pq);
    let q_zxy = _mm_shuffle_ps::<0xd2>(pq, pq);
    let v_zxy = _mm_shuffle_ps::<0xd2>(v, v);
    let v_yzx = _mm_shuffle_ps::<0xc9>(v, v);
    let c = _mm_fnmadd_ps(q_zxy, v_yzx, _mm_mul_ps(q_yzx, v_zxy));
    let c2 = _mm_add_ps(c, c);
    let c2_zxy = _mm_shuffle_ps::<0xd2>(c2, c2);
    let c2_yzx = _mm_shuffle_ps::<0xc9>(c2, c2);
    let qxc2 = _mm_fnmadd_ps(q_zxy, c2_yzx, _mm_mul_ps(q_yzx, c2_zxy));
    let pw = _mm_shuffle_ps::<0xff>(pq, pq);
    let out_t = _mm_add_ps(_mm_fmadd_ps(pw, c2, _mm_add_ps(v, parent.t)), qxc2);

    // Hamilton product `pq * lq`
    let neg_lq = _mm_xor_ps(lq, _mm_set1_ps(-0.0f32));
    let px = _mm_shuffle_ps::<0x00>(pq, pq);
    let py = _mm_shuffle_ps::<0x55>(pq, pq);
    let pz = _mm_shuffle_ps::<0xaa>(pq, pq);

    let bx_tmp = _mm_blend_ps::<0x0a>(neg_lq, lq); // [-x, y, -z, w]
    let bx = _mm_shuffle_ps::<0x1b>(bx_tmp, bx_tmp); // [w, -z, y, -x]
    let by = _mm_castpd_ps(_mm_shuffle_pd::<0x01>(_mm_castps_pd(lq), _mm_castps_pd(neg_lq))); // [z, w, -x, -y]
    let bz_tmp = _mm_blend_ps::<0x09>(neg_lq, lq); // [x, -y, -z, w]
    let bz = _mm_shuffle_ps::<0xb1>(bz_tmp, bz_tmp); // [-y, x, w, -z]

    let mut out_q = _mm_mul_ps(pw, lq);
    out_q = _mm_fmadd_ps(px, bx, out_q);
    out_q = _mm_fmadd_ps(py, by, out_q);
    out_q = _mm_fmadd_ps(pz, bz, out_q);

    QtsSimd { q: out_q, t: out_t, s: out_s }
}

/// Loads a 48-byte aligned QTS transform directly into registers (scalar/tests).
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
unsafe fn load_qts(ptr: *const u8) -> Qts {
    unsafe {
        let p = ptr as *const [f32; 4];
        Qts { q: *p, t: *p.add(1), s: *p.add(2) }
    }
}

/// Stores a 48-byte aligned QTS transform (scalar/tests).
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
unsafe fn store_qts(ptr: *mut u8, v: Qts) {
    unsafe {
        let p = ptr as *mut [f32; 4];
        *p = v.q;
        *p.add(1) = v.t;
        *p.add(2) = v.s;
    }
}

/// Returns pointer to bone `idx`'s 64-byte bind/rest 4×4 matrix in `skel`.
#[inline(always)]
unsafe fn skel_bone_mat4(skel: *const u8, split: i32, idx: i32) -> *const [f32; 4] {
    unsafe {
        if idx < split {
            let sub = *(skel.add(0x18) as *const *const u8);
            let base = *(sub.add(0x30) as *const *const u8);
            base.offset((idx as isize) << 6) as *const [f32; 4]
        } else {
            let base = *(skel.add(0x1a0) as *const *const u8);
            base.offset(((idx - split) as isize) << 6) as *const [f32; 4]
        }
    }
}

/// Inlined `sub_144DA5A50`: returns direct parent bone index for `bone_idx`.
#[inline(always)]
unsafe fn skel_direct_parent(skel: *const u8, split: i32, bone_idx: i32) -> i32 {
    unsafe {
        if bone_idx < split {
            let sub = *(skel.add(0x18) as *const *const u8);
            let tbl = *(sub.add(0x40) as *const *const i16);
            *tbl.offset(bone_idx as isize) as i32
        } else {
            let tbl = *(skel.add(0x198) as *const *const i16);
            *tbl.offset((bone_idx - split) as isize) as i32
        }
    }
}

/// Packed AVX+FMA `M_a_inv * M_b -> QtsSimd` (zero `vhaddps`, zero `vrcpps+NR`,
/// single branch-selected Shepperd quaternion normalization).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn mat4_relative_to_qts_simd(m_a: *const [f32; 4], m_b: *const [f32; 4]) -> QtsSimd {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_broadcast_ss, _mm_cvtss_f32, _mm_div_ps, _mm_fmadd_ps, _mm_fnmsub_ps,
        _mm_loadu_ps, _mm_mul_ps, _mm_set_ps, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps,
        _mm_sqrt_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    };
    unsafe {
        let pa = m_a as *const f32;
        let pb = m_b as *const f32;
        let a0 = _mm_loadu_ps(pa);
        let a1 = _mm_loadu_ps(pa.add(4));
        let a2 = _mm_loadu_ps(pa.add(8));
        let zero = _mm_setzero_ps();

        // Transpose 3×3 `A` into columns `c0, c1, c2`
        let t0 = _mm_unpacklo_ps(a0, a2);
        let t1 = _mm_unpacklo_ps(a1, zero);
        let t2 = _mm_unpackhi_ps(a0, a2);
        let t3 = _mm_unpackhi_ps(a1, zero);
        let c0 = _mm_unpacklo_ps(t0, t1);
        let c1 = _mm_unpackhi_ps(t0, t1);
        let c2 = _mm_unpacklo_ps(t2, t3);

        // neg_t_a = -(c0 * a3.x + c1 * a3.y + c2 * a3.z)
        let ax3 = _mm_broadcast_ss(&*pa.add(12));
        let ay3 = _mm_broadcast_ss(&*pa.add(13));
        let az3 = _mm_broadcast_ss(&*pa.add(14));
        let neg_t = _mm_fnmsub_ps(c2, az3, _mm_fmadd_ps(c1, ay3, _mm_mul_ps(c0, ax3)));

        let b0 = _mm_loadu_ps(pb);
        let b1 = _mm_loadu_ps(pb.add(4));
        let b2 = _mm_loadu_ps(pb.add(8));
        let b3 = _mm_loadu_ps(pb.add(12));

        let m0 = _mm_fmadd_ps(
            b2,
            _mm_shuffle_ps::<0x00>(a2, a2),
            _mm_fmadd_ps(b1, _mm_shuffle_ps::<0x00>(a1, a1), _mm_mul_ps(b0, _mm_shuffle_ps::<0x00>(a0, a0))),
        );
        let m1 = _mm_fmadd_ps(
            b2,
            _mm_shuffle_ps::<0x55>(a2, a2),
            _mm_fmadd_ps(b1, _mm_shuffle_ps::<0x55>(a1, a1), _mm_mul_ps(b0, _mm_shuffle_ps::<0x55>(a0, a0))),
        );
        let m2 = _mm_fmadd_ps(
            b2,
            _mm_shuffle_ps::<0xaa>(a2, a2),
            _mm_fmadd_ps(b1, _mm_shuffle_ps::<0xaa>(a1, a1), _mm_mul_ps(b0, _mm_shuffle_ps::<0xaa>(a0, a0))),
        );
        let t_rel = _mm_fmadd_ps(
            b2,
            _mm_shuffle_ps::<0xaa>(neg_t, neg_t),
            _mm_fmadd_ps(b1, _mm_shuffle_ps::<0x55>(neg_t, neg_t), _mm_fmadd_ps(b0, _mm_shuffle_ps::<0x00>(neg_t, neg_t), b3)),
        );

        // Transpose `(m0, m1, m2)` to compute `[|m0|^2, |m1|^2, |m2|^2, 0]`
        let u0 = _mm_unpacklo_ps(m0, m2);
        let u1 = _mm_unpacklo_ps(m1, zero);
        let u2 = _mm_unpackhi_ps(m0, m2);
        let u3 = _mm_unpackhi_ps(m1, zero);
        let mc0 = _mm_unpacklo_ps(u0, u1);
        let mc1 = _mm_unpackhi_ps(u0, u1);
        let mc2 = _mm_unpacklo_ps(u2, u3);
        let sq = _mm_fmadd_ps(mc2, mc2, _mm_fmadd_ps(mc1, mc1, _mm_mul_ps(mc0, mc0)));

        let mut sq_arr = [0.0f32; 4];
        _mm_storeu_ps(sq_arr.as_mut_ptr(), sq);
        if sq_arr[0] * sq_arr[0] + sq_arr[1] * sq_arr[1] + sq_arr[2] * sq_arr[2] == 0.0 {
            return QtsSimd { q: _mm_set_ps(1.0, 0.0, 0.0, 0.0), t: t_rel, s: zero };
        }

        let scale = _mm_sqrt_ps(sq);
        let inv_scale = _mm_div_ps(_mm_set1_ps(1.0), scale);
        let r0 = _mm_mul_ps(m0, _mm_shuffle_ps::<0x00>(inv_scale, inv_scale));
        let r1 = _mm_mul_ps(m1, _mm_shuffle_ps::<0x55>(inv_scale, inv_scale));
        let r2 = _mm_mul_ps(m2, _mm_shuffle_ps::<0xaa>(inv_scale, inv_scale));

        let mut a_r0 = [0.0f32; 4];
        let mut a_r1 = [0.0f32; 4];
        let mut a_r2 = [0.0f32; 4];
        _mm_storeu_ps(a_r0.as_mut_ptr(), r0);
        _mm_storeu_ps(a_r1.as_mut_ptr(), r1);
        _mm_storeu_ps(a_r2.as_mut_ptr(), r2);

        let trace = a_r0[0] + a_r1[1] + a_r2[2];
        let raw_q = if trace > 0.0 {
            _mm_set_ps(1.0 + trace, a_r0[1] - a_r1[0], a_r2[0] - a_r0[2], a_r1[2] - a_r2[1])
        } else if a_r0[0] < a_r2[2] && a_r1[1] < a_r2[2] {
            _mm_set_ps(a_r0[1] - a_r1[0], 1.0 - a_r0[0] - a_r1[1] + a_r2[2], a_r1[2] + a_r2[1], a_r2[0] + a_r0[2])
        } else if a_r0[0] < a_r1[1] {
            _mm_set_ps(a_r2[0] - a_r0[2], a_r1[2] + a_r2[1], 1.0 - a_r0[0] + a_r1[1] - a_r2[2], a_r0[1] + a_r1[0])
        } else {
            _mm_set_ps(a_r1[2] - a_r2[1], a_r2[0] + a_r0[2], a_r0[1] + a_r1[0], 1.0 + a_r0[0] - a_r1[1] - a_r2[2])
        };

        let q2 = _mm_mul_ps(raw_q, raw_q);
        let q2_s1 = _mm_add_ps(q2, _mm_shuffle_ps::<0x4e>(q2, q2));
        let q2_sum = _mm_add_ps(q2_s1, _mm_shuffle_ps::<0xb1>(q2_s1, q2_s1));
        let inv_q = 1.0f32 / _mm_cvtss_f32(q2_sum).sqrt();
        let q = _mm_mul_ps(raw_q, _mm_set1_ps(inv_q));
        let s = _mm_set_ps(0.0, sq_arr[2].sqrt(), sq_arr[1].sqrt(), sq_arr[0].sqrt());

        QtsSimd { q, t: t_rel, s }
    }
}

/// Scalar fallback / unit-test entry for `mat4_relative_to_qts`.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline(always)]
unsafe fn mat4_relative_to_qts(m_a: *const [f32; 4], m_b: *const [f32; 4]) -> Qts {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma") {
            let mut out = Qts::IDENTITY;
            unsafe {
                let s = mat4_relative_to_qts_simd(m_a, m_b);
                store_qts_simd(&mut out as *mut Qts as *mut u8, s);
            }
            return out;
        }
    }
    unsafe {
        let a0 = *m_a;
        let a1 = *m_a.add(1);
        let a2 = *m_a.add(2);
        let a3 = *m_a.add(3);
        let b0 = *m_b;
        let b1 = *m_b.add(1);
        let b2 = *m_b.add(2);
        let b3 = *m_b.add(3);
        let ntx = -(a0[0] * a3[0] + a0[1] * a3[1] + a0[2] * a3[2]);
        let nty = -(a1[0] * a3[0] + a1[1] * a3[1] + a1[2] * a3[2]);
        let ntz = -(a2[0] * a3[0] + a2[1] * a3[1] + a2[2] * a3[2]);
        let m0 = [
            a0[0] * b0[0] + a1[0] * b1[0] + a2[0] * b2[0],
            a0[0] * b0[1] + a1[0] * b1[1] + a2[0] * b2[1],
            a0[0] * b0[2] + a1[0] * b1[2] + a2[0] * b2[2],
            a0[0] * b0[3] + a1[0] * b1[3] + a2[0] * b2[3],
        ];
        let m1 = [
            a0[1] * b0[0] + a1[1] * b1[0] + a2[1] * b2[0],
            a0[1] * b0[1] + a1[1] * b1[1] + a2[1] * b2[1],
            a0[1] * b0[2] + a1[1] * b1[2] + a2[1] * b2[2],
            a0[1] * b0[3] + a1[1] * b1[3] + a2[1] * b2[3],
        ];
        let m2 = [
            a0[2] * b0[0] + a1[2] * b1[0] + a2[2] * b2[0],
            a0[2] * b0[1] + a1[2] * b1[1] + a2[2] * b2[1],
            a0[2] * b0[2] + a1[2] * b1[2] + a2[2] * b2[2],
            a0[2] * b0[3] + a1[2] * b1[3] + a2[2] * b2[3],
        ];
        let t_rel = [
            b3[0] + ntx * b0[0] + nty * b1[0] + ntz * b2[0],
            b3[1] + ntx * b0[1] + nty * b1[1] + ntz * b2[1],
            b3[2] + ntx * b0[2] + nty * b1[2] + ntz * b2[2],
            b3[3] + ntx * b0[3] + nty * b1[3] + ntz * b2[3],
        ];
        let sq0 = m0[0] * m0[0] + m0[1] * m0[1] + m0[2] * m0[2];
        let sq1 = m1[0] * m1[0] + m1[1] * m1[1] + m1[2] * m1[2];
        let sq2 = m2[0] * m2[0] + m2[1] * m2[1] + m2[2] * m2[2];
        if sq0 * sq0 + sq1 * sq1 + sq2 * sq2 == 0.0 {
            return Qts { q: [0.0, 0.0, 0.0, 1.0], t: t_rel, s: [0.0, 0.0, 0.0, 0.0] };
        }
        let (s0, s1, s2) = (sq0.sqrt(), sq1.sqrt(), sq2.sqrt());
        let (inv0, inv1, inv2) = (1.0 / s0, 1.0 / s1, 1.0 / s2);
        let (r0x, r0y, r0z) = (m0[0] * inv0, m0[1] * inv0, m0[2] * inv0);
        let (r1x, r1y, r1z) = (m1[0] * inv1, m1[1] * inv1, m1[2] * inv1);
        let (r2x, r2y, r2z) = (m2[0] * inv2, m2[1] * inv2, m2[2] * inv2);
        let trace = r0x + r1y + r2z;
        let raw_q = if trace > 0.0 {
            [r1z - r2y, r2x - r0z, r0y - r1x, 1.0 + trace]
        } else if r0x < r2z && r1y < r2z {
            [r2x + r0z, r1z + r2y, 1.0 - r0x - r1y + r2z, r0y - r1x]
        } else if r0x < r1y {
            [r0y + r1x, 1.0 - r0x + r1y - r2z, r1z + r2y, r2x - r0z]
        } else {
            [1.0 + r0x - r1y - r2z, r0y + r1x, r2x + r0z, r1z - r2y]
        };
        let inv_q = 1.0 / (raw_q[0] * raw_q[0] + raw_q[1] * raw_q[1] + raw_q[2] * raw_q[2] + raw_q[3] * raw_q[3]).sqrt();
        Qts {
            q: [raw_q[0] * inv_q, raw_q[1] * inv_q, raw_q[2] * inv_q, raw_q[3] * inv_q],
            t: t_rel,
            s: [s0, s1, s2, 0.0],
        }
    }
}

/// Out-of-line missing-parent helper for `ANIM_UpdateBoneChainTransforms`,
/// `ANIM_ComposeRelativeBoneQuatTransform` (`+0x4da5ae0`), and
/// `ANIM_BuildBoneSkinningMatricesEx` (`+0x4e333f0`). Kept out-of-line to hold
/// down hot-loop XMM register pressure, but NOT `#[cold]` (live perf shows
/// ~0.32% CPU here) so LLVM places it in hot `.text` and optimizes for speed,
/// overlapping `m_a` and `parent_world` prefetches with `parent_table` /
/// `mat4_relative_to_qts_simd`.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn compose_relative_bone_qts_cold(
    skel: *const u8,
    buf_base: *const u8,
    total_bones: isize,
    remap_base: *const i16,
    parent_table: *const i16,
    split: i32,
    bone_idx: i32,
    out: *mut u8,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    unsafe {
        let m_a = skel_bone_mat4(skel, split, bone_idx);
        _mm_prefetch(m_a as *const i8, _MM_HINT_T0);
        let parent_bone = *parent_table.offset(bone_idx as isize) as i32;
        let res = if parent_bone == -1 {
            let root = load_qts_simd(buf_base.offset(total_bones * 48));
            compose_qts_simd(root, qts_identity_simd())
        } else {
            let m_b = skel_bone_mat4(skel, split, parent_bone);
            _mm_prefetch(m_b as *const i8, _MM_HINT_T0);
            let parent_slot = *remap_base.offset(parent_bone as isize) as isize;
            let parent_world_ptr = buf_base.offset(total_bones * 48 + parent_slot * 48 + 0x30);
            _mm_prefetch(parent_world_ptr as *const i8, _MM_HINT_T0);
            let rel = mat4_relative_to_qts_simd(m_a, m_b);
            let parent_world = load_qts_simd(parent_world_ptr);
            compose_qts_simd(parent_world, rel)
        };
        store_qts_simd(out, res);
    }
}

/// Replacement for `ANIM_ComposeRelativeBoneQuatTransform` (`+0x4da5ae0`, 1258 B, LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_compose_relative_bone_qts(
    skel: *const u8,
    out: *mut u8,
    bone_idx: i32,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let parent_table = remap_base.add(remap_stride);
        let split = *(skel.add(0x1d0) as *const i32);
        compose_relative_bone_qts_cold(
            skel,
            buf_base,
            total_bones,
            remap_base,
            parent_table,
            split,
            bone_idx,
            out,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let parent_table = remap_base.add(remap_stride);
        let split = *(skel.add(0x1d0) as *const i32);
        let parent_bone = *parent_table.offset(bone_idx as isize) as i32;
        let res = if parent_bone == -1 {
            compose_qts(load_qts(buf_base.offset(total_bones * 48)), Qts::IDENTITY)
        } else {
            let rel = mat4_relative_to_qts(
                skel_bone_mat4(skel, split, bone_idx),
                skel_bone_mat4(skel, split, parent_bone),
            );
            let parent_slot = *remap_base.offset(parent_bone as isize) as isize;
            compose_qts(load_qts(buf_base.offset(total_bones * 48 + parent_slot * 48 + 0x30)), rel)
        };
        store_qts(out, res);
    }
}

/// Core of `ANIM_ComputeBoneDeltaQuatTransform` (`+0x4da50b0`) using native AVX+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn compute_bone_delta_qts_simd(
    skel: *const u8,
    remap_base: *const i16,
    remap_stride: usize,
    split: i32,
    bone_idx: i32,
) -> Option<QtsSimd> {
    unsafe {
        let remapped_parent = *remap_base.add(remap_stride).offset(bone_idx as isize) as i32;
        if remapped_parent == -1 {
            return None;
        }
        let direct_parent = skel_direct_parent(skel, split, bone_idx);
        if direct_parent == remapped_parent {
            return None;
        }
        let m_a = skel_bone_mat4(skel, split, direct_parent);
        let m_b = skel_bone_mat4(skel, split, remapped_parent);
        Some(mat4_relative_to_qts_simd(m_a, m_b))
    }
}

/// Replacement for `ANIM_ComputeBoneDeltaQuatTransform` (`+0x4da50b0`, 1073 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_compute_bone_delta_qts(
    skel: *const u8,
    out: *mut u8,
    bone_idx: i32,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let split = *(skel.add(0x1d0) as *const i32);
        let qts = compute_bone_delta_qts_simd(skel, remap_base, remap_stride, split, bone_idx)
            .unwrap_or_else(|| qts_identity_simd());
        store_qts_simd(out, qts);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let split = *(skel.add(0x1d0) as *const i32);
        let remapped_parent = *remap_base.add(remap_stride).offset(bone_idx as isize) as i32;
        let qts = if remapped_parent == -1 {
            Qts::IDENTITY
        } else {
            let direct_parent = skel_direct_parent(skel, split, bone_idx);
            if direct_parent == remapped_parent {
                Qts::IDENTITY
            } else {
                mat4_relative_to_qts(
                    skel_bone_mat4(skel, split, direct_parent),
                    skel_bone_mat4(skel, split, remapped_parent),
                )
            }
        };
        store_qts(out, qts);
    }
}

/// Replacement for `ANIM_UpdateSingleBoneWorldTransform` (`+0x4da4e20`, 655 B).
/// Native AVX+FMA `compose_qts_simd` in registers + identity delta skip.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn anim_update_single_bone_world_simd(skel: *mut u8, bone_idx: i32) {
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *mut u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let split = *(skel.add(0x1d0) as *const i32);

        let local_slot = *remap_base.offset(bone_idx as isize) as isize;
        let local = load_qts_simd(buf_base.offset(local_slot * 48));

        let mid = match compute_bone_delta_qts_simd(skel, remap_base, remap_stride, split, bone_idx) {
            Some(delta) => compose_qts_simd(delta, local),
            None => local,
        };

        let parent_bone = *remap_base.add(remap_stride).offset(bone_idx as isize) as isize;
        let parent_slot = if parent_bone == -1 {
            -1isize
        } else {
            *remap_base.offset(parent_bone) as isize
        };
        let world_base = buf_base.offset(total_bones * 48 + 0x30);
        let parent_world = load_qts_simd(world_base.offset(parent_slot * 48));
        let out = compose_qts_simd(parent_world, mid);
        store_qts_simd(world_base.offset(local_slot * 48), out);
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_update_single_bone_world(skel: *mut u8, bone_idx: i32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        anim_update_single_bone_world_simd(skel, bone_idx);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *mut u8);
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let split = *(skel.add(0x1d0) as *const i32);
        let local_slot = *remap_base.offset(bone_idx as isize) as isize;
        let local = load_qts(buf_base.offset(local_slot * 48));
        let parent_bone = *remap_base.add(remap_stride).offset(bone_idx as isize) as i32;
        let mid = if parent_bone == -1 {
            local
        } else {
            let direct_parent = skel_direct_parent(skel, split, bone_idx);
            if direct_parent == parent_bone {
                local
            } else {
                let d = mat4_relative_to_qts(
                    skel_bone_mat4(skel, split, direct_parent),
                    skel_bone_mat4(skel, split, parent_bone),
                );
                compose_qts(d, local)
            }
        };
        let parent_slot = if parent_bone == -1 {
            -1isize
        } else {
            *remap_base.offset(parent_bone as isize) as isize
        };
        let world_base = buf_base.offset(total_bones * 48 + 0x30);
        let parent_world = load_qts(world_base.offset(parent_slot * 48));
        store_qts(world_base.offset(local_slot * 48), compose_qts(parent_world, mid));
    }
}

/// Inlined `sub_144DA5A80` (`0.220%` total CPU) returning `QtsSimd` directly in
/// 3 XMM registers (zero 48-byte stack round-trip).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn gather_bone_qts_with_defaults_simd(
    src_buf: *const u8,
    idx_ptr: *const u16,
    defaults: *const u8,
) -> QtsSimd {
    use std::arch::x86_64::{
        _mm_blendv_ps, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_ps, _mm_loadu_si128,
        _mm_set1_epi32,
    };
    unsafe {
        let i_q = (*idx_ptr.add(1) & 0x7fff) as usize;
        let i_t = (*idx_ptr & 0x7fff) as usize;
        let i_s = (*idx_ptr.add(2) & 0x7fff) as usize;

        let ones = _mm_set1_epi32(-1);
        let vq = _mm_loadu_si128(src_buf.add(i_q * 4) as *const _);
        let vt = _mm_loadu_si128(src_buf.add(i_t * 4) as *const _);
        let vs = _mm_loadu_si128(src_buf.add(i_s * 4) as *const _);
        let dq = _mm_loadu_ps(defaults as *const f32);
        let dt = _mm_loadu_ps(defaults.add(0x10) as *const f32);
        let ds = _mm_loadu_ps(defaults.add(0x20) as *const f32);
        let mq = _mm_castsi128_ps(_mm_cmpeq_epi32(vq, ones));
        let mt = _mm_castsi128_ps(_mm_cmpeq_epi32(vt, ones));
        let ms = _mm_castsi128_ps(_mm_cmpeq_epi32(vs, ones));
        QtsSimd {
            q: _mm_blendv_ps(_mm_castsi128_ps(vq), dq, mq),
            t: _mm_blendv_ps(_mm_castsi128_ps(vt), dt, mt),
            s: _mm_blendv_ps(_mm_castsi128_ps(vs), ds, ms),
        }
    }
}

/// Core AVX+FMA loop for `ANIM_UpdateBoneChainTransforms` (`+0x4da5740`):
/// keeps all bone QTS values in native `__m128` registers, uses packed AVX+FMA
/// `compose_qts_simd`, keeps the rare missing-parent fallback out-of-line
/// (`#[cold] #[inline(never)]`) to avoid spilling callee-saved XMM regs in the
/// hot loop, and prefetches upcoming bone descriptors 4 ahead.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn anim_update_bone_chain_transforms_simd(
    skel: *mut u8,
    src_buf: *const u8,
    idx_buf: *const u16,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch, _mm_sfence};
    unsafe {
        let num_groups = *(skel.add(0x14) as *const u32) as usize;
        if num_groups == 0 {
            _mm_sfence();
            return;
        }

        let total_bones = *(skel.add(0x1d8) as *const u32) as isize;
        let buf_base = *(skel as *const *mut u8);
        let root_ptr = buf_base.offset(total_bones * 48);
        let world_base = root_ptr.add(0x30);
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let parent_table = remap_base.add(remap_stride);
        let split = *(skel.add(0x1d0) as *const i32);
        let first_group = *(skel.add(0x18) as *const *const u8);
        let parent_lo = if !first_group.is_null() {
            *(first_group.add(0x40) as *const *const i16)
        } else {
            std::ptr::null()
        };
        let parent_hi = *(skel.add(0x198) as *const *const i16);

        let mut bone_idx: i32 = 0;
        let mut out_idx: isize = 0;

        for g in 0..num_groups {
            let group = *(skel.add(0x18 + g * 8) as *const *const u8);
            let bone_count = *(group.add(0x6c) as *const u16) as usize;
            if bone_count == 0 {
                continue;
            }
            let mut defaults_ptr = *(group.add(0x28) as *const *const u8);
            let mut idx_ptr = idx_buf.offset((bone_idx as isize) * 6);

            for rem in (1..=bone_count).rev() {
                if rem > 4 {
                    _mm_prefetch(defaults_ptr.add(0x50 * 4) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(idx_ptr.add(24) as *const i8, _MM_HINT_T0);
                }

                if *remap_base.offset(bone_idx as isize) != -1 {
                    let local = gather_bone_qts_with_defaults_simd(src_buf, idx_ptr, defaults_ptr);

                    let parent_bone = if bone_idx < split {
                        *parent_lo.offset(bone_idx as isize) as i32
                    } else {
                        *parent_hi.offset((bone_idx - split) as isize) as i32
                    };

                    let parent_world = if parent_bone == -1 {
                        load_qts_simd(root_ptr)
                    } else {
                        let parent_slot = *remap_base.offset(parent_bone as isize) as isize;
                        if parent_slot == -1 {
                            #[repr(C, align(16))]
                            struct AlignedQts([u8; 48]);
                            let mut tmp = std::mem::MaybeUninit::<AlignedQts>::uninit();
                            compose_relative_bone_qts_cold(
                                skel,
                                buf_base,
                                total_bones,
                                remap_base,
                                parent_table,
                                split,
                                parent_bone,
                                tmp.as_mut_ptr() as *mut u8,
                            );
                            load_qts_simd(tmp.as_ptr() as *const u8)
                        } else {
                            load_qts_simd(world_base.offset(parent_slot * 48))
                        }
                    };

                    let world = compose_qts_simd(parent_world, local);
                    let byte_off = out_idx * 48;
                    store_qts_simd(world_base.offset(byte_off), world);
                    stream_store_qts_simd(buf_base.offset(byte_off), local);
                    out_idx += 1;
                }

                bone_idx += 1;
                idx_ptr = idx_ptr.add(6);
                defaults_ptr = defaults_ptr.add(0x50);
            }
        }

        _mm_sfence();
    }
}

/// Replacement for `ANIM_UpdateBoneChainTransforms` (`+0x4da5740`, 782 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_update_bone_chain_transforms(
    skel: *mut u8,
    src_buf: *const u8,
    idx_buf: *const u16,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        anim_update_bone_chain_transforms_simd(skel, src_buf, idx_buf);
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let num_groups = *(skel.add(0x14) as *const u32) as usize;
        if num_groups == 0 {
            return;
        }
        let total_bones = *(skel.add(0x1d8) as *const u32) as isize;
        let buf_base = *(skel as *const *mut u8);
        let root_ptr = buf_base.offset(total_bones * 48);
        let world_base = root_ptr.add(0x30);
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let parent_table = remap_base.add(remap_stride);
        let split = *(skel.add(0x1d0) as *const i32);
        let first_group = *(skel.add(0x18) as *const *const u8);
        let parent_lo = if !first_group.is_null() {
            *(first_group.add(0x40) as *const *const i16)
        } else {
            std::ptr::null()
        };
        let parent_hi = *(skel.add(0x198) as *const *const i16);
        let mut bone_idx: i32 = 0;
        let mut out_idx: isize = 0;
        for g in 0..num_groups {
            let group = *(skel.add(0x18 + g * 8) as *const *const u8);
            let bone_count = *(group.add(0x6c) as *const u16) as usize;
            let mut defaults_ptr = *(group.add(0x28) as *const *const u8);
            let mut idx_ptr = idx_buf.offset((bone_idx as isize) * 6);
            for _ in 0..bone_count {
                if *remap_base.offset(bone_idx as isize) != -1 {
                    let pick = |src_off: usize, def_off: usize| -> [f32; 4] {
                        let s = *(src_buf.add(src_off) as *const [u32; 4]);
                        let d = *(defaults_ptr.add(def_off) as *const [f32; 4]);
                        [
                            if s[0] == u32::MAX { d[0] } else { f32::from_bits(s[0]) },
                            if s[1] == u32::MAX { d[1] } else { f32::from_bits(s[1]) },
                            if s[2] == u32::MAX { d[2] } else { f32::from_bits(s[2]) },
                            if s[3] == u32::MAX { d[3] } else { f32::from_bits(s[3]) },
                        ]
                    };
                    let local = Qts {
                        q: pick((*idx_ptr.add(1) & 0x7fff) as usize * 4, 0x00),
                        t: pick((*idx_ptr & 0x7fff) as usize * 4, 0x10),
                        s: pick((*idx_ptr.add(2) & 0x7fff) as usize * 4, 0x20),
                    };
                    let parent_bone = if bone_idx < split {
                        *parent_lo.offset(bone_idx as isize) as i32
                    } else {
                        *parent_hi.offset((bone_idx - split) as isize) as i32
                    };
                    let parent_world = if parent_bone == -1 {
                        load_qts(root_ptr)
                    } else {
                        let parent_slot = *remap_base.offset(parent_bone as isize) as isize;
                        if parent_slot == -1 {
                            let gp = *parent_table.offset(parent_bone as isize) as i32;
                            if gp == -1 {
                                compose_qts(load_qts(root_ptr), Qts::IDENTITY)
                            } else {
                                let rel = mat4_relative_to_qts(
                                    skel_bone_mat4(skel, split, parent_bone),
                                    skel_bone_mat4(skel, split, gp),
                                );
                                let gp_slot = *remap_base.offset(gp as isize) as isize;
                                compose_qts(load_qts(world_base.offset(gp_slot * 48)), rel)
                            }
                        } else {
                            load_qts(world_base.offset(parent_slot * 48))
                        }
                    };
                    let world = compose_qts(parent_world, local);
                    let byte_off = out_idx * 48;
                    store_qts(world_base.offset(byte_off), world);
                    store_qts(buf_base.offset(byte_off), local);
                    out_idx += 1;
                }
                bone_idx += 1;
                idx_ptr = idx_ptr.add(6);
                defaults_ptr = defaults_ptr.add(0x50);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Software occlusion rasterizer 4×3 tile binner (`OCCL_BinRasterTriangle`,
// `+0x4de98b0`, 1611 B, 0.207% CPU).
// ----------------------------------------------------------------------------

/// Cold slow path for triangles surviving backface, small-depth, and subpixel
/// culls. Takes ONLY the original 7 pointer/int arguments (no `[f32; 4]` value
/// copies on the stack!) so the fast-entry wrapper can run strictly in Win64
/// volatile registers (`xmm0..xmm5`) with ZERO callee-saved XMM spills (`160 B`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_bin_raster_triangle_slow(
    binner: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_buf: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
    small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8,
) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe {
            occl_bin_raster_triangle_slow_avx(
                binner,
                v0_ptr,
                v1_ptr,
                v2_ptr,
                tri_out_buf,
                local_tri_idx,
                base_tri_idx,
                small_tri_cb,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let v0 = *v0_ptr;
        let v1 = *v1_ptr;
        let v2 = *v2_ptr;
        let ex = [v0[0] - v1[0], v1[0] - v2[0], v2[0] - v0[0]];
        let ey = [v0[1] - v1[1], v1[1] - v2[1], v2[1] - v0[1]];
        let area2 = ex[0] * ey[2] - ey[0] * ex[2];
        let min_xy = [v0[0].min(v1[0]).min(v2[0]).floor(), v0[1].min(v1[1]).min(v2[1]).floor()];
        let max_xy = [v0[0].max(v1[0]).max(v2[0]), v0[1].max(v1[1]).max(v2[1])];
        let dx = max_xy[0] - min_xy[0];
        let dy = max_xy[1] - min_xy[1];
        let extent = if dx > dy { dx } else { dy };
        let flags = *(binner.add(0xf4) as *const u32);
        let inv_z0 = 1.0f32 / v0[2];
        let inv_z1 = 1.0f32 / v1[2];
        let inv_z2 = 1.0f32 / v2[2];
        let dz0 = inv_z0 - inv_z1;
        let dz2 = inv_z2 - inv_z0;
        let inv_area = 1.0f32 / area2;
        let dz_dx = inv_area * (dz2 * ey[0] - ey[2] * dz0);
        let dz_dy = inv_area * (dz0 * ex[2] - dz2 * ex[0]);
        let z_const = inv_z0 + dz_dx * v0[0] + dz_dy * v0[1];
        let ec0 = ey[0] * v0[0] - ex[0] * v0[1];
        let ec1 = ey[1] * v1[0] - ex[1] * v1[1];
        let ec2 = ey[2] * v2[0] - ex[2] * v2[1];
        #[repr(C, align(16))]
        struct TriData([[f32; 4]; 4]);
        let tri_data = TriData([
            [ec0, ec1, ec2, z_const],
            [ex[0], ex[1], ex[2], -dz_dy],
            [ey[0], ey[1], ey[2], dz_dx],
            [min_xy[0], max_xy[0], min_xy[1], max_xy[1]],
        ]);
        if 2.0f32 >= extent && (flags & 4) != 0 && small_tri_cb(tri_data.0.as_ptr()) == 0 {
            return 0;
        }
        const X_LEFT: [f32; 4] = [0.0, 32.0, 64.0, 96.0];
        const X_RIGHT: [f32; 4] = [32.0, 64.0, 96.0, 128.0];
        const Y_LO: [f32; 3] = [0.0, 24.0, 48.0];
        const Y_HI: [f32; 3] = [24.0, 48.0, 72.0];
        let mut tile_mask = 0u32;
        let mut b0 = ey[0] * (if ey[0] < 0.0 { 32.0 } else { 0.0 }) - ex[0] * (if ex[0] >= 0.0 { 24.0 } else { 0.0 });
        let mut b1 = ey[1] * (if ey[1] < 0.0 { 32.0 } else { 0.0 }) - ex[1] * (if ex[1] >= 0.0 { 24.0 } else { 0.0 });
        let mut b2 = ey[2] * (if ey[2] < 0.0 { 32.0 } else { 0.0 }) - ex[2] * (if ex[2] >= 0.0 { 24.0 } else { 0.0 });
        for r in 0..3 {
            if min_xy[1] < Y_HI[r] && Y_LO[r] < max_xy[1] {
                for c in 0..4 {
                    if X_LEFT[c] < max_xy[0]
                        && min_xy[0] < X_RIGHT[c]
                        && b0 < ec0 - X_LEFT[c] * ey[0]
                        && b1 < ec1 - X_LEFT[c] * ey[1]
                        && b2 < ec2 - X_LEFT[c] * ey[2]
                    {
                        tile_mask |= 1u32 << (r * 4 + c);
                    }
                }
            }
            b0 -= ex[0] * 24.0;
            b1 -= ex[1] * 24.0;
            b2 -= ex[2] * 24.0;
        }
        if tile_mask == 0 {
            return 0;
        }
        let out_dst = tri_out_buf.offset((local_tri_idx as isize) << 6) as *mut [f32; 4];
        *out_dst = tri_data.0[0];
        *out_dst.add(1) = tri_data.0[1];
        *out_dst.add(2) = tri_data.0[2];
        *out_dst.add(3) = tri_data.0[3];
        let tri_id = local_tri_idx.wrapping_add(base_tri_idx) as u16;
        let (cnt_off, step): (usize, i32) = if 4.0f32 >= extent { (0x30, -1) } else { (0x00, 1) };
        let counters = binner.add(cnt_off) as *mut i32;
        let mut active = tile_mask;
        while active != 0 {
            let t = active.trailing_zeros() as usize;
            active &= active - 1;
            let cnt = *counters.add(t);
            *(binner.add(0xfc + t * 0xe00) as *mut u16).offset(cnt as isize) = tri_id;
            *counters.add(t) = cnt.wrapping_add(step);
        }
        1
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_bin_raster_triangle_slow_avx(
    binner: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_buf: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
    small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8,
) -> u8 {
    use std::arch::x86_64::{
        _mm_and_ps, _mm_cmpge_ps, _mm_cmplt_ps, _mm_cvtss_f32, _mm_div_ps, _mm_floor_ps,
        _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps, _mm_insert_ps, _mm_loadu_ps, _mm_max_ps,
        _mm_max_ss, _mm_min_ps, _mm_movehdup_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set_ps,
        _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps, _mm_store_ps, _mm_storeu_ps, _mm_sub_ps,
        _mm_unpackhi_ps, _mm_unpacklo_ps, _mm_xor_ps,
    };
    unsafe {
        let v0 = _mm_loadu_ps(v0_ptr as *const f32);
        let v1 = _mm_loadu_ps(v1_ptr as *const f32);
        let v2 = _mm_loadu_ps(v2_ptr as *const f32);
        let zero = _mm_setzero_ps();

        // Transpose `(v0, v1, v2)` -> `vx`, `vy`, `vz`
        let xy02 = _mm_unpacklo_ps(v0, v2);
        let xy1z = _mm_unpacklo_ps(v1, zero);
        let vx = _mm_unpacklo_ps(xy02, xy1z);
        let vy = _mm_unpackhi_ps(xy02, xy1z);
        let zw02 = _mm_unpackhi_ps(v0, v2);
        let zw1z = _mm_unpackhi_ps(v1, zero);
        let vz = _mm_unpacklo_ps(zw02, zw1z);

        let ex = _mm_sub_ps(vx, _mm_shuffle_ps::<0xc9>(vx, vx));
        let ey = _mm_sub_ps(vy, _mm_shuffle_ps::<0xc9>(vy, vy));

        let ex0 = _mm_shuffle_ps::<0x00>(ex, ex);
        let ey0 = _mm_shuffle_ps::<0x00>(ey, ey);
        let ex2 = _mm_shuffle_ps::<0xaa>(ex, ex);
        let ey2 = _mm_shuffle_ps::<0xaa>(ey, ey);
        let area2 = _mm_fmsub_ps(ex0, ey2, _mm_mul_ps(ey0, ex2));

        let min_v = _mm_floor_ps(_mm_min_ps(_mm_min_ps(v0, v1), v2));
        let max_v = _mm_max_ps(_mm_max_ps(v0, v1), v2);
        let diff = _mm_sub_ps(max_v, min_v);
        let extent = _mm_cvtss_f32(_mm_max_ss(diff, _mm_movehdup_ps(diff)));

        let inv_z = _mm_div_ps(_mm_set1_ps(1.0), vz);
        let dz = _mm_sub_ps(inv_z, _mm_shuffle_ps::<0xc9>(inv_z, inv_z));
        let dz0 = _mm_shuffle_ps::<0x00>(dz, dz);
        let dz2 = _mm_shuffle_ps::<0xaa>(dz, dz);

        let inv_area = _mm_div_ps(_mm_set1_ps(1.0), area2);
        let dz_dx = _mm_mul_ps(inv_area, _mm_fmsub_ps(dz2, ey0, _mm_mul_ps(ey2, dz0)));
        let dz_dy = _mm_mul_ps(inv_area, _mm_fmsub_ps(dz0, ex2, _mm_mul_ps(dz2, ex0)));
        let z_const = _mm_fmadd_ps(
            dz_dy,
            _mm_shuffle_ps::<0x55>(v0, v0),
            _mm_fmadd_ps(dz_dx, _mm_shuffle_ps::<0x00>(v0, v0), _mm_shuffle_ps::<0x00>(inv_z, inv_z)),
        );

        let ec = _mm_fnmadd_ps(ex, vy, _mm_mul_ps(ey, vx));

        #[repr(C, align(16))]
        struct TriData([[f32; 4]; 4]);
        let mut tri_data = TriData([[0.0; 4]; 4]);
        let r0_vec = _mm_insert_ps::<0x30>(ec, z_const);
        let neg_dz_dy = _mm_xor_ps(dz_dy, _mm_set1_ps(-0.0f32));
        let r1_vec = _mm_insert_ps::<0x30>(ex, neg_dz_dy);
        let r2_vec = _mm_insert_ps::<0x30>(ey, dz_dx);
        let r3_vec = _mm_unpacklo_ps(min_v, max_v);
        _mm_store_ps(tri_data.0[0].as_mut_ptr(), r0_vec);
        _mm_store_ps(tri_data.0[1].as_mut_ptr(), r1_vec);
        _mm_store_ps(tri_data.0[2].as_mut_ptr(), r2_vec);
        _mm_store_ps(tri_data.0[3].as_mut_ptr(), r3_vec);

        let flags = *(binner.add(0xf4) as *const u32);
        if 2.0f32 >= extent && (flags & 4) != 0 && small_tri_cb(tri_data.0.as_ptr()) == 0 {
            return 0;
        }

        // Packed 4-column SSE tile coverage for all 3 rows (screen 128×72, tiles 32×24).
        let x_left = _mm_set_ps(96.0, 64.0, 32.0, 0.0);
        let x_right = _mm_set_ps(128.0, 96.0, 64.0, 32.0);
        let min_x = _mm_shuffle_ps::<0x00>(min_v, min_v);
        let max_x = _mm_shuffle_ps::<0x00>(max_v, max_v);
        let col_x = _mm_and_ps(_mm_cmplt_ps(x_left, max_x), _mm_cmplt_ps(min_x, x_right));
        if _mm_movemask_ps(col_x) == 0 {
            return 0;
        }

        let tx = _mm_and_ps(_mm_cmplt_ps(ey, zero), _mm_set1_ps(32.0));
        let ty = _mm_and_ps(_mm_cmpge_ps(ex, zero), _mm_set1_ps(24.0));
        let step_y = _mm_mul_ps(ex, _mm_set1_ps(24.0));
        let bias0 = _mm_fmsub_ps(ey, tx, _mm_mul_ps(ex, ty));
        let bias1 = _mm_sub_ps(bias0, step_y);
        let bias2 = _mm_sub_ps(bias1, step_y);

        let e0_col = _mm_fnmadd_ps(x_left, ey0, _mm_shuffle_ps::<0x00>(ec, ec));
        let e1_col = _mm_fnmadd_ps(x_left, _mm_shuffle_ps::<0x55>(ey, ey), _mm_shuffle_ps::<0x55>(ec, ec));
        let e2_col = _mm_fnmadd_ps(x_left, ey2, _mm_shuffle_ps::<0xaa>(ec, ec));

        let min_y = _mm_cvtss_f32(_mm_movehdup_ps(min_v));
        let max_y = _mm_cvtss_f32(_mm_movehdup_ps(max_v));

        let mut tile_mask = 0u32;
        if min_y < 24.0 && 0.0 < max_y {
            let m0 = _mm_and_ps(
                _mm_and_ps(
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x00>(bias0, bias0), e0_col),
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x55>(bias0, bias0), e1_col),
                ),
                _mm_and_ps(_mm_cmplt_ps(_mm_shuffle_ps::<0xaa>(bias0, bias0), e2_col), col_x),
            );
            tile_mask |= _mm_movemask_ps(m0) as u32;
        }
        if min_y < 48.0 && 24.0 < max_y {
            let m1 = _mm_and_ps(
                _mm_and_ps(
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x00>(bias1, bias1), e0_col),
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x55>(bias1, bias1), e1_col),
                ),
                _mm_and_ps(_mm_cmplt_ps(_mm_shuffle_ps::<0xaa>(bias1, bias1), e2_col), col_x),
            );
            tile_mask |= (_mm_movemask_ps(m1) as u32) << 4;
        }
        if min_y < 72.0 && 48.0 < max_y {
            let m2 = _mm_and_ps(
                _mm_and_ps(
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x00>(bias2, bias2), e0_col),
                    _mm_cmplt_ps(_mm_shuffle_ps::<0x55>(bias2, bias2), e1_col),
                ),
                _mm_and_ps(_mm_cmplt_ps(_mm_shuffle_ps::<0xaa>(bias2, bias2), e2_col), col_x),
            );
            tile_mask |= (_mm_movemask_ps(m2) as u32) << 8;
        }

        if tile_mask == 0 {
            return 0;
        }

        let out_dst = tri_out_buf.offset((local_tri_idx as isize) << 6) as *mut f32;
        _mm_storeu_ps(out_dst, r0_vec);
        _mm_storeu_ps(out_dst.add(4), r1_vec);
        _mm_storeu_ps(out_dst.add(8), r2_vec);
        _mm_storeu_ps(out_dst.add(12), r3_vec);

        let tri_id = local_tri_idx.wrapping_add(base_tri_idx) as u16;
        let (cnt_off, step): (usize, i32) = if 4.0f32 >= extent { (0x30, -1) } else { (0x00, 1) };
        let counters = binner.add(cnt_off) as *mut i32;

        let mut active = tile_mask;
        while active != 0 {
            let t = active.trailing_zeros() as usize;
            active &= active - 1;
            let cnt = *counters.add(t);
            *(binner.add(0xfc + t * 0xe00) as *mut u16).offset(cnt as isize) = tri_id;
            *counters.add(t) = cnt.wrapping_add(step);
        }
        1
    }
}

/// Fast-entry cull check for `OCCL_BinRasterTriangle` (`+0x4de98b0`):
/// executes backface, small-triangle depth, and subpixel culls using ONLY
/// Win64 volatile registers (`xmm0..xmm5`) with direct SSE `vminps`/`vmaxps`/`vroundps`
/// (zero `vcmpunordps`/`vblendvps`, zero callee-saved spills on culled tris).
#[inline(always)]
unsafe fn occl_bin_raster_triangle_is_culled(
    binner: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{
            _mm_add_ps, _mm_cmpeq_ps, _mm_cvtss_f32, _mm_floor_ps, _mm_loadu_ps, _mm_max_ps,
            _mm_max_ss, _mm_min_ps, _mm_movehdup_ps, _mm_movemask_ps, _mm_mul_ps, _mm_round_ps,
            _mm_set1_ps, _mm_shuffle_ps, _mm_sub_ps, _mm_sub_ss, _MM_FROUND_NO_EXC,
            _MM_FROUND_TO_ZERO,
        };
        let v0 = _mm_loadu_ps(v0_ptr as *const f32);
        let v1 = _mm_loadu_ps(v1_ptr as *const f32);
        let v2 = _mm_loadu_ps(v2_ptr as *const f32);

        // Backface cull in volatile registers (`xmm0..xmm5` only!):
        // `area2 = (v0.x - v1.x) * (v2.y - v0.y) - (v0.y - v1.y) * (v2.x - v0.x)`
        let e0 = _mm_sub_ps(v0, v1);
        let e2 = _mm_sub_ps(v2, v0);
        let p = _mm_mul_ps(e0, _mm_shuffle_ps::<0x01>(e2, e2));
        let area2 = _mm_cvtss_f32(_mm_sub_ss(p, _mm_movehdup_ps(p)));
        if !(area2 > 0.0) {
            return true;
        }

        // Direct `vminps`/`vmaxps`/`vroundps` (no Rust NaN-preserving `vcmpunordps` branches!)
        let min_v = _mm_floor_ps(_mm_min_ps(_mm_min_ps(v0, v1), v2));
        let max_v = _mm_max_ps(_mm_max_ps(v0, v1), v2);
        let diff = _mm_sub_ps(max_v, min_v);
        let extent = _mm_cvtss_f32(_mm_max_ss(diff, _mm_movehdup_ps(diff)));

        if 2.0f32 >= extent {
            let flags = *(binner.add(0xf4) as *const u32);
            if (flags & 1) != 0 {
                let z_thresh = *(binner.add(0xf0) as *const f32);
                if (*v0_ptr)[2] > z_thresh && (*v1_ptr)[2] > z_thresh && (*v2_ptr)[2] > z_thresh {
                    return true;
                }
            }
            if (flags & 2) != 0 {
                const TRUNC: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
                let half = _mm_set1_ps(0.5);
                let t0 = _mm_round_ps::<TRUNC>(_mm_add_ps(v0, half));
                let t1 = _mm_round_ps::<TRUNC>(_mm_add_ps(v1, half));
                if (_mm_movemask_ps(_mm_cmpeq_ps(t0, t1)) & 3) == 3 {
                    let t2 = _mm_round_ps::<TRUNC>(_mm_add_ps(v2, half));
                    if (_mm_movemask_ps(_mm_cmpeq_ps(t2, t1)) & 3) == 3 {
                        return true;
                    }
                }
            }
        }
        false
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let v0 = *v0_ptr;
        let v1 = *v1_ptr;
        let v2 = *v2_ptr;
        let area2 = (v0[0] - v1[0]) * (v2[1] - v0[1]) - (v0[1] - v1[1]) * (v2[0] - v0[0]);
        if !(area2 > 0.0) {
            return true;
        }
        let min_x = v0[0].min(v1[0]).min(v2[0]).floor();
        let min_y = v0[1].min(v1[1]).min(v2[1]).floor();
        let max_x = v0[0].max(v1[0]).max(v2[0]);
        let max_y = v0[1].max(v1[1]).max(v2[1]);
        let dx = max_x - min_x;
        let dy = max_y - min_y;
        let extent = if dx > dy { dx } else { dy };
        if 2.0f32 >= extent {
            let flags = *(binner.add(0xf4) as *const u32);
            if (flags & 1) != 0 {
                let z_thresh = *(binner.add(0xf0) as *const f32);
                if v0[2] > z_thresh && v1[2] > z_thresh && v2[2] > z_thresh {
                    return true;
                }
            }
            if (flags & 2) != 0 {
                let (t0x, t0y) = ((v0[0] + 0.5).trunc(), (v0[1] + 0.5).trunc());
                let (t1x, t1y) = ((v1[0] + 0.5).trunc(), (v1[1] + 0.5).trunc());
                if t0x == t1x && t0y == t1y {
                    let (t2x, t2y) = ((v2[0] + 0.5).trunc(), (v2[1] + 0.5).trunc());
                    if t2x == t1x && t2y == t1y {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Testable entry for `OCCL_BinRasterTriangle` with an injectable small-triangle callback.
#[inline(always)]
#[allow(clippy::too_many_arguments, dead_code)]
unsafe fn occl_bin_raster_triangle_inner(
    binner: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_buf: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
    small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8,
) -> u8 {
    unsafe {
        if occl_bin_raster_triangle_is_culled(binner, v0_ptr, v1_ptr, v2_ptr) {
            return 0;
        }
        occl_bin_raster_triangle_slow(
            binner,
            v0_ptr,
            v1_ptr,
            v2_ptr,
            tri_out_buf,
            local_tri_idx,
            base_tri_idx,
            small_tri_cb,
        )
    }
}

/// Exact 7-arg Win64 slow-path trampoline for `recomp_occl_bin_raster_triangle`
/// so the fast entry tail-jumps directly with a 0-byte stack frame and zero
/// `IMAGE_BASE` load on culled triangles.
#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn occl_bin_raster_triangle_slow_hook(
    binner: *mut u8,
    v0: *const [f32; 4],
    v1: *const [f32; 4],
    v2: *const [f32; 4],
    tri_out_buf: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
) -> u8 {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8 =
            std::mem::transmute(base + OCCL_SMALL_TRI_COVERAGE_FN_RVA);
        occl_bin_raster_triangle_slow(
            binner,
            v0,
            v1,
            v2,
            tri_out_buf,
            local_tri_idx,
            base_tri_idx,
            small_tri_cb,
        )
    }
}

/// Replacement for `OCCL_BinRasterTriangle` (`+0x4de98b0`, 1611 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_occl_bin_raster_triangle(
    binner: *mut u8,
    v0: *const [f32; 4],
    v1: *const [f32; 4],
    v2: *const [f32; 4],
    tri_out_buf: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
) -> u8 {
    unsafe {
        if occl_bin_raster_triangle_is_culled(binner, v0, v1, v2) {
            return 0;
        }
        occl_bin_raster_triangle_slow_hook(
            binner,
            v0,
            v1,
            v2,
            tri_out_buf,
            local_tri_idx,
            base_tri_idx,
        )
    }
}

// ---------------------------------------------------------------------------
// `OCCL_CullAndBinOcclMeshTriangles` (`+0x4dea280`, 1,310 B):
// Computes 5-bit frustum clip outcodes for clip-space occluder mesh vertices,
// culls offscreen/back-facing triangles, perspective-divides & bins unclipped
// triangles directly into `OCCL_BinRasterTriangle`, and clips straddling
// triangles against up to 5 frustum planes before binning.
//
// Improvements over original `+0x4dea280` + `+0x4dea7a0`:
// - Replaces the 4 KiB `[u32; 4; 256]` stack outcode buffer + `__chkstk` call
//   with a 256-byte `[u8; 256]` array computed 2 vertices at a time in AVX2.
// - Replaces the 29-instruction 3×3 homogeneous determinant backface test
//   (16 redundant `vbroadcastss` ops) with 6 scalar multiplies + 4 FMAs.
// - Inlines `+0x4dea7a0`: replaces three 18-instruction 2-step Newton-Raphson
//   `vrcpps` blocks (54 insns) with one 4-lane `vdivps` + direct Rust call to
//   `occl_bin_raster_triangle_inner` (zero Win64 trampoline/XMM save overhead).

pub const OCCL_CULL_AND_BIN_MESH_TRIS_RVA: usize = 0x4de_a280;
pub(crate) const OCCL_CULL_AND_BIN_MESH_TRIS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0xb8, 0x58, 0x11, 0x00, 0x00, 0xe8, 0xaa, 0xce, 0x85, 0x00, 0x48, 0x29,
];

const OCCL_CLIP_MESH_NEAR_RVA: usize = 0x4de_b200;
const OCCL_CLIP_MESH_LEFT_RVA: usize = 0x4de_a8e0;
const OCCL_CLIP_MESH_RIGHT_RVA: usize = 0x4de_ab20;
const OCCL_CLIP_MESH_TOP_RVA: usize = 0x4de_ad60;
const OCCL_CLIP_MESH_BOTTOM_RVA: usize = 0x4de_afb0;

type OcclMeshClipFn = unsafe extern "win64" fn(*const [f32; 4], i32, *mut [f32; 4], *const [f32; 4]) -> i32;

/// Computes exact 5-bit frustum outcodes matching `+0x4dea310..+0x4dea370`:
/// - bit `0x01`: `x <= -w`
/// - bit `0x02`: `129.0 * w <= x`
/// - bit `0x04`: `y <= -w`
/// - bit `0x08`: `73.0 * w <= y`
/// - bit `0x10`: `z <= 1e-4`
#[inline]
fn occl_mesh_vertex_outcode_scalar(v: [f32; 4]) -> u8 {
    let w = v[3];
    let mut code = 0u8;
    if v[0] <= -w {
        code |= 0x01;
    }
    if 129.0 * w <= v[0] {
        code |= 0x02;
    }
    if v[1] <= -w {
        code |= 0x04;
    }
    if 73.0 * w <= v[1] {
        code |= 0x08;
    }
    if v[2] <= f32::from_bits(0x38d1_b717) {
        code |= 0x10;
    }
    code
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn occl_mesh_compute_outcodes_avx2(verts: *const [f32; 4], count: usize, out: &mut [u8; 256]) {
    use core::arch::x86_64::*;
    let hi_mul = _mm256_setr_ps(129.0, 73.0, 0.0, 0.0, 129.0, 73.0, 0.0, 0.0);
    let lo_mul = _mm256_setr_ps(-1.0, -1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0);
    let near_z = _mm256_setr_ps(
        0.0,
        0.0,
        f32::from_bits(0x38d1_b717),
        0.0,
        0.0,
        0.0,
        f32::from_bits(0x38d1_b717),
        0.0,
    );
    let mut i = 0usize;
    while i + 1 < count {
        // SAFETY: `i + 1 < count <= 256` within `verts` and `out`.
        unsafe {
            let v = _mm256_loadu_ps(verts.add(i).cast());
            let w = _mm256_permute_ps::<0xff>(v);
            let hi_bound = _mm256_mul_ps(w, hi_mul);
            let lo_bound = _mm256_add_ps(_mm256_mul_ps(w, lo_mul), near_z);
            let hm = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(hi_bound, v)) as u32;
            let lm = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v, lo_bound)) as u32;
            let c0 = (lm & 1) | ((lm & 2) << 1) | ((lm & 4) << 2) | ((hm & 1) << 1) | ((hm & 2) << 2);
            let lm1 = lm >> 4;
            let hm1 = hm >> 4;
            let c1 = (lm1 & 1) | ((lm1 & 2) << 1) | ((lm1 & 4) << 2) | ((hm1 & 1) << 1) | ((hm1 & 2) << 2);
            *out.get_unchecked_mut(i) = c0 as u8;
            *out.get_unchecked_mut(i + 1) = c1 as u8;
        }
        i += 2;
    }
    if i < count {
        unsafe {
            *out.get_unchecked_mut(i) = occl_mesh_vertex_outcode_scalar(*verts.add(i));
        }
    }
}

/// Exact homogeneous 3×3 determinant backface check matching `+0x4dea457..+0x4dea4bd`.
/// Returns `true` if triangle `(v0, v1, v2)` is front-facing (passes culling).
#[inline(always)]
fn occl_mesh_tri_front_facing(v0: [f32; 4], v1: [f32; 4], v2: [f32; 4]) -> bool {
    let (x0, y0, w0) = (v0[0], v0[1], v0[3]);
    let (x1, y1, w1) = (v1[0], v1[1], v1[3]);
    let (x2, y2, w2) = (v2[0], v2[1], v2[3]);
    let p0 = x0.mul_add(y1 * w2, (x1 * y2) * w0);
    let det_a = y0.mul_add(x2 * w1, p0);
    let q0 = y0.mul_add(x1 * w2, (x2 * y1) * w0);
    let det_b = x0.mul_add(y2 * w1, q0);
    det_a < det_b
}

/// Inline replacement for `+0x4dea7a0`: perspective-divides `(v0, v1, v2)` in
/// one 4-lane `vdivps`, applies `depth_scale = *(binner + 0xcc)` to Z and adds
/// `vp_offset = *(binner + 0x26910)`, then bins directly via
/// [`occl_bin_raster_triangle_inner`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn occl_persp_and_bin_triangle_avx2(
    binner: *mut u8,
    v0: [f32; 4],
    v1: [f32; 4],
    v2: [f32; 4],
    out_tris: *mut u8,
    local_idx: i32,
    base_idx: i32,
    small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8,
) -> u8 {
    use core::arch::x86_64::*;
    unsafe {
        let depth_scale = _mm_broadcast_ss(&*(binner.add(0xcc) as *const f32));
        let vp_off = _mm_loadu_ps(binner.add(0x26910).cast());
        let inv_w = _mm_div_ps(_mm_set1_ps(1.0), _mm_setr_ps(v0[3], v1[3], v2[3], 1.0));
        let iw0 = _mm_permute_ps::<0x00>(inv_w);
        let iw1 = _mm_permute_ps::<0x55>(inv_w);
        let iw2 = _mm_permute_ps::<0xaa>(inv_w);

        let a0 = _mm_loadu_ps(v0.as_ptr());
        let a1 = _mm_loadu_ps(v1.as_ptr());
        let a2 = _mm_loadu_ps(v2.as_ptr());

        let s0 = _mm_add_ps(_mm_blend_ps::<0x4>(_mm_mul_ps(a0, iw0), _mm_mul_ps(a0, depth_scale)), vp_off);
        let s1 = _mm_add_ps(_mm_blend_ps::<0x4>(_mm_mul_ps(a1, iw1), _mm_mul_ps(a1, depth_scale)), vp_off);
        let s2 = _mm_add_ps(_mm_blend_ps::<0x4>(_mm_mul_ps(a2, iw2), _mm_mul_ps(a2, depth_scale)), vp_off);

        let mut p0 = AlignedVec4([0.0; 4]);
        let mut p1 = AlignedVec4([0.0; 4]);
        let mut p2 = AlignedVec4([0.0; 4]);
        _mm_store_ps(p0.0.as_mut_ptr(), s0);
        _mm_store_ps(p1.0.as_mut_ptr(), s1);
        _mm_store_ps(p2.0.as_mut_ptr(), s2);

        occl_bin_raster_triangle_inner(
            binner,
            &p0.0,
            &p1.0,
            &p2.0,
            out_tris,
            local_idx,
            base_idx,
            small_tri_cb,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_cull_and_bin_mesh_tris_avx2(
    base: usize,
    binner: *mut u8,
    verts: *const [f32; 4],
    indices: *const u8,
    num_indices: i32,
    num_verts: i32,
    out_tris: *mut u8,
    base_idx: i32,
) -> i32 {
    if num_indices <= 0 {
        return 0;
    }
    let mut codes = [0u8; 256];
    let nv = (num_verts.max(0) as usize).min(256);
    if nv > 0 {
        unsafe { occl_mesh_compute_outcodes_avx2(verts, nv, &mut codes) };
    }

    let small_tri_cb: unsafe extern "win64" fn(*const [f32; 4]) -> u8 =
        unsafe { std::mem::transmute(base + OCCL_SMALL_TRI_COVERAGE_FN_RVA) };
    let clip_buf0 = unsafe { *(binner.add(0x26900) as *const *mut [f32; 4]) };
    let mut clip_count: i32 = 0;
    let mut clip_flags: u8 = 0;
    let mut emitted: i32 = 0;

    let n_idx = num_indices as usize;
    let mut p = 0usize;
    while p < n_idx {
        unsafe {
            let i0 = *indices.add(p) as usize;
            let i1 = *indices.add(p + 1) as usize;
            let i2 = *indices.add(p + 2) as usize;
            let c0 = *codes.get_unchecked(i0);
            let c1 = *codes.get_unchecked(i1);
            let c2 = *codes.get_unchecked(i2);
            if (c0 & c1 & c2) == 0 {
                let v0 = *verts.add(i0);
                let v1 = *verts.add(i1);
                let v2 = *verts.add(i2);
                if occl_mesh_tri_front_facing(v0, v1, v2) {
                    let any = c0 | c1 | c2;
                    if any == 0 {
                        if emitted + base_idx <= 0x6ff {
                            emitted += occl_persp_and_bin_triangle_avx2(
                                binner,
                                v0,
                                v1,
                                v2,
                                out_tris,
                                emitted,
                                base_idx,
                                small_tri_cb,
                            ) as i32;
                        }
                    } else {
                        if clip_count <= 0x2f4 {
                            let dst = clip_buf0.add(clip_count as usize);
                            dst.write(v0);
                            dst.add(1).write(v1);
                            dst.add(2).write(v2);
                            clip_count += 3;
                        }
                        clip_flags |= any;
                    }
                }
            }
        }
        p += 3;
    }

    if clip_count != 0 {
        // Cold frustum-clipping post-pass ping-ponging `buf0` and `buf1`.
        let mut src = clip_buf0;
        let mut dst = unsafe { *(binner.add(0x26908) as *const *mut [f32; 4]) };
        let mut cnt = clip_count;
        let lo_plane = AlignedVec4([-1.0, -1.0, f32::from_bits(0x3a83_126f), -1.0]);
        let hi_plane = AlignedVec4([129.0, 73.0, 0.0, 129.0]);

        unsafe {
            if (clip_flags & 0x10) != 0 {
                let f: OcclMeshClipFn = std::mem::transmute(base + OCCL_CLIP_MESH_NEAR_RVA);
                cnt = f(src, cnt, dst, &lo_plane.0);
                std::mem::swap(&mut src, &mut dst);
            }
            if (clip_flags & 0x01) != 0 {
                let f: OcclMeshClipFn = std::mem::transmute(base + OCCL_CLIP_MESH_LEFT_RVA);
                cnt = f(src, cnt, dst, &lo_plane.0);
                std::mem::swap(&mut src, &mut dst);
            }
            if (clip_flags & 0x02) != 0 {
                let f: OcclMeshClipFn = std::mem::transmute(base + OCCL_CLIP_MESH_RIGHT_RVA);
                cnt = f(src, cnt, dst, &hi_plane.0);
                std::mem::swap(&mut src, &mut dst);
            }
            if (clip_flags & 0x04) != 0 {
                let f: OcclMeshClipFn = std::mem::transmute(base + OCCL_CLIP_MESH_TOP_RVA);
                cnt = f(src, cnt, dst, &lo_plane.0);
                std::mem::swap(&mut src, &mut dst);
            }
            if (clip_flags & 0x08) != 0 {
                let f: OcclMeshClipFn = std::mem::transmute(base + OCCL_CLIP_MESH_BOTTOM_RVA);
                cnt = f(src, cnt, dst, &hi_plane.0);
                std::mem::swap(&mut src, &mut dst);
            }
        }

        if cnt > 0 && emitted + base_idx <= 0x6ff {
            let mut k = 0usize;
            let total = cnt as usize;
            while k < total {
                unsafe {
                    let v0 = *src.add(k);
                    let v1 = *src.add(k + 1);
                    let v2 = *src.add(k + 2);
                    emitted += occl_persp_and_bin_triangle_avx2(
                        binner,
                        v0,
                        v1,
                        v2,
                        out_tris,
                        emitted,
                        base_idx,
                        small_tri_cb,
                    ) as i32;
                }
                k += 3;
                if emitted + base_idx >= 0x700 {
                    break;
                }
            }
        }
    }

    emitted
}

/// Replacement for `OCCL_CullAndBinOcclMeshTriangles` (`+0x4dea280`, 1,310 B).
#[cfg_attr(not(windows), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
extern "win64" fn recomp_occl_cull_and_bin_mesh_tris(
    binner: *mut u8,
    verts: *const [f32; 4],
    indices: *const u8,
    num_indices: i32,
    num_verts: i32,
    out_tris: *mut u8,
    base_idx: i32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        occl_cull_and_bin_mesh_tris_avx2(base, binner, verts, indices, num_indices, num_verts, out_tris, base_idx)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (binner, verts, indices, num_indices, num_verts, out_tris, base_idx);
        0
    }
}

// ---------------------------------------------------------------------------
// `OCCL_RasterizeBinnedTriangles` (`+0x5283bf0`, 4,414 B, 0.26% CPU):
// Rasterizes binned large occluder triangles (`extent > 4`) into a 32×24-quad
// (64×48 sub-pixel, 12 KiB) macro-tile Hi-Z depth buffer subdivided into 4×4
// sub-tiles of 8×6 quads.
//
// Improvements over original `+0x5283bf0`:
// - Eliminates the TLS static-local init check (`0x149e4ff40`, constant
//   `sy * 192 + sx * 8`).
// - Replaces the 62-instruction 16-lane `vpextrd` + scalar prefix-sum + stack
//   index list (`23.5%` of original) with 2× `_mm256_movemask_ps` + `tzcnt`/`blsr`,
//   plus an instant `aabb_mask == 0` early-out before edge evaluation.
// - Splits each 8-quad sub-tile row into two 4-quad half-passes (`p = 0,1` and
//   `p = 2,3`) so all 8 `rhs` edge/depth vectors stay live in 8 YMM registers
//   across all rows — eliminating ALL 76 YMM stack spills/reloads per sub-tile
//   (`24.6%` spill storm + heavy reloads across all 6 rows) and cutting the
//   per-triangle row table from 24× YMM (768 B) to 24× XMM (384 B).
// - Clamps active rows (`r_start..r_end`) and half-columns (`left`/`right`) per
//   sub-tile with a conservative 0.5-quad (= 1 full sub-pixel) margin, skipping
//   out-of-AABB border work while preserving bit-exact `vmaxps` semantics on the
//   `1.0`-cleared reverse-Z tile buffer.
// - Prefetches upcoming 64-byte `OcclTri` structs 2 triangles ahead.

pub const OCCL_RASTERIZE_BINNED_TRIS_RVA: usize = 0x528_3bf0;
pub(crate) const OCCL_RASTERIZE_BINNED_TRIS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0x18, 0x07, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_raster_half_subtile(
    sub_base_256: core::arch::x86_64::__m256,
    neg_a_256: core::arch::x86_64::__m256,
    step_a: core::arch::x86_64::__m256,
    step_b: core::arch::x86_64::__m256,
    rows: &[[core::arch::x86_64::__m128; 4]; 6],
    r_start: usize,
    r_end: usize,
    dst_base: *mut f32,
) {
    use core::arch::x86_64::*;

    let va = _mm256_fmadd_ps(neg_a_256, step_a, sub_base_256);
    let vb = _mm256_fmadd_ps(neg_a_256, step_b, sub_base_256);

    let e0_a = _mm256_shuffle_ps::<0x00>(va, va);
    let e1_a = _mm256_shuffle_ps::<0x55>(va, va);
    let e2_a = _mm256_shuffle_ps::<0xaa>(va, va);
    let z_a = _mm256_shuffle_ps::<0xff>(va, va);

    let e0_b = _mm256_shuffle_ps::<0x00>(vb, vb);
    let e1_b = _mm256_shuffle_ps::<0x55>(vb, vb);
    let e2_b = _mm256_shuffle_ps::<0xaa>(vb, vb);
    let z_b = _mm256_shuffle_ps::<0xff>(vb, vb);

    let mut r = r_start;
    while r < r_end {
        unsafe {
            let row = rows.get_unchecked(r);
            let r_e0 = _mm256_broadcast_ps(row.get_unchecked(0));
            let mut ma = _mm256_cmp_ps::<_CMP_LT_OS>(r_e0, e0_a);
            let mut mb = _mm256_cmp_ps::<_CMP_LT_OS>(r_e0, e0_b);

            let r_e1 = _mm256_broadcast_ps(row.get_unchecked(1));
            ma = _mm256_and_ps(ma, _mm256_cmp_ps::<_CMP_LT_OS>(r_e1, e1_a));
            mb = _mm256_and_ps(mb, _mm256_cmp_ps::<_CMP_LT_OS>(r_e1, e1_b));

            let r_e2 = _mm256_broadcast_ps(row.get_unchecked(2));
            ma = _mm256_and_ps(ma, _mm256_cmp_ps::<_CMP_LT_OS>(r_e2, e2_a));
            mb = _mm256_and_ps(mb, _mm256_cmp_ps::<_CMP_LT_OS>(r_e2, e2_b));

            let r_z = _mm256_broadcast_ps(row.get_unchecked(3));
            let za = _mm256_and_ps(ma, _mm256_sub_ps(z_a, r_z));
            let zb = _mm256_and_ps(mb, _mm256_sub_ps(z_b, r_z));

            let p = dst_base.add(r * 128);
            let old_a = _mm256_loadu_ps(p);
            let old_b = _mm256_loadu_ps(p.add(8));
            _mm256_storeu_ps(p, _mm256_max_ps(old_a, za));
            _mm256_storeu_ps(p.add(8), _mm256_max_ps(old_b, zb));
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occl_rasterize_binned_tris_avx2(
    indices: *const u16,
    count: i32,
    tris: *const u8,
    zbuf: *mut f32,
    tile_origin: *const [f32; 4],
) {
    use core::arch::x86_64::*;

    if count <= 0 {
        return;
    }
    const ROW_EXPAND: [u32; 16] = [
        0x0000, 0x000F, 0x00F0, 0x00FF, 0x0F00, 0x0F0F, 0x0FF0, 0x0FFF,
        0xF000, 0xF00F, 0xF0F0, 0xF0FF, 0xFF00, 0xFF0F, 0xFFF0, 0xFFFF,
    ];

    let (tx, ty) = unsafe { ((*tile_origin)[0], (*tile_origin)[1]) };
    let tx_4 = _mm_set1_ps(tx);
    let ty_4 = _mm_set1_ps(ty);
    let x_base_4 = _mm_add_ps(tx_4, _mm_setr_ps(0.0, 0.5, 0.0, 0.5));
    let y_neg_4 = _mm_sub_ps(_mm_setr_ps(-0.0, -0.0, -0.5, -0.5), ty_4);
    let sub_x_lo = _mm_add_ps(tx_4, _mm_setr_ps(0.0, 8.0, 16.0, 24.0));
    let sub_x_mid = _mm_add_ps(tx_4, _mm_setr_ps(4.0, 12.0, 20.0, 28.0));
    let sub_x_hi = _mm_add_ps(tx_4, _mm_setr_ps(8.0, 16.0, 24.0, 32.0));
    let sub_y_lo = _mm_add_ps(ty_4, _mm_setr_ps(0.0, 6.0, 12.0, 18.0));
    let sub_y_hi = _mm_add_ps(ty_4, _mm_setr_ps(6.0, 12.0, 18.0, 24.0));

    let sub_x_step8 = _mm256_setr_ps(0.0, 8.0, 16.0, 24.0, 0.0, 8.0, 16.0, 24.0);
    let mul_0_neg1 = _mm256_setr_ps(-0.0, -0.0, -0.0, -0.0, -1.0, -1.0, -1.0, -1.0);
    let mul_neg2_neg3 = _mm256_setr_ps(-2.0, -2.0, -2.0, -2.0, -3.0, -3.0, -3.0, -3.0);
    let step_01 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0);
    let step_23 = _mm256_setr_ps(2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0);
    let step_45 = _mm256_setr_ps(4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0);
    let step_67 = _mm256_setr_ps(6.0, 6.0, 6.0, 6.0, 7.0, 7.0, 7.0, 7.0);

    let sign_mask = _mm_set1_ps(-0.0f32);
    let zero_4 = _mm_setzero_ps();
    let half_4 = _mm_set1_ps(0.5f32);
    let one_half_4 = _mm_set1_ps(1.5f32);
    let eight_4 = _mm_set1_ps(8.0f32);
    let six_4 = _mm_set1_ps(6.0f32);

    let n = count as usize;
    let mut i = 0usize;
    while i < n {
        unsafe {
            if i + 2 < n {
                let pf_idx = usize::from(*indices.add(i + 2));
                _mm_prefetch(tris.add(pf_idx << 6) as *const i8, _MM_HINT_T0);
            }
            let tri_idx = usize::from(*indices.add(i));
            let tri = tris.add(tri_idx << 6) as *const f32;

            // Load triangle AABB `[min_x, max_x, min_y, max_y]` in one 16 B load.
            let bbox = _mm_loadu_ps(tri.add(12));
            let min_x4 = _mm_shuffle_ps::<0x00>(bbox, bbox);
            let max_x4 = _mm_shuffle_ps::<0x55>(bbox, bbox);
            let min_y4 = _mm_shuffle_ps::<0xaa>(bbox, bbox);
            let max_y4 = _mm_shuffle_ps::<0xff>(bbox, bbox);

            let col_ok = _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OS>(min_x4, sub_x_hi),
                _mm_cmp_ps::<_CMP_LT_OS>(sub_x_lo, max_x4),
            );
            let row_ok = _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OS>(min_y4, sub_y_hi),
                _mm_cmp_ps::<_CMP_LT_OS>(sub_y_lo, max_y4),
            );
            let col4 = _mm_movemask_ps(col_ok) as u32;
            let row4 = _mm_movemask_ps(row_ok) as u32;
            let aabb_mask = (col4 * 0x1111) & *ROW_EXPAND.get_unchecked(row4 as usize);
            if aabb_mask == 0 {
                i += 1;
                continue;
            }

            let b_vec = _mm_loadu_ps(tri.add(4));
            let a_vec = _mm_loadu_ps(tri.add(8));
            let neg_a = _mm_xor_ps(a_vec, sign_mask);
            let neg_b = _mm_xor_ps(b_vec, sign_mask);

            // Trivial-reject corner of each 8×6 sub-tile (exact match to +0x5283e26..+0x5283f3c).
            let dx_corner = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(a_vec, neg_a), eight_4);
            let dy_corner = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(b_vec, neg_b), six_4);
            let mut corner = _mm_mul_ps(a_vec, tx_4);
            corner = _mm_fnmadd_ps(b_vec, ty_4, corner);
            corner = _mm_fnmadd_ps(b_vec, dy_corner, corner);
            corner = _mm_fmadd_ps(a_vec, dx_corner, corner);

            let b6 = _mm_mul_ps(b_vec, six_4);
            let b6_256 = _mm256_set_m128(b6, b6);
            let corner_256 = _mm256_set_m128(corner, corner);
            let rows01 = _mm256_fmadd_ps(b6_256, mul_0_neg1, corner_256);
            let rows23 = _mm256_fmadd_ps(b6_256, mul_neg2_neg3, corner_256);

            let c_vec = _mm_loadu_ps(tri);
            let na0 = _mm256_broadcastss_ps(neg_a);
            let na1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
            let na2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));
            let e0_rhs = _mm256_fmadd_ps(sub_x_step8, na0, _mm256_broadcastss_ps(c_vec));
            let e1_rhs = _mm256_fmadd_ps(
                sub_x_step8,
                na1,
                _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(c_vec, c_vec)),
            );
            let e2_rhs = _mm256_fmadd_ps(
                sub_x_step8,
                na2,
                _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(c_vec, c_vec)),
            );

            let pass01 = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x00>(rows01, rows01), e0_rhs),
                    _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x55>(rows01, rows01), e1_rhs),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0xaa>(rows01, rows01), e2_rhs),
            );
            let pass23 = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x00>(rows23, rows23), e0_rhs),
                    _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x55>(rows23, rows23), e1_rhs),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0xaa>(rows23, rows23), e2_rhs),
            );

            let edge_mask = (_mm256_movemask_ps(pass01) as u32)
                | ((_mm256_movemask_ps(pass23) as u32) << 8);
            let mut active = aabb_mask & edge_mask;
            if active == 0 {
                i += 1;
                continue;
            }

            // Precompute 6×4 128-bit row terms (384 B, 6 cache lines, bit-exact stepping).
            let mut r0 = _mm_fmadd_ps(
                _mm_shuffle_ps::<0x00>(b_vec, b_vec),
                y_neg_4,
                _mm_mul_ps(_mm_shuffle_ps::<0x00>(a_vec, a_vec), x_base_4),
            );
            let mut r1 = _mm_fmadd_ps(
                _mm_shuffle_ps::<0x55>(b_vec, b_vec),
                y_neg_4,
                _mm_mul_ps(_mm_shuffle_ps::<0x55>(a_vec, a_vec), x_base_4),
            );
            let mut r2 = _mm_fmadd_ps(
                _mm_shuffle_ps::<0xaa>(b_vec, b_vec),
                y_neg_4,
                _mm_mul_ps(_mm_shuffle_ps::<0xaa>(a_vec, a_vec), x_base_4),
            );
            let mut r3 = _mm_fmadd_ps(
                _mm_shuffle_ps::<0xff>(b_vec, b_vec),
                y_neg_4,
                _mm_mul_ps(_mm_shuffle_ps::<0xff>(a_vec, a_vec), x_base_4),
            );
            let s0 = _mm_shuffle_ps::<0x00>(neg_b, neg_b);
            let s1 = _mm_shuffle_ps::<0x55>(neg_b, neg_b);
            let s2 = _mm_shuffle_ps::<0xaa>(neg_b, neg_b);
            let s3 = _mm_shuffle_ps::<0xff>(neg_b, neg_b);

            let mut rows = [[r0; 4]; 6];
            rows[0] = [r0, r1, r2, r3];
            let mut rr = 1usize;
            while rr < 6 {
                r0 = _mm_add_ps(r0, s0);
                r1 = _mm_add_ps(r1, s1);
                r2 = _mm_add_ps(r2, s2);
                r3 = _mm_add_ps(r3, s3);
                rows[rr] = [r0, r1, r2, r3];
                rr += 1;
            }

            let neg_a_256 = _mm256_set_m128(neg_a, neg_a);
            // Precompute all 4 sub-tile row bounds and left/right half-column masks
            // once per triangle in 4-lane SSE (no saturating `f32 as usize` casts
            // or per-sub-tile float comparisons inside `while active != 0`).
            let rs_f = _mm_min_ps(_mm_max_ps(_mm_sub_ps(min_y4, sub_y_lo), zero_4), six_4);
            let re_ok = _mm_cmpgt_ps(_mm_add_ps(max_y4, half_4), sub_y_lo);
            let re_f = _mm_and_ps(
                re_ok,
                _mm_min_ps(_mm_max_ps(_mm_sub_ps(_mm_add_ps(max_y4, one_half_4), sub_y_lo), zero_4), six_4),
            );
            let r_starts: [i32; 4] = std::mem::transmute(_mm_cvttps_epi32(rs_f));
            let r_ends: [i32; 4] = std::mem::transmute(_mm_cvttps_epi32(re_f));
            let left_cols = _mm_movemask_ps(_mm_cmplt_ps(min_x4, sub_x_mid)) as u32;
            let right_cols = _mm_movemask_ps(_mm_cmpgt_ps(_mm_add_ps(max_x4, half_4), sub_x_mid)) as u32;

            while active != 0 {
                let sub = active.trailing_zeros() as usize;
                active &= active - 1;
                let sx = sub & 3;
                let sy = sub >> 2;
                let r_start = *r_starts.get_unchecked(sy) as usize;
                let r_end = *r_ends.get_unchecked(sy) as usize;
                if r_start >= r_end {
                    continue;
                }
                let sub_x_rel = (sx * 8) as f32;
                let sub_y_rel = (sy * 6) as f32;

                let sub_base = _mm_fnmadd_ps(
                    a_vec,
                    _mm_set1_ps(sub_x_rel),
                    _mm_fmadd_ps(b_vec, _mm_set1_ps(sub_y_rel), c_vec),
                );
                let sub_base_256 = _mm256_set_m128(sub_base, sub_base);
                let sub_zbuf = zbuf.add(sy * 768 + sx * 32);

                if (left_cols >> sx) & 1 != 0 {
                    occl_raster_half_subtile(
                        sub_base_256,
                        neg_a_256,
                        step_01,
                        step_23,
                        &rows,
                        r_start,
                        r_end,
                        sub_zbuf,
                    );
                }
                if (right_cols >> sx) & 1 != 0 {
                    occl_raster_half_subtile(
                        sub_base_256,
                        neg_a_256,
                        step_45,
                        step_67,
                        &rows,
                        r_start,
                        r_end,
                        sub_zbuf.add(16),
                    );
                }
            }
        }
        i += 1;
    }
}

/// Replacement for `OCCL_RasterizeBinnedTriangles` (`+0x5283bf0`, 4,414 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_occl_rasterize_binned_triangles(
    indices: *const u16,
    count: i32,
    tris: *const u8,
    zbuf: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        occl_rasterize_binned_tris_avx2(indices, count, tris, zbuf, tile_origin);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (indices, count, tris, zbuf, tile_origin);
    }
}

// ============================================================================
// OCCL_RasterizeSmallBinnedTriangles (+0x52836e0, 1,287 B)
// ============================================================================
//
// Small-triangle sibling of `OCCL_RasterizeBinnedTriangles` (`+0x5283bf0`):
// rasterizes every triangle in a tile's small-tri bin (<= 4x4 quads = 8x8
// sub-pixels) into the 32x24-quad (`3072 f32`) tile Z-buffer with `vmaxps`.
//
// Why the original is slow (`0.06%` total CPU, 1,287 B pure leaf):
// - Unrolls all 4 rows x 2 half-passes simultaneously, exceeding 16 YMM
//   registers and spilling/reloading 8 YMM vectors on the stack EVERY triangle.
// - Unconditionally evaluates and loads/stores all 4 rows x 2 halves (8 YMM
//   read-modify-writes = 256 B) even for tiny 1x1 or 2x1 quad triangles.
// - No prefetching of upcoming 64-byte `OcclTri` structs.
//
// Optimizations (100% bit-exact):
// - Splits into two 2-quad half-passes (cols 0..1, and cols 2..3 only when
//   `tri_max_x + 0.5 > cx + 2.0`), keeping all vectors in <= 14 YMM registers
//   with ZERO stack spills.
// - Clamps active rows `n_rows in 0..=4` conservatively from `tri_max_y + 1.5 - cy`
//   with a >= 0.5-quad margin, skipping completely out-of-AABB rows.
// - Prefetches upcoming 64-byte `OcclTri` structs 2 triangles ahead.

pub const OCCL_RASTERIZE_SMALL_BINNED_TRIS_RVA: usize = 0x528_36e0;
pub(crate) const OCCL_RASTERIZE_SMALL_BINNED_TRIS_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x81, 0xec, 0xd0, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc,
    0x24, 0xc0, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24, 0xb0, 0x01,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_raster_small_half_avx2(
    base_256: core::arch::x86_64::__m256,
    neg_a_256: core::arch::x86_64::__m256,
    step_cols: core::arch::x86_64::__m256,
    lhs0_init: core::arch::x86_64::__m128,
    lhs1_init: core::arch::x86_64::__m128,
    lhs2_init: core::arch::x86_64::__m128,
    lhsz_init: core::arch::x86_64::__m128,
    neg_b: core::arch::x86_64::__m128,
    n_rows: usize,
    dst_base: *mut f32,
) {
    use core::arch::x86_64::*;

    let v = _mm256_fmadd_ps(neg_a_256, step_cols, base_256);
    let e0 = _mm256_shuffle_ps::<0x00>(v, v);
    let e1 = _mm256_shuffle_ps::<0x55>(v, v);
    let e2 = _mm256_shuffle_ps::<0xaa>(v, v);
    let ez = _mm256_shuffle_ps::<0xff>(v, v);

    let mut l0 = _mm256_set_m128(lhs0_init, lhs0_init);
    let mut l1 = _mm256_set_m128(lhs1_init, lhs1_init);
    let mut l2 = _mm256_set_m128(lhs2_init, lhs2_init);
    let mut lz = _mm256_set_m128(lhsz_init, lhsz_init);

    let s0 = _mm256_broadcastss_ps(neg_b);
    let s1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_b, neg_b));
    let s2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_b, neg_b));
    let sz = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xff>(neg_b, neg_b));

    let mut r = 0usize;
    while r < n_rows {
        unsafe {
            let m0 = _mm256_cmp_ps::<_CMP_LT_OS>(l0, e0);
            let m1 = _mm256_cmp_ps::<_CMP_LT_OS>(l1, e1);
            let m2 = _mm256_cmp_ps::<_CMP_LT_OS>(l2, e2);
            let mask = _mm256_and_ps(_mm256_and_ps(m0, m1), m2);
            let zval = _mm256_and_ps(mask, _mm256_sub_ps(ez, lz));
            let p = dst_base.add(r * 128);
            let old = _mm256_loadu_ps(p);
            _mm256_storeu_ps(p, _mm256_max_ps(old, zval));
        }
        l0 = _mm256_add_ps(l0, s0);
        l1 = _mm256_add_ps(l1, s1);
        l2 = _mm256_add_ps(l2, s2);
        lz = _mm256_add_ps(lz, sz);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occl_rasterize_small_binned_tris_avx2(
    indices: *const u16,
    count: u32,
    tris: *const u8,
    zbuf: *mut f32,
    tile_origin: *const [f32; 4],
) {
    use core::arch::x86_64::*;

    if count == 0 {
        return;
    }
    let (tx, ty) = unsafe { ((*tile_origin)[0], (*tile_origin)[1]) };
    let origin_lo = _mm_setr_ps(tx, tx, ty, ty);
    let origin_hi = _mm_add_ps(origin_lo, _mm_setr_ps(28.0, 28.0, 20.0, 20.0));
    let x_sub = _mm_setr_ps(0.0, 0.5, 0.0, 0.5);
    let y_sub = _mm_setr_ps(0.0, 0.0, 0.5, 0.5);
    let sign_mask = _mm_set1_ps(-0.0f32);
    let step_01 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0);
    let step_23 = _mm256_setr_ps(2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0);

    let n = count as usize;
    let mut i = 0usize;
    while i < n {
        unsafe {
            if i + 2 < n {
                let pf_idx = usize::from(*indices.add(i + 2));
                _mm_prefetch(tris.add(pf_idx << 6) as *const i8, _MM_HINT_T0);
            }
            let tri_idx = usize::from(*indices.add(i));
            let tri = tris.add(tri_idx << 6) as *const f32;

            let bbox = _mm_loadu_ps(tri.add(12));
            let clamped = _mm_min_ps(_mm_max_ps(bbox, origin_lo), origin_hi);
            let qxy = _mm_cvttps_epi32(_mm_sub_ps(clamped, origin_lo));
            let qx = _mm_cvtsi128_si32(qxy) as isize;
            let qy = _mm_extract_epi32::<2>(qxy) as isize;

            let cx = _mm_cvtss_f32(clamped);
            let cy = _mm_cvtss_f32(_mm_shuffle_ps::<0xaa>(clamped, clamped));
            let max_x = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bbox, bbox));
            let max_y = _mm_cvtss_f32(_mm_shuffle_ps::<0xff>(bbox, bbox));

            if max_y + 0.5 <= cy {
                i += 1;
                continue;
            }
            let n_rows = _mm_cvttss_si32(_mm_min_ss(
                _mm_max_ss(_mm_set_ss(max_y + 1.5 - cy), _mm_set_ss(1.0)),
                _mm_set_ss(4.0),
            )) as usize;

            let c_vec = _mm_loadu_ps(tri);
            let b_vec = _mm_loadu_ps(tri.add(4));
            let a_vec = _mm_loadu_ps(tri.add(8));
            let neg_a = _mm_xor_ps(a_vec, sign_mask);
            let neg_b = _mm_xor_ps(b_vec, sign_mask);

            // Exact sub-pixel edge/z offsets: `-((b * y_sub) - (a * x_sub))`.
            let b0 = _mm_shuffle_ps::<0x00>(b_vec, b_vec);
            let b1 = _mm_shuffle_ps::<0x55>(b_vec, b_vec);
            let b2 = _mm_shuffle_ps::<0xaa>(b_vec, b_vec);
            let bz = _mm_shuffle_ps::<0xff>(b_vec, b_vec);
            let a0 = _mm_shuffle_ps::<0x00>(a_vec, a_vec);
            let a1 = _mm_shuffle_ps::<0x55>(a_vec, a_vec);
            let a2 = _mm_shuffle_ps::<0xaa>(a_vec, a_vec);
            let az = _mm_shuffle_ps::<0xff>(a_vec, a_vec);

            let lhs0 = _mm_xor_ps(_mm_fnmadd_ps(a0, x_sub, _mm_mul_ps(b0, y_sub)), sign_mask);
            let lhs1 = _mm_xor_ps(_mm_fnmadd_ps(a1, x_sub, _mm_mul_ps(b1, y_sub)), sign_mask);
            let lhs2 = _mm_xor_ps(_mm_fnmadd_ps(a2, x_sub, _mm_mul_ps(b2, y_sub)), sign_mask);
            let lhsz = _mm_xor_ps(_mm_fnmadd_ps(az, x_sub, _mm_mul_ps(bz, y_sub)), sign_mask);

            let cx_4 = _mm_shuffle_ps::<0x00>(clamped, clamped);
            let cy_4 = _mm_shuffle_ps::<0xaa>(clamped, clamped);
            let base = _mm_fnmadd_ps(cx_4, a_vec, _mm_fmadd_ps(b_vec, cy_4, c_vec));
            let base_256 = _mm256_set_m128(base, base);
            let neg_a_256 = _mm256_set_m128(neg_a, neg_a);

            let dst = zbuf.offset(qy * 128 + qx * 4);
            occl_raster_small_half_avx2(base_256, neg_a_256, step_01, lhs0, lhs1, lhs2, lhsz, neg_b, n_rows, dst);
            if max_x + 0.5 > cx + 2.0 {
                occl_raster_small_half_avx2(
                    base_256,
                    neg_a_256,
                    step_23,
                    lhs0,
                    lhs1,
                    lhs2,
                    lhsz,
                    neg_b,
                    n_rows,
                    dst.add(8),
                );
            }
        }
        i += 1;
    }
}

/// Replacement for `OCCL_RasterizeSmallBinnedTriangles` (`+0x52836e0`, 1,287 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_occl_rasterize_small_binned_triangles(
    indices: *const u16,
    count: u32,
    tris: *const u8,
    zbuf: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        occl_rasterize_small_binned_tris_avx2(indices, count, tris, zbuf, tile_origin);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (indices, count, tris, zbuf, tile_origin);
    }
}

// ============================================================================
// OCCL_CollectVisibleOccluders (+0x55d33e0, 2,168 B)
// ============================================================================
//
// Pure-leaf batched frustum-cull + screen-area-ranked top-512 occluder collector
// called by the occlusion rasterizer (`+0x4834933`).
//
// Why the original is slow (`0.05%` total CPU, 0 calls, 60 spills):
// - Reloads `m0_xy` (`0x10(%rsp)`) and `m1_xy` (`0x140(%rsp)`) from the stack
//   on EVERY single occluder box in the inner loop.
// - Has zero software prefetching on the 64-byte box array (`21.3%` stalled on
//   loading the next box's `zmax` at `+0x18`).
// - Keeps the full ZW projection, perspective divide, camera-inside override,
//   and 512-entry linear eviction scan inline inside the inner loop, blowing
//   register pressure (60 spills).
//
// Optimizations (100% bit-exact):
// - Keeps `m0_xy..m3_xy` permanently resident in YMM registers across the entire
//   inner cull loop (zero stack reloads per culled box) and prefetches 2 boxes ahead.
// - Outlines the passing-XY path (ZW cull + screen area + top-512 insert) so the
//   hot reject loop stays tiny with zero YMM spills.
// - Vectorizes the 512-entry min-area rescan with 8-wide AVX2 while preserving
//   exact tie-breaking semantics.

pub const OCCL_COLLECT_VISIBLE_OCCLUDERS_RVA: usize = 0x55d_33e0;
pub(crate) const OCCL_COLLECT_VISIBLE_OCCLUDERS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0x08, 0x02, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24,
];

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct OcclCollectPrepared {
    m0_zw: core::arch::x86_64::__m256,
    m1_zw: core::arch::x86_64::__m256,
    m2_zw: core::arch::x86_64::__m256,
    m3_zw: core::arch::x86_64::__m256,
    cam_pos: core::arch::x86_64::__m128,
    screen_dims: core::arch::x86_64::__m128,
    scr_w: core::arch::x86_64::__m128,
    scr_h: core::arch::x86_64::__m128,
    scr_area: core::arch::x86_64::__m128,
    z_scale: core::arch::x86_64::__m128,
    z_near_thresh: core::arch::x86_64::__m128,
    min_area: core::arch::x86_64::__m128,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_col_xy_avx2(m: core::arch::x86_64::__m128) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let p = _mm_shuffle_ps::<0x50>(m, m);
    _mm256_castpd_ps(_mm256_permute4x64_pd::<0x50>(_mm256_castps_pd(_mm256_castps128_ps256(p))))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_col_zw_avx2(m: core::arch::x86_64::__m128) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let p = _mm_shuffle_ps::<0xfa>(m, m);
    _mm256_castpd_ps(_mm256_permute4x64_pd::<0x50>(_mm256_castps_pd(_mm256_castps128_ps256(p))))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_test_zw_planes_avx2(
    prep: &OcclCollectPrepared,
    x_pat: core::arch::x86_64::__m256,
    y_pat: core::arch::x86_64::__m256,
    z0_8: core::arch::x86_64::__m256,
    z1_8: core::arch::x86_64::__m256,
    xy_z0: core::arch::x86_64::__m256,
    xy_z1: core::arch::x86_64::__m256,
) -> Option<(
    core::arch::x86_64::__m128,
    core::arch::x86_64::__m128,
    core::arch::x86_64::__m128,
    core::arch::x86_64::__m128,
)> {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let zw0 = _mm256_fmadd_ps(
        prep.m0_zw,
        x_pat,
        _mm256_fmadd_ps(prep.m1_zw, y_pat, _mm256_fmadd_ps(prep.m2_zw, z0_8, prep.m3_zw)),
    );
    let zw1 = _mm256_fmadd_ps(
        prep.m0_zw,
        x_pat,
        _mm256_fmadd_ps(prep.m1_zw, y_pat, _mm256_fmadd_ps(prep.m2_zw, z1_8, prep.m3_zw)),
    );
    let cz0 = _mm256_castps256_ps128(zw0);
    let cz1 = _mm256_castps256_ps128(zw1);
    if _mm_movemask_ps(_mm_and_ps(_mm_cmple_ps(cz0, zero), _mm_cmple_ps(cz1, zero))) == 0xF {
        return None;
    }
    let cw0 = _mm256_extractf128_ps::<1>(zw0);
    let cw1 = _mm256_extractf128_ps::<1>(zw1);
    let cy0 = _mm256_extractf128_ps::<1>(xy_z0);
    let cy1 = _mm256_extractf128_ps::<1>(xy_z1);
    if _mm_movemask_ps(_mm_and_ps(
        _mm_cmplt_ps(_mm_mul_ps(prep.scr_h, cw0), cy0),
        _mm_cmplt_ps(_mm_mul_ps(prep.scr_h, cw1), cy1),
    )) == 0xF
    {
        return None;
    }
    let cx0 = _mm256_castps256_ps128(xy_z0);
    let cx1 = _mm256_castps256_ps128(xy_z1);
    if _mm_movemask_ps(_mm_and_ps(
        _mm_cmplt_ps(_mm_mul_ps(prep.scr_w, cw0), cx0),
        _mm_cmplt_ps(_mm_mul_ps(prep.scr_w, cw1), cx1),
    )) == 0xF
    {
        return None;
    }
    Some((cz0, cz1, cw0, cw1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_collect_accept_box_avx2(
    prep: &OcclCollectPrepared,
    box_ptr: *const u8,
    bmin: core::arch::x86_64::__m128,
    bmax: core::arch::x86_64::__m128,
    x_pat: core::arch::x86_64::__m256,
    y_pat: core::arch::x86_64::__m256,
    z0_8: core::arch::x86_64::__m256,
    z1_8: core::arch::x86_64::__m256,
    xy_z0: core::arch::x86_64::__m256,
    xy_z1: core::arch::x86_64::__m256,
    out_boxes: *mut u8,
    out_flags: *mut u8,
    out_keys: *mut u32,
    count: &mut u32,
    min_slot_area: &mut f32,
    min_slot_idx: &mut u32,
) {
    use core::arch::x86_64::*;

    let Some((cz0, cz1, cw0, cw1)) = (unsafe { occl_test_zw_planes_avx2(prep, x_pat, y_pat, z0_8, z1_8, xy_z0, xy_z1) }) else {
        return;
    };

    let zero = _mm_setzero_ps();
    let sign_mask = _mm_set1_ps(-0.0f32);
    let one = _mm_set1_ps(1.0f32);

    let zs0 = _mm_mul_ps(cz0, prep.z_scale);
    let zs1 = _mm_mul_ps(cz1, prep.z_scale);
    let z_min4 = _mm_min_ps(zs0, zs1);
    let z_max4 = _mm_max_ps(zs0, zs1);

    let w0_pos = _mm_movemask_ps(_mm_cmplt_ps(_mm_xor_ps(cw0, sign_mask), cw0)) == 0xF;
    let w1_pos = _mm_movemask_ps(_mm_cmplt_ps(zero, cw1)) == 0xF;

    let (scr_min, scr_max) = if w0_pos && w1_pos {
        let r0 = _mm_rcp_ps(cw0);
        let inv_w0 = _mm_fnmadd_ps(_mm_fmsub_ps(r0, cw0, one), r0, r0);
        let r1 = _mm_rcp_ps(cw1);
        let inv_w1 = _mm_fnmadd_ps(_mm_fmsub_ps(r1, cw1, one), r1, r1);

        let cx0 = _mm256_castps256_ps128(xy_z0);
        let cy0 = _mm256_extractf128_ps::<1>(xy_z0);
        let cx1 = _mm256_castps256_ps128(xy_z1);
        let cy1 = _mm256_extractf128_ps::<1>(xy_z1);

        let px0 = _mm_mul_ps(cx0, inv_w0);
        let py0 = _mm_mul_ps(cy0, inv_w0);
        let px1 = _mm_mul_ps(cx1, inv_w1);
        let py1 = _mm_mul_ps(cy1, inv_w1);

        let min_x = _mm_min_ps(px0, px1);
        let min_y = _mm_min_ps(py0, py1);
        let max_x = _mm_max_ps(px0, px1);
        let max_y = _mm_max_ps(py0, py1);

        // Exact 4-lane horizontal min/max for [x, y, z, z].
        let hmin4 = |v: __m128| -> __m128 {
            let a = _mm_min_ps(v, _mm_shuffle_ps::<0x4e>(v, v));
            _mm_min_ps(a, _mm_shuffle_ps::<0xb1>(a, a))
        };
        let hmax4 = |v: __m128| -> __m128 {
            let a = _mm_max_ps(v, _mm_shuffle_ps::<0x4e>(v, v));
            _mm_max_ps(a, _mm_shuffle_ps::<0xb1>(a, a))
        };
        let smin_xy = _mm_unpacklo_ps(hmin4(min_x), hmin4(min_y));
        let smin_zz = hmin4(z_min4);
        let smax_xy = _mm_unpacklo_ps(hmax4(max_x), hmax4(max_y));
        let smax_zz = hmax4(z_max4);
        (
            _mm_movelh_ps(smin_xy, smin_zz),
            _mm_movelh_ps(smax_xy, smax_zz),
        )
    } else {
        let a_min = _mm_min_ps(z_min4, _mm_shuffle_ps::<0x4e>(z_min4, z_min4));
        let hz_min = _mm_min_ps(a_min, _mm_shuffle_ps::<0xb1>(a_min, a_min));
        let a_max = _mm_max_ps(z_max4, _mm_shuffle_ps::<0x4e>(z_max4, z_max4));
        let hz_max = _mm_max_ps(a_max, _mm_shuffle_ps::<0xb1>(a_max, a_max));
        (
            _mm_blend_ps::<0x4>(zero, hz_min),
            _mm_blend_ps::<0xb>(hz_max, prep.screen_dims),
        )
    };

    let clamp_lo = _mm_setr_ps(0.0, 0.0, -100.0, 0.0);
    let c_max = _mm_min_ps(_mm_max_ps(scr_max, clamp_lo), prep.screen_dims);
    let c_min = _mm_min_ps(_mm_max_ps(scr_min, clamp_lo), prep.screen_dims);
    let diff = _mm_sub_ps(c_max, c_min);
    let area_raw = _mm_mul_ps(_mm_shuffle_ps::<0x00>(diff, diff), _mm_shuffle_ps::<0x55>(diff, diff));
    let z_ok = _mm_shuffle_ps::<0xaa>(_mm_cmplt_ps(zero, c_max), _mm_cmplt_ps(zero, c_max));

    let cam_in = _mm_and_ps(_mm_cmplt_ps(prep.cam_pos, bmax), _mm_cmplt_ps(bmin, prep.cam_pos));
    let cam_all = _mm_and_ps(
        _mm_and_ps(_mm_shuffle_ps::<0x00>(cam_in, cam_in), _mm_shuffle_ps::<0x55>(cam_in, cam_in)),
        _mm_shuffle_ps::<0xaa>(cam_in, cam_in),
    );
    let area_v = _mm_blendv_ps(area_raw, prep.scr_area, cam_all);
    let area_ok = _mm_cmplt_ps(prep.min_area, area_v);
    if _mm_testz_ps(area_ok, z_ok) != 0 {
        return;
    }

    let area_f = _mm_cvtss_f32(area_v);
    let area_u32 = _mm_cvtsi128_si32(_mm_cvttps_epi32(area_v)) as u32;
    let cmin_z = _mm_shuffle_ps::<0xaa>(c_min, c_min);
    // Exact match to `vcmpnleps z_near_thresh, cmin_z; vtestps; sete` (`1` iff `cmin_z <= z_near_thresh`).
    let flag = u8::from(_mm_movemask_ps(_mm_cmp_ps::<_CMP_NLE_US>(cmin_z, prep.z_near_thresh)) == 0);

    unsafe {
        if *count < 512 {
            let idx = *count;
            if *min_slot_area > area_f {
                *min_slot_area = area_f;
                *min_slot_idx = idx;
            }
            out_flags.add(idx as usize).write(flag);
            let b0 = _mm256_loadu_ps(box_ptr as *const f32);
            let b1 = _mm256_loadu_ps(box_ptr.add(32) as *const f32);
            let dst = out_boxes.add((idx as usize) << 6) as *mut f32;
            _mm256_storeu_ps(dst, b0);
            _mm256_storeu_ps(dst.add(8), b1);
            out_keys.add(idx as usize).write((area_u32 << 16) | idx);
            *count = idx + 1;
        } else {
            if *min_slot_area > area_f {
                return;
            }
            let idx = *min_slot_idx;
            out_flags.add(idx as usize).write(flag);
            let b0 = _mm256_loadu_ps(box_ptr as *const f32);
            let b1 = _mm256_loadu_ps(box_ptr.add(32) as *const f32);
            let dst = out_boxes.add((idx as usize) << 6) as *mut f32;
            _mm256_storeu_ps(dst, b0);
            _mm256_storeu_ps(dst.add(8), b1);
            out_keys.add(idx as usize).write((area_u32 << 16) | idx);

            // 8-wide AVX2 min-area rescan matching exact `vucomiss` strict-greater tie-breaking.
            let mut cur_min = area_f;
            let mut cur_idx = idx;
            let mut v_cur = _mm256_set1_ps(cur_min);
            let mut k = 0usize;
            while k < 512 {
                let keys8 = _mm256_loadu_si256(out_keys.add(k) as *const __m256i);
                let areas8 = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(keys8));
                let lt = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(areas8, v_cur)) as u32;
                if lt != 0 {
                    for lane in 0..8usize {
                        if (lt >> lane) & 1 != 0 {
                            let val = (out_keys.add(k + lane).read() >> 16) as f32;
                            if cur_min > val {
                                cur_min = val;
                                cur_idx = (k + lane) as u32;
                            }
                        }
                    }
                    v_cur = _mm256_set1_ps(cur_min);
                }
                k += 8;
            }
            *min_slot_area = cur_min;
            *min_slot_idx = cur_idx;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_collect_visible_occluders_avx2(
    ctx: *const u8,
    buckets: *const u8,
    out_boxes: *mut u8,
    out_flags: *mut u8,
    bucket_count: usize,
    min_area_ptr: *const [f32; 4],
    out_keys: *mut u32,
) -> i32 {
    use core::arch::x86_64::*;

    if bucket_count == 0 {
        return 0;
    }

    unsafe {
        let m0 = _mm_loadu_ps(ctx as *const f32);
        let m1 = _mm_loadu_ps(ctx.add(0x10) as *const f32);
        let m2 = _mm_loadu_ps(ctx.add(0x20) as *const f32);
        let m3 = _mm_loadu_ps(ctx.add(0x30) as *const f32);
        let cam_pos = _mm_loadu_ps(ctx.add(0x40) as *const f32);
        let screen_dims = _mm_loadu_ps(ctx.add(0x60) as *const f32);

        let m0_xy = occl_col_xy_avx2(m0);
        let m1_xy = occl_col_xy_avx2(m1);
        let m2_xy = occl_col_xy_avx2(m2);
        let m3_xy = occl_col_xy_avx2(m3);

        let scr_w = _mm_shuffle_ps::<0x00>(screen_dims, screen_dims);
        let scr_h = _mm_shuffle_ps::<0x55>(screen_dims, screen_dims);
        let z_scale = _mm_shuffle_ps::<0xff>(screen_dims, screen_dims);
        let scr_area = _mm_mul_ps(scr_w, scr_h);
        let z_near_thresh = _mm_mul_ps(z_scale, _mm_set1_ps(5.0f32));

        let prep = OcclCollectPrepared {
            m0_zw: occl_col_zw_avx2(m0),
            m1_zw: occl_col_zw_avx2(m1),
            m2_zw: occl_col_zw_avx2(m2),
            m3_zw: occl_col_zw_avx2(m3),
            cam_pos,
            screen_dims,
            scr_w,
            scr_h,
            scr_area,
            z_scale,
            z_near_thresh,
            min_area: _mm_loadu_ps(min_area_ptr.cast()),
        };

        let zero = _mm_setzero_ps();
        let mut count = 0u32;
        let mut min_slot_area = f32::MAX;
        let mut min_slot_idx = 0u32;

        for bi in 0..bucket_count {
            let bucket = buckets.add(bi << 6);
            let bmin = _mm_loadu_ps(bucket.add(0x20) as *const f32);
            let bmax = _mm_loadu_ps(bucket.add(0x30) as *const f32);

            let y_pair = _mm_shuffle_ps::<0x55>(bmin, bmax);
            let x_pair = _mm_shuffle_ps::<0x00>(bmin, bmax);
            let x_alt = _mm_shuffle_ps::<0xd8>(x_pair, x_pair);
            let y_pat = _mm256_set_m128(y_pair, y_pair);
            let x_pat = _mm256_set_m128(x_alt, x_alt);
            let z0_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(bmin, bmin));
            let z1_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(bmax, bmax));

            let xy_z0 = _mm256_fmadd_ps(
                m0_xy,
                x_pat,
                _mm256_fmadd_ps(m1_xy, y_pat, _mm256_fmadd_ps(m2_xy, z0_8, m3_xy)),
            );
            let xy_z1 = _mm256_fmadd_ps(
                m0_xy,
                x_pat,
                _mm256_fmadd_ps(m1_xy, y_pat, _mm256_fmadd_ps(m2_xy, z1_8, m3_xy)),
            );

            if _mm_movemask_ps(_mm_and_ps(
                _mm_cmple_ps(_mm256_castps256_ps128(xy_z0), zero),
                _mm_cmple_ps(_mm256_castps256_ps128(xy_z1), zero),
            )) == 0xF
            {
                continue;
            }
            if _mm_movemask_ps(_mm_and_ps(
                _mm_cmple_ps(_mm256_extractf128_ps::<1>(xy_z0), zero),
                _mm_cmple_ps(_mm256_extractf128_ps::<1>(xy_z1), zero),
            )) == 0xF
            {
                continue;
            }
            if occl_test_zw_planes_avx2(&prep, x_pat, y_pat, z0_8, z1_8, xy_z0, xy_z1).is_none() {
                continue;
            }

            let box_count = (bucket.add(0x08) as *const i32).read_unaligned();
            if box_count <= 0 {
                continue;
            }
            let boxes = (bucket as *const *const u8).read_unaligned();
            let n = box_count as usize;
            for i in 0..n {
                if i + 2 < n {
                    _mm_prefetch(boxes.add((i + 2) << 6) as *const i8, _MM_HINT_T0);
                }
                let bp = boxes.add(i << 6);
                let imin = _mm_loadu_ps(bp as *const f32);
                let imax = _mm_loadu_ps(bp.add(0x10) as *const f32);

                let iy_pair = _mm_shuffle_ps::<0x55>(imin, imax);
                let ix_pair = _mm_shuffle_ps::<0x00>(imin, imax);
                let ix_alt = _mm_shuffle_ps::<0xd8>(ix_pair, ix_pair);
                let iy_pat = _mm256_set_m128(iy_pair, iy_pair);
                let ix_pat = _mm256_set_m128(ix_alt, ix_alt);
                let iz0_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(imin, imin));
                let iz1_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(imax, imax));

                let ixy_z0 = _mm256_fmadd_ps(
                    m0_xy,
                    ix_pat,
                    _mm256_fmadd_ps(m1_xy, iy_pat, _mm256_fmadd_ps(m2_xy, iz0_8, m3_xy)),
                );
                let ixy_z1 = _mm256_fmadd_ps(
                    m0_xy,
                    ix_pat,
                    _mm256_fmadd_ps(m1_xy, iy_pat, _mm256_fmadd_ps(m2_xy, iz1_8, m3_xy)),
                );

                if _mm_movemask_ps(_mm_and_ps(
                    _mm_cmple_ps(_mm256_castps256_ps128(ixy_z0), zero),
                    _mm_cmple_ps(_mm256_castps256_ps128(ixy_z1), zero),
                )) == 0xF
                {
                    continue;
                }
                if _mm_movemask_ps(_mm_and_ps(
                    _mm_cmple_ps(_mm256_extractf128_ps::<1>(ixy_z0), zero),
                    _mm_cmple_ps(_mm256_extractf128_ps::<1>(ixy_z1), zero),
                )) == 0xF
                {
                    continue;
                }

                occl_collect_accept_box_avx2(
                    &prep,
                    bp,
                    imin,
                    imax,
                    ix_pat,
                    iy_pat,
                    iz0_8,
                    iz1_8,
                    ixy_z0,
                    ixy_z1,
                    out_boxes,
                    out_flags,
                    out_keys,
                    &mut count,
                    &mut min_slot_area,
                    &mut min_slot_idx,
                );
            }
        }
        count as i32
    }
}

/// Replacement for `OCCL_CollectVisibleOccluders` (`+0x55d33e0`, 2,168 B).
#[cfg_attr(not(windows), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
extern "win64" fn recomp_occl_collect_visible_occluders(
    ctx: *const u8,
    buckets: *const u8,
    out_boxes: *mut u8,
    out_flags: *mut u8,
    bucket_count: usize,
    min_area_ptr: *const [f32; 4],
    out_keys: *mut u32,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        occl_collect_visible_occluders_avx2(
            ctx,
            buckets,
            out_boxes,
            out_flags,
            bucket_count,
            min_area_ptr,
            out_keys,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ctx, buckets, out_boxes, out_flags, bucket_count, min_area_ptr, out_keys);
        0
    }
}

// ============================================================================
// OCCL_CollectVisibleOBBs (+0x12a62b0, 2,046 B + inlined 0x55d32e0 helper)
// ============================================================================
//
// Oriented-bounding-box occluder collector (`0.064%` self + `0.011%` in
// `0x1455d32e0` = `0.075%` total CPU on culling threads).
//
// Why the original is slow:
// - Calls out-of-line `0x1455d32e0` (with `vzeroupper`, 5 XMM callee-save
//   stores/restores, and 8×16 B stack corner writes) on EVERY single OBB.
// - Reloads all 8 corners from stack to find world AABB, then reloads all 8
//   YMM matrix vectors from stack, executes an 18-insn SSE corner transpose +
//   18-insn `vunpcklps`/`vunpckhps` min/max shuffle, and reloads 4 YMM vectors
//   at the bottom of every rejected OBB iteration (`3.0%` on `0x140(%rsp)`).
//
// Optimizations:
// - Computes the exact world AABB directly in registers (`min/max(lo*axis,
//   hi*axis)` summed over X/Y/Z — zero 8-corner expansion on behind-camera
//   rejects, zero `call`, zero `vzeroupper`, zero stack spills).
// - Projects all 8 OBB corners directly in 8-wide AVX2 SoA (`wx, wy, wz ->
//   cx, cy, cz, cw`) with a single 8-wide `vrcpps` + 1 NR pass and compact
//   horizontal min/max reduction, prefetching 2 OBBs ahead.

pub const OCCL_COLLECT_VISIBLE_OBBS_RVA: usize = 0x12a_62b0;
pub(crate) const OCCL_COLLECT_VISIBLE_OBBS_PROLOGUE: &[u8] = &[
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
    0x48, 0x81, 0xec, 0x38, 0x03, 0x00, 0x00, 0x48, 0x8d, 0xac, 0x24, 0x80,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_hmin_max_256(v: core::arch::x86_64::__m256) -> (f32, f32) {
    use core::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let mn4 = _mm_min_ps(lo, hi);
    let mx4 = _mm_max_ps(lo, hi);
    let mn2 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4));
    let mx2 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
    let mn1 = _mm_min_ss(mn2, _mm_shuffle_ps::<0x55>(mn2, mn2));
    let mx1 = _mm_max_ss(mx2, _mm_shuffle_ps::<0x55>(mx2, mx2));
    (_mm_cvtss_f32(mn1), _mm_cvtss_f32(mx1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_collect_visible_obbs_avx2(
    ctx: *const u8,
    buckets: *const u8,
    out_obbs: *mut u8,
    out_flags: *mut u8,
    bucket_count: usize,
    min_area_ptr: *const f32,
    out_keys: *mut u32,
) -> u32 {
    use core::arch::x86_64::*;

    if bucket_count == 0 {
        return 0;
    }

    unsafe {
        let m0 = _mm_loadu_ps(ctx as *const f32);
        let m1 = _mm_loadu_ps(ctx.add(0x10) as *const f32);
        let m2 = _mm_loadu_ps(ctx.add(0x20) as *const f32);
        let m3 = _mm_loadu_ps(ctx.add(0x30) as *const f32);
        let cam_pos = _mm_loadu_ps(ctx.add(0x40) as *const f32);
        let cam_fwd = _mm_loadu_ps(ctx.add(0x50) as *const f32);
        let screen_dims = _mm_loadu_ps(ctx.add(0x60) as *const f32);
        let near_r = (ctx.add(0x80) as *const f32).read_unaligned();
        let near_r_sq = near_r * near_r;

        let m0_xy = occl_col_xy_avx2(m0);
        let m1_xy = occl_col_xy_avx2(m1);
        let m2_xy = occl_col_xy_avx2(m2);
        let m3_xy = occl_col_xy_avx2(m3);

        let scr_w = _mm_shuffle_ps::<0x00>(screen_dims, screen_dims);
        let scr_h = _mm_shuffle_ps::<0x55>(screen_dims, screen_dims);
        let z_scale = _mm_shuffle_ps::<0xff>(screen_dims, screen_dims);
        let scr_area_f = _mm_cvtss_f32(scr_w) * _mm_cvtss_f32(scr_h);
        let scr_area_key_hi = ((scr_area_f as i32) as u32) << 16;
        let z_scale_f = _mm_cvtss_f32(z_scale);
        let z_scale_8 = _mm256_set1_ps(z_scale_f);
        let z_near_thresh = 5.0f32 * z_scale_f;

        let prep = OcclCollectPrepared {
            m0_zw: occl_col_zw_avx2(m0),
            m1_zw: occl_col_zw_avx2(m1),
            m2_zw: occl_col_zw_avx2(m2),
            m3_zw: occl_col_zw_avx2(m3),
            cam_pos,
            screen_dims,
            scr_w,
            scr_h,
            scr_area: _mm_set1_ps(scr_area_f),
            z_scale,
            z_near_thresh: _mm_set1_ps(z_near_thresh),
            min_area: _mm_setzero_ps(),
        };

        // Scalar matrix elements for 8-wide SoA corner projection (kept in a
        // single 64 B stack cache line for fast `vbroadcastss` memory operands).
        let mut mat = [[0.0f32; 4]; 4];
        _mm_storeu_ps(mat[0].as_mut_ptr(), m0);
        _mm_storeu_ps(mat[1].as_mut_ptr(), m1);
        _mm_storeu_ps(mat[2].as_mut_ptr(), m2);
        _mm_storeu_ps(mat[3].as_mut_ptr(), m3);

        let zero = _mm_setzero_ps();
        let one_8 = _mm256_set1_ps(1.0f32);
        let clamp_lo = _mm_setr_ps(0.0, 0.0, -100.0, 0.0);
        let min_area = min_area_ptr.read_unaligned();
        let mut count = 0u32;

        for bi in 0..bucket_count {
            let bucket = buckets.add(bi << 6);
            let bmin = _mm_loadu_ps(bucket.add(0x10) as *const f32);
            let bmax = _mm_loadu_ps(bucket.add(0x20) as *const f32);

            let y_pair = _mm_shuffle_ps::<0x55>(bmin, bmax);
            let x_pair = _mm_shuffle_ps::<0x00>(bmin, bmax);
            let x_alt = _mm_shuffle_ps::<0xd8>(x_pair, x_pair);
            let y_pat = _mm256_set_m128(y_pair, y_pair);
            let x_pat = _mm256_set_m128(x_alt, x_alt);
            let z0_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(bmin, bmin));
            let z1_8 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(bmax, bmax));

            let xy_z0 = _mm256_fmadd_ps(
                m0_xy,
                x_pat,
                _mm256_fmadd_ps(m1_xy, y_pat, _mm256_fmadd_ps(m2_xy, z0_8, m3_xy)),
            );
            let xy_z1 = _mm256_fmadd_ps(
                m0_xy,
                x_pat,
                _mm256_fmadd_ps(m1_xy, y_pat, _mm256_fmadd_ps(m2_xy, z1_8, m3_xy)),
            );

            if _mm_movemask_ps(_mm_and_ps(
                _mm_cmple_ps(_mm256_castps256_ps128(xy_z0), zero),
                _mm_cmple_ps(_mm256_castps256_ps128(xy_z1), zero),
            )) == 0xF
            {
                continue;
            }
            if _mm_movemask_ps(_mm_and_ps(
                _mm_cmple_ps(_mm256_extractf128_ps::<1>(xy_z0), zero),
                _mm_cmple_ps(_mm256_extractf128_ps::<1>(xy_z1), zero),
            )) == 0xF
            {
                continue;
            }
            if occl_test_zw_planes_avx2(&prep, x_pat, y_pat, z0_8, z1_8, xy_z0, xy_z1).is_none() {
                continue;
            }

            let obb_count = (bucket.add(0x30) as *const i32).read_unaligned();
            if obb_count <= 0 {
                continue;
            }
            let obbs = (bucket as *const *const u8).read_unaligned();
            let n = obb_count as usize;
            for i in 0..n {
                if i + 2 < n {
                    _mm_prefetch(obbs.add((i + 2) * 0x50) as *const i8, _MM_HINT_T0);
                }
                let obb = obbs.add(i * 0x50);
                let lo = _mm_loadu_ps(obb as *const f32);
                let hi = _mm_loadu_ps(obb.add(0x10) as *const f32);
                let ax = _mm_loadu_ps(obb.add(0x20) as *const f32);
                let ay = _mm_loadu_ps(obb.add(0x30) as *const f32);
                let az = _mm_loadu_ps(obb.add(0x40) as *const f32);

                // Exact world AABB of all 8 OBB corners in registers (no call, no stack).
                let x_lo_v = _mm_mul_ps(_mm_shuffle_ps::<0x00>(lo, lo), ax);
                let x_hi_v = _mm_mul_ps(_mm_shuffle_ps::<0x00>(hi, hi), ax);
                let y_lo_v = _mm_mul_ps(_mm_shuffle_ps::<0x55>(lo, lo), ay);
                let y_hi_v = _mm_mul_ps(_mm_shuffle_ps::<0x55>(hi, hi), ay);
                let z_lo_v = _mm_mul_ps(_mm_shuffle_ps::<0xaa>(lo, lo), az);
                let z_hi_v = _mm_mul_ps(_mm_shuffle_ps::<0xaa>(hi, hi), az);

                let aabb_min = _mm_add_ps(
                    _mm_add_ps(_mm_min_ps(x_lo_v, x_hi_v), _mm_min_ps(y_lo_v, y_hi_v)),
                    _mm_min_ps(z_lo_v, z_hi_v),
                );
                let aabb_max = _mm_add_ps(
                    _mm_add_ps(_mm_max_ps(x_lo_v, x_hi_v), _mm_max_ps(y_lo_v, y_hi_v)),
                    _mm_max_ps(z_lo_v, z_hi_v),
                );

                // Signed distance along `cam_fwd` for AABB min & max corners.
                let pm_min = _mm_blend_ps::<0x8>(_mm_mul_ps(_mm_sub_ps(aabb_min, cam_pos), cam_fwd), zero);
                let pm_max = _mm_blend_ps::<0x8>(_mm_mul_ps(_mm_sub_ps(aabb_max, cam_pos), cam_fwd), zero);
                let h_min = _mm_hadd_ps(pm_min, pm_max);
                let h_both = _mm_hadd_ps(h_min, h_min);
                let d_min = _mm_cvtss_f32(h_both);
                let d_max = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(h_both, h_both));

                if !(d_min > 0.0 || d_max > 0.0) {
                    continue;
                }

                let (flag, key_hi): (u8, u32) = if !(d_min > 5.0 && d_max > 5.0) {
                    // Near-camera sphere-vs-AABB distance test (`L948`).
                    let clamped = _mm_min_ps(_mm_max_ps(cam_pos, aabb_min), aabb_max);
                    let diff = _mm_sub_ps(cam_pos, clamped);
                    let d2 = _mm_blend_ps::<0x8>(_mm_mul_ps(diff, diff), zero);
                    let dh = _mm_hadd_ps(d2, d2);
                    let dist_sq = _mm_cvtss_f32(_mm_hadd_ps(dh, dh));
                    if !(near_r_sq >= dist_sq) {
                        continue;
                    }
                    (1u8, scr_area_key_hi)
                } else {
                    // Normal projected screen-area path (`L732`): build all 8 world
                    // corners directly in 8-wide AVX2 SoA and project in one pass.
                    let x_pair = _mm_shuffle_ps::<0x00>(lo, hi);
                    let x_alt = _mm_shuffle_ps::<0xd8>(x_pair, x_pair); // [lx, hx, lx, hx]
                    let y_pair = _mm_shuffle_ps::<0x55>(lo, hi);        // [ly, ly, hy, hy]
                    let vx = _mm256_set_m128(x_alt, x_alt);
                    let vy = _mm256_set_m128(y_pair, y_pair);
                    let vz = _mm256_set_m128(
                        _mm_shuffle_ps::<0xaa>(hi, hi),
                        _mm_shuffle_ps::<0xaa>(lo, lo),
                    );

                    let ax_x = _mm256_broadcastss_ps(ax);
                    let ax_y = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(ax, ax));
                    let ax_z = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(ax, ax));
                    let ay_x = _mm256_broadcastss_ps(ay);
                    let ay_y = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(ay, ay));
                    let ay_z = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(ay, ay));
                    let az_x = _mm256_broadcastss_ps(az);
                    let az_y = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(az, az));
                    let az_z = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(az, az));

                    let wx = _mm256_fmadd_ps(vx, ax_x, _mm256_fmadd_ps(vy, ay_x, _mm256_mul_ps(vz, az_x)));
                    let wy = _mm256_fmadd_ps(vx, ax_y, _mm256_fmadd_ps(vy, ay_y, _mm256_mul_ps(vz, az_y)));
                    let wz = _mm256_fmadd_ps(vx, ax_z, _mm256_fmadd_ps(vy, ay_z, _mm256_mul_ps(vz, az_z)));

                    let cx = _mm256_fmadd_ps(
                        wx,
                        _mm256_set1_ps(mat[0][0]),
                        _mm256_fmadd_ps(
                            wy,
                            _mm256_set1_ps(mat[1][0]),
                            _mm256_fmadd_ps(wz, _mm256_set1_ps(mat[2][0]), _mm256_set1_ps(mat[3][0])),
                        ),
                    );
                    let cy = _mm256_fmadd_ps(
                        wx,
                        _mm256_set1_ps(mat[0][1]),
                        _mm256_fmadd_ps(
                            wy,
                            _mm256_set1_ps(mat[1][1]),
                            _mm256_fmadd_ps(wz, _mm256_set1_ps(mat[2][1]), _mm256_set1_ps(mat[3][1])),
                        ),
                    );
                    let cz = _mm256_fmadd_ps(
                        wx,
                        _mm256_set1_ps(mat[0][2]),
                        _mm256_fmadd_ps(
                            wy,
                            _mm256_set1_ps(mat[1][2]),
                            _mm256_fmadd_ps(wz, _mm256_set1_ps(mat[2][2]), _mm256_set1_ps(mat[3][2])),
                        ),
                    );
                    let cw = _mm256_fmadd_ps(
                        wx,
                        _mm256_set1_ps(mat[0][3]),
                        _mm256_fmadd_ps(
                            wy,
                            _mm256_set1_ps(mat[1][3]),
                            _mm256_fmadd_ps(wz, _mm256_set1_ps(mat[2][3]), _mm256_set1_ps(mat[3][3])),
                        ),
                    );

                    // 8-wide `vrcpps` + 1 Newton-Raphson step (matches original `1412a6841`).
                    let r = _mm256_rcp_ps(cw);
                    let inv_w = _mm256_fnmadd_ps(_mm256_fmsub_ps(cw, r, one_8), r, r);

                    let sx = _mm256_mul_ps(cx, inv_w);
                    let sy = _mm256_mul_ps(cy, inv_w);
                    let sz = _mm256_mul_ps(cz, z_scale_8);

                    let (min_x, max_x) = occl_hmin_max_256(sx);
                    let (min_y, max_y) = occl_hmin_max_256(sy);
                    let (min_z, max_z) = occl_hmin_max_256(sz);

                    let smin = _mm_setr_ps(min_x, min_y, min_z, 0.0);
                    let smax = _mm_setr_ps(max_x, max_y, max_z, 0.0);
                    let cmin = _mm_min_ps(_mm_max_ps(smin, clamp_lo), screen_dims);
                    let cmax = _mm_min_ps(_mm_max_ps(smax, clamp_lo), screen_dims);
                    let ext = _mm_sub_ps(cmax, cmin);
                    let area = _mm_cvtss_f32(ext) * _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(ext, ext));
                    if !(area >= min_area) {
                        continue;
                    }
                    let cmin_z = _mm_cvtss_f32(_mm_shuffle_ps::<0xaa>(cmin, cmin));
                    (u8::from(cmin_z < z_near_thresh), 0u32)
                };

                let idx = count as usize;
                out_flags.add(idx).write(flag);
                let dst = out_obbs.add(idx * 0x50);
                _mm_storeu_ps(dst as *mut f32, lo);
                _mm_storeu_ps(dst.add(0x10) as *mut f32, hi);
                _mm_storeu_ps(dst.add(0x20) as *mut f32, ax);
                _mm_storeu_ps(dst.add(0x30) as *mut f32, ay);
                _mm_storeu_ps(dst.add(0x40) as *mut f32, az);
                out_keys.add(idx).write(key_hi | count);
                count += 1;
                if count == 512 {
                    return 512;
                }
            }
        }
        count
    }
}

/// Replacement for `OCCL_CollectVisibleOBBs` (`+0x12a62b0`, 2,046 B).
#[cfg_attr(not(windows), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
extern "win64" fn recomp_occl_collect_visible_obbs(
    ctx: *const u8,
    buckets: *const u8,
    out_obbs: *mut u8,
    out_flags: *mut u8,
    bucket_count: usize,
    min_area_ptr: *const f32,
    out_keys: *mut u32,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        occl_collect_visible_obbs_avx2(
            ctx,
            buckets,
            out_obbs,
            out_flags,
            bucket_count,
            min_area_ptr,
            out_keys,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ctx, buckets, out_obbs, out_flags, bucket_count, min_area_ptr, out_keys);
        0
    }
}

// ============================================================================
// AUDIO_LoudnessMeterProcess (+0x4e5eb50, 2,702 B)
// ============================================================================
//
// ITU-R BS.1770 / LUFS loudness meter processing 256-sample audio blocks across
// all surround channels.
//
// Why the original is slow (`0.06%` total CPU on audio threads):
// - Executes 32 hardware `divl` instructions + stack spills + 32 scalar
//   `vinsertps` gathers PER 32-element chunk just to sum contiguous floats in
//   each channel's circular energy ring buffer (`25.1%+` stalled on gathers/divl).
// - Calls `+0x4e5f5e0` (which calls 22-insn biquad `+0x4e5f640` twice) 64 times
//   per channel with `vzeroupper` on every 4-sample chunk (1,536 calls + 512
//   `vzeroupper`s per 8-channel audio block), reloading/storing filter state
//   every 4 samples.
//
// Optimizations:
// - Replaces the `divl` + `vinsertps` ring-buffer sum with a zero-division
//   contiguous 1-or-2-slice AVX2 sum (32 floats/iter, ~20-50x faster).
// - Inlines both K-weighting biquad stages directly across all 64 4-sample
//   chunks, keeping `s0`/`s1` state and `acc4` energy live in XMM registers
//   with zero nested calls and zero `vzeroupper` transitions.

pub const AUDIO_LOUDNESS_METER_PROCESS_RVA: usize = 0x4e5_eb50;
pub(crate) const AUDIO_LOUDNESS_METER_PROCESS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xb8, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x9c, 0x24,
];

const AUDIO_LOUDNESS_WEIGHTS_RVA: usize = 0x66d_0aa0;
const AUDIO_LOUDNESS_FLUSH_GATE_RVA: usize = 0x4ac_f6e0;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn audio_sum_slice_avx2(ptr: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 32 <= len {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(ptr.add(i)));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(ptr.add(i + 8)));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(ptr.add(i + 16)));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        let mut s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        while i + 8 <= len {
            s = _mm256_add_ps(s, _mm256_loadu_ps(ptr.add(i)));
            i += 8;
        }
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let v4 = _mm_add_ps(lo, hi);
        let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        let mut sum = _mm_cvtss_f32(_mm_add_ss(v2, _mm_shuffle_ps::<0x55>(v2, v2)));
        while i < len {
            sum += *ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// Zero-division contiguous AVX2 sum of `win_len` elements walking backwards
/// from `start_idx` (inclusive) in a circular buffer `ring[0..ring_len]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn audio_sum_ring_avx2(ring: *const f32, ring_len: usize, start_idx: usize, win_len: usize) -> f32 {
    if win_len == 0 || ring_len == 0 {
        return 0.0;
    }
    let mut total = 0.0f32;
    let mut rem = win_len;
    if rem >= ring_len {
        let full_wraps = rem / ring_len;
        let whole = unsafe { audio_sum_slice_avx2(ring, ring_len) };
        total += whole * (full_wraps as f32);
        rem %= ring_len;
        if rem == 0 {
            return total;
        }
    }
    // First contiguous slice ends at `start_idx` inclusive: `[start_idx + 1 - first .. start_idx + 1)`.
    let avail_lo = start_idx + 1;
    let first = rem.min(avail_lo);
    total += unsafe { audio_sum_slice_avx2(ring.add(avail_lo - first), first) };
    let second = rem - first;
    if second > 0 {
        total += unsafe { audio_sum_slice_avx2(ring.add(ring_len - second), second) };
    }
    total
}

/// Exact 4-sample biquad step matching `+0x4e5f640` (`s0` = `st[0x00]`, `s1` = `st[0x10]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn audio_biquad4_step_avx2(
    st: *const u8,
    x: core::arch::x86_64::__m128,
    s0: &mut core::arch::x86_64::__m128,
    s1: &mut core::arch::x86_64::__m128,
) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    unsafe {
        let p = st as *const f32;
        let x0 = _mm_shuffle_ps::<0x00>(x, x);
        let x1 = _mm_shuffle_ps::<0x55>(x, x);
        let x2 = _mm_shuffle_ps::<0xaa>(x, x);
        let x3 = _mm_shuffle_ps::<0xff>(x, x);

        let mut t = _mm_mul_ps(_mm_loadu_ps(p.add(0x50 / 4)), x3);
        t = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x60 / 4)), x2, t);
        t = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x70 / 4)), x1, t);
        t = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x80 / 4)), x0, t);
        t = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x90 / 4)), *s0, t);
        t = _mm_fmadd_ps(_mm_loadu_ps(p.add(0xa0 / 4)), *s1, t);

        let m2 = _mm_movelh_ps(*s0, t);
        let m0 = _mm_movelh_ps(*s1, *s0);
        let d2 = _mm_shuffle_ps::<0x98>(m2, t);
        let d1 = _mm_shuffle_ps::<0x48>(m0, t);

        let mut y = _mm_mul_ps(_mm_loadu_ps(p.add(0x30 / 4)), d2);
        y = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x40 / 4)), d1, y);
        y = _mm_fmadd_ps(_mm_loadu_ps(p.add(0x20 / 4)), t, y);

        *s1 = _mm_shuffle_ps::<0xaa>(t, t);
        *s0 = _mm_shuffle_ps::<0xff>(t, t);
        y
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn audio_loudness_meter_process_avx2(
    self_ptr: *mut u8,
    channels: *const *const f32,
    mode: u32,
    num_channels: i32,
    weights_ptr: *const f32,
    flush_gate_fn: Option<unsafe extern "win64" fn(*mut u8)>,
) {
    use core::arch::x86_64::*;

    unsafe {
        let ready_a = (self_ptr.add(0x9894) as *const i32).read_unaligned() != 0;
        let ready_b = (self_ptr.add(0x8d84) as *const i32).read_unaligned() != 0;
        let means_ptr = self_ptr.add(0x8d40) as *mut f32;

        if ready_a && ready_b && num_channels > 0 {
            let nch = num_channels as usize;
            let win_len = (self_ptr.add(0xa3a0) as *const i32).read_unaligned();

            for ch in 0..nch {
                let src = *channels.add(ch);
                if src.is_null() {
                    continue;
                }
                let st_a = self_ptr.add(0x8d90 + ch * 0xb0);
                let st_b = self_ptr.add(0x98a0 + ch * 0xb0);
                let mut sa0 = _mm_loadu_ps(st_a as *const f32);
                let mut sa1 = _mm_loadu_ps(st_a.add(0x10) as *const f32);
                let mut sb0 = _mm_loadu_ps(st_b as *const f32);
                let mut sb1 = _mm_loadu_ps(st_b.add(0x10) as *const f32);
                let mut acc4 = _mm_setzero_ps();

                if mode == 1 {
                    for blk in 0..64usize {
                        let x = _mm_loadu_ps(src.add(blk * 4));
                        let y1 = audio_biquad4_step_avx2(st_a, x, &mut sa0, &mut sa1);
                        let y2 = audio_biquad4_step_avx2(st_b, y1, &mut sb0, &mut sb1);
                        acc4 = _mm_fmadd_ps(y2, y2, acc4);
                    }
                } else {
                    // Exact match to `+0x4e5f3e0..+0x4e5f4b2` non-planar path.
                    let g = |idx: usize| -> f32 {
                        let ptr = *channels.add(idx >> 8);
                        *ptr.add(idx & 0xff)
                    };
                    let x_fixed = _mm_setr_ps(
                        g(ch),
                        g(ch + nch),
                        g(ch + 2 * nch),
                        g(ch + 3 * nch),
                    );
                    for _ in 0..64usize {
                        let y1 = audio_biquad4_step_avx2(st_a, x_fixed, &mut sa0, &mut sa1);
                        let y2 = audio_biquad4_step_avx2(st_b, y1, &mut sb0, &mut sb1);
                        acc4 = _mm_fmadd_ps(y2, y2, acc4);
                    }
                }

                _mm_storeu_ps(st_a as *mut f32, sa0);
                _mm_storeu_ps(st_a.add(0x10) as *mut f32, sa1);
                _mm_storeu_ps(st_b as *mut f32, sb0);
                _mm_storeu_ps(st_b.add(0x10) as *mut f32, sb1);

                let h1 = _mm_hadd_ps(acc4, acc4);
                let energy = _mm_cvtss_f32(_mm_hadd_ps(h1, h1));

                let ch_ring = self_ptr.add(ch * 0x8d4);
                let ring_ptr = ch_ring as *mut f32;
                let write_idx = (ch_ring.add(0x8cc) as *const u32).read_unaligned();
                let ring_len = (ch_ring.add(0x8d0) as *const u32).read_unaligned();
                ring_ptr.add(write_idx as usize).write(energy);
                let new_write = if write_idx + 1 >= ring_len { 0 } else { write_idx + 1 };
                (ch_ring.add(0x8cc) as *mut u32).write_unaligned(new_write);

                let sum = if win_len > 0 && ring_len > 0 {
                    audio_sum_ring_avx2(ring_ptr, ring_len as usize, new_write as usize, win_len as usize)
                } else {
                    0.0
                };
                let denom = (win_len.wrapping_shl(8)) as f32;
                means_ptr.add(ch).write(sum / denom);
            }
        }

        let mut weighted_sum = 0.0f32;
        if num_channels > 0 {
            let nch = num_channels as usize;
            for ch in 0..nch {
                weighted_sum = (*means_ptr.add(ch)).mul_add(*weights_ptr.add(ch), weighted_sum);
            }
        }

        let raw_lufs = 10.0f32.mul_add(weighted_sum.log10(), -0.691f32);
        // Exact match to `vmaxss %xmm1, %xmm0, %xmm0` where `xmm0 = -100.0`, `xmm1 = raw_lufs`.
        let lufs = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(-100.0f32), _mm_set_ss(raw_lufs)));
        (self_ptr.add(0xa3a4) as *mut f32).write_unaligned(lufs);

        if *self_ptr.add(0xa3b8) == 1 && lufs > -70.0f32 {
            let cnt = (self_ptr.add(0xadb8) as *const i32).read_unaligned();
            if cnt == 75 {
                if let Some(flush_fn) = flush_gate_fn {
                    flush_fn(self_ptr);
                }
            } else {
                (self_ptr.add(0xadb8) as *mut i32).write_unaligned(cnt + 1);
                (self_ptr.add(0xac8c + (cnt as isize * 4) as usize) as *mut f32).write_unaligned(lufs);
            }
        }
    }
}

/// Replacement for `AUDIO_LoudnessMeterProcess` (`+0x4e5eb50`, 2,702 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_audio_loudness_meter_process(
    self_ptr: *mut u8,
    channels: *const *const f32,
    mode: u32,
    num_channels: i32,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let weights = (base + AUDIO_LOUDNESS_WEIGHTS_RVA) as *const f32;
        let flush_fn: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + AUDIO_LOUDNESS_FLUSH_GATE_RVA);
        audio_loudness_meter_process_avx2(self_ptr, channels, mode, num_channels, weights, Some(flush_fn));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (self_ptr, channels, mode, num_channels);
    }
}

// ----------------------------------------------------------------------------
// `JOB_WorkStealEntityVFuncLoop` (`+0x4eea9a0`, 205 B, 0.153% CPU).
// ----------------------------------------------------------------------------

/// Work-stealing bucket header (`64 B` cache-line padded in the title's 28-slot array).
#[repr(C)]
struct WorkStealBucket {
    cur: std::sync::atomic::AtomicU32,
    end: u32,
}

/// Adaptive chunk size for `JOB_WorkStealEntityVFuncLoop`: claims up to 8 items
/// per `lock xadd` when plenty of work remains, tapering smoothly to 1 near the
/// tail so zero load imbalance is introduced.
#[inline(always)]
fn work_steal_chunk_size(remaining: u32) -> u32 {
    if remaining >= 64 {
        8
    } else if remaining >= 16 {
        4
    } else if remaining >= 4 {
        2
    } else {
        1
    }
}

/// Core of `JOB_WorkStealEntityVFuncLoop` (`+0x4eea9a0`, 205 B, 0.153% CPU).
///
/// Both callers in the entire binary (`0x142677814` and `0x142677864`) only
/// pass `&buckets[i]` and never read `bucket.cur` afterwards (initialized once
/// per frame in `0x142678721`). Checking `cur >= end` with a relaxed load
/// before issuing `lock xadd` eliminates RFO cache-line bounces on drained
/// buckets, adaptive chunking cuts `lock xadd` contention 4–8×, and 2-stage
/// prefetching hides `[entries + i*32] -> [obj + 0x28] -> [vtable]` misses.
#[inline(always)]
unsafe fn job_work_steal_entity_vfunc_inner(
    bucket: *mut WorkStealBucket,
    entries_base: *const u8,
    param_u32: u32,
    fast_a: usize,
    fast_b: usize,
    fast_c: usize,
) {
    use std::sync::atomic::Ordering::Relaxed;
    unsafe {
        let b = &*bucket;
        let end = b.end;
        loop {
            let cur_est = b.cur.load(Relaxed);
            if cur_est >= end {
                return;
            }
            let chunk = work_steal_chunk_size(end - cur_est);
            let start = b.cur.fetch_add(chunk, Relaxed);
            if start >= end {
                return;
            }
            let stop = start.saturating_add(chunk).min(end);
            for i in start..stop {
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    if i + 2 < stop {
                        let e2 = entries_base.add(((i + 2) as usize) << 5);
                        _mm_prefetch(e2 as *const i8, _MM_HINT_T0);
                        if (*e2.add(0x0c) & 1) != 0 {
                            let obj2 = *(e2 as *const *const u8);
                            if !obj2.is_null() {
                                _mm_prefetch(obj2.add(0x28) as *const i8, _MM_HINT_T0);
                            }
                        }
                    }
                    if i + 1 < stop {
                        let e1 = entries_base.add(((i + 1) as usize) << 5);
                        if (*e1.add(0x0c) & 1) != 0 {
                            let obj1 = *(e1 as *const *const u8);
                            if !obj1.is_null() {
                                let comp1 = *(obj1.add(0x28) as *const *const u8);
                                if !comp1.is_null() {
                                    _mm_prefetch(comp1 as *const i8, _MM_HINT_T0);
                                }
                            }
                        }
                    }
                }

                let entry = entries_base.add((i as usize) << 5);
                let rdx = if (*entry.add(0x0c) & 1) != 0 {
                    *(entry as *const *mut u8)
                } else {
                    std::ptr::null_mut()
                };
                let rcx = *(rdx.add(0x28) as *const *mut u8);
                let r9 = *(entry.add(0x10) as *const u64) >> 8;
                let vtable = *(rcx as *const *const usize);
                let vfn = *vtable.add(2); // vtable + 0x10

                type EntVFunc = unsafe extern "win64" fn(*mut u8, *mut u8, u32, u64);
                if vfn == fast_a {
                    let f: EntVFunc = std::mem::transmute(fast_a);
                    f(rcx, rdx, param_u32, r9);
                } else if vfn == fast_b {
                    let f: EntVFunc = std::mem::transmute(fast_b);
                    f(rcx, rdx, param_u32, r9);
                } else if vfn == fast_c {
                    let f: EntVFunc = std::mem::transmute(fast_c);
                    f(rcx, rdx, param_u32, r9);
                } else {
                    let f: EntVFunc = std::mem::transmute(vfn);
                    f(rcx, rdx, param_u32, r9);
                }
            }
        }
    }
}

/// Replacement for `JOB_WorkStealEntityVFuncLoop` (`+0x4eea9a0`, 205 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_job_work_steal_entity_vfunc(bucket: *mut u8) {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let param_u32 = *((base + JOB_WS_PARAM_U32_RVA) as *const u32);
        let entries_base = *((base + JOB_WS_ENTRIES_PTR_RVA) as *const *const u8);
        job_work_steal_entity_vfunc_inner(
            bucket as *mut WorkStealBucket,
            entries_base,
            param_u32,
            base + JOB_WS_FAST_FN_A_RVA,
            base + JOB_WS_FAST_FN_B_RVA,
            base + JOB_WS_FAST_FN_C_RVA,
        );
    }
}

// ----------------------------------------------------------------------------
// `ANIM_DecompressQuantizedChannels` (`+0x4f3c8c0`, 825 B, 100% LEAF AVX2, 0.149% CPU).
// ----------------------------------------------------------------------------

/// Reads an unaligned 64-bit word at `base + 4 * (bit_pos >> 5)` and shifts right
/// by `bit_pos & 31` (`shrx r64, [rdx + 4*(pos>>5)], pos&31`).
#[inline(always)]
unsafe fn read_bits_u64(base: *const u8, bit_pos: u32) -> u64 {
    unsafe {
        let word_off = ((bit_pos >> 5) as usize) << 2;
        let shift = bit_pos & 31;
        let w = std::ptr::read_unaligned(base.add(word_off) as *const u64);
        w >> shift
    }
}

/// Mask of low `n` bits (`0..=32`) matching `0x14667a150[n]` without a table load.
#[inline(always)]
fn low_bits_mask(n: u32) -> u32 {
    ((1u64 << (n & 63)).wrapping_sub(1)) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn anim_decompress_quantized_channels_avx2(
    count: u32,
    mut stream: *const u8,
    mut chan_ids: *const u16,
    frame_idx: u32,
    frac: f32,
    out_buf: *mut f32,
    remap_table: *const u16,
    total_frames: u32,
    skip_sentinel_plus_16: u32,
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_add_epi32, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_prefetch,
        _mm_shuffle_epi32, _mm256_add_epi32, _mm256_and_si256, _mm256_bslli_epi128,
        _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_extracti128_si256,
        _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_permute4x64_epi64,
        _mm256_set_epi32, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shuffle_epi32,
        _mm256_sll_epi32, _mm256_srl_epi32, _mm256_srli_epi32, _mm256_sub_epi32, _mm256_xor_si256,
    };

    if count == 0 {
        return;
    }

    let block_idx = frame_idx >> 6;
    let sub_frame = frame_idx & 0x3f;
    let lane_k = (frame_idx & 7) as i32;
    let num_blocks = total_frames.wrapping_add(0x3f) >> 6;
    let is_last_block = block_idx == num_blocks.wrapping_sub(1);
    let skip_val = skip_sentinel_plus_16.wrapping_sub(0x10);
    let block_bit_bias = (block_idx << 3).wrapping_add(0x80);

    let v_ones = _mm256_set1_epi32(1);
    let v_zero = _mm256_setzero_si256();
    let v_all_ones = _mm256_set1_epi32(-1);
    let v_k = _mm256_set1_epi32(lane_k);
    // `v_mask_lt_k`: lane j is -1 iff j < lane_k (`0x145f43820`).
    let v_mask_lt_k = _mm256_cmpgt_epi32(v_k, _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0));

    let mut rem = count;
    while rem != 0 {
        let chan_id = unsafe { *chan_ids } as u32;
        let stride_dwords = unsafe { *(stream as *const u32) };
        let next_stream = unsafe { stream.add((stride_dwords as usize) << 2) };

        // Prefetch the next channel's header and ID list while decompressing this channel.
        if rem > 1 {
            unsafe {
                _mm_prefetch(next_stream as *const i8, _MM_HINT_T0);
                _mm_prefetch(next_stream.add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(chan_ids.add(8) as *const i8, _MM_HINT_T0);
            }
        }

        let mapped = unsafe { *remap_table.add((chan_id >> 2) as usize) } as u32;
        if mapped != skip_val {
            let hdr = unsafe { *(stream.add(4) as *const u32) };
            let bits_off = hdr & 0xff;
            let bits_base = (hdr >> 8) & 0xff;

            let bit_off_pos = bits_off.wrapping_mul(block_idx).wrapping_add(0x80);
            let bit_off_next_pos = bit_off_pos.wrapping_add(bits_off);
            let off_mask = low_bits_mask(bits_off);

            let mut delta_bit = (unsafe { read_bits_u64(stream, bit_off_pos) } as u32) & off_mask;
            let next_delta_bit =
                (unsafe { read_bits_u64(stream, bit_off_next_pos) } as u32) & off_mask;

            let base_bit_pos = bits_off
                .wrapping_mul(num_blocks)
                .wrapping_add(bits_base.wrapping_mul(block_idx))
                .wrapping_add(0x80);
            let base_val = (unsafe { read_bits_u64(stream, base_bit_pos) } as u32)
                & low_bits_mask(bits_base);

            let scale = unsafe { *(stream.add(8) as *const f32) };
            let bias = unsafe { *(stream.add(12) as *const f32) };
            let out_idx = (mapped as usize) + ((chan_id & 3) as usize);

            if !is_last_block && next_delta_bit == delta_bit {
                // Zero-AVX2 constant-block fast path: `val0 == val1 == base_val`.
                let v = (base_val as i32 as f32).mul_add(scale, bias);
                unsafe { *out_buf.add(out_idx) = v };
            } else {
                let delta_bytes = (hdr >> 16) << 5;
                let delta_base = unsafe { next_stream.sub(delta_bytes as usize) };
                let mut unary_bit = bits_off
                    .wrapping_add(bits_base)
                    .wrapping_mul(num_blocks)
                    .wrapping_add(block_bit_bias)
                    .wrapping_add(delta_bit);

                unsafe {
                    let first_off = (delta_bit & !31) as usize;
                    _mm_prefetch(delta_base.add(first_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(delta_base.add(first_off + 64) as *const i8, _MM_HINT_T0);
                }

                let mut acc = _mm256_castsi128_si256(_mm_cvtsi32_si128(base_val as i32));
                let mut cur = v_zero;
                let mut f = 0u32;

                loop {
                    acc = _mm256_add_epi32(cur, acc);
                    // Broadcast lane 7 of `cur` to all 8 lanes (`vpshufd 0xff` + `vpermq 0xaa`).
                    cur = _mm256_permute4x64_epi64::<0xaa>(_mm256_shuffle_epi32::<0xff>(cur));
                    f = f.wrapping_add(8);

                    let unary_word = unsafe { read_bits_u64(stream, unary_bit) } as u32;
                    let bw = unary_word.trailing_zeros();

                    let byte_off = (delta_bit & !31) as usize;
                    let bit_in_u32 = delta_bit & 31;
                    let lo = unsafe { _mm256_loadu_si256(delta_base.add(byte_off) as *const _) };
                    let hi = unsafe { _mm256_loadu_si256(delta_base.add(byte_off + 32) as *const _) };

                    let sh_r = _mm_cvtsi32_si128(bit_in_u32 as i32);
                    let sh_l = _mm_cvtsi32_si128(32i32 - (bit_in_u32 as i32));
                    let mask_sh = _mm_cvtsi32_si128(32i32 - (bw as i32));

                    let raw = _mm256_or_si256(
                        _mm256_sll_epi32(hi, sh_l),
                        _mm256_srl_epi32(lo, sh_r),
                    );
                    let masked = _mm256_and_si256(raw, _mm256_srl_epi32(v_all_ones, mask_sh));
                    // Zig-zag signed decode: `(x >> 1) ^ -(x & 1)`.
                    let zz = _mm256_xor_si256(
                        _mm256_srli_epi32::<1>(masked),
                        _mm256_sub_epi32(v_zero, _mm256_and_si256(masked, v_ones)),
                    );

                    // 8-lane inclusive prefix sum.
                    let p1 = _mm256_add_epi32(zz, _mm256_bslli_epi128::<4>(zz));
                    let p2 = _mm256_add_epi32(p1, _mm256_bslli_epi128::<8>(p1));
                    let lo128 = _mm256_castsi256_si128(p2);
                    let hi128 = _mm256_extracti128_si256::<1>(p2);
                    let lane3 = _mm_shuffle_epi32::<0xff>(lo128);
                    let p3 = _mm256_inserti128_si256::<1>(p2, _mm_add_epi32(hi128, lane3));
                    cur = _mm256_add_epi32(p3, cur);

                    unary_bit = unary_bit.wrapping_add(bw).wrapping_add(1);
                    delta_bit = delta_bit.wrapping_add(bw);

                    if f > sub_frame {
                        break;
                    }
                }

                // Exact modular hsum replacing all 6× slow `vphaddd`:
                // `val0 = sum(acc + (mask_lt_k & cur))`, `val1 = val0.wrapping_add(cur[lane_k])`.
                let sum_v0 = _mm256_add_epi32(_mm256_and_si256(v_mask_lt_k, cur), acc);
                let s128 = _mm_add_epi32(
                    _mm256_castsi256_si128(sum_v0),
                    _mm256_extracti128_si256::<1>(sum_v0),
                );
                let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4e>(s128));
                let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0xb1>(s64));
                let val0 = _mm_cvtsi128_si32(s32);

                // Extract `cur[lane_k]` directly in registers via `vpermd` (`_mm256_permutevar8x32_epi32`),
                // eliminating the 32 B store -> 4 B load STLF stall on a stack array.
                let cur_k = _mm_cvtsi128_si32(_mm256_castsi256_si128(
                    std::arch::x86_64::_mm256_permutevar8x32_epi32(cur, v_k),
                ));
                let val1 = val0.wrapping_add(cur_k);

                let f0 = val0 as f32;
                let f1 = val1 as f32;
                let interp = frac.mul_add(f1 - f0, f0);
                let out_val = scale.mul_add(interp, bias);
                unsafe { *out_buf.add(out_idx) = out_val };
            }
        }

        chan_ids = unsafe { chan_ids.add(1) };
        stream = next_stream;
        rem -= 1;
    }
}

/// Scalar fallback / reference for `ANIM_DecompressQuantizedChannels`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"), allow(dead_code))]
unsafe fn anim_decompress_quantized_channels_scalar(
    count: u32,
    mut stream: *const u8,
    mut chan_ids: *const u16,
    frame_idx: u32,
    frac: f32,
    out_buf: *mut f32,
    remap_table: *const u16,
    total_frames: u32,
    skip_sentinel_plus_16: u32,
) {
    if count == 0 {
        return;
    }
    let block_idx = frame_idx >> 6;
    let sub_frame = frame_idx & 0x3f;
    let lane_k = (frame_idx & 7) as usize;
    let num_blocks = total_frames.wrapping_add(0x3f) >> 6;
    let is_last_block = block_idx == num_blocks.wrapping_sub(1);
    let skip_val = skip_sentinel_plus_16.wrapping_sub(0x10);
    let block_bit_bias = (block_idx << 3).wrapping_add(0x80);

    for _ in 0..count {
        let chan_id = unsafe { *chan_ids } as u32;
        let stride_dwords = unsafe { *(stream as *const u32) };
        let next_stream = unsafe { stream.add((stride_dwords as usize) << 2) };
        let mapped = unsafe { *remap_table.add((chan_id >> 2) as usize) } as u32;
        if mapped != skip_val {
            let hdr = unsafe { *(stream.add(4) as *const u32) };
            let bits_off = hdr & 0xff;
            let bits_base = (hdr >> 8) & 0xff;

            let bit_off_pos = bits_off.wrapping_mul(block_idx).wrapping_add(0x80);
            let off_mask = low_bits_mask(bits_off);
            let mut delta_bit = (unsafe { read_bits_u64(stream, bit_off_pos) } as u32) & off_mask;
            let next_delta_bit =
                (unsafe { read_bits_u64(stream, bit_off_pos.wrapping_add(bits_off)) } as u32) & off_mask;
            let base_bit_pos = bits_off
                .wrapping_mul(num_blocks)
                .wrapping_add(bits_base.wrapping_mul(block_idx))
                .wrapping_add(0x80);
            let base_val = (unsafe { read_bits_u64(stream, base_bit_pos) } as u32)
                & low_bits_mask(bits_base);
            let scale = unsafe { *(stream.add(8) as *const f32) };
            let bias = unsafe { *(stream.add(12) as *const f32) };
            let out_idx = (mapped as usize) + ((chan_id & 3) as usize);

            let mut acc = [base_val as i32, 0, 0, 0, 0, 0, 0, 0];
            let mut cur = [0i32; 8];
            if is_last_block || next_delta_bit != delta_bit {
                let delta_bytes = (hdr >> 16) << 5;
                let delta_base = unsafe { next_stream.sub(delta_bytes as usize) };
                let mut unary_bit = bits_off
                    .wrapping_add(bits_base)
                    .wrapping_mul(num_blocks)
                    .wrapping_add(block_bit_bias)
                    .wrapping_add(delta_bit);
                let mut f = 0u32;
                loop {
                    for j in 0..8 {
                        acc[j] = acc[j].wrapping_add(cur[j]);
                    }
                    let carry = cur[7];
                    f = f.wrapping_add(8);
                    let bw = (unsafe { read_bits_u64(stream, unary_bit) } as u32).trailing_zeros();
                    let byte_off = (delta_bit & !31) as usize;
                    let bit_in_u32 = delta_bit & 31;
                    let mask = if bw == 0 {
                        0u32
                    } else if bw >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << bw) - 1
                    };
                    let mut run = 0i32;
                    for j in 0..8 {
                        let lo = unsafe {
                            std::ptr::read_unaligned(delta_base.add(byte_off + j * 4) as *const u32)
                        };
                        let hi = unsafe {
                            std::ptr::read_unaligned(delta_base.add(byte_off + 32 + j * 4) as *const u32)
                        };
                        let combined = if bit_in_u32 == 0 {
                            lo
                        } else {
                            (lo >> bit_in_u32) | (hi << (32 - bit_in_u32))
                        };
                        let m = combined & mask;
                        let zz = ((m >> 1) ^ 0u32.wrapping_sub(m & 1)) as i32;
                        run = run.wrapping_add(zz);
                        cur[j] = carry.wrapping_add(run);
                    }
                    unary_bit = unary_bit.wrapping_add(bw).wrapping_add(1);
                    delta_bit = delta_bit.wrapping_add(bw);
                    if f > sub_frame {
                        break;
                    }
                }
            }

            let mut val0 = 0i32;
            for j in 0..8 {
                let term = if j < lane_k { cur[j] } else { 0 };
                val0 = val0.wrapping_add(acc[j].wrapping_add(term));
            }
            let val1 = val0.wrapping_add(cur[lane_k]);
            let f0 = val0 as f32;
            let f1 = val1 as f32;
            let interp = frac.mul_add(f1 - f0, f0);
            unsafe { *out_buf.add(out_idx) = scale.mul_add(interp, bias) };
        }
        chan_ids = unsafe { chan_ids.add(1) };
        stream = next_stream;
    }
}

/// Replacement for `ANIM_DecompressQuantizedChannels` (`+0x4f3c8c0`, 825 B, LEAF AVX2).
#[cfg_attr(not(windows), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
extern "win64" fn recomp_anim_decompress_quantized_channels(
    count: u32,
    stream: *const u8,
    chan_ids: *const u16,
    frame_idx: u32,
    frac: f32,
    out_buf: *mut f32,
    remap_table: *const u16,
    total_frames: u32,
    skip_sentinel_plus_16: u32,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        unsafe {
            anim_decompress_quantized_channels_avx2(
                count,
                stream,
                chan_ids,
                frame_idx,
                frac,
                out_buf,
                remap_table,
                total_frames,
                skip_sentinel_plus_16,
            );
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                anim_decompress_quantized_channels_avx2(
                    count,
                    stream,
                    chan_ids,
                    frame_idx,
                    frac,
                    out_buf,
                    remap_table,
                    total_frames,
                    skip_sentinel_plus_16,
                );
            }
            return;
        }
        unsafe {
            anim_decompress_quantized_channels_scalar(
                count,
                stream,
                chan_ids,
                frame_idx,
                frac,
                out_buf,
                remap_table,
                total_frames,
                skip_sentinel_plus_16,
            );
        }
    }
}

// ----------------------------------------------------------------------------
// `ANIM_PushCommandSlot` (`+0x4da2d90`, 150 B, 0.234% CPU).
//
// Original saves 4 callee-saved GPRs + allocates 40 B frame and unconditionally
// calls `+0x4da2e30` (which saves 5 more callee-saved GPRs + 32 B frame) just
// to bump `used += (payload_size + 16) as u8` when `used + total <= cap` (99.9%).
// Fast path here is a 0-byte stack-frame leaf; rare buffer growth tail-jumps
// into `anim_push_command_slot_slow_hook`.
// ----------------------------------------------------------------------------

#[inline(always)]
unsafe fn anim_write_command_slot(
    buf: *mut u8,
    a2: u32,
    a3: u32,
    total_size: u32,
) -> *mut u8 {
    unsafe {
        *(buf.add(0x18) as *mut u64) |= 1u64 << (a3 & 63);
        *(buf.add(0x20) as *mut u32) |= 1u32 << (a2 & 31);
        let cnt_ptr = buf.add(0x24) as *mut u16;
        *cnt_ptr = (*cnt_ptr).wrapping_add(1);
        let cap = *(buf.add(0x28) as *const u16) as usize;
        let used = *(buf.add(0x26) as *const u16) as usize;
        let base = *(buf.add(0x08) as *const *mut u8);
        let ptr = base.add(cap).sub(used);
        let seq_ptr = buf.add(0x2a) as *mut u16;
        let old_seq = *seq_ptr;
        let seq12 = old_seq.wrapping_add(1) & 0x0fff;
        *seq_ptr = (old_seq & 0xf000) | seq12;
        let hdr_c = ptr.add(0x0c) as *mut u16;
        let old_c = *hdr_c;
        *(ptr.add(0x08) as *mut u32) = a2;
        *ptr.add(0x0f) = a3 as u8;
        *ptr.add(0x0e) = total_size as u8;
        *hdr_c = (old_c & 0xe000) | seq12;
        *(ptr as *mut u64) = 0;
        ptr
    }
}

/// Testable entry for `ANIM_PushCommandSlot` with an injectable grow callback.
#[inline(always)]
#[allow(dead_code)]
unsafe fn anim_push_command_slot_inner(
    buf: *mut u8,
    a2: u32,
    a3: u32,
    payload_size: u8,
    reserve_cb: unsafe extern "win64" fn(*mut u8, u32),
) -> *mut u8 {
    unsafe {
        let total_size = payload_size.wrapping_add(0x10) as u32;
        let cur = *(buf.add(0x26) as *const u16) as u32;
        let cap = *(buf.add(0x28) as *const u16) as u32;
        let new_used = cur.wrapping_add(total_size);
        if new_used <= cap {
            *(buf.add(0x26) as *mut u16) = new_used as u16;
        } else {
            reserve_cb(buf, total_size);
        }
        anim_write_command_slot(buf, a2, a3, total_size)
    }
}

/// Exact 4-arg Win64 slow-path trampoline for `recomp_anim_push_command_slot`
/// so the 99.9% non-growing fast path stays a 0-byte leaf and tail-jumps here
/// only when `used + total_size > cap`.
#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn anim_push_command_slot_slow_hook(
    buf: *mut u8,
    a2: u32,
    a3: u32,
    payload_size: u8,
) -> *mut u8 {
    unsafe {
        let total_size = payload_size.wrapping_add(0x10) as u32;
        let base = IMAGE_BASE.load(Relaxed);
        let reserve_cb: unsafe extern "win64" fn(*mut u8, u32) =
            std::mem::transmute(base + ANIM_RESERVE_COMMAND_SLOT_FN_RVA);
        reserve_cb(buf, total_size);
        anim_write_command_slot(buf, a2, a3, total_size)
    }
}

/// Replacement for `ANIM_PushCommandSlot` (`+0x4da2d90`, 150 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_push_command_slot(
    buf: *mut u8,
    a2: u32,
    a3: u32,
    payload_size: u8,
) -> *mut u8 {
    unsafe {
        let total_size = payload_size.wrapping_add(0x10) as u32;
        let cur = *(buf.add(0x26) as *const u16) as u32;
        let cap = *(buf.add(0x28) as *const u16) as u32;
        let new_used = cur.wrapping_add(total_size);
        if new_used > cap {
            return anim_push_command_slot_slow_hook(buf, a2, a3, payload_size);
        }
        *(buf.add(0x26) as *mut u16) = new_used as u16;
        anim_write_command_slot(buf, a2, a3, total_size)
    }
}

// ----------------------------------------------------------------------------
// `ANIM_BuildBoneSkinningMatrices` (`+0x534dba0`, 1104 B, 0.287% CPU).
//
// Converts each palette bone's world QTS `(q, t, s)` into a scaled 3×4 matrix,
// multiplies by its inverse bind-pose 4×4 matrix, transposes to 3 rows (48 B),
// and streams out via `vmovntps`. Hoists group/inv-bind pointers out of the
// loop, prefetches remap/inv-bind 4 ahead and world QTS 2 ahead, and isolates
// the rare collapsed-bone bitmask walk into a `#[cold]` helper that calls our
// `compose_relative_bone_qts_cold` directly.
// ----------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn anim_build_skinning_collapsed_bone_cold(
    skel: *const u8,
    buf_base: *const u8,
    world_base: *const u8,
    total_bones: isize,
    remap_base: *const i16,
    parent_table: *const i16,
    bitmask: *const u32,
    split: i32,
    mut bone: i32,
    out_qt: *mut u8,
) {
    unsafe {
        loop {
            if bone == 0 {
                let slot0 = *remap_base as isize;
                if slot0 == -1 {
                    compose_relative_bone_qts_cold(
                        skel,
                        buf_base,
                        total_bones,
                        remap_base,
                        parent_table,
                        split,
                        0,
                        out_qt,
                    );
                } else {
                    store_qts_simd(out_qt, load_qts_simd(world_base.offset(slot0 * 48)));
                }
                return;
            }
            let prev = bone;
            bone = skel_direct_parent(skel, split, bone);
            if bone >= 0 {
                let word = *bitmask.add((bone as u32 >> 5) as usize);
                if (word & (1u32 << (bone & 31))) != 0 {
                    continue;
                }
            }
            if prev == -1 {
                store_qts_simd(out_qt, load_qts_simd(buf_base.offset(total_bones * 48)));
            } else {
                let slot = *remap_base.offset(prev as isize) as isize;
                if slot == -1 {
                    compose_relative_bone_qts_cold(
                        skel,
                        buf_base,
                        total_bones,
                        remap_base,
                        parent_table,
                        split,
                        prev,
                        out_qt,
                    );
                } else {
                    store_qts_simd(out_qt, load_qts_simd(world_base.offset(slot * 48)));
                }
            }
            return;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn anim_build_bone_skinning_matrices_simd(
    skel: *const u8,
    out_mats: *mut u8,
    count: u32,
    bone_indices: *const u16,
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_add_ps, _mm_blend_ps, _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps,
        _mm_fnmsub_ps, _mm_loadu_ps, _mm_mul_ps, _mm_prefetch, _mm_set1_ps, _mm_setzero_ps,
        _mm_sfence, _mm_shuffle_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    };
    if count == 0 {
        return;
    }
    unsafe {
        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let world_base = buf_base.offset(total_bones * 48 + 0x30);
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let parent_table = remap_base.add(remap_stride);
        let bitmask = parent_table.add(remap_stride) as *const u32;
        let split = *(skel.add(0x1d0) as *const i32);
        let first_group = *(skel.add(0x18) as *const *const u8);
        let inv_bind_lo = if !first_group.is_null() {
            *(first_group.add(0x30) as *const *const u8)
        } else {
            std::ptr::null()
        };
        let inv_bind_hi = *(skel.add(0x1a0) as *const *const u8);
        let one = _mm_set1_ps(1.0);
        let n = count as usize;

        for i in 0..n {
            // Two-stage indirect gather prefetch:
            //   +4 ahead: prefetch `remap_base[b4]` and `inv_bind[b4]`
            //   +2 ahead: read warmed `remap_base[b2]` and prefetch `world_base[slot2]`
            if i + 4 < n {
                let b4 = *bone_indices.add(i + 4) as i32;
                _mm_prefetch(remap_base.offset(b4 as isize) as *const i8, _MM_HINT_T0);
                let m4 = if b4 < split {
                    inv_bind_lo.offset((b4 as isize) * 64)
                } else {
                    inv_bind_hi.offset(((b4 - split) as isize) * 64)
                };
                _mm_prefetch(m4 as *const i8, _MM_HINT_T0);
            }
            if i + 2 < n {
                let b2 = *bone_indices.add(i + 2) as isize;
                let s2 = *remap_base.offset(b2) as isize;
                if s2 != -1 {
                    _mm_prefetch(world_base.offset(s2 * 48) as *const i8, _MM_HINT_T0);
                }
            }

            let mut bone = *bone_indices.add(i) as i32;
            let mut slot = *remap_base.offset(bone as isize);
            if slot == -1 {
                bone = *parent_table.offset(bone as isize) as i32;
                slot = *remap_base.offset(bone as isize);
            }

            let bm_word = *bitmask.add((bone as u32 >> 5) as usize);
            let (q, t, s) = if (bm_word & (1u32 << (bone & 31))) != 0 {
                #[repr(C, align(16))]
                struct AlignedQts([u8; 48]);
                let mut tmp = std::mem::MaybeUninit::<AlignedQts>::uninit();
                anim_build_skinning_collapsed_bone_cold(
                    skel,
                    buf_base,
                    world_base,
                    total_bones,
                    remap_base,
                    parent_table,
                    bitmask,
                    split,
                    bone,
                    tmp.as_mut_ptr() as *mut u8,
                );
                let p = tmp.as_ptr() as *const f32;
                (_mm_loadu_ps(p), _mm_loadu_ps(p.add(4)), _mm_setzero_ps())
            } else {
                let qts = load_qts_simd(world_base.offset((slot as isize) * 48));
                (qts.q, qts.t, qts.s)
            };

            let m = if bone < split {
                inv_bind_lo.offset((bone as isize) * 64) as *const f32
            } else {
                inv_bind_hi.offset(((bone - split) as isize) * 64) as *const f32
            };

            // Exact quaternion-to-3×3 rotation matrix matching `+0x534dba0` FMA order:
            let q2 = _mm_add_ps(q, q);
            let q_w = _mm_shuffle_ps::<0xff>(q, q);
            let q_yzx = _mm_shuffle_ps::<0xc9>(q, q);
            let q_zxy = _mm_shuffle_ps::<0xd2>(q, q);
            let q2_yzx = _mm_shuffle_ps::<0xc9>(q2, q2);
            let q2_zxy = _mm_shuffle_ps::<0xd2>(q2, q2);

            let v9 = _mm_fmadd_ps(q_zxy, q2, _mm_mul_ps(q2_yzx, q_w));
            let v7 = _mm_fnmsub_ps(q2_zxy, q_zxy, _mm_fmsub_ps(q2_yzx, q_yzx, one));
            let v5 = _mm_fnmadd_ps(q_w, q2_zxy, _mm_mul_ps(q_yzx, q2));

            let r2 = _mm_blend_ps::<0x3>(v7, _mm_blend_ps::<0x2>(v9, v5));
            let r0 = _mm_blend_ps::<0x3>(v5, _mm_blend_ps::<0x2>(v7, v9));
            let r1 = _mm_blend_ps::<0x3>(v9, _mm_blend_ps::<0x2>(v5, v7));

            let c0 = _mm_mul_ps(r0, _mm_shuffle_ps::<0x00>(s, s));
            let c1 = _mm_mul_ps(r1, _mm_shuffle_ps::<0x55>(s, s));
            let c2 = _mm_mul_ps(r2, _mm_shuffle_ps::<0xaa>(s, s));

            let m0 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(2)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(1)), _mm_mul_ps(c0, _mm_set1_ps(*m))),
            );
            let m1 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(6)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(5)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(4)))),
            );
            let m2 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(10)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(9)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(8)))),
            );
            let m3 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(14)),
                _mm_fmadd_ps(
                    c1,
                    _mm_set1_ps(*m.add(13)),
                    _mm_fmadd_ps(c0, _mm_set1_ps(*m.add(12)), t),
                ),
            );

            let t0 = _mm_unpacklo_ps(m0, m2);
            let t2 = _mm_unpackhi_ps(m0, m2);
            let t1 = _mm_unpacklo_ps(m1, m3);
            let t3 = _mm_unpackhi_ps(m1, m3);
            let row0 = _mm_unpacklo_ps(t0, t1);
            let row1 = _mm_unpackhi_ps(t0, t1);
            let row2 = _mm_unpacklo_ps(t2, t3);

            stream_store_qts_simd(out_mats.add(i * 48), QtsSimd { q: row0, t: row1, s: row2 });
        }
        _mm_sfence();
    }
}

/// Replacement for `ANIM_BuildBoneSkinningMatrices` (`+0x534dba0`, 1104 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_build_bone_skinning_matrices(
    skel: *const u8,
    out_mats: *mut u8,
    count: u32,
    bone_indices: *const u16,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        anim_build_bone_skinning_matrices_simd(skel, out_mats, count, bone_indices);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (skel, out_mats, count, bone_indices);
}

// ----------------------------------------------------------------------------
// Batch 6 — RAGE Motion-Tree & Crowd Animation Cluster:
//   - `ANIM_AllocMotionTreeFrameData` (`+0x4da2740`, 236 B, 0.113% CPU)
//   - `ANIM_InitMotionTreeNodeFrameData` (`+0x4da2720`, 27 B, 0.135% CPU)
//   - `ANIM_LookupBoneChannelParams` (`+0x4da33f0`, 312 B, 0.222%–0.324% CPU)
//   - `ANIM_EvaluateMotionTree` (`+0x110ed0`, 1217 B, 0.670%–1.289% CPU, #1!)
//   - `ANIM_ResetCommandBuffer` (`+0x4dd1b90`, 129 B, 0.175% CPU)
// ----------------------------------------------------------------------------

/// Per-thread motion-tree frame-data bump pool (`tls + 0x1240`).
#[repr(C)]
struct MtFramePool {
    ptr: *mut u8,
    used: u32,
    cap: u32,
}

/// Zeroes the exact 51 bytes cleared by `+0x4da2740` (`[0x00..0x19)`,
/// `[0x20..0x39)`, and `[0x80]`) without unaligned overlapping stores.
#[inline(always)]
unsafe fn anim_zero_mt_frame_slot(slot: *mut u8) {
    unsafe {
        std::ptr::write_unaligned(slot as *mut u128, 0);
        std::ptr::write_unaligned(slot.add(0x10) as *mut u64, 0);
        *slot.add(0x18) = 0;
        std::ptr::write_unaligned(slot.add(0x20) as *mut u128, 0);
        std::ptr::write_unaligned(slot.add(0x30) as *mut u64, 0);
        *slot.add(0x38) = 0;
        *slot.add(0x80) = 0;
    }
}

/// Testable core for `ANIM_AllocMotionTreeFrameData` (`+0x4da2740`).
#[inline(always)]
#[allow(dead_code)]
unsafe fn anim_alloc_mt_frame_data_fast(
    tls_slot: *mut *mut MtFramePool,
    slow: unsafe fn(*mut *mut MtFramePool) -> *mut u8,
) -> *mut u8 {
    unsafe {
        let pool = *tls_slot;
        if pool.is_null() {
            return slow(tls_slot);
        }
        let used = (*pool).used;
        if used == (*pool).cap {
            return slow(tls_slot);
        }
        let base = (*pool).ptr;
        let slot = base.wrapping_add((used as usize) * 0x88);
        if !base.is_null() {
            anim_zero_mt_frame_slot(slot);
        }
        (*pool).used = used.wrapping_add(1);
        slot
    }
}

/// Reads `tls + 0x1240` (`*mut *mut MtFramePool`) without any function call or
/// unwindable fallback so callers stay 0-byte stack frame leaves.
#[inline(always)]
unsafe fn mt_tls_slot_cached() -> Option<*mut *mut MtFramePool> {
    let idx = MT_TLS_INDEX.load(Relaxed);
    if idx == usize::MAX {
        return None;
    }
    let tls_array: *const *mut u8;
    // SAFETY: Windows x64 TEB `gs:[0x58]` always holds `ThreadLocalStoragePointer`.
    unsafe {
        core::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, pure, readonly),
        );
        let tls = *tls_array.add(idx);
        Some(tls.add(0x1240) as *mut *mut MtFramePool)
    }
}

/// Rare 1-per-thread TLS registration or 1-in-100 chunk refill for `+0x4da2740`.
#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
unsafe fn anim_alloc_mt_frame_data_slow_live(tls_slot: *mut *mut MtFramePool) -> *mut u8 {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let mut pool = *tls_slot;
        if pool.is_null() {
            let cs = (base + ANIM_MT_TLS_LOCK_GLOBAL_RVA) as *mut u8;
            let lock_fn: unsafe extern "win64" fn(*mut u8) =
                std::mem::transmute(base + ANIM_MT_CS_LOCK_FN_RVA);
            let unlock_fn: unsafe extern "win64" fn(*mut u8) =
                std::mem::transmute(base + ANIM_MT_CS_UNLOCK_FN_RVA);
            lock_fn(cs);
            let cnt_ptr = (base + ANIM_MT_TLS_COUNT_RVA) as *mut u32;
            let idx = *cnt_ptr;
            *cnt_ptr = idx.wrapping_add(1);
            let entry = (base + ANIM_MT_TLS_TABLE_BASE_RVA + 8 + (idx as usize) * 16) as *mut u8;
            std::ptr::write_unaligned(entry as *mut u128, 0);
            *tls_slot = entry as *mut MtFramePool;
            unlock_fn(cs);
            pool = *tls_slot;
        }
        let mut used = (*pool).used;
        let chunk_base = if used == (*pool).cap {
            let alloc_fn: unsafe extern "win64" fn(u32, u32) -> *mut u8 =
                std::mem::transmute(base + ANIM_MT_CHUNK_ALLOC_FN_RVA);
            let mem = alloc_fn(0x3520, 0x10);
            pool = *tls_slot;
            (*pool).ptr = mem;
            (*pool).used = 0;
            (*pool).cap = 0x64;
            used = 0;
            mem
        } else {
            (*pool).ptr
        };
        let slot = chunk_base.wrapping_add((used as usize) * 0x88);
        if !chunk_base.is_null() {
            anim_zero_mt_frame_slot(slot);
        }
        (*pool).used = used.wrapping_add(1);
        slot
    }
}

#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn anim_alloc_mt_frame_data_slow_hook() -> *mut u8 {
    unsafe {
        let tls = crate::sync::current_title_tls_block();
        let tls_slot = tls.add(0x1240) as *mut *mut MtFramePool;
        anim_alloc_mt_frame_data_slow_live(tls_slot)
    }
}

/// Replacement for `ANIM_AllocMotionTreeFrameData` (`+0x4da2740`, 236 B):
/// 0-push, 0-byte stack frame leaf on the 99% bump-alloc fast path; eliminates
/// the `tls::redirect` thunk call and redundant reload of `pool.used`.
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_alloc_mt_frame_data() -> *mut u8 {
    unsafe {
        let Some(tls_slot) = mt_tls_slot_cached() else {
            return anim_alloc_mt_frame_data_slow_hook();
        };
        let pool = *tls_slot;
        if pool.is_null() {
            return anim_alloc_mt_frame_data_slow_hook();
        }
        let used = (*pool).used;
        if used == (*pool).cap {
            return anim_alloc_mt_frame_data_slow_hook();
        }
        let base = (*pool).ptr;
        let slot = base.wrapping_add((used as usize) * 0x88);
        if !base.is_null() {
            anim_zero_mt_frame_slot(slot);
        }
        (*pool).used = used.wrapping_add(1);
        slot
    }
}

#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn anim_init_mt_node_frame_data_slow_hook(node_data: *mut u8) {
    unsafe {
        let tls = crate::sync::current_title_tls_block();
        let tls_slot = tls.add(0x1240) as *mut *mut MtFramePool;
        let slot = anim_alloc_mt_frame_data_slow_live(tls_slot);
        *(node_data.add(0x10) as *mut *mut u8) = slot;
        *node_data.add(0x18) = 2;
    }
}

/// Replacement for `ANIM_InitMotionTreeNodeFrameData` (`+0x4da2720`, 27 B):
/// 0-push, 0-byte stack frame leaf inlining the TLS bump allocator directly.
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_init_mt_node_frame_data(node_data: *mut u8) {
    unsafe {
        let Some(tls_slot) = mt_tls_slot_cached() else {
            anim_init_mt_node_frame_data_slow_hook(node_data);
            return;
        };
        let pool = *tls_slot;
        if pool.is_null() {
            anim_init_mt_node_frame_data_slow_hook(node_data);
            return;
        }
        let used = (*pool).used;
        if used == (*pool).cap {
            anim_init_mt_node_frame_data_slow_hook(node_data);
            return;
        }
        let base = (*pool).ptr;
        let slot = base.wrapping_add((used as usize) * 0x88);
        if !base.is_null() {
            anim_zero_mt_frame_slot(slot);
        }
        (*pool).used = used.wrapping_add(1);
        *(node_data.add(0x10) as *mut *mut u8) = slot;
        *node_data.add(0x18) = 2;
    }
}

/// Testable core for `ANIM_LookupBoneChannelParams` (`+0x4da33f0`, 312 B, PURE LEAF).
#[inline(always)]
#[allow(dead_code, clippy::too_many_arguments)]
unsafe fn anim_lookup_bone_channel_params_inner(
    count: u32,
    tbl: *const u8,
    base0: *const u8,
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        if count <= idx {
            const ONE_F32_BITS: u32 = 0x3f80_0000;
            *out_a = ONE_F32_BITS;
            *out_b = ONE_F32_BITS;
            *out_c = 0;
            *out_d = 0;
            *out_e = 0;
            return;
        }
        let entry = tbl.add((idx as usize) * 24);
        let flags = *entry.add(0x14);
        if (flags & 1) == 0 {
            *out_a = 0;
            *out_b = 0;
            *out_c = 0;
            *out_d = 0;
            *out_e = 0;
            *out_f = 0;
            return;
        }
        let g0 = *(entry as *const u32) as usize;
        let g1 = *(entry.add(0x04) as *const u32) as usize;
        let g3 = *(entry.add(0x0c) as *const u32) as usize;
        let group_ptr = *(base0.add((g0 << 5) + 8) as *const *const u8);
        let node = group_ptr.add(g1 << 6);
        if (flags & 6) == 2 {
            let p = (*(node.add(0x08) as *const *const u8)).add(g3 << 4);
            let v4 = *(p.add(0x04) as *const u32);
            let v8 = *(p.add(0x08) as *const u32);
            *out_a = v4;
            *out_b = v4;
            *out_c = 0;
            *out_d = 0;
            *out_e = v8;
            *out_f = v8;
            return;
        }
        let p = (*(node.add(0x18) as *const *const u8)).add(g3 << 5);
        if (flags & 2) != 0 {
            let v4 = *(p.add(0x04) as *const u32);
            let vc = *(p.add(0x0c) as *const u32);
            *out_a = v4;
            *out_b = v4;
            *out_e = vc;
            *out_f = vc;
            *out_c = *(p.add(0x14) as *const u32);
            *out_d = 0;
        } else if (flags & 8) != 0 {
            const ONE_F32_BITS: u32 = 0x3f80_0000;
            let vc = *(p.add(0x0c) as *const u32);
            *out_a = ONE_F32_BITS;
            *out_b = ONE_F32_BITS;
            *out_e = vc;
            *out_f = vc;
            *out_c = *(p.add(0x14) as *const u32);
            *out_d = *(p.add(0x1c) as *const u32);
        } else {
            *out_a = *(p.add(0x04) as *const u32);
            *out_b = *(p.add(0x08) as *const u32);
            *out_e = *(p.add(0x0c) as *const u32);
            *out_f = *(p.add(0x10) as *const u32);
            *out_c = *(p.add(0x14) as *const u32);
            *out_d = *(p.add(0x1c) as *const u32);
        }
    }
}

/// Replacement for `ANIM_LookupBoneChannelParams` (`+0x4da33f0`, 312 B, PURE LEAF):
/// zero-push, zero-pop volatile-only x86_64 Win64 leaf (eliminates all 5 callee-saved
/// pushes/pops and cross-domain `vmovss` float round-trips from the original).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_lookup_bone_channel_params(
    _idx: u32,
    _out_a: *mut u32,
    _out_b: *mut u32,
    _out_c: *mut u32,
    _out_d: *mut u32,
    _out_e: *mut u32,
    _out_f: *mut u32,
) {
    // Win64 entry (0 pushes -> rsp points to return address):
    //   ecx       = idx
    //   rdx       = out_a
    //   r8        = out_b
    //   r9        = out_c
    //   [rsp+0x28]= out_d
    //   [rsp+0x30]= out_e
    //   [rsp+0x38]= out_f
    // Clobbers only volatile regs: rax, rcx, r10, r11 (0 stack ops!).
    core::arch::naked_asm!(
        "mov rax, qword ptr [rip + {img_base}]",
        "cmp dword ptr [rax + {count_rva}], ecx",
        "jbe 2f",
        "mov r10, qword ptr [rax + {tbl_rva}]",
        "mov ecx, ecx",
        "lea r11, [rcx + rcx*2]",
        "lea r10, [r10 + r11*8]",
        "movzx r11d, byte ptr [r10 + 0x14]",
        "test r11b, 1",
        "jz 3f",
        "mov ecx, dword ptr [r10]",
        "mov rax, qword ptr [rax + {base0_rva}]",
        "shl rcx, 5",
        "mov rax, qword ptr [rax + rcx + 8]",
        "mov ecx, dword ptr [r10 + 4]",
        "shl rcx, 6",
        "add rax, rcx",
        "mov ecx, dword ptr [r10 + 0x0c]",
        "mov r10d, r11d",
        "and r10b, 6",
        "cmp r10b, 2",
        "je 4f",
        // Full 32-byte entry path (`p = *(node + 0x18) + g3 * 32`)
        "shl rcx, 5",
        "add rax, 0x18",
        "mov rax, qword ptr [rax]",
        "add rax, rcx",
        "test r11b, 2",
        "jnz 5f",
        "test r11b, 8",
        "jnz 6f",
        // Default: all 6 distinct fields from 32-byte entry
        "mov ecx, dword ptr [rax + 0x04]",
        "mov dword ptr [rdx], ecx",
        "mov ecx, dword ptr [rax + 0x08]",
        "mov dword ptr [r8], ecx",
        "mov ecx, dword ptr [rax + 0x14]",
        "mov dword ptr [r9], ecx",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov ecx, dword ptr [rax + 0x1c]",
        "mov dword ptr [r10], ecx",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov ecx, dword ptr [rax + 0x0c]",
        "mov dword ptr [r10], ecx",
        "mov r10, qword ptr [rsp + 0x38]",
        "mov ecx, dword ptr [rax + 0x10]",
        "mov dword ptr [r10], ecx",
        "ret",
        // Branch 2: idx >= count (out_f intentionally untouched!)
        "2:",
        "mov eax, 0x3f800000",
        "mov dword ptr [rdx], eax",
        "mov dword ptr [r8], eax",
        "xor eax, eax",
        "mov dword ptr [r9], eax",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov dword ptr [r10], eax",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov dword ptr [r10], eax",
        "ret",
        // Branch 3: (flags & 1) == 0 -> all 6 zero
        "3:",
        "xor eax, eax",
        "mov dword ptr [rdx], eax",
        "mov dword ptr [r8], eax",
        "mov dword ptr [r9], eax",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov dword ptr [r10], eax",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov dword ptr [r10], eax",
        "mov r10, qword ptr [rsp + 0x38]",
        "mov dword ptr [r10], eax",
        "ret",
        // Branch 4: (flags & 6) == 2 -> 16-byte entry path
        "4:",
        "shl rcx, 4",
        "mov rax, qword ptr [rax + 8]",
        "add rax, rcx",
        "mov ecx, dword ptr [rax + 4]",
        "mov dword ptr [rdx], ecx",
        "mov dword ptr [r8], ecx",
        "xor ecx, ecx",
        "mov dword ptr [r9], ecx",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov dword ptr [r10], ecx",
        "mov ecx, dword ptr [rax + 8]",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov dword ptr [r10], ecx",
        "mov r10, qword ptr [rsp + 0x38]",
        "mov dword ptr [r10], ecx",
        "ret",
        // Branch 5: (flags & 6) != 2 && (flags & 2) != 0
        "5:",
        "mov ecx, dword ptr [rax + 0x04]",
        "mov dword ptr [rdx], ecx",
        "mov dword ptr [r8], ecx",
        "mov ecx, dword ptr [rax + 0x14]",
        "mov dword ptr [r9], ecx",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov dword ptr [r10], 0",
        "mov ecx, dword ptr [rax + 0x0c]",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov dword ptr [r10], ecx",
        "mov r10, qword ptr [rsp + 0x38]",
        "mov dword ptr [r10], ecx",
        "ret",
        // Branch 6: (flags & 2) == 0 && (flags & 8) != 0
        "6:",
        "mov ecx, 0x3f800000",
        "mov dword ptr [rdx], ecx",
        "mov dword ptr [r8], ecx",
        "mov ecx, dword ptr [rax + 0x14]",
        "mov dword ptr [r9], ecx",
        "mov r10, qword ptr [rsp + 0x28]",
        "mov ecx, dword ptr [rax + 0x1c]",
        "mov dword ptr [r10], ecx",
        "mov ecx, dword ptr [rax + 0x0c]",
        "mov r10, qword ptr [rsp + 0x30]",
        "mov dword ptr [r10], ecx",
        "mov r10, qword ptr [rsp + 0x38]",
        "mov dword ptr [r10], ecx",
        "ret",
        img_base = sym IMAGE_BASE,
        count_rva = const ANIM_BONE_CHAN_COUNT_RVA,
        tbl_rva = const ANIM_BONE_CHAN_TBL_RVA,
        base0_rva = const ANIM_BONE_CHAN_BASE0_RVA,
    );
}

#[cfg(not(target_arch = "x86_64"))]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_lookup_bone_channel_params(
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let count = *(base.wrapping_add(ANIM_BONE_CHAN_COUNT_RVA) as *const u32);
        let tbl = *(base.wrapping_add(ANIM_BONE_CHAN_TBL_RVA) as *const *const u8);
        let base0 = *(base.wrapping_add(ANIM_BONE_CHAN_BASE0_RVA) as *const *const u8);
        anim_lookup_bone_channel_params_inner(count, tbl, base0, idx, out_a, out_b, out_c, out_d, out_e, out_f);
    }
}

/// Observer message struct layout passed on stack to `crmtObserver` callbacks.
#[repr(C)]
struct AnimMtMsg {
    iter_slot: *mut *mut u8,
    id: u32,
    _pad: u32,
}

#[inline(always)]
fn mt_decode_node(raw: u32, pool0: usize, pool1: usize) -> *mut u8 {
    let off = (raw & 0x7fff_ffff) as usize;
    if off == 0 {
        return std::ptr::null_mut();
    }
    let pool = if (raw as i32) < 0 { pool1 } else { pool0 };
    pool.wrapping_add(off) as *mut u8
}

#[inline(never)]
unsafe fn anim_mt_dispatch_observers(node: *mut u8, msg: *const AnimMtMsg) {
    unsafe {
        let id = (*msg).id;
        let hi = (id >> 16) & 0xff;
        if hi == 1 || *node.add(0x14) == (hi as u8) {
            let lo = id & 0xffff;
            if lo <= 0x0f {
                let mask = *(node.add(0x16) as *const u16) as u32;
                if (mask & (1u32 << lo)) == 0 {
                    return;
                }
            }
        }
        let mut obs = *(node.add(0x30) as *const *mut u8);
        while !obs.is_null() {
            let vtbl = *(obs as *const *const usize);
            let next = *(obs.add(0x10) as *const *mut u8);
            #[cfg(target_arch = "x86_64")]
            if !next.is_null() {
                std::arch::x86_64::_mm_prefetch(next as *const i8, std::arch::x86_64::_MM_HINT_T0);
            }
            let cb: unsafe extern "win64" fn(*mut u8, *const AnimMtMsg) =
                std::mem::transmute(*vtbl.add(2));
            cb(obs, msg);
            obs = next;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn anim_mt_destroy_node(node: *mut u8) {
    unsafe {
        let vtbl = *(node as *const *const usize);
        let dtor: unsafe extern "win64" fn(*mut u8, u32) = std::mem::transmute(*vtbl);
        dtor(node, 1);
    }
}

/// Inlined replacement for `+0x4da2990` -> `+0x4da29d0`/`+0x4da2a00`/`+0x4da2be0`
/// -> `+0x4da2a30`/`+0x4da2af0`/`+0x4da2c10`, reusing already-loaded `pool0`/`pool1`.
#[inline(always)]
unsafe fn anim_mt_collect_children(
    node_type: u8,
    node_data: *mut u8,
    pool0: usize,
    pool1: usize,
) {
    const MASK_A: u64 = 0x6840_0880_0000;
    const MASK_B: u64 = 0x5000_0000;
    unsafe {
        let node = *(node_data.add(0x08) as *const *const u8);
        let fslot = *(node_data.add(0x10) as *const *mut u8);
        let first_raw = *(node.add(0x18) as *const u32);
        if node_type <= 0x2e && ((MASK_A >> node_type) & 1) != 0 {
            // `+0x4da2a00` -> `+0x4da2af0`
            *node_data.add(0x18) = 6;
            let mut cur = mt_decode_node(first_raw, pool0, pool1);
            if cur.is_null() {
                return;
            }
            let skip_steps = *node.add(0x15);
            let mut skip_node = cur;
            for _ in 0..skip_steps {
                skip_node = mt_decode_node(*(skip_node.add(0x1c) as *const u32), pool0, pool1);
                if skip_node.is_null() {
                    break;
                }
            }
            let mut cnt = *fslot.add(0x80) as i8;
            let mut before_skip = true;
            let dst = fslot.add(0x40) as *mut *mut u8;
            while !cur.is_null() {
                let idx = cnt as isize;
                before_skip &= cur != skip_node;
                cnt = cnt.wrapping_add(1);
                *fslot.add(0x80) = cnt as u8;
                let val = if before_skip {
                    std::ptr::null_mut()
                } else {
                    let cdata = *(cur.add(0x28) as *const *const u8);
                    let cslot = *(cdata.add(0x10) as *const *mut u8);
                    if (*(cslot.add(0x14) as *const u32) & 0x7fff) != 0 {
                        cslot
                    } else {
                        std::ptr::null_mut()
                    }
                };
                *dst.offset(idx) = val;
                cur = mt_decode_node(*(cur.add(0x1c) as *const u32), pool0, pool1);
            }
        } else if node_type <= 0x2e && ((MASK_B >> node_type) & 1) != 0 {
            // `+0x4da2be0` -> `+0x4da2c10`
            *node_data.add(0x18) = 2;
            let limit_steps = *node.add(0x15);
            let mut cur = mt_decode_node(first_raw, pool0, pool1);
            if cur.is_null() || limit_steps == 0 {
                return;
            }
            let mut stop_node = cur;
            for _ in 0..limit_steps {
                stop_node = mt_decode_node(*(stop_node.add(0x1c) as *const u32), pool0, pool1);
                if stop_node.is_null() {
                    break;
                }
            }
            if cur == stop_node {
                return;
            }
            let mut cnt = *fslot.add(0x80) as i8;
            let dst = fslot.add(0x40) as *mut *mut u8;
            loop {
                let idx = cnt as isize;
                cnt = cnt.wrapping_add(1);
                *fslot.add(0x80) = cnt as u8;
                let cdata = *(cur.add(0x28) as *const *const u8);
                let cslot = *(cdata.add(0x10) as *const *mut u8);
                let val = if (*(cslot.add(0x14) as *const u32) & 0x7fff) != 0 {
                    cslot
                } else {
                    std::ptr::null_mut()
                };
                *dst.offset(idx) = val;
                cur = mt_decode_node(*(cur.add(0x1c) as *const u32), pool0, pool1);
                if cur.is_null() || cur == stop_node {
                    break;
                }
            }
        } else {
            // `+0x4da29d0` -> `+0x4da2a30` (default / hottest case)
            *node_data.add(0x18) = 6;
            let mut cur = mt_decode_node(first_raw, pool0, pool1);
            if cur.is_null() {
                return;
            }
            let mut cnt = *fslot.add(0x80) as i8;
            let dst = fslot.add(0x40) as *mut *mut u8;
            loop {
                let idx = cnt as isize;
                cnt = cnt.wrapping_add(1);
                *fslot.add(0x80) = cnt as u8;
                let cdata = *(cur.add(0x28) as *const *const u8);
                let cslot = *(cdata.add(0x10) as *const *mut u8);
                let val = if (*(cslot.add(0x14) as *const u32) & 0x7fff) != 0 {
                    cslot
                } else {
                    std::ptr::null_mut()
                };
                *dst.offset(idx) = val;
                cur = mt_decode_node(*(cur.add(0x1c) as *const u32), pool0, pool1);
                if cur.is_null() {
                    break;
                }
            }
        }
    }
}

/// Callbacks injected into `anim_evaluate_motion_tree_inner` for live hooks & unit tests.
struct MtEvalCallbacks {
    pool0_ptr: *const usize,
    pool1_ptr: *const usize,
    tls_slot: *mut *mut MtFramePool,
    alloc_slow: unsafe fn(*mut *mut MtFramePool) -> *mut u8,
    eval_weights: unsafe extern "win64" fn(*mut u8, *mut u8),
    node26_pre: unsafe extern "win64" fn(*mut u8, *mut u8),
    node26_post: unsafe extern "win64" fn(*mut u8, *mut u8),
    post_finalize: unsafe extern "win64" fn(*mut u8, *const u8, u8),
}

/// Core traversal state machine for `ANIM_EvaluateMotionTree` (`+0x110ed0`, 1217 B):
/// - Hoists `tls_slot` + `pool0`/`pool1` base pointers once per evaluation.
/// - Inlines `+0x4da26c0` -> `+0x4da2720` -> `+0x4da2740` (TLS bump alloc),
///   `+0x4da6f80` (stack top read), `+0x4da2990` (4-hop child collector thunks),
///   and `+0x4da6f10` -> `+0x4da6fa0` (99% fast-path check).
/// - Moves rare observer dispatch & node destructors into `#[cold]` out-of-line
///   helpers and prefetches both `sib` and `sib->m_pData` into L1/L2 (`T0`).
#[inline(always)]
unsafe fn anim_evaluate_motion_tree_inner(
    iter: *mut u8,
    desc: *mut u8,
    out_complete: *mut u8,
    cb: &MtEvalCallbacks,
) -> u32 {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        PreVisit,
        DescendChildren,
        AfterChildren,
        PostVisit,
    }

    unsafe {
        *(iter.add(0x08) as *mut u32) = 1;
        *(iter.add(0x0c) as *mut u32) = *(desc as *const u32);
        let stack_base = *(desc.add(0x08) as *const *mut u8);
        *(iter.add(0x10) as *mut *mut u8) = stack_base;
        let top_idx = *(desc.add(0x10) as *const u32) as usize;
        let stack_top = stack_base.add(top_idx << 4);
        *(iter.add(0x18) as *mut *mut u8) = stack_top;
        *(iter.add(0x20) as *mut u64) = *(desc.add(0x18) as *const u64);
        *(iter.add(0x28) as *mut u16) = *(desc.add(0x20) as *const u16);
        *out_complete = 1;

        let mut node = *(stack_top as *const *mut u8);
        let mut flag_bp = *stack_top.add(8);
        let frame_tag = *desc.add(0x22);

        let mut iter_slot = iter;
        let msg_pre = AnimMtMsg { iter_slot: &mut iter_slot, id: 0x0001_0003, _pad: 0 };
        let msg_mid = AnimMtMsg { iter_slot: &mut iter_slot, id: 0x0001_0004, _pad: 0 };
        let msg_post = AnimMtMsg { iter_slot: &mut iter_slot, id: 0x0001_0005, _pad: 0 };

        let mut pool0 = *cb.pool0_ptr;
        let mut pool1 = *cb.pool1_ptr;

        let mut node_flags: u16 = 0;
        let mut obs_mask: u16 = 0;
        let mut node_type: u8 = 0;
        let mut sib: *mut u8 = std::ptr::null_mut();

        let init_state = *(desc.add(0x04) as *const u32);
        let mut phase = if init_state == 0 {
            Phase::PreVisit
        } else {
            let rc = node.add(0x0a) as *mut u16;
            *rc = (*rc).wrapping_add(1);
            node_flags = *(node.add(0x08) as *const u16);
            obs_mask = *(node.add(0x16) as *const u16);
            if init_state == 1 {
                node_type = *node.add(0x14);
                Phase::DescendChildren
            } else {
                sib = if flag_bp != 0 {
                    std::ptr::null_mut()
                } else {
                    let mut s = mt_decode_node(*(node.add(0x1c) as *const u32), pool0, pool1);
                    while !s.is_null() && *s.add(0x10) == frame_tag {
                        s = mt_decode_node(*(s.add(0x1c) as *const u32), pool0, pool1);
                    }
                    #[cfg(target_arch = "x86_64")]
                    if !s.is_null() {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        _mm_prefetch(s as *const i8, _MM_HINT_T0);
                    }
                    s
                };
                Phase::PostVisit
            }
        };

        let save_and_yield = |ret_code: u32, cur_node: *mut u8, cur_bp: u8| -> u32 {
            let rc = cur_node.add(0x0a) as *mut u16;
            let new_rc = (*rc).wrapping_sub(1);
            *rc = new_rc;
            if new_rc == 0 {
                anim_mt_destroy_node(cur_node);
            }
            let top = *(iter.add(0x18) as *const *mut u8);
            *(top as *mut *mut u8) = cur_node;
            *top.add(8) = cur_bp;
            let base_p = *(iter.add(0x10) as *const *mut u8);
            *(desc.add(0x10) as *mut u32) = ((top as usize - base_p as usize) >> 4) as u32;
            *(desc.add(0x20) as *mut u16) = *(iter.add(0x28) as *const u16);
            *(iter.add(0x08) as *mut u32) = 0;
            ret_code
        };

        loop {
            match phase {
                Phase::PreVisit => {
                    let rc = node.add(0x0a) as *mut u16;
                    *rc = (*rc).wrapping_add(1);
                    node_flags = *(node.add(0x08) as *const u16);
                    obs_mask = *(node.add(0x16) as *const u16);
                    node_type = *node.add(0x14);
                    #[cfg(target_arch = "x86_64")]
                    {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        if (obs_mask & 0x38) != 0 {
                            let obs = *(node.add(0x30) as *const *const i8);
                            if !obs.is_null() {
                                _mm_prefetch(obs, _MM_HINT_T0);
                            }
                        }
                        // Prefetch first child (and sibling if non-proxy) ahead of
                        // frame-data allocation and callbacks to hide L3 misses at
                        // DescendChildren (`*child.add(0x10)`) and AfterChildren.
                        let fc = mt_decode_node(*(node.add(0x18) as *const u32), pool0, pool1);
                        if !fc.is_null() {
                            _mm_prefetch(fc as *const i8, _MM_HINT_T0);
                        } else if (flag_bp & 1) == 0 {
                            let ns = mt_decode_node(*(node.add(0x1c) as *const u32), pool0, pool1);
                            if !ns.is_null() {
                                _mm_prefetch(ns as *const i8, _MM_HINT_T0);
                            }
                        }
                    }

                    // Inlined `+0x4da26c0(iter, node)` -> `+0x4da2720` -> `+0x4da2740` + `+0x4da6f80`
                    let data = *(node.add(0x28) as *const *mut u8);
                    let fslot = anim_alloc_mt_frame_data_fast(cb.tls_slot, cb.alloc_slow);
                    *(data.add(0x10) as *mut *mut u8) = fslot;
                    *data.add(0x18) = 2;
                    if node_type == 0x26 && *(node.add(0x54) as *const u32) != 0 {
                        (cb.node26_pre)(iter, node);
                    }
                    let w_cnt = *(iter.add(0x28) as *const u16);
                    if w_cnt != 0 {
                        let w_arr = *(iter.add(0x20) as *const *const u64);
                        std::ptr::write_unaligned(
                            data.add(0x1c) as *mut u64,
                            *w_arr.add((w_cnt as usize) - 1),
                        );
                    }

                    if (obs_mask & 0x08) != 0 {
                        anim_mt_dispatch_observers(node, &msg_pre);
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }
                    phase = Phase::DescendChildren;
                }

                Phase::DescendChildren => {
                    if (node_flags & 1) != 0 {
                        let vtbl = *(node as *const *const usize);
                        let cb_pre: unsafe extern "win64" fn(*mut u8, *mut u8) -> u8 =
                            std::mem::transmute(*vtbl.add(3)); // [vtbl + 0x18]
                        if cb_pre(node, iter) == 0 {
                            return save_and_yield(1, node, flag_bp);
                        }
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    *node.add(0x10) = frame_tag;

                    // First unvisited child
                    let mut child = mt_decode_node(*(node.add(0x18) as *const u32), pool0, pool1);
                    while !child.is_null() && *child.add(0x10) == frame_tag {
                        child = mt_decode_node(*(child.add(0x1c) as *const u32), pool0, pool1);
                    }
                    if !child.is_null() {
                        let limit = (*(iter.add(0x10) as *const *mut u8)).add(0x1310);
                        let top = *(iter.add(0x18) as *const *mut u8);
                        if top < limit {
                            *(top as *mut *mut u8) = node;
                            *top.add(8) = flag_bp;
                            *(iter.add(0x18) as *mut *mut u8) = top.add(0x10);
                            flag_bp = 0;
                            node = child;
                            phase = Phase::PreVisit;
                            continue;
                        }
                        *out_complete = 0;
                    }

                    // Special node_type == 0x11 proxy child
                    if node_type == 0x11 {
                        let proxy = *(node.add(0x48) as *const *mut u8);
                        if !proxy.is_null() && *proxy.add(0x11) != frame_tag {
                            let limit = (*(iter.add(0x10) as *const *mut u8)).add(0x1310);
                            let top = *(iter.add(0x18) as *const *mut u8);
                            if top < limit {
                                *(top as *mut *mut u8) = node;
                                *top.add(8) = flag_bp;
                                *(iter.add(0x18) as *mut *mut u8) = top.add(0x10);
                                flag_bp = 1;
                                node = proxy;
                                phase = Phase::PreVisit;
                                continue;
                            }
                            *out_complete = 0;
                        }
                    }

                    phase = Phase::AfterChildren;
                }

                Phase::AfterChildren => {
                    sib = if (flag_bp & 1) != 0 {
                        std::ptr::null_mut()
                    } else {
                        let mut s = mt_decode_node(*(node.add(0x1c) as *const u32), pool0, pool1);
                        while !s.is_null() && *s.add(0x10) == frame_tag {
                            s = mt_decode_node(*(s.add(0x1c) as *const u32), pool0, pool1);
                        }
                        #[cfg(target_arch = "x86_64")]
                        if !s.is_null() {
                            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                            _mm_prefetch(s as *const i8, _MM_HINT_T0);
                            _mm_prefetch(*(s.add(0x28) as *const *const i8), _MM_HINT_T0);
                        }
                        s
                    };

                    // Inlined `+0x4da2990(node_type, *(node+0x28))`
                    anim_mt_collect_children(*node.add(0x14), *(node.add(0x28) as *const *mut u8), pool0, pool1);

                    if (obs_mask & 0x10) != 0 {
                        anim_mt_dispatch_observers(node, &msg_mid);
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    phase = Phase::PostVisit;
                }

                Phase::PostVisit => {
                    *node.add(0x08) &= 0xc7;

                    if (node_flags & 2) != 0 {
                        let vtbl = *(node as *const *const usize);
                        let cb_mid: unsafe extern "win64" fn(*mut u8, *mut u8) -> u8 =
                            std::mem::transmute(*vtbl.add(2)); // [vtbl + 0x10]
                        if cb_mid(node, iter) == 0 {
                            return save_and_yield(2, node, flag_bp);
                        }
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    if (obs_mask & 0x20) != 0 {
                        anim_mt_dispatch_observers(node, &msg_post);
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    (cb.eval_weights)(iter, node);
                    *node.add(0x11) = frame_tag;

                    if (node_flags & 4) != 0 {
                        let vtbl = *(node as *const *const usize);
                        let cb_post: unsafe extern "win64" fn(*mut u8, *mut u8) =
                            std::mem::transmute(*vtbl.add(4)); // [vtbl + 0x20]
                        cb_post(node, iter);
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    // Inlined `+0x4da6f10(iter, node)` -> `+0x4da6fa0` (99% fast guard) + `+0x4da6f80`
                    let data = *(node.add(0x28) as *const *mut u8);
                    let owner = *(data.add(0x08) as *const *const u8);
                    if *owner.add(0x13) >= 2 || (*(owner.add(0x16) as *const i16)) < 0 {
                        (cb.post_finalize)(*(data.add(0x10) as *const *mut u8), owner, 0);
                    }
                    *data.add(0x18) = 1;
                    if *node.add(0x14) == 0x26 && *(node.add(0x54) as *const u32) != 0 {
                        (cb.node26_post)(iter, node);
                    }
                    let w_cnt = *(iter.add(0x28) as *const u16);
                    let w_val = if w_cnt == 0 {
                        0u64
                    } else {
                        let w_arr = *(iter.add(0x20) as *const *const u64);
                        *w_arr.add((w_cnt as usize) - 1)
                    };
                    std::ptr::write_unaligned(data.add(0x1c) as *mut u64, w_val);

                    let rc = node.add(0x0a) as *mut u16;
                    let new_rc = (*rc).wrapping_sub(1);
                    *rc = new_rc;
                    if new_rc == 0 {
                        anim_mt_destroy_node(node);
                        pool0 = *cb.pool0_ptr;
                        pool1 = *cb.pool1_ptr;
                    }

                    if !sib.is_null() {
                        node = sib;
                        phase = Phase::PreVisit;
                        continue;
                    }

                    let top = *(iter.add(0x18) as *const *mut u8);
                    let base_p = *(iter.add(0x10) as *const *mut u8);
                    if top <= base_p {
                        *(iter.add(0x08) as *mut u32) = 0;
                        return 0;
                    }
                    let new_top = top.sub(0x10);
                    *(iter.add(0x18) as *mut *mut u8) = new_top;
                    node = *(new_top as *const *mut u8);
                    flag_bp = *new_top.add(8);
                    node_flags = *(node.add(0x08) as *const u16);
                    obs_mask = *(node.add(0x16) as *const u16);
                    phase = Phase::AfterChildren;
                }
            }
        }
    }
}

/// Replacement for `ANIM_EvaluateMotionTree` (`+0x110ed0`, 1217 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_evaluate_motion_tree(
    iter: *mut u8,
    desc: *mut u8,
    out_complete: *mut u8,
) -> u32 {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let tls = crate::sync::current_title_tls_block();
        let cb = MtEvalCallbacks {
            pool0_ptr: (base + ANIM_MT_POOL0_RVA) as *const usize,
            pool1_ptr: (base + ANIM_MT_POOL1_RVA) as *const usize,
            tls_slot: tls.add(0x1240) as *mut *mut MtFramePool,
            alloc_slow: anim_alloc_mt_frame_data_slow_live,
            eval_weights: std::mem::transmute(base + ANIM_MT_EVAL_WEIGHTS_FN_RVA),
            node26_pre: std::mem::transmute(base + ANIM_MT_NODE26_PRE_FN_RVA),
            node26_post: std::mem::transmute(base + ANIM_MT_NODE26_POST_FN_RVA),
            post_finalize: std::mem::transmute(base + ANIM_MT_POST_FINALIZE_FN_RVA),
        };
        anim_evaluate_motion_tree_inner(iter, desc, out_complete, &cb)
    }
}

/// Testable core for `ANIM_ResetCommandBuffer` (`+0x4dd1b90`, 129 B).
#[inline(always)]
#[allow(dead_code)]
unsafe fn anim_reset_command_buffer_inner(
    buf: *mut u8,
    free_head: unsafe extern "win64" fn(*mut u8),
    cleanup_slot: unsafe extern "win64" fn(*mut u8),
) {
    unsafe {
        let head = *(buf as *const *mut u8);
        if !head.is_null() {
            free_head(head);
            *(buf as *mut u64) = 0;
        }
        let mut flags = *(buf.add(0x2a) as *const u16);
        if (flags & 0x1000) != 0 {
            let mut count = *(buf.add(0x24) as *const u16) as u32;
            if count != 0 {
                let cap = *(buf.add(0x28) as *const u16) as usize;
                let used = *(buf.add(0x26) as *const u16) as usize;
                let mut cur = (*(buf.add(0x08) as *const *mut u8)).add(cap).sub(used);
                loop {
                    if (*cur.add(0x0d) & 0x10) != 0 {
                        cleanup_slot(cur);
                    }
                    count -= 1;
                    if count == 0 {
                        break;
                    }
                    cur = cur.add(*cur.add(0x0e) as usize);
                }
                flags = *(buf.add(0x2a) as *const u16);
            }
        }
        *(buf.add(0x2a) as *mut u16) = flags & 0x4000;
        std::ptr::write_unaligned(buf.add(0x10) as *mut u128, 0);
        *(buf.add(0x20) as *mut u64) = 0;
    }
}

#[cold]
#[inline(never)]
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn anim_reset_command_buffer_slow_hook(buf: *mut u8) {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let free_head: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + ANIM_CMD_FREE_HEAD_FN_RVA);
        let cleanup_slot: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + ANIM_CMD_CLEANUP_SLOT_FN_RVA);
        anim_reset_command_buffer_inner(buf, free_head, cleanup_slot);
    }
}

/// Replacement for `ANIM_ResetCommandBuffer` (`+0x4dd1b90`, 129 B):
/// 0-byte stack frame leaf when `head == null` and no slot cleanup is needed
/// (`(flags & 0x1000) == 0 || count == 0`), avoiding the unconditional call to
/// `+0x4dd1c20` and 3 callee-saved register pushes.
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_reset_command_buffer(buf: *mut u8) {
    unsafe {
        let head = *(buf as *const *mut u8);
        let flags = *(buf.add(0x2a) as *const u16);
        if !head.is_null() || ((flags & 0x1000) != 0 && *(buf.add(0x24) as *const u16) != 0) {
            anim_reset_command_buffer_slow_hook(buf);
            return;
        }
        *(buf.add(0x2a) as *mut u16) = flags & 0x4000;
        std::ptr::write_unaligned(buf.add(0x10) as *mut u128, 0);
        *(buf.add(0x20) as *mut u64) = 0;
    }
}

// ----------------------------------------------------------------------------
// Batch 7 — Audio Vector Biquad, Extended Bone Skinning, and Bit-Sliced
// Task Conflict Graph Propagator / Releaser:
//   - `AUDIO_VectorBiquad256` (`+0x4dcd7d0`, 2031 B, 0.208%–0.249% CPU, LEAF)
//   - `ANIM_BuildBoneSkinningMatricesEx` (`+0x4e333f0`, 2309 B, 0.255%–0.281%)
//   - `TASK_PropagateConflictGraph` (`+0x4e53ef0`, 2007 B, 0.235% CPU)
//   - `TASK_ReleaseConflictBitSliced7` (`+0x4e53ad0`, 330 B, 0.156%–0.172%, LEAF)
// ----------------------------------------------------------------------------

/// Pure 128-bit XMM Block-4 biquad filter for `AUDIO_VectorBiquad256`
/// (`+0x4dcd7d0`, 2031 B, PURE LEAF).
///
/// The title binary calls a non-inlined stack-bouncing lane extractor
/// (`+0x4dcdfc0`) 32 times (64× `vzeroupper` + 32 STLF stalls) just to
/// transpose the 4×8 block matrix, then runs a 64-iteration loop with 3×
/// cross-lane `vpermpd` + `vextractf128` + `vaddps` on a ~22-cycle loop-carried
/// feedback dependency chain.
///
/// We construct the exact 8 column vectors directly in XMM registers (0 calls,
/// 0 `vzeroupper`) and compute the input-only feedforward sum independently of
/// `y_prev`, cutting the loop-carried feedback chain from ~22 cycles down to
/// 8 cycles per 4 samples (`vshufps` + parallel `vfmadd`/`vmulps` + `vaddps`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn audio_vector_biquad_256_simd(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_fmadd_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set_ps, _mm_shuffle_ps,
        _mm_storeu_ps,
    };
    let na1 = -a1;
    let na2 = -a2;

    // Exact 4×8 block-4 biquad matrix (rows = output sample 0..3, cols =
    // [x3, x2, x1, x0, x[-1], x[-2], y[-1], y[-2]]):
    //   row0 = [0,  0,  0,  b0, b1, b2, na1, na2]
    //   row1 = [0,  0,  b0, b1, b2, 0,  na2, 0  ] + na1*row0
    //   row2 = [0,  b0, b1, b2, 0,  0,  0,   0  ] + na1*row1 + na2*row0
    //   row3 = [b0, b1, b2, 0,  0,  0,  0,   0  ] + na1*row2 + na2*row1
    let r0 = [0.0f32, 0.0, 0.0, b0, b1, b2, na1, na2];
    let b1_base = [0.0f32, 0.0, b0, b1, b2, 0.0, na2, 0.0];
    let b2_base = [0.0f32, b0, b1, b2, 0.0, 0.0, 0.0, 0.0];
    let b3_base = [b0, b1, b2, 0.0, 0.0, 0.0, 0.0, 0.0];

    let mut r1 = [0.0f32; 8];
    let mut r2 = [0.0f32; 8];
    let mut r3 = [0.0f32; 8];
    for c in 0..8 {
        r1[c] = na1.mul_add(r0[c], b1_base[c]);
        r2[c] = na2.mul_add(r0[c], na1.mul_add(r1[c], b2_base[c]));
        r3[c] = na2.mul_add(r1[c], na1.mul_add(r2[c], b3_base[c]));
    }

    let col0 = _mm_set_ps(r3[0], r2[0], r1[0], r0[0]);
    let col1 = _mm_set_ps(r3[1], r2[1], r1[1], r0[1]);
    let col2 = _mm_set_ps(r3[2], r2[2], r1[2], r0[2]);
    let col3 = _mm_set_ps(r3[3], r2[3], r1[3], r0[3]);
    let col4 = _mm_set_ps(r3[4], r2[4], r1[4], r0[4]);
    let col5 = _mm_set_ps(r3[5], r2[5], r1[5], r0[5]);
    let col6 = _mm_set_ps(r3[6], r2[6], r1[6], r0[6]);
    let col7 = _mm_set_ps(r3[7], r2[7], r1[7], r0[7]);

    unsafe {
        // state = [y[-1], y[-2], x[-1], x[-2]]
        let st = _mm_loadu_ps(state as *const f32);
        let mut x_m1 = _mm_shuffle_ps::<0xaa>(st, st); // s2 = x[-1]
        let mut x_m2 = _mm_shuffle_ps::<0xff>(st, st); // s3 = x[-2]
        // Pack [?, ?, y[-2], y[-1]] so lane 3 = y[-1] (`s0`) and lane 2 = y[-2] (`s1`)
        let mut y_prev = _mm_shuffle_ps::<0x10>(st, st); // [s0, s0, s1, s0]
        let mut x_last = st;

        let mut i = 0usize;
        while i < 256 {
            let x = _mm_loadu_ps(samples.add(i));
            let x0 = _mm_shuffle_ps::<0x00>(x, x);
            let x1 = _mm_shuffle_ps::<0x55>(x, x);
            let x2 = _mm_shuffle_ps::<0xaa>(x, x);
            let x3 = _mm_shuffle_ps::<0xff>(x, x);

            // Feedforward depends solely on `x` and runs ahead out-of-order.
            let ff_a = _mm_fmadd_ps(x_m1, col4, _mm_fmadd_ps(x3, col0, _mm_mul_ps(x1, col2)));
            let ff_b = _mm_fmadd_ps(x_m2, col5, _mm_fmadd_ps(x2, col1, _mm_mul_ps(x0, col3)));
            let ff = _mm_add_ps(ff_a, ff_b);

            // Minimal 8-cycle feedback critical path: shuf(1) + fma||mul(4) + add(3).
            let y_m1 = _mm_shuffle_ps::<0xff>(y_prev, y_prev);
            let y_m2 = _mm_shuffle_ps::<0xaa>(y_prev, y_prev);
            let y_hi = _mm_mul_ps(y_m2, col7);
            let y = _mm_add_ps(_mm_fmadd_ps(y_m1, col6, ff), y_hi);

            _mm_storeu_ps(samples.add(i), y);
            x_m1 = x3;
            x_m2 = x2;
            y_prev = y;
            x_last = x;
            i += 4;
        }

        // Write updated state = [y[255], y[254], x[255], x[254]] in one shuffle.
        let out_st = _mm_shuffle_ps::<0xbb>(y_prev, x_last);
        _mm_storeu_ps(state as *mut f32, out_st);
    }
}

/// Replacement for `AUDIO_VectorBiquad256` (`+0x4dcd7d0`, 2031 B, PURE LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_audio_vector_biquad_256(
    samples: *mut f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        audio_vector_biquad_256_simd(samples, b0, b1, b2, a1, a2, state);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (samples, b0, b1, b2, a1, a2, state);
}

/// Cold attachment-group path for `ANIM_BuildBoneSkinningMatricesEx`
/// (`+0x4e337c0..+0x4e33a66`, taken only when `cfg[0x22] == 1`).
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn anim_build_skinning_ex_attach_cold(
    skel: *const u8,
    buf_base: *const u8,
    world_base: *const u8,
    total_bones: isize,
    remap_base: *const i16,
    parent_table: *const i16,
    split: i32,
    bone: i32,
    bone_q: std::arch::x86_64::__m128,
    bone_t: std::arch::x86_64::__m128,
    bone_s: std::arch::x86_64::__m128,
    find_attach: unsafe extern "win64" fn(*const u8, i32, *mut i32) -> i32,
    out_slot: *mut u8,
) -> bool {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_and_ps, _mm_blend_ps, _mm_castsi128_ps, _mm_cmpeq_ps, _mm_cmpneq_ps,
        _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps, _mm_fnmsub_ps, _mm_loadu_ps, _mm_movemask_ps,
        _mm_mul_ps, _mm_rcp_ps, _mm_set1_epi32, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_pd,
        _mm_shuffle_ps, _mm_storeu_ps, _mm_sub_ps, _mm_unpackhi_ps, _mm_unpacklo_ps, _mm_xor_ps,
        _mm_castps_pd, _mm_castpd_ps,
    };
    unsafe {
        let mut sub_bone_idx = 0i32;
        let group_idx = find_attach(skel, bone, &mut sub_bone_idx);
        if group_idx <= 0 {
            return false;
        }
        let sub_group = *(skel.add(0x18 + (group_idx as u32 as usize) * 8) as *const *const u8);
        // Inlined `+0x4e33d10(*(skel+0x198), split, bone - sub_bone_idx)`
        let diff = bone.wrapping_sub(sub_bone_idx).wrapping_sub(split);
        let attach_bone = if diff >= 0 {
            let attach_tbl = *(skel.add(0x198) as *const *const i16);
            *attach_tbl.offset(diff as isize) as i32
        } else {
            0i32
        };

        let (aq, at, as_) = if attach_bone == -1 {
            let qts = load_qts_simd(buf_base.offset(total_bones * 48));
            (qts.q, qts.t, qts.s)
        } else {
            let aslot = *remap_base.offset(attach_bone as isize) as isize;
            if aslot == -1 {
                #[repr(C, align(16))]
                struct AlignedQts([u8; 48]);
                let mut tmp = std::mem::MaybeUninit::<AlignedQts>::uninit();
                compose_relative_bone_qts_cold(
                    skel,
                    buf_base,
                    total_bones,
                    remap_base,
                    parent_table,
                    split,
                    attach_bone,
                    tmp.as_mut_ptr() as *mut u8,
                );
                let p = tmp.as_ptr() as *const f32;
                (_mm_loadu_ps(p), _mm_loadu_ps(p.add(4)), _mm_loadu_ps(p.add(8)))
            } else {
                let qts = load_qts_simd(world_base.offset(aslot * 48));
                (qts.q, qts.t, qts.s)
            }
        };

        let one = _mm_set1_ps(1.0);
        let sign = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
        let zero = _mm_setzero_ps();

        // Exact `+0x4e33881..+0x4e33964` relative QTS `attach^-1 * bone`:
        let eq_zero = _mm_cmpeq_ps(as_, zero);
        let nz_mask = (!_mm_movemask_ps(eq_zero)) & 7;
        let safe_s = if nz_mask != 0 { as_ } else { one };
        let rcp0 = _mm_rcp_ps(safe_s);
        let neg_safe_s = _mm_xor_ps(sign, safe_s);
        let inv_s_nr = _mm_fnmadd_ps(_mm_fmsub_ps(rcp0, safe_s, one), rcp0, rcp0);
        let inv_s = _mm_and_ps(inv_s_nr, _mm_cmpneq_ps(safe_s, neg_safe_s));
        let rel_s = _mm_mul_ps(bone_s, inv_s);

        let d = _mm_sub_ps(bone_t, at);
        let conj_q = _mm_blend_ps::<0x8>(_mm_xor_ps(sign, aq), aq);
        let conj_yzx = _mm_shuffle_ps::<0xc9>(conj_q, conj_q);
        let conj_zxy = _mm_shuffle_ps::<0xd2>(conj_q, conj_q);
        let d_zxy = _mm_shuffle_ps::<0xd2>(d, d);
        let d_yzx = _mm_shuffle_ps::<0xc9>(d, d);
        let mut t2 = _mm_fnmadd_ps(conj_zxy, d_yzx, _mm_mul_ps(d_zxy, conj_yzx));
        t2 = _mm_add_ps(t2, t2);
        let t2_zxy = _mm_shuffle_ps::<0xd2>(t2, t2);
        let t2_yzx = _mm_shuffle_ps::<0xc9>(t2, t2);
        let cross2 = _mm_fmsub_ps(conj_zxy, t2_yzx, _mm_mul_ps(t2_zxy, conj_yzx));
        let aq_w = _mm_shuffle_ps::<0xff>(aq, aq);
        let neg_rot_d = _mm_add_ps(_mm_fnmsub_ps(t2, aq_w, d), cross2);
        let neg_rel_t = _mm_mul_ps(inv_s, neg_rot_d);

        // Exact `+0x4e33919..+0x4e33964` quaternion product:
        let aq_x = _mm_shuffle_ps::<0x00>(aq, aq);
        let aq_y = _mm_shuffle_ps::<0x55>(aq, aq);
        let aq_z = _mm_shuffle_ps::<0xaa>(aq, aq);
        let bq_w = _mm_mul_ps(bone_q, aq_w);
        let neg_bq = _mm_xor_ps(bone_q, sign);
        let perm_x = _mm_shuffle_ps::<0x1b>(_mm_blend_ps::<0xa>(neg_bq, bone_q), _mm_blend_ps::<0xa>(neg_bq, bone_q));
        let acc1 = _mm_fmsub_ps(perm_x, aq_x, bq_w);
        let perm_y = _mm_castpd_ps(_mm_shuffle_pd::<0x1>(_mm_castps_pd(bone_q), _mm_castps_pd(neg_bq)));
        let acc2 = _mm_fmadd_ps(perm_y, aq_y, acc1);
        let perm_z = _mm_shuffle_ps::<0xb1>(_mm_blend_ps::<0x9>(neg_bq, bone_q), _mm_blend_ps::<0x9>(neg_bq, bone_q));
        let rel_q = _mm_fnmsub_ps(perm_z, aq_z, acc2);

        // Quaternion -> 3×3 rotation matrix * rel_s * sub_inv_bind[sub_bone_idx]:
        let q2 = _mm_add_ps(rel_q, rel_q);
        let q_w = _mm_shuffle_ps::<0xff>(rel_q, rel_q);
        let q_yzx = _mm_shuffle_ps::<0xc9>(rel_q, rel_q);
        let q_zxy = _mm_shuffle_ps::<0xd2>(rel_q, rel_q);
        let q2_yzx = _mm_shuffle_ps::<0xc9>(q2, q2);
        let q2_zxy = _mm_shuffle_ps::<0xd2>(q2, q2);

        let v9 = _mm_fmadd_ps(q_zxy, q2, _mm_mul_ps(q2_yzx, q_w));
        let v7 = _mm_fnmsub_ps(q2_zxy, q_zxy, _mm_fmsub_ps(q2_yzx, q_yzx, one));
        let v5 = _mm_fnmadd_ps(q_w, q2_zxy, _mm_mul_ps(q_yzx, q2));

        let r2 = _mm_blend_ps::<0x3>(v7, _mm_blend_ps::<0x2>(v9, v5));
        let r0 = _mm_blend_ps::<0x3>(v5, _mm_blend_ps::<0x2>(v7, v9));
        let r1 = _mm_blend_ps::<0x3>(v9, _mm_blend_ps::<0x2>(v5, v7));

        let c0 = _mm_mul_ps(_mm_shuffle_ps::<0x00>(rel_s, rel_s), r0);
        let c1 = _mm_mul_ps(_mm_shuffle_ps::<0x55>(rel_s, rel_s), r1);
        let c2 = _mm_mul_ps(_mm_shuffle_ps::<0xaa>(rel_s, rel_s), r2);

        let inv_arr = *(sub_group.add(0x30) as *const *const u8);
        let m = inv_arr.offset((sub_bone_idx as isize) * 64) as *const f32;

        let m0 = _mm_fmadd_ps(
            c2,
            _mm_set1_ps(*m.add(2)),
            _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(1)), _mm_mul_ps(c0, _mm_set1_ps(*m))),
        );
        let m1 = _mm_fmadd_ps(
            c2,
            _mm_set1_ps(*m.add(6)),
            _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(5)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(4)))),
        );
        let m2 = _mm_fmadd_ps(
            c2,
            _mm_set1_ps(*m.add(10)),
            _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(9)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(8)))),
        );
        // Exact `+0x4e33a57..+0x4e33a61`: `c2*m[14] + c1*m[13] + c0*m[12] - neg_rel_t`
        let m3_a = _mm_fnmadd_ps(_mm_set1_ps(*m.add(12)), c0, neg_rel_t);
        let m3_b = _mm_fnmadd_ps(c1, _mm_set1_ps(*m.add(13)), m3_a);
        let m3 = _mm_fmsub_ps(c2, _mm_set1_ps(*m.add(14)), m3_b);

        let t0 = _mm_unpacklo_ps(m0, m2);
        let t2 = _mm_unpackhi_ps(m0, m2);
        let t1 = _mm_unpacklo_ps(m1, m3);
        let t3 = _mm_unpackhi_ps(m1, m3);
        let row0 = _mm_unpacklo_ps(t0, t1);
        let row1 = _mm_unpackhi_ps(t0, t1);
        let row2 = _mm_unpacklo_ps(t2, t3);

        _mm_storeu_ps(out_slot as *mut f32, row0);
        _mm_storeu_ps(out_slot.add(16) as *mut f32, row1);
        _mm_storeu_ps(out_slot.add(32) as *mut f32, row2);
        true
    }
}

/// Cold non-QTS fallback (`mode != 1`) for `ANIM_BuildBoneSkinningMatricesEx`
/// (`+0x4e33ac2..+0x4e33b3e` and `+0x4e33c05..+0x4e33c88`).
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx,fma")]
unsafe fn anim_build_skinning_ex_fallback_cold(
    skel: *const u8,
    mut out_mats: *mut u8,
    bone_indices: *const u16,
    count: usize,
    eval_mat4: unsafe extern "win64" fn(*const u8, i32, *mut u8),
) {
    use std::arch::x86_64::{_mm_loadu_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps};
    #[repr(C, align(16))]
    struct Mat4([f32; 16]);
    let mut mat = std::mem::MaybeUninit::<Mat4>::uninit();
    unsafe {
        for i in 0..count {
            let bone = if bone_indices.is_null() {
                i as i32
            } else {
                *bone_indices.add(i) as i32
            };
            eval_mat4(skel, bone, mat.as_mut_ptr() as *mut u8);
            let p = mat.as_ptr() as *const f32;
            let c0 = _mm_loadu_ps(p);
            let c1 = _mm_loadu_ps(p.add(4));
            let c2 = _mm_loadu_ps(p.add(8));
            let c3 = _mm_loadu_ps(p.add(12));
            let t0 = _mm_unpacklo_ps(c0, c2);
            let t2 = _mm_unpackhi_ps(c0, c2);
            let t1 = _mm_unpacklo_ps(c1, c3);
            let t3 = _mm_unpackhi_ps(c1, c3);
            _mm_storeu_ps(out_mats as *mut f32, _mm_unpacklo_ps(t0, t1));
            _mm_storeu_ps(out_mats.add(16) as *mut f32, _mm_unpackhi_ps(t0, t1));
            _mm_storeu_ps(out_mats.add(32) as *mut f32, _mm_unpacklo_ps(t2, t3));
            out_mats = out_mats.add(48);
        }
    }
}

/// Core AVX+FMA implementation for `ANIM_BuildBoneSkinningMatricesEx`
/// (`+0x4e333f0`, 2309 B, `0.255%–0.281%` CPU).
///
/// Fixes the title binary's severe Zen 3 overlapping-store-to-load-forwarding
/// stall (`vmovups [rsp+0x40], ymm1; vmovups [rsp+0x30], ymm0; vmovaps xmm10,
/// [rsp+0x30]` — 41.3% of all samples in live perf!), hoists skeleton pointers
/// out of the bone loop, inlines `+0x4e33d00`/`+0x4da5a50`/`+0x4e33d10`, calls
/// `compose_relative_bone_qts_cold` directly, isolates `has_attach` / `mode != 1`
/// / collapsed-bone walks into `#[cold]` helpers, and prefetches next bones.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn anim_build_bone_skinning_matrices_ex_simd(
    cfg: *const u8,
    find_attach: unsafe extern "win64" fn(*const u8, i32, *mut i32) -> i32,
    eval_mat4: unsafe extern "win64" fn(*const u8, i32, *mut u8),
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_add_ps, _mm_blend_ps, _mm_fmadd_ps, _mm_fmsub_ps, _mm_fnmadd_ps,
        _mm_fnmsub_ps, _mm_loadu_ps, _mm_mul_ps, _mm_prefetch, _mm_set1_ps, _mm_setzero_ps,
        _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
    };
    unsafe {
        let skel = *(cfg as *const *const u8);
        let mut out_mats = *(cfg.add(0x08) as *const *mut u8);
        let mode = *(cfg.add(0x10) as *const u32);
        let bone_indices = *(cfg.add(0x18) as *const *const u16);
        let bone_count_u16 = *(cfg.add(0x20) as *const u16) as usize;
        let has_attach = *cfg.add(0x22) == 1;
        let prepend_zero = *cfg.add(0x23) == 1;

        // Inlined `+0x4e33d00(bone_indices, bone_count_u16, skel->remap_stride)`
        let remap_stride = *(skel.add(0x1d4) as *const u32) as usize;
        let count = if bone_indices.is_null() { remap_stride } else { bone_count_u16 };

        if prepend_zero {
            let zero = _mm_setzero_ps();
            _mm_storeu_ps(out_mats as *mut f32, zero);
            _mm_storeu_ps(out_mats.add(16) as *mut f32, zero);
            _mm_storeu_ps(out_mats.add(32) as *mut f32, zero);
            out_mats = out_mats.add(48);
        }

        if count == 0 {
            return;
        }
        if mode != 1 {
            anim_build_skinning_ex_fallback_cold(skel, out_mats, bone_indices, count, eval_mat4);
            return;
        }

        let total_bones = *(skel.add(0x1d8) as *const i32) as isize;
        let buf_base = *(skel as *const *const u8);
        let world_base = buf_base.offset(total_bones * 48 + 0x30);
        let remap_base = buf_base.offset(total_bones * 96 + 0x30) as *const i16;
        let parent_table = remap_base.add(remap_stride);
        let bitmask = parent_table.add(remap_stride) as *const u32;
        let split = *(skel.add(0x1d0) as *const i32);
        let first_group = *(skel.add(0x18) as *const *const u8);
        let inv_bind_lo = if !first_group.is_null() {
            *(first_group.add(0x30) as *const *const u8)
        } else {
            std::ptr::null()
        };
        let inv_bind_hi = *(skel.add(0x1a0) as *const *const u8);
        let one = _mm_set1_ps(1.0);

        for i in 0..count {
            if i + 4 < count {
                let b4 = if bone_indices.is_null() {
                    (i + 4) as i32
                } else {
                    *bone_indices.add(i + 4) as i32
                };
                _mm_prefetch(remap_base.offset(b4 as isize) as *const i8, _MM_HINT_T0);
                let m4 = if b4 < split {
                    inv_bind_lo.offset((b4 as isize) * 64)
                } else {
                    inv_bind_hi.offset(((b4 - split) as isize) * 64)
                };
                _mm_prefetch(m4 as *const i8, _MM_HINT_T0);
            }
            if i + 2 < count {
                let b2 = if bone_indices.is_null() {
                    (i + 2) as isize
                } else {
                    *bone_indices.add(i + 2) as isize
                };
                let s2 = *remap_base.offset(b2) as isize;
                if s2 != -1 {
                    _mm_prefetch(world_base.offset(s2 * 48) as *const i8, _MM_HINT_T0);
                }
            }

            let bone = if bone_indices.is_null() {
                i as i32
            } else {
                *bone_indices.add(i) as i32
            };

            let bm_word = *bitmask.add((bone as u32 >> 5) as usize);
            let (q, t, s) = if (bm_word & (1u32 << (bone & 31))) != 0 {
                #[repr(C, align(16))]
                struct AlignedQts([u8; 48]);
                let mut tmp = std::mem::MaybeUninit::<AlignedQts>::uninit();
                anim_build_skinning_collapsed_bone_cold(
                    skel,
                    buf_base,
                    world_base,
                    total_bones,
                    remap_base,
                    parent_table,
                    bitmask,
                    split,
                    bone,
                    tmp.as_mut_ptr() as *mut u8,
                );
                let p = tmp.as_ptr() as *const f32;
                (_mm_loadu_ps(p), _mm_loadu_ps(p.add(4)), _mm_setzero_ps())
            } else {
                let slot = *remap_base.offset(bone as isize) as isize;
                if slot == -1 {
                    #[repr(C, align(16))]
                    struct AlignedQts([u8; 48]);
                    let mut tmp = std::mem::MaybeUninit::<AlignedQts>::uninit();
                    compose_relative_bone_qts_cold(
                        skel,
                        buf_base,
                        total_bones,
                        remap_base,
                        parent_table,
                        split,
                        bone,
                        tmp.as_mut_ptr() as *mut u8,
                    );
                    let p = tmp.as_ptr() as *const f32;
                    (_mm_loadu_ps(p), _mm_loadu_ps(p.add(4)), _mm_loadu_ps(p.add(8)))
                } else {
                    // Direct 3×16B loads eliminate the title's 2×32B overlapping-store STLF stall.
                    let qts = load_qts_simd(world_base.offset(slot * 48));
                    (qts.q, qts.t, qts.s)
                }
            };

            let out_slot = out_mats.add(i * 48);
            if has_attach
                && anim_build_skinning_ex_attach_cold(
                    skel,
                    buf_base,
                    world_base,
                    total_bones,
                    remap_base,
                    parent_table,
                    split,
                    bone,
                    q,
                    t,
                    s,
                    find_attach,
                    out_slot,
                )
            {
                continue;
            }

            let m = if bone < split {
                inv_bind_lo.offset((bone as isize) * 64) as *const f32
            } else {
                inv_bind_hi.offset(((bone - split) as isize) * 64) as *const f32
            };

            let q2 = _mm_add_ps(q, q);
            let q_w = _mm_shuffle_ps::<0xff>(q, q);
            let q_yzx = _mm_shuffle_ps::<0xc9>(q, q);
            let q_zxy = _mm_shuffle_ps::<0xd2>(q, q);
            let q2_yzx = _mm_shuffle_ps::<0xc9>(q2, q2);
            let q2_zxy = _mm_shuffle_ps::<0xd2>(q2, q2);

            let v9 = _mm_fmadd_ps(q_zxy, q2, _mm_mul_ps(q2_yzx, q_w));
            let v7 = _mm_fnmsub_ps(q2_zxy, q_zxy, _mm_fmsub_ps(q2_yzx, q_yzx, one));
            let v5 = _mm_fnmadd_ps(q_w, q2_zxy, _mm_mul_ps(q_yzx, q2));

            let r2 = _mm_blend_ps::<0x3>(v7, _mm_blend_ps::<0x2>(v9, v5));
            let r0 = _mm_blend_ps::<0x3>(v5, _mm_blend_ps::<0x2>(v7, v9));
            let r1 = _mm_blend_ps::<0x3>(v9, _mm_blend_ps::<0x2>(v5, v7));

            let c0 = _mm_mul_ps(r0, _mm_shuffle_ps::<0x00>(s, s));
            let c1 = _mm_mul_ps(r1, _mm_shuffle_ps::<0x55>(s, s));
            let c2 = _mm_mul_ps(r2, _mm_shuffle_ps::<0xaa>(s, s));

            let m0 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(2)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(1)), _mm_mul_ps(c0, _mm_set1_ps(*m))),
            );
            let m1 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(6)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(5)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(4)))),
            );
            let m2 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(10)),
                _mm_fmadd_ps(c1, _mm_set1_ps(*m.add(9)), _mm_mul_ps(c0, _mm_set1_ps(*m.add(8)))),
            );
            let m3 = _mm_fmadd_ps(
                c2,
                _mm_set1_ps(*m.add(14)),
                _mm_fmadd_ps(
                    c1,
                    _mm_set1_ps(*m.add(13)),
                    _mm_fmadd_ps(c0, _mm_set1_ps(*m.add(12)), t),
                ),
            );

            let t0 = _mm_unpacklo_ps(m0, m2);
            let t2 = _mm_unpackhi_ps(m0, m2);
            let t1 = _mm_unpacklo_ps(m1, m3);
            let t3 = _mm_unpackhi_ps(m1, m3);
            let row0 = _mm_unpacklo_ps(t0, t1);
            let row1 = _mm_unpackhi_ps(t0, t1);
            let row2 = _mm_unpacklo_ps(t2, t3);

            _mm_storeu_ps(out_slot as *mut f32, row0);
            _mm_storeu_ps(out_slot.add(16) as *mut f32, row1);
            _mm_storeu_ps(out_slot.add(32) as *mut f32, row2);
        }
    }
}

/// Replacement for `ANIM_BuildBoneSkinningMatricesEx` (`+0x4e333f0`, 2309 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_build_bone_skinning_matrices_ex(cfg: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let find_attach: unsafe extern "win64" fn(*const u8, i32, *mut i32) -> i32 =
            std::mem::transmute(base + ANIM_FIND_ATTACH_GROUP_FN_RVA);
        let eval_mat4: unsafe extern "win64" fn(*const u8, i32, *mut u8) =
            std::mem::transmute(base + ANIM_EVAL_BONE_MAT4_FALLBACK_FN_RVA);
        anim_build_bone_skinning_matrices_ex_simd(cfg, find_attach, eval_mat4);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cfg;
}

/// AVX2 7-bit vertical bit-sliced counter increment over 544 bytes (`17 × 32 B`)
/// maintaining `nonzero[+0x11f0] == b0 | b1 | b2 | b3 | b4 | b5 | b6`:
/// - Skips all 15 loads/stores whenever the 256-bit conflict-row chunk `m == 0`.
/// - When carry drops to 0 after plane `k < 6`, skips all upper planes `k+1..=6`
///   and updates `nonzero |= m` (provably bit-exact because any bit with `m == 1`
///   whose carry stopped at `<= k` flipped a 0->1 bit in `0..=k`, so its 7-bit
///   counter is strictly nonzero).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn task_bitsliced7_add_row_avx2(sched: *mut u8, row: *const u8) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256,
        _mm256_testz_si256, _mm256_xor_si256,
    };
    const STRIDE: usize = 0x220;
    unsafe {
        let mut off = 0usize;
        while off < STRIDE {
            let m = _mm256_loadu_si256(row.add(off) as *const __m256i);
            if _mm256_testz_si256(m, m) != 0 {
                off += 32;
                continue;
            }
            let p0 = sched.add(0x310 + off) as *mut __m256i;
            let b0 = _mm256_loadu_si256(p0);
            let s0 = _mm256_xor_si256(b0, m);
            let c0 = _mm256_and_si256(b0, m);
            _mm256_storeu_si256(p0, s0);
            if _mm256_testz_si256(c0, c0) != 0 {
                let pnz = sched.add(0x11f0 + off) as *mut __m256i;
                _mm256_storeu_si256(pnz, _mm256_or_si256(_mm256_loadu_si256(pnz), m));
                off += 32;
                continue;
            }

            let p1 = sched.add(0x530 + off) as *mut __m256i;
            let b1 = _mm256_loadu_si256(p1);
            let s1 = _mm256_xor_si256(b1, c0);
            let c1 = _mm256_and_si256(b1, c0);
            _mm256_storeu_si256(p1, s1);
            if _mm256_testz_si256(c1, c1) != 0 {
                let pnz = sched.add(0x11f0 + off) as *mut __m256i;
                _mm256_storeu_si256(pnz, _mm256_or_si256(_mm256_loadu_si256(pnz), m));
                off += 32;
                continue;
            }

            let mut nz = _mm256_or_si256(s0, s1);

            let p2 = sched.add(0x750 + off) as *mut __m256i;
            let b2 = _mm256_loadu_si256(p2);
            let s2 = _mm256_xor_si256(b2, c1);
            let c2 = _mm256_and_si256(b2, c1);
            _mm256_storeu_si256(p2, s2);
            nz = _mm256_or_si256(nz, s2);

            let p3 = sched.add(0x970 + off) as *mut __m256i;
            let b3 = _mm256_loadu_si256(p3);
            let s3 = _mm256_xor_si256(b3, c2);
            let c3 = _mm256_and_si256(b3, c2);
            _mm256_storeu_si256(p3, s3);
            nz = _mm256_or_si256(nz, s3);

            let p4 = sched.add(0xb90 + off) as *mut __m256i;
            let b4 = _mm256_loadu_si256(p4);
            let s4 = _mm256_xor_si256(b4, c3);
            let c4 = _mm256_and_si256(b4, c3);
            _mm256_storeu_si256(p4, s4);
            nz = _mm256_or_si256(nz, s4);

            let p5 = sched.add(0xdb0 + off) as *mut __m256i;
            let b5 = _mm256_loadu_si256(p5);
            let s5 = _mm256_xor_si256(b5, c4);
            let c5 = _mm256_and_si256(b5, c4);
            _mm256_storeu_si256(p5, s5);
            nz = _mm256_or_si256(nz, s5);

            let p6 = sched.add(0xfd0 + off) as *mut __m256i;
            let s6 = _mm256_xor_si256(_mm256_loadu_si256(p6), c5);
            _mm256_storeu_si256(p6, s6);
            nz = _mm256_or_si256(nz, s6);

            _mm256_storeu_si256(sched.add(0x11f0 + off) as *mut __m256i, nz);
            off += 32;
        }
    }
}

/// Fused AVX2 544-byte (`17 × 32 B`) mask refresh replacing the title's
/// `memcpy(0x1410, 0x11f0, 0x220)` + 34 unrolled XMM OR passes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn task_bitsliced_refresh_mask_avx2(sched: *mut u8) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256};
    unsafe {
        let mut off = 0usize;
        while off < 0x220 {
            let a = _mm256_loadu_si256(sched.add(0x11f0 + off) as *const __m256i);
            let b = _mm256_loadu_si256(sched.add(0x1630 + off) as *const __m256i);
            _mm256_storeu_si256(sched.add(0x1410 + off) as *mut __m256i, _mm256_or_si256(a, b));
            off += 32;
        }
        *sched.add(0x1850) = 0;
    }
}

/// Cold slow-path handler for `TASK_PropagateConflictGraph` when
/// `(*(task + 0xd8) & 6) == 2` (`+0x4e545fe..+0x4e546c2`), keeping the
/// 2,720-byte scratch buffer off the hot stack frame.
#[cold]
#[inline(never)]
unsafe fn task_propagate_flag2_cold(
    sched: *mut u8,
    task: *mut u8,
    fn_init: unsafe extern "win64" fn(*mut u8, *mut u8, u64),
    fn_exec: unsafe extern "win64" fn(*mut u8, u64, u32, u32),
    fn_done: unsafe extern "win64" fn(*mut u8),
) {
    // Original frame places `r14` at `rsp+0x28` (`8 mod 16`) so that
    // `r14+0x468`, `r14+0x678`, `r14+0x888` are all 16-byte aligned.
    #[repr(C, align(16))]
    struct Flag2Buf([u8; 0xab0]);
    let mut raw = std::mem::MaybeUninit::<Flag2Buf>::uninit();
    unsafe {
        let r14 = (raw.as_mut_ptr() as *mut u8).add(8);
        *(r14 as *mut u64) = 0x78;
        *(r14.add(0x08) as *mut *mut u8) = r14.add(0x10);
        *(r14.add(0x3d0) as *mut u64) = 0x78;
        *(r14.add(0x3d8) as *mut *mut u8) = r14.add(0x3e0);
        *(r14.add(0x458) as *mut u64) = 0x40;
        *(r14.add(0x460) as *mut *mut u8) = r14.add(0x468);
        *(r14.add(0x668) as *mut u64) = 0x40;
        *(r14.add(0x670) as *mut *mut u8) = r14.add(0x678);
        *(r14.add(0x878) as *mut u64) = 0x40;
        *(r14.add(0x880) as *mut *mut u8) = r14.add(0x888);
        *(r14.add(0xa88) as *mut u64) = 0;
        *(r14.add(0xa90) as *mut *mut u8) = sched;
        *r14.add(0xa98) = 0;

        fn_init(r14, task, 0);
        fn_exec(r14, 0, 7, 4);
        fn_done(r14);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn task_propagate_conflict_graph_avx2(
    sched: *mut u8,
    out_list: *mut u8,
    out_first: *mut *mut u8,
    min_prio: i32,
    want_cat: i32,
    notify_special: unsafe extern "win64" fn(*mut u8, *mut u8),
    fn_init: unsafe extern "win64" fn(*mut u8, *mut u8, u64),
    fn_exec: unsafe extern "win64" fn(*mut u8, u64, u32, u32),
    fn_done: unsafe extern "win64" fn(*mut u8),
) {
    unsafe {
        if !out_first.is_null() {
            *out_first = std::ptr::null_mut();
        }
        loop {
            let blocked = if *sched.add(0x1851) == 1 {
                if *sched.add(0x1850) == 1 {
                    task_bitsliced_refresh_mask_avx2(sched);
                }
                sched.add(0x1410) as *const u64
            } else {
                sched.add(0x11f0) as *const u64
            };

            let pending_count = *(sched.add(0x1a94) as *const u16);
            if pending_count == 0 {
                return;
            }
            let min_idx = *(sched.add(0x1a90) as *const u16) as usize;
            let max_idx = *(sched.add(0x1a92) as *const u16) as usize;

            let idx: usize = if pending_count < 2 && min_idx == max_idx {
                let word = *blocked.add(min_idx >> 6);
                let bit = 1u64 << (63 - (min_idx & 63));
                if (word & bit) != 0 {
                    return;
                }
                min_idx
            } else {
                let lo_w = min_idx >> 6;
                let hi_w = max_idx >> 6;
                if lo_w > hi_w {
                    return;
                }
                let pending = sched.add(0x1870) as *const u64;
                let mut found = usize::MAX;
                let mut w = lo_w;
                while w <= hi_w {
                    let avail = (!*blocked.add(w)) & *pending.add(w);
                    if avail != 0 {
                        found = (w << 6) | (avail.leading_zeros() as usize);
                        break;
                    }
                    w += 1;
                }
                if found == usize::MAX {
                    return;
                }
                found
            };

            let task_ptrs = *(sched.add(0x1ab0) as *const *const *mut u8);
            let task = *task_ptrs.add(idx);

            let mut prio = *sched.add(0x1b38);
            if (prio as i8) < 0 {
                prio = *task.add(0xc8);
            }
            *task.add(0x74) = prio;

            if !out_first.is_null()
                && (*out_first).is_null()
                && (prio as u32 as i32) >= min_prio
                && (*task.add(0x73) as u32 as i32) == want_cat
            {
                *out_first = task;
            } else {
                let n = *(out_list.add(4) as *const u32);
                *(out_list.add(4) as *mut u32) = n.wrapping_add(1);
                *(out_list.add(8 + (n as usize) * 8) as *mut *mut u8) = task.add(0x68);
            }

            let matrix_base = *(sched.add(0x1aa0) as *const *const u8);
            let row = matrix_base.add(idx * 0x220);
            task_bitsliced7_add_row_avx2(sched, row);

            *sched.add(0x1850) = 1;
            let pend_ptr = (sched.add(0x1870) as *mut u64).add(idx >> 6);
            let pend_word = *pend_ptr;
            let pend_bit = 1u64 << (63 - (idx & 63));
            if (pend_word & pend_bit) != 0 {
                *pend_ptr = pend_word & !pend_bit;
                let cnt_ptr = sched.add(0x1a94) as *mut u16;
                *cnt_ptr = (*cnt_ptr).wrapping_sub(1);
            }

            if *task.add(0xf8) == 1 {
                notify_special(sched, task);
            }
            if (*(task.add(0xd8) as *const u32) & 6) == 2 {
                task_propagate_flag2_cold(sched, task, fn_init, fn_exec, fn_done);
            }
        }
    }
}

/// Replacement for `TASK_PropagateConflictGraph` (`+0x4e53ef0`, 2007 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_task_propagate_conflict_graph(
    sched: *mut u8,
    out_list: *mut u8,
    out_first: *mut *mut u8,
    min_prio: i32,
    want_cat: i32,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let notify_special: unsafe extern "win64" fn(*mut u8, *mut u8) =
            std::mem::transmute(base + TASK_NOTIFY_SPECIAL_FN_RVA);
        let fn_init: unsafe extern "win64" fn(*mut u8, *mut u8, u64) =
            std::mem::transmute(base + TASK_FLAG2_INIT_FN_RVA);
        let fn_exec: unsafe extern "win64" fn(*mut u8, u64, u32, u32) =
            std::mem::transmute(base + TASK_FLAG2_EXEC_FN_RVA);
        let fn_done: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + TASK_FLAG2_DONE_FN_RVA);
        task_propagate_conflict_graph_avx2(
            sched,
            out_list,
            out_first,
            min_prio,
            want_cat,
            notify_special,
            fn_init,
            fn_exec,
            fn_done,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (sched, out_list, out_first, min_prio, want_cat);
}

/// AVX2 7-bit vertical bit-sliced counter decrement over 544 bytes (`17 × 32 B`)
/// for `TASK_ReleaseConflictBitSliced7` (`+0x4e53ad0`, 330 B, PURE LEAF).
///
/// Widens the title's 34 × 16-byte XMM full-subtractor loop to 17 × 32-byte
/// AVX2 `ymm` and skips all 15 loads/stores on any 256-bit zero mask chunk.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn task_release_conflict_bitsliced7_avx2(sched: *mut u8, task_idx: i16) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256,
        _mm256_testz_si256, _mm256_xor_si256,
    };
    unsafe {
        // Exact title index sign-extend `i16 -> i32 -> u32 -> usize` (`movsx rax, dx; mov eax, eax`).
        let idx = (task_idx as i32 as u32) as usize;
        let matrix_base = *(sched.add(0x1aa0) as *const *const u8);
        let row = matrix_base.add(idx * 0x220);

        let mut off = 0usize;
        while off < 0x220 {
            let m = _mm256_loadu_si256(row.add(off) as *const __m256i);
            if _mm256_testz_si256(m, m) != 0 {
                off += 32;
                continue;
            }
            // Plane 0: s0 = b0 ^ m; c = b0 & m (adding 0b1111111 mod 128 == subtracting 1)
            let p0 = sched.add(0x310 + off) as *mut __m256i;
            let b0 = _mm256_loadu_si256(p0);
            let s0 = _mm256_xor_si256(b0, m);
            let mut c = _mm256_and_si256(b0, m);
            _mm256_storeu_si256(p0, s0);
            let mut nz = s0;

            // Planes 1..5: full adder with `m` + carry `c`
            for plane_off in [0x530usize, 0x750, 0x970, 0xb90, 0xdb0] {
                let pk = sched.add(plane_off + off) as *mut __m256i;
                let bk = _mm256_loadu_si256(pk);
                let t = _mm256_xor_si256(bk, m);
                let g = _mm256_and_si256(bk, m);
                let sk = _mm256_xor_si256(t, c);
                c = _mm256_or_si256(_mm256_and_si256(t, c), g);
                _mm256_storeu_si256(pk, sk);
                nz = _mm256_or_si256(nz, sk);
            }

            // Plane 6: s6 = (b6 ^ c) ^ m
            let p6 = sched.add(0xfd0 + off) as *mut __m256i;
            let b6 = _mm256_loadu_si256(p6);
            let s6 = _mm256_xor_si256(_mm256_xor_si256(b6, c), m);
            _mm256_storeu_si256(p6, s6);
            nz = _mm256_or_si256(nz, s6);

            _mm256_storeu_si256(sched.add(0x11f0 + off) as *mut __m256i, nz);
            off += 32;
        }
        *sched.add(0x1850) = 1;
    }
}

/// Replacement for `TASK_ReleaseConflictBitSliced7` (`+0x4e53ad0`, 330 B, PURE LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_task_release_conflict_bitsliced7(sched: *mut u8, task_idx: i16) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        task_release_conflict_bitsliced7_avx2(sched, task_idx);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (sched, task_idx);
}

// ---------------------------------------------------------------------------
// 35. `ANIM_EvalLinearExpressionBatch` (`+0x5145290`, 736 B, PURE LEAF).
//
// Hot helper of `crExpressions` (`+0x5141100`): evaluates packed batches of
// four linear-expression op groups over a float channel buffer `*ctx`:
//   header at `batch + 0`: `[c0: u16, c1: u16, c2: u16, c3: u16]`
//   ops    at `batch + 8`: `(src: u16, w: u16, dst: u16)` × `(c0+c1+c2+c3)`
//   data   at `batch + 8 + 6*(c0+c1+c2+c3)`:
//     - `c0` × 12 B Vec3 deltas: `dst.xyz = src.xyz + w * delta.xyz`
//     - `c1` × 12 B Vec3 scales: `dst.xyz = src.xyz + w * (src.xyz * delta.xyz)`
//     - `c2` × 16 B target quats: `dst_q = src_q * nlerp(identity, sign(q.w)*q, w)`
//     - `c3` ×  4 B scalars:     `dst = src + w * k`
//
// Eliminates per-iteration `*ctx` and `c2` reloads in the hot quat loop,
// replaces 4× scalar `vbroadcastss` loads with 1× `vmovups` + 4× `vshufps`,
// replaces 2× microcoded `vhaddps` with `vshufps`+`vaddps`, streamlines 12B
// Vec3 loads from 5 insns to 3 insns (`vmovsd`+`vmovss`+`vmovlhps`), and
// prefetches upcoming channel slots.

pub const ANIM_EVAL_LINEAR_EXPR_BATCH_RVA: usize = 0x514_5290;
pub const ANIM_EVAL_LINEAR_EXPR_BATCH_PROLOGUE: &[u8] = &[
    0x41, 0x57, // push r15
    0x41, 0x56, // push r14
    0x41, 0x55, // push r13
    0x41, 0x54, // push r12
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x83, 0xec, 0x48, // sub rsp, 0x48
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
#[inline]
unsafe fn load_vec3_12b(p: *const f32) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let xy = _mm_castpd_ps(_mm_load_sd(p as *const f64));
        let z = _mm_load_ss(p.add(2));
        _mm_movelh_ps(xy, z)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
#[inline]
unsafe fn store_vec3_12b(dst: *mut f32, v: std::arch::x86_64::__m128) {
    use std::arch::x86_64::*;
    unsafe {
        _mm_store_sd(dst as *mut f64, _mm_castps_pd(v));
        _mm_store_ss(dst.add(2), _mm_movehl_ps(v, v));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn anim_eval_linear_expr_batch_avx(batch: *const u8, ctx: *const *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        let c0 = (batch as *const u16).read_unaligned() as usize;
        let c1 = (batch.add(2) as *const u16).read_unaligned() as usize;
        let c2 = (batch.add(4) as *const u16).read_unaligned() as usize;
        let c3 = (batch.add(6) as *const u16).read_unaligned() as usize;
        let total = c0 + c1 + c2 + c3;
        if total == 0 {
            return;
        }

        let base = *ctx;
        let mut ops = batch.add(8) as *const u16;
        let mut data = batch.add(8 + total * 6);

        // Group 0: Vec3 additive delta (12 B each): dst = delta * w + src
        for i in 0..c0 {
            if i + 2 < c0 {
                let pf_src = ops.add(6).read_unaligned() as usize;
                let pf_dst = ops.add(8).read_unaligned() as usize;
                _mm_prefetch(base.add(pf_src) as *const i8, _MM_HINT_T0);
                _mm_prefetch(base.add(pf_dst) as *const i8, _MM_HINT_T0);
            }
            let src_idx = ops.read_unaligned() as usize;
            let w_idx = ops.add(1).read_unaligned() as usize;
            let dst_idx = ops.add(2).read_unaligned() as usize;
            ops = ops.add(3);

            let src = load_vec3_12b(base.add(src_idx));
            let delta = load_vec3_12b(data as *const f32);
            data = data.add(12);
            let w = _mm_broadcast_ss(&*base.add(w_idx));
            let res = _mm_fmadd_ps(delta, w, src);
            store_vec3_12b(base.add(dst_idx), res);
        }

        // Group 1: Vec3 proportional scale-add (12 B each): dst = (delta * src) * w + src
        for i in 0..c1 {
            if i + 2 < c1 {
                let pf_src = ops.add(6).read_unaligned() as usize;
                let pf_dst = ops.add(8).read_unaligned() as usize;
                _mm_prefetch(base.add(pf_src) as *const i8, _MM_HINT_T0);
                _mm_prefetch(base.add(pf_dst) as *const i8, _MM_HINT_T0);
            }
            let src_idx = ops.read_unaligned() as usize;
            let w_idx = ops.add(1).read_unaligned() as usize;
            let dst_idx = ops.add(2).read_unaligned() as usize;
            ops = ops.add(3);

            let src = load_vec3_12b(base.add(src_idx));
            let delta = load_vec3_12b(data as *const f32);
            data = data.add(12);
            let w = _mm_broadcast_ss(&*base.add(w_idx));
            let scaled = _mm_mul_ps(delta, src);
            let res = _mm_fmadd_ps(scaled, w, src);
            store_vec3_12b(base.add(dst_idx), res);
        }

        // Group 2: Quaternion nlerp-delta product (16 B each, hottest loop):
        //   qf = q ^ sign(q.w)
        //   d  = fmsub(w, qf + [-0,-0,-0,-1], [-0,-0,-0,-1])
        //   dq = d * rsqrt_nr(dot(d, d))
        //   dst_q = src_q * dq
        if c2 != 0 {
            let sign_mask = _mm_set1_ps(-0.0f32);
            let ident_neg = _mm_set_ps(-1.0f32, -0.0f32, -0.0f32, -0.0f32);
            let neg_half = _mm_set1_ps(-0.5f32);
            for i in 0..c2 {
                if i + 2 < c2 {
                    let pf_src = ops.add(6).read_unaligned() as usize;
                    let pf_dst = ops.add(8).read_unaligned() as usize;
                    _mm_prefetch(base.add(pf_src) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(base.add(pf_dst) as *const i8, _MM_HINT_T0);
                }
                let src_idx = ops.read_unaligned() as usize;
                let w_idx = ops.add(1).read_unaligned() as usize;
                let dst_idx = ops.add(2).read_unaligned() as usize;
                ops = ops.add(3);

                let q = _mm_loadu_ps(data as *const f32);
                data = data.add(16);
                let w = _mm_broadcast_ss(&*base.add(w_idx));
                let src_q = _mm_loadu_ps(base.add(src_idx));

                let qw_sign = _mm_and_ps(_mm_shuffle_ps::<0xff>(q, q), sign_mask);
                let qf = _mm_xor_ps(q, qw_sign);
                let d = _mm_fmsub_ps(w, _mm_add_ps(qf, ident_neg), ident_neg);

                // Bit-exact (sq0+sq1)+(sq2+sq3) horizontal sum without microcoded `vhaddps`.
                let sq = _mm_mul_ps(d, d);
                let s01_23 = _mm_add_ps(sq, _mm_shuffle_ps::<0xb1>(sq, sq));
                let dot = _mm_add_ps(s01_23, _mm_shuffle_ps::<0x4e>(s01_23, s01_23));

                let r = _mm_rsqrt_ps(dot);
                let dr2 = _mm_mul_ps(_mm_mul_ps(r, r), dot);
                let nr = _mm_fmsub_ps(neg_half, dr2, neg_half);
                let inv_len = _mm_fmadd_ps(nr, r, r);

                let dq = _mm_mul_ps(inv_len, d);
                let ndq = _mm_xor_ps(dq, sign_mask);

                let sx = _mm_shuffle_ps::<0x00>(src_q, src_q);
                let sy = _mm_shuffle_ps::<0x55>(src_q, src_q);
                let sz = _mm_shuffle_ps::<0xaa>(src_q, src_q);
                let sw = _mm_shuffle_ps::<0xff>(src_q, src_q);

                let acc0 = _mm_mul_ps(dq, sw);
                let b_x = _mm_blend_ps::<0x0a>(ndq, dq);
                let p_x = _mm_shuffle_ps::<0x1b>(b_x, b_x);
                let acc1 = _mm_fmadd_ps(sx, p_x, acc0);

                let p_y = _mm_castpd_ps(_mm_shuffle_pd::<0x01>(_mm_castps_pd(dq), _mm_castps_pd(ndq)));
                let acc2 = _mm_fmadd_ps(sy, p_y, acc1);

                let b_z = _mm_blend_ps::<0x09>(ndq, dq);
                let p_z = _mm_shuffle_ps::<0xb1>(b_z, b_z);
                let out = _mm_fmadd_ps(sz, p_z, acc2);

                _mm_storeu_ps(base.add(dst_idx), out);
            }
        }

        // Group 3: Scalar FMA (4 B each): dst = k * w + src
        let scalars = data as *const f32;
        for i in 0..c3 {
            let src_idx = ops.read_unaligned() as usize;
            let w_idx = ops.add(1).read_unaligned() as usize;
            let dst_idx = ops.add(2).read_unaligned() as usize;
            ops = ops.add(3);

            let k = _mm_load_ss(scalars.add(i));
            let w = _mm_load_ss(base.add(w_idx));
            let src = _mm_load_ss(base.add(src_idx));
            let res = _mm_fmadd_ss(k, w, src);
            _mm_store_ss(base.add(dst_idx), res);
        }
    }
}

/// Replacement for `ANIM_EvalLinearExpressionBatch` (`+0x5145290`, 736 B, PURE LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_anim_eval_linear_expr_batch(batch: *const u8, ctx: *const *mut f32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        anim_eval_linear_expr_batch_avx(batch, ctx);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (batch, ctx);
}

// ---------------------------------------------------------------------------
// 36. `COMP_FindExtensionByTypeId` (`+0x50705d0`, 60 B, PURE LEAF).
//
// Bitmask-gated linear pointer-array search (`arr[i]->id_at_0x10 == type_id`).
// 573/576 hits in Drop5 stalled on un-prefetched pointer chasing; priming the
// first 8 pointers and prefetching `i + 8` ahead overlaps L3/DRAM misses.

pub const COMP_FIND_EXTENSION_BY_TYPE_ID_RVA: usize = 0x507_05d0;
pub const COMP_FIND_EXTENSION_BY_TYPE_ID_PROLOGUE: &[u8] = &[
    0x48, 0x8b, 0x41, 0x10, // mov rax, qword ptr [rcx + 0x10]
    0x41, 0xb8, 0x01, 0x00, 0x00, 0x00, // mov r8d, 1
    0xc4, 0x42, 0xe9, 0xf7, 0xc0, // shlx r8, r8, rdx
];

#[inline]
unsafe fn comp_find_extension_by_type_id_inner(container: *const u8, type_id: u32) -> *mut u8 {
    unsafe {
        // Matches 64-bit `shlx r8, r8, rdx` (masks shift by 63) + `shr rax, 31` + `test r8d, eax`.
        let bits = (*(container.add(0x10) as *const u64) >> 31) as u32;
        let mask = (1u64 << (type_id & 63)) as u32;
        if (bits & mask) == 0 {
            return std::ptr::null_mut();
        }
        let count = *(container.add(0x04) as *const u32) as usize;
        if count == 0 {
            return std::ptr::null_mut();
        }
        let arr = *(container.add(0x08) as *const *const *mut u8);

        // Fast-check index 0 before priming prefetches so 1-element lists and
        // immediate hits skip the prime loop (36% of samples in Pass-3 perf).
        let obj0 = *arr;
        if *(obj0.add(0x10) as *const u32) == type_id {
            return obj0;
        }
        if count == 1 {
            return std::ptr::null_mut();
        }

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let prime = count.min(5);
            for p in 1..prime {
                _mm_prefetch((*arr.add(p)).cast::<i8>(), _MM_HINT_T0);
            }
            for i in 1..count {
                if i + 4 < count {
                    _mm_prefetch((*arr.add(i + 4)).cast::<i8>(), _MM_HINT_T0);
                }
                let obj = *arr.add(i);
                if *(obj.add(0x10) as *const u32) == type_id {
                    return obj;
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for i in 1..count {
                let obj = *arr.add(i);
                if *(obj.add(0x10) as *const u32) == type_id {
                    return obj;
                }
            }
        }
        std::ptr::null_mut()
    }
}

/// Replacement for `COMP_FindExtensionByTypeId` (`+0x50705d0`, 60 B, PURE LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_comp_find_extension_by_type_id(container: *const u8, type_id: u32) -> *mut u8 {
    unsafe { comp_find_extension_by_type_id_inner(container, type_id) }
}

// ---------------------------------------------------------------------------
// 37. `TASK_DeduplicateAndMergeFlags32` (`+0x50a1190`, 207 B, PURE LEAF).
//
// Original executes an O(N^2) nested scan over 32-byte entries (`arr = *(list+0x28)`,
// `n = *(list+0x24)`), reloading both `arr` and `key` on every inner iteration,
// OR-ing 4 flag fields (`+0x12 u16`, `+0x14 u32`, `+0x1c u16`, `+0x1e u16 & 0x1f`)
// from duplicate entries with `*(i16*)(ptr + 0x14) < 0` into the first occurrence
// and zeroing duplicate `+0x08` pointers.
//
// Replaced with a bit-exact O(N) stack-allocated open-addressed hash table for
// `24 <= n <= 1024` (zero heap allocation) and a hoisted-register fast path for
// small/huge counts.

pub const TASK_DEDUPLICATE_MERGE_FLAGS32_RVA: usize = 0x50a_1190;
pub const TASK_DEDUPLICATE_MERGE_FLAGS32_PROLOGUE: &[u8] = &[
    0x56, // push rsi
    0x57, // push rdi
    0x53, // push rbx
    0x44, 0x8b, 0x49, 0x24, // mov r9d, dword ptr [rcx + 0x24]
    0x41, 0x83, 0xf9, 0x02, // cmp r9d, 2
    0x0f, 0x82, 0xba, 0x00, 0x00, 0x00, // jb +0xba
];

#[inline(always)]
unsafe fn merge_entry32_flags(dst: *mut u8, src: *mut u8) {
    unsafe {
        *(dst.add(0x12) as *mut u16) |= *(src.add(0x12) as *const u16);
        *(dst.add(0x14) as *mut u32) |= *(src.add(0x14) as *const u32);
        *(dst.add(0x1c) as *mut u16) |= *(src.add(0x1c) as *const u16);
        *(dst.add(0x1e) as *mut u16) |= *(src.add(0x1e) as *const u16) & 0x1f;
        *(src.add(0x08) as *mut u64) = 0;
    }
}

#[inline(never)]
unsafe fn task_dedup_hash_pass<const CAP: usize>(arr: *mut u8, n: usize) {
    debug_assert!(CAP.is_power_of_two());
    let mask = CAP - 1;
    let shift = 64 - CAP.trailing_zeros();
    let mut keys = [0u64; CAP];
    let mut first_idx = [std::mem::MaybeUninit::<u16>::uninit(); CAP];

    unsafe {
        for i in 0..n {
            let entry = arr.add(i << 5);
            let ptr = *(entry.add(0x08) as *const u64);
            if ptr == 0 {
                continue;
            }
            let mut slot = ((ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> shift) as usize;
            loop {
                let k = *keys.get_unchecked(slot);
                if k == ptr {
                    let idx = (*first_idx.get_unchecked(slot)).assume_init() as usize;
                    let dst = arr.add(idx << 5);
                    merge_entry32_flags(dst, entry);
                    break;
                }
                if k == 0 {
                    // Never dereference `arr[n - 1].ptr + 0x14` on a miss (matches original `0..n-1` outer loop).
                    if i + 1 < n && *((ptr as *const u8).add(0x14) as *const i16) < 0 {
                        *keys.get_unchecked_mut(slot) = ptr;
                        first_idx.get_unchecked_mut(slot).write(i as u16);
                    }
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }
}

#[inline]
unsafe fn task_dedup_nested_hoisted(arr: *mut u8, n: usize) {
    unsafe {
        for i in 0..(n - 1) {
            let dst = arr.add(i << 5);
            let ptr = *(dst.add(0x08) as *const u64);
            if ptr == 0 || *((ptr as *const u8).add(0x14) as *const i16) >= 0 {
                continue;
            }
            let mut cur = dst.add(32);
            let end = arr.add(n << 5);
            while cur < end {
                if *(cur.add(0x08) as *const u64) == ptr {
                    merge_entry32_flags(dst, cur);
                }
                cur = cur.add(32);
            }
        }
    }
}

unsafe fn task_deduplicate_merge_flags32_inner(list: *mut u8) {
    unsafe {
        let n = *(list.add(0x24) as *const u32) as usize;
        if n < 2 {
            return;
        }
        let arr = *(list.add(0x28) as *const *mut u8);
        if n < 24 {
            task_dedup_nested_hoisted(arr, n);
        } else if n <= 256 {
            task_dedup_hash_pass::<512>(arr, n);
        } else if n <= 1024 {
            task_dedup_hash_pass::<2048>(arr, n);
        } else {
            task_dedup_nested_hoisted(arr, n);
        }
    }
}

/// Replacement for `TASK_DeduplicateAndMergeFlags32` (`+0x50a1190`, 207 B, PURE LEAF).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_task_deduplicate_merge_flags32(list: *mut u8) {
    unsafe { task_deduplicate_merge_flags32_inner(list) }
}

// ---------------------------------------------------------------------------
// 38. `LIGHT_BuildLightDescFromPool` (`+0x4e50940`, 792 B).
//
// Builds a light descriptor from SoA light-pool arrays. Original makes 5–6
// out-of-line calls (including 1-insn setters `+0x4e50c60`/`+0x4e50cb0`,
// struct store `+0x4e50c70`, octahedral decode `+0x4e50d50`, and dual-normalize
// `+0x4e50cc0` with 6× microcoded `vhaddps`) across a 200-byte stack frame.
// Inlines all 5 helpers with AVX+FMA+F16C and zero `vhaddps`, calling only the
// spotlight cone helper `+0x4e50e20` when `light_type == 2`.

pub const LIGHT_BUILD_DESC_FROM_POOL_RVA: usize = 0x4e5_0940;
pub const LIGHT_BUILD_DESC_FROM_POOL_PROLOGUE: &[u8] = &[
    0x41, 0x57, // push r15
    0x41, 0x56, // push r14
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00, // sub rsp, 0xc8
];
const LIGHT_POOL_GLOBALS_RVA: usize = 0x898_1f90;
const LIGHT_SET_SPOT_CONE_RVA: usize = 0x4e5_0e20;

type LightSetSpotConeFn = unsafe extern "win64" fn(*mut u8, f32, f32, f32);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
#[inline]
unsafe fn load_vec3_12b_dup0(p: *const f32) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let xy = _mm_castpd_ps(_mm_load_sd(p as *const f64));
        let z = _mm_load_ss(p.add(2));
        let xyz0 = _mm_movelh_ps(xy, z);
        _mm_insert_ps::<0x30>(xyz0, xy)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma")]
#[inline]
unsafe fn normalize_vec3_rsqrt(v: std::arch::x86_64::__m128, zero: std::arch::x86_64::__m128, neg_half: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let sq = _mm_blend_ps::<0x08>(_mm_mul_ps(v, v), zero);
    let s01_20 = _mm_add_ps(sq, _mm_shuffle_ps::<0xb1>(sq, sq));
    let dot = _mm_add_ps(s01_20, _mm_shuffle_ps::<0x4e>(s01_20, s01_20));
    let r = _mm_rsqrt_ps(dot);
    let dr2 = _mm_mul_ps(_mm_mul_ps(r, r), dot);
    let nr = _mm_fmsub_ps(neg_half, dr2, neg_half);
    let inv = _mm_fmadd_ps(nr, r, r);
    let pos = _mm_cmplt_ps(zero, dot);
    _mm_and_ps(pos, _mm_mul_ps(inv, v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn light_build_desc_from_pool_avx(
    extra: *const u8,
    base_pool: *const u8,
    idx: u32,
    use_alt: u8,
    out_light: *mut u8,
    intensity_scale: f32,
    flag_rad: u8,
    g_base: *const u8,
    spot_fn: LightSetSpotConeFn,
) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let i = idx as usize;
        let rad_flag_scale = if flag_rad != 0 { *(g_base.add(0x44) as *const f32) } else { 1.0f32 };
        let force_emit = *(g_base.add(0x48) as *const f32);
        let mut rad_mult = *(g_base.add(0x40) as *const f32);

        let (inten_mult, c_scale, c_bias) = if use_alt == 0 {
            (
                *(g_base.add(0x0c) as *const f32),
                _mm_loadu_ps(g_base as *const f32),
                _mm_loadu_ps(g_base.add(0x20) as *const f32),
            )
        } else {
            let flags_arr = *(base_pool.add(0x40) as *const *const u32);
            let code = (*flags_arr.add(i) >> 22) & 7;
            let f4 = if code <= 5 {
                *(g_base.add(0x54 + (code as usize) * 4) as *const f32)
            } else {
                1.0f32
            };
            rad_mult *= f4;
            (
                *(g_base.add(0x1c) as *const f32),
                _mm_loadu_ps(g_base.add(0x10) as *const f32),
                _mm_loadu_ps(g_base.add(0x30) as *const f32),
            )
        };

        let color_arr = *(base_pool.add(0x10) as *const *const u32);
        let inten_arr = *(base_pool.add(0x20) as *const *const f32);
        let pos_arr = *(base_pool as *const *const f32);
        let type_arr = *(base_pool.add(0x90) as *const *const u8);

        let c_rgba = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*color_arr.add(i) as i32)));
        let inv_255 = _mm_set1_ps(f32::from_bits(0x3b80_8081));
        let color = _mm_fmadd_ps(c_rgba, _mm_mul_ps(c_scale, inv_255), c_bias);
        let intensity = (inten_mult * intensity_scale) * *inten_arr.add(i);
        let pos = load_vec3_12b_dup0(pos_arr.add(i * 3));
        let light_type = u32::from(*type_arr.add(i));

        // Inlined `+0x4e50c70` + `*(out_light + 0x7c) = 0u64` (4-byte aligned offset)
        _mm_storeu_ps(out_light as *mut f32, pos);
        _mm_storeu_ps(out_light.add(0x10) as *mut f32, color);
        *(out_light.add(0x44) as *mut f32) = intensity;
        *(out_light.add(0x74) as *mut u32) = 0;
        std::ptr::write_unaligned(out_light.add(0x7c) as *mut u64, 0);
        *(out_light.add(0x84) as *mut u32) = light_type;

        if force_emit == 0.0f32 && 0.0f32 >= intensity {
            return 0.0f32;
        }

        let dir_arr = *(extra as *const *const f32);
        let dir = load_vec3_12b_dup0(dir_arr.add(i * 3));
        let tang_packed = if u32::from(*(extra.add(0x68) as *const u16)) > idx {
            *(*(extra.add(0x60) as *const *const u32)).add(i)
        } else {
            0u32
        };

        // Inlined `+0x4e50d50` (octahedral FP16x2 -> unit Vec3)
        let zero = _mm_setzero_ps();
        let neg_half = _mm_set1_ps(-0.5f32);
        let sign_mask = _mm_set1_ps(-0.0f32);
        let f16 = _mm_cvtph_ps(_mm_cvtsi32_si128(tang_packed as i32));
        let e = _mm_fmadd_ps(_mm_set1_ps(2.0f32), f16, _mm_set1_ps(-1.0f32));
        let abs_e = _mm_and_ps(e, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)));
        let abs_sum = _mm_add_ss(abs_e, _mm_shuffle_ps::<0xf5>(abs_e, abs_e));
        let z = _mm_sub_ss(_mm_set_ss(1.0f32), abs_sum);
        let v = _mm_insert_ps::<0x20>(_mm_shuffle_ps::<0x24>(e, e), z);
        let z_s = _mm_cvtss_f32(z);
        let t = if 0.0f32 < z_s {
            0.0f32
        } else if -1.0f32 > z_s {
            1.0f32
        } else {
            -z_s
        };
        let t_vec = _mm_set1_ps(t);
        let adj = _mm_blendv_ps(t_vec, _mm_xor_ps(t_vec, sign_mask), _mm_cmple_ps(zero, e));
        let adj_xy = _mm_insert_ps::<0x34>(adj, adj);
        let tang_raw = _mm_add_ps(adj_xy, v);

        // Inlined `+0x4e50c60` (radius) & `+0x4e50cc0` (normalize dir & tangent)
        let rad_arr = *(extra.add(0x10) as *const *const f32);
        *(out_light.add(0x40) as *mut f32) = (rad_mult * rad_flag_scale) * *rad_arr.add(i);

        let dir_n = normalize_vec3_rsqrt(dir, zero, neg_half);
        let tang_n = normalize_vec3_rsqrt(tang_raw, zero, neg_half);
        _mm_storeu_ps(out_light.add(0x20) as *mut f32, dir_n);
        _mm_storeu_ps(out_light.add(0x30) as *mut f32, tang_n);

        match light_type {
            2 => {
                let inner_arr = *(extra.add(0x40) as *const *const u8);
                let outer_arr = *(extra.add(0x50) as *const *const u8);
                let k = f32::from_bits(0x3f34_b4b5);
                let inner = f32::from(*inner_arr.add(i)) * k;
                let outer = f32::from(*outer_arr.add(i)) * k;
                spot_fn(out_light, inner, outer, 1.0f32);
            }
            4 => {
                let cap_arr = *(extra.add(0x50) as *const *const u8);
                *(out_light.add(0x70) as *mut f32) = f32::from(*cap_arr.add(i)) * f32::from_bits(0x3f0c_8c8d);
            }
            0x20 => {
                let w_arr = *(extra.add(0x40) as *const *const u8);
                let h_arr = *(extra.add(0x50) as *const *const u8);
                let k = f32::from_bits(0x3e00_8081);
                *(out_light.add(0x6c) as *mut f32) = f32::from(*w_arr.add(i)) * k;
                *(out_light.add(0x70) as *mut f32) = f32::from(*h_arr.add(i)) * k;
            }
            _ => {}
        }

        let f = *(out_light.add(0x7c) as *const u32);
        *(out_light.add(0x7c) as *mut u32) = (f & 0xffff_dffc) | 0x2000;
        intensity
    }
}

/// Replacement for `LIGHT_BuildLightDescFromPool` (`+0x4e50940`, 792 B).
#[cfg_attr(not(windows), allow(dead_code))]
extern "win64" fn recomp_light_build_desc_from_pool(
    extra: *const u8,
    base_pool: *const u8,
    idx: u32,
    use_alt: u8,
    out_light: *mut u8,
    intensity_scale: f32,
    flag_rad: u8,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let g_base = (base + LIGHT_POOL_GLOBALS_RVA) as *const u8;
        let spot_fn: LightSetSpotConeFn = std::mem::transmute(base + LIGHT_SET_SPOT_CONE_RVA);
        light_build_desc_from_pool_avx(
            extra,
            base_pool,
            idx,
            use_alt,
            out_light,
            intensity_scale,
            flag_rad,
            g_base,
            spot_fn,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (extra, base_pool, idx, use_alt, out_light, intensity_scale, flag_rad);
        0.0
    }
}

/// Image RVA of `OCCL_ProjectBoxSilhouette` (`0x144e94350 - 0x140000000`).
pub const OCCL_PROJECT_BOX_SILHOUETTE_RVA: usize = 0x4e9_4350;
pub(crate) const OCCL_PROJECT_BOX_SILHOUETTE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x81, 0xec, 0xf8, 0x02, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x9c, 0x24,
];

const OCCL_SIL_TABLE_RVA: usize = 0x668_0960;
const OCCL_FACE_VERTS_RVA: usize = 0x668_0c40;

/// Image RVA of `PHYS_ComputeBoundCompositeAabb` (`0x145383290 - 0x140000000`).
pub const PHYS_COMPUTE_BOUND_COMPOSITE_AABB_RVA: usize = 0x538_3290;
pub(crate) const PHYS_COMPUTE_BOUND_COMPOSITE_AABB_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48,
    0x81, 0xec, 0x30, 0x02, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24, 0x20,
];

const PHYS_BOUND_FALLBACK_AABB_RVA: usize = 0x56d_1890;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AlignedVec4([f32; 4]);

/// Inline Sutherland-Hodgman frustum-plane clipper replacing all 5 pure-leaf
/// game clippers (`+0x4e94ab0` left, `+0x4e94ba0` right, `+0x4e94cc0` top,
/// `+0x4e94db0` bottom, `+0x4e94ed0` near — `0.29%` CPU combined):
/// - `PLANE == 0`: Left   (`d = v.x`)
/// - `PLANE == 1`: Right  (`d = 64.0 * v.w - v.x`, `param = 64.0`)
/// - `PLANE == 2`: Top    (`d = v.y`)
/// - `PLANE == 3`: Bottom (`d = 36.0 * v.w - v.y`, `param = 36.0`)
/// - `PLANE == 4`: Near   (`d = v.z - near_z`, `param = near_z`)
///
/// Matches the game binary's exact `vrcpps` + 1-step FMA Newton-Raphson
/// intersection formula, sign-bit inside predicate, and 12-vertex cap without
/// Win64 call overhead, XMM6 stack spills, or per-vertex pointer reloads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occl_clip_poly_plane_avx2<const PLANE: u8>(
    src: *const AlignedVec4,
    dst: *mut AlignedVec4,
    count: i32,
    param: core::arch::x86_64::__m128,
) -> i32 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn signed_dist<const P: u8>(v: __m128, param: __m128) -> __m128 {
        match P {
            0 => _mm_shuffle_ps::<0x00>(v, v),
            1 => _mm_fmsub_ps(param, _mm_shuffle_ps::<0xff>(v, v), _mm_shuffle_ps::<0x00>(v, v)),
            2 => _mm_shuffle_ps::<0x55>(v, v),
            3 => _mm_fmsub_ps(param, _mm_shuffle_ps::<0xff>(v, v), _mm_shuffle_ps::<0x55>(v, v)),
            _ => _mm_sub_ps(_mm_shuffle_ps::<0xaa>(v, v), param),
        }
    }

    if count <= 0 {
        return 0;
    }
    let n = count as usize;
    let one = _mm_set1_ps(1.0f32);
    unsafe {
        let mut prev_v = _mm_load_ps((*src.add(n - 1)).0.as_ptr());
        let mut prev_d = signed_dist::<PLANE>(prev_v, param);
        let mut prev_in = _mm_movemask_ps(prev_d) == 0;
        let mut out = 0usize;

        for i in 0..n {
            let cur_v = _mm_load_ps((*src.add(i)).0.as_ptr());
            let cur_d = signed_dist::<PLANE>(cur_v, param);
            let cur_in = _mm_movemask_ps(cur_d) == 0;

            if out < 12 && prev_in != cur_in {
                let num = _mm_fnmadd_ps(cur_v, prev_d, _mm_mul_ps(prev_v, cur_d));
                let den = _mm_sub_ps(cur_d, prev_d);
                let r0 = _mm_rcp_ps(den);
                let err = _mm_fmsub_ps(r0, den, one);
                let inv = _mm_fnmadd_ps(err, r0, r0);
                _mm_store_ps((*dst.add(out)).0.as_mut_ptr(), _mm_mul_ps(num, inv));
                out += 1;
            }
            if cur_in && out < 12 {
                _mm_store_ps((*dst.add(out)).0.as_mut_ptr(), cur_v);
                out += 1;
            }
            prev_v = cur_v;
            prev_d = cur_d;
            prev_in = cur_in;
        }
        out as i32
    }
}

/// Inner helper for `OCCL_ProjectBoxSilhouette` (`+0x4e94350`, 1,884 B):
/// eliminates the original's per-vertex aliasing reloads/stores of `out_min`,
/// `out_max`, `out_count`, and `out_verts[i]`, inlines all 5 Sutherland-Hodgman
/// frustum clippers (`+0x4e94ab0`..`+0x4e94ed0`), removes dead stack zeroing,
/// and batches 4-wide `vdivps` reciprocals for perspective projection.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn occl_project_box_silhouette_avx2(
    mat: *const [f32; 4],
    box_verts: *const [f32; 4],
    packed_code: u16,
    depth_scale: *const [f32; 4],
    near_z: f32,
    out_min: *mut [f32; 4],
    out_max: *mut [f32; 4],
    out_min_z: *mut [f32; 4],
    out_verts: *mut [f32; 4],
    out_count: *mut i32,
    sil_table: *const u8,
    face_verts: *const u8,
) -> u8 {
    use core::arch::x86_64::*;

    unsafe {
        let sil_idx = usize::from(packed_code & 0xff);
        let n_verts = usize::from(packed_code >> 8);
        let row = sil_table.add(sil_idx * 17);
        let n_front_faces = usize::from(row.add(7).read());
        let v_center = usize::from(row.add(11).read());

        let m0 = _mm_load_ps(mat.cast());
        let m1 = _mm_load_ps(mat.add(1).cast());
        let m2 = _mm_load_ps(mat.add(2).cast());
        let m3 = _mm_load_ps(mat.add(3).cast());
        let d_scale = _mm_load_ps(depth_scale.cast());
        let sign_mask = _mm_set1_ps(-0.0f32);
        let bounds_mul = _mm_setr_ps(0.0, 64.0, 0.0, 36.0);
        let near_ss = _mm_set_ss(near_z);

        let mut transformed = std::mem::MaybeUninit::<[AlignedVec4; 8]>::uninit();
        let mut codes = [0u32; 8];
        let mut poly_a = std::mem::MaybeUninit::<[AlignedVec4; 12]>::uninit();
        let mut poly_b = std::mem::MaybeUninit::<[AlignedVec4; 12]>::uninit();
        let transformed_ptr = transformed.as_mut_ptr().cast::<AlignedVec4>();
        let poly_a_ptr = poly_a.as_mut_ptr().cast::<AlignedVec4>();
        let poly_b_ptr = poly_b.as_mut_ptr().cast::<AlignedVec4>();

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn xform_and_code(
            v_ptr: *const f32,
            m0: __m128,
            m1: __m128,
            m2: __m128,
            m3: __m128,
            sign_mask: __m128,
            bounds_mul: __m128,
            near_ss: __m128,
        ) -> (__m128, u32) {
            unsafe {
                let vx = _mm_broadcast_ss(&*v_ptr);
                let vy = _mm_broadcast_ss(&*v_ptr.add(1));
                let vz = _mm_broadcast_ss(&*v_ptr.add(2));
                let p = _mm_fmadd_ps(m2, vz, _mm_fmadd_ps(m1, vy, _mm_fmadd_ps(m0, vx, m3)));
                let w_splat = _mm_shuffle_ps(p, p, 0xff);
                let w_lim = _mm_mul_ps(w_splat, bounds_mul);
                let neg_p = _mm_xor_ps(p, sign_mask);
                let test_xy = _mm_unpacklo_ps(neg_p, p);
                let xy_code = _mm_movemask_ps(_mm_cmple_ps(w_lim, test_xy)) as u32;
                let z_lo = _mm_shuffle_ps(p, p, 0xaa);
                let near_bit = u32::from(_mm_ucomige_ss(near_ss, z_lo) != 0) << 4;
                (p, xy_code | near_bit)
            }
        }

        let (p_center, code_center) = xform_and_code(
            box_verts.add(v_center).cast(),
            m0,
            m1,
            m2,
            m3,
            sign_mask,
            bounds_mul,
            near_ss,
        );
        _mm_store_ps((*transformed_ptr.add(v_center)).0.as_mut_ptr(), p_center);
        codes[v_center] = code_center;

        let z_center_scaled = _mm_mul_ps(d_scale, _mm_shuffle_ps(p_center, p_center, 0xaa));
        let mut min_depth = _mm_cvtss_f32(_mm_shuffle_ps(z_center_scaled, z_center_scaled, 0xaa));
        let mut min_depth_code = code_center;

        let (start_i, mut and_mask, mut or_mask) = if n_front_faces == 3 {
            (0usize, u32::MAX, 0u32)
        } else {
            _mm_store_ps((*poly_a_ptr).0.as_mut_ptr(), p_center);
            (1usize, code_center, code_center)
        };

        for i in start_i..n_verts {
            let vi = usize::from(row.add(1 + i).read());
            let (p, code) = xform_and_code(
                box_verts.add(vi).cast(),
                m0,
                m1,
                m2,
                m3,
                sign_mask,
                bounds_mul,
                near_ss,
            );
            _mm_store_ps((*transformed_ptr.add(vi)).0.as_mut_ptr(), p);
            _mm_store_ps((*poly_a_ptr.add(i)).0.as_mut_ptr(), p);
            codes[vi] = code;
            and_mask &= code;
            or_mask |= code;

            let sz = _mm_mul_ps(_mm_shuffle_ps(p, p, 0xaa), d_scale);
            let z_val = _mm_cvtss_f32(_mm_shuffle_ps(sz, sz, 0xaa));
            if z_val < min_depth {
                min_depth = z_val;
                min_depth_code = code;
            }
        }

        if and_mask != 0 {
            out_count.write(0);
            _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
            return u8::from((and_mask & 0x0f) == 0);
        }

        let mut src_ptr: *mut AlignedVec4 = poly_a_ptr;
        let mut dst_ptr: *mut AlignedVec4 = poly_b_ptr;
        let mut count: i32 = n_verts as i32;
        let near_4 = _mm_set1_ps(near_z);
        let lim_x4 = _mm_set1_ps(64.0f32);
        let lim_y4 = _mm_set1_ps(36.0f32);

        if or_mask != 0 {
            if (or_mask & 0x10) != 0 {
                count = occl_clip_poly_plane_avx2::<4>(src_ptr, dst_ptr, count, near_4);
                std::mem::swap(&mut src_ptr, &mut dst_ptr);
                if count < 3 {
                    out_count.write(0);
                    _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
                    return 1;
                }
            }
            if (or_mask & 0x01) != 0 {
                count = occl_clip_poly_plane_avx2::<0>(src_ptr, dst_ptr, count, near_4);
                std::mem::swap(&mut src_ptr, &mut dst_ptr);
                if count < 3 {
                    out_count.write(0);
                    _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
                    return 1;
                }
            }
            if (or_mask & 0x02) != 0 {
                count = occl_clip_poly_plane_avx2::<1>(src_ptr, dst_ptr, count, lim_x4);
                std::mem::swap(&mut src_ptr, &mut dst_ptr);
                if count < 3 {
                    out_count.write(0);
                    _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
                    return 1;
                }
            }
            if (or_mask & 0x04) != 0 {
                count = occl_clip_poly_plane_avx2::<2>(src_ptr, dst_ptr, count, near_4);
                std::mem::swap(&mut src_ptr, &mut dst_ptr);
                if count < 3 {
                    out_count.write(0);
                    _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
                    return 1;
                }
            }
            if (or_mask & 0x08) != 0 {
                count = occl_clip_poly_plane_avx2::<3>(src_ptr, dst_ptr, count, lim_y4);
                std::mem::swap(&mut src_ptr, &mut dst_ptr);
                if count < 3 {
                    out_count.write(0);
                    _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
                    return 1;
                }
            }
        }

        out_count.write(count);
        let one_ps = _mm_set1_ps(1.0f32);
        let n_out = count.max(0) as usize;

        let mut min_v = _mm_setzero_ps();
        if n_out > 0 {
            let mut max_v = _mm_setzero_ps();
            let mut i = 0usize;
            while i + 4 <= n_out {
                let v0 = _mm_load_ps((*src_ptr.add(i)).0.as_ptr());
                let v1 = _mm_load_ps((*src_ptr.add(i + 1)).0.as_ptr());
                let v2 = _mm_load_ps((*src_ptr.add(i + 2)).0.as_ptr());
                let v3 = _mm_load_ps((*src_ptr.add(i + 3)).0.as_ptr());
                let w01 = _mm_unpackhi_ps(v0, v1);
                let w23 = _mm_unpackhi_ps(v2, v3);
                let w0123 = _mm_movehl_ps(w23, w01);
                let inv_w = _mm_div_ps(one_ps, w0123);
                let p0 = _mm_blend_ps::<0x4>(
                    _mm_mul_ps(_mm_shuffle_ps::<0x00>(inv_w, inv_w), v0),
                    _mm_mul_ps(v0, d_scale),
                );
                let p1 = _mm_blend_ps::<0x4>(
                    _mm_mul_ps(_mm_shuffle_ps::<0x55>(inv_w, inv_w), v1),
                    _mm_mul_ps(v1, d_scale),
                );
                let p2 = _mm_blend_ps::<0x4>(
                    _mm_mul_ps(_mm_shuffle_ps::<0xaa>(inv_w, inv_w), v2),
                    _mm_mul_ps(v2, d_scale),
                );
                let p3 = _mm_blend_ps::<0x4>(
                    _mm_mul_ps(_mm_shuffle_ps::<0xff>(inv_w, inv_w), v3),
                    _mm_mul_ps(v3, d_scale),
                );
                _mm_store_ps(out_verts.add(i).cast(), p0);
                _mm_store_ps(out_verts.add(i + 1).cast(), p1);
                _mm_store_ps(out_verts.add(i + 2).cast(), p2);
                _mm_store_ps(out_verts.add(i + 3).cast(), p3);
                let bmin = _mm_min_ps(_mm_min_ps(p0, p1), _mm_min_ps(p2, p3));
                let bmax = _mm_max_ps(_mm_max_ps(p0, p1), _mm_max_ps(p2, p3));
                if i == 0 {
                    min_v = bmin;
                    max_v = bmax;
                } else {
                    min_v = _mm_min_ps(min_v, bmin);
                    max_v = _mm_max_ps(max_v, bmax);
                }
                i += 4;
            }
            while i < n_out {
                let vi = _mm_load_ps((*src_ptr.add(i)).0.as_ptr());
                let wi = _mm_shuffle_ps(vi, vi, 0xff);
                let inv_wi_s = _mm_div_ss(one_ps, wi);
                let inv_wi = _mm_shuffle_ps(inv_wi_s, inv_wi_s, 0x00);
                let proji = _mm_blend_ps::<0x4>(_mm_mul_ps(inv_wi, vi), _mm_mul_ps(vi, d_scale));
                _mm_store_ps(out_verts.add(i).cast(), proji);
                if i == 0 {
                    min_v = proji;
                    max_v = proji;
                } else {
                    min_v = _mm_min_ps(min_v, proji);
                    max_v = _mm_max_ps(max_v, proji);
                }
                i += 1;
            }
            _mm_store_ps(out_min.cast(), min_v);
            _mm_store_ps(out_max.cast(), max_v);
        }

        if min_depth_code == 0 {
            _mm_store_ps(out_min_z.cast(), _mm_set1_ps(min_depth));
            return 1;
        }
        if n_front_faces == 1 {
            _mm_store_ps(out_min_z.cast(), _mm_shuffle_ps(min_v, min_v, 0xaa));
            return 1;
        }
        if n_front_faces == 0 {
            _mm_store_ps(out_min_z.cast(), _mm_setzero_ps());
            return 1;
        }

        let mut face_min_z = _mm_set1_ps(f32::MAX);
        let mut any_visible = false;
        for f in 0..n_front_faces {
            let face_id = usize::from(row.add(8 + f).read());
            let fv = face_verts.add(face_id * 4);
            let c0 = usize::from(fv.read());
            let c1 = usize::from(fv.add(1).read());
            let c2 = usize::from(fv.add(2).read());
            let c3 = usize::from(fv.add(3).read());

            let k0 = codes[c0];
            let k1 = codes[c1];
            let k2 = codes[c2];
            let k3 = codes[c3];
            if (k0 & k1 & k2 & k3) != 0 {
                continue;
            }
            _mm_store_ps((*poly_a_ptr).0.as_mut_ptr(), _mm_load_ps((*transformed_ptr.add(c0)).0.as_ptr()));
            _mm_store_ps((*poly_a_ptr.add(1)).0.as_mut_ptr(), _mm_load_ps((*transformed_ptr.add(c1)).0.as_ptr()));
            _mm_store_ps((*poly_a_ptr.add(2)).0.as_mut_ptr(), _mm_load_ps((*transformed_ptr.add(c2)).0.as_ptr()));
            _mm_store_ps((*poly_a_ptr.add(3)).0.as_mut_ptr(), _mm_load_ps((*transformed_ptr.add(c3)).0.as_ptr()));
            let f_or = k0 | k1 | k2 | k3;
            let mut f_src: *mut AlignedVec4 = poly_a_ptr;
            let mut f_dst: *mut AlignedVec4 = poly_b_ptr;
            let mut f_cnt: i32 = 4;

            if (f_or & 0x10) != 0 {
                f_cnt = occl_clip_poly_plane_avx2::<4>(f_src, f_dst, f_cnt, near_4);
                std::mem::swap(&mut f_src, &mut f_dst);
                if f_cnt < 3 {
                    continue;
                }
            }
            if (f_or & 0x01) != 0 {
                f_cnt = occl_clip_poly_plane_avx2::<0>(f_src, f_dst, f_cnt, near_4);
                std::mem::swap(&mut f_src, &mut f_dst);
                if f_cnt < 3 {
                    continue;
                }
            }
            if (f_or & 0x02) != 0 {
                f_cnt = occl_clip_poly_plane_avx2::<1>(f_src, f_dst, f_cnt, lim_x4);
                std::mem::swap(&mut f_src, &mut f_dst);
                if f_cnt < 3 {
                    continue;
                }
            }
            if (f_or & 0x08) != 0 {
                f_cnt = occl_clip_poly_plane_avx2::<3>(f_src, f_dst, f_cnt, lim_y4);
                std::mem::swap(&mut f_src, &mut f_dst);
                if f_cnt < 3 {
                    continue;
                }
            }
            if (f_or & 0x04) != 0 {
                f_cnt = occl_clip_poly_plane_avx2::<2>(f_src, f_dst, f_cnt, near_4);
                std::mem::swap(&mut f_src, &mut f_dst);
                if f_cnt < 3 {
                    continue;
                }
            }

            for k in 0..(f_cnt as usize) {
                let zk = _mm_broadcast_ss(&(*f_src.add(k)).0[2]);
                face_min_z = _mm_min_ps(face_min_z, _mm_mul_ps(zk, d_scale));
            }
            any_visible = true;
        }

        _mm_store_ps(
            out_min_z.cast(),
            if any_visible { face_min_z } else { _mm_setzero_ps() },
        );
        1
    }
}

/// Direct Rust entry point for `OCCL_ProjectBoxSilhouette` (`+0x4e94350`) used
/// by `core_rt::recomp_occl_test_box_against_hiz` to avoid Win64 detour + XMM6..15
/// callee-save overhead on every box occlusion test.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn occl_project_box_silhouette_direct(
    base: usize,
    mat: *const [f32; 4],
    box_verts: *const [f32; 4],
    packed_code: u16,
    depth_scale: *const [f32; 4],
    near_z: f32,
    out_min: *mut [f32; 4],
    out_max: *mut [f32; 4],
    out_min_z: *mut [f32; 4],
    out_verts: *mut [f32; 4],
    out_count: *mut i32,
) -> u8 {
    // SAFETY: caller provides valid title `base` and aligned silhouette buffers.
    unsafe {
        occl_project_box_silhouette_avx2(
            mat,
            box_verts,
            packed_code,
            depth_scale,
            near_z,
            out_min,
            out_max,
            out_min_z,
            out_verts,
            out_count,
            (base + OCCL_SIL_TABLE_RVA) as *const u8,
            (base + OCCL_FACE_VERTS_RVA) as *const u8,
        )
    }
}

/// Replacement for `OCCL_ProjectBoxSilhouette` (`+0x4e94350`, 1,884 B).
#[allow(clippy::too_many_arguments)]
pub extern "win64" fn recomp_occl_project_box_silhouette(
    mat: *const [f32; 4],
    box_verts: *const [f32; 4],
    packed_code: u16,
    depth_scale: *const [f32; 4],
    near_z: f32,
    out_min: *mut [f32; 4],
    out_max: *mut [f32; 4],
    out_min_z: *mut [f32; 4],
    out_verts: *mut [f32; 4],
    out_count: *mut i32,
) -> u8 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        occl_project_box_silhouette_avx2(
            mat,
            box_verts,
            packed_code,
            depth_scale,
            near_z,
            out_min,
            out_max,
            out_min_z,
            out_verts,
            out_count,
            (base + OCCL_SIL_TABLE_RVA) as *const u8,
            (base + OCCL_FACE_VERTS_RVA) as *const u8,
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (mat, box_verts, packed_code, depth_scale, near_z, out_min, out_max, out_min_z, out_verts, out_count);
        0
    }
}

type PhysBoundFallbackFn =
    unsafe extern "win64" fn(*const u8, *const [AlignedVec4; 4], *mut [f32; 4], *mut [f32; 4], u8);
type PhysSupportFn = unsafe extern "win64" fn(*const u8, *const AlignedVec4, *mut AlignedVec4);

/// Inner helper for `PHYS_ComputeBoundCompositeAabb` (`+0x5383290`, 2,320 B):
/// replaces the 9 horizontal `vhaddps` setup instructions with a clean transpose
/// + FMA transform, hoists `child_mats` outside the child loop, and prefetches
/// `child_ptrs[i - 2]` (`+0x20`) and `child_mats[i - 2]` to hide LLC misses.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn phys_compute_bound_composite_aabb_avx2(
    inst: *const u8,
    parent_mat: *const [f32; 4],
    out_min: *mut [f32; 4],
    out_max: *mut [f32; 4],
    use_support_mapping: u8,
    fallback_fn: PhysBoundFallbackFn,
) {
    use core::arch::x86_64::*;

    unsafe {
        let ir0 = _mm_load_ps(inst.add(0x50).cast());
        let ir1 = _mm_load_ps(inst.add(0x60).cast());
        let ir2 = _mm_load_ps(inst.add(0x70).cast());
        let pos_raw = _mm_load_ps(inst.add(0x80).cast());

        // Add 32-meter world sector offset packed as two `i16` values in lane 3 (`+0x8c`).
        let sx = (inst.add(0x8c) as *const i16).read() as f32;
        let sy = (inst.add(0x8e) as *const i16).read() as f32;
        let sector = _mm_setr_ps(sx * 32.0, sy * 32.0, 0.0, 0.0);
        let world_pos = _mm_add_ps(pos_raw, sector);

        let p0 = _mm_load_ps(parent_mat.cast());
        let p1 = _mm_load_ps(parent_mat.add(1).cast());
        let p2 = _mm_load_ps(parent_mat.add(2).cast());
        let p3 = _mm_load_ps(parent_mat.add(3).cast());
        let delta = _mm_sub_ps(world_pos, p3);

        // Transpose `[p0, p1, p2, p1]` (matching original lane 3 = `dot3(p1, v)`).
        let t_lo0 = _mm_unpacklo_ps(p0, p2);
        let t_lo1 = _mm_unpacklo_ps(p1, p1);
        let t_hi0 = _mm_unpackhi_ps(p0, p2);
        let t_hi1 = _mm_unpackhi_ps(p1, p1);
        let col_x = _mm_unpacklo_ps(t_lo0, t_lo1);
        let col_y = _mm_unpackhi_ps(t_lo0, t_lo1);
        let col_z = _mm_unpacklo_ps(t_hi0, t_hi1);

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul_pt(col_x: __m128, col_y: __m128, col_z: __m128, v: __m128) -> __m128 {
            let vx = _mm_shuffle_ps(v, v, 0x00);
            let vy = _mm_shuffle_ps(v, v, 0x55);
            let vz = _mm_shuffle_ps(v, v, 0xaa);
            _mm_fmadd_ps(col_z, vz, _mm_fmadd_ps(col_y, vy, _mm_mul_ps(col_x, vx)))
        }

        let lm0 = mul_pt(col_x, col_y, col_z, ir0);
        let lm1 = mul_pt(col_x, col_y, col_z, ir1);
        let lm2 = mul_pt(col_x, col_y, col_z, ir2);
        let lm3 = mul_pt(col_x, col_y, col_z, delta);

        let arch = (inst.add(0x8) as *const *const u8).read();
        let bound = (arch.add(0x20) as *const *const u8).read();
        if bound.add(0x10).read() != 6 {
            let mut local_mat = [AlignedVec4([0.0; 4]); 4];
            _mm_store_ps(local_mat[0].0.as_mut_ptr(), lm0);
            _mm_store_ps(local_mat[1].0.as_mut_ptr(), lm1);
            _mm_store_ps(local_mat[2].0.as_mut_ptr(), lm2);
            _mm_store_ps(local_mat[3].0.as_mut_ptr(), lm3);
            fallback_fn(bound, &local_mat, out_min, out_max, use_support_mapping);
            return;
        }

        let count = usize::from((bound.add(0x9a) as *const u16).read());
        if count == 0 {
            let z = _mm_setzero_ps();
            _mm_store_ps(out_min.cast(), z);
            _mm_store_ps(out_max.cast(), z);
            return;
        }

        let child_ptrs = (bound.add(0x70) as *const *const *const u8).read();
        let child_mats = (bound.add(0x78) as *const *const [f32; 4]).read();

        let mut acc_min = _mm_set1_ps(f32::MAX);
        let mut acc_max = _mm_set1_ps(-f32::MAX);
        let mut any = false;

        if use_support_mapping == 0 {
            let half = _mm_set1_ps(0.5f32);
            let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));

            let mut i = count;
            while i > 0 {
                i -= 1;
                if i >= 2 {
                    let p_child = child_ptrs.add(i - 2).read();
                    if !p_child.is_null() {
                        _mm_prefetch(p_child.add(0x20) as *const i8, _MM_HINT_T0);
                    }
                    _mm_prefetch(child_mats.add((i - 2) * 4) as *const i8, _MM_HINT_T0);
                } else if i == 1 {
                    let p_child = child_ptrs.read();
                    if !p_child.is_null() {
                        _mm_prefetch(p_child.add(0x20) as *const i8, _MM_HINT_T0);
                    }
                }

                let child = child_ptrs.add(i).read();
                if child.is_null() {
                    continue;
                }
                let cm = child_mats.add(i * 4);
                let cm0 = _mm_load_ps(cm.cast());
                let cm1 = _mm_load_ps(cm.add(1).cast());
                let cm2 = _mm_load_ps(cm.add(2).cast());
                let cm3 = _mm_load_ps(cm.add(3).cast());

                let ax0 = mul_pt(lm0, lm1, lm2, cm0);
                let ax1 = mul_pt(lm0, lm1, lm2, cm1);
                let ax2 = mul_pt(lm0, lm1, lm2, cm2);
                let pos = _mm_add_ps(mul_pt(lm0, lm1, lm2, cm3), lm3);

                let c_max = _mm_load_ps(child.add(0x20).cast());
                let c_min = _mm_load_ps(child.add(0x30).cast());
                let ctr = _mm_mul_ps(_mm_add_ps(c_max, c_min), half);
                let ext = _mm_sub_ps(c_max, ctr);

                let abs0 = _mm_and_ps(ax0, abs_mask);
                let abs1 = _mm_and_ps(ax1, abs_mask);
                let abs2 = _mm_and_ps(ax2, abs_mask);

                let world_ext = _mm_fmadd_ps(
                    abs2,
                    _mm_shuffle_ps(ext, ext, 0xaa),
                    _mm_fmadd_ps(
                        abs0,
                        _mm_shuffle_ps(ext, ext, 0x00),
                        _mm_mul_ps(abs1, _mm_shuffle_ps(ext, ext, 0x55)),
                    ),
                );
                let world_ctr = _mm_fmadd_ps(
                    ax2,
                    _mm_shuffle_ps(ctr, ctr, 0xaa),
                    _mm_fmadd_ps(
                        ax1,
                        _mm_shuffle_ps(ctr, ctr, 0x55),
                        _mm_fmadd_ps(ax0, _mm_shuffle_ps(ctr, ctr, 0x00), pos),
                    ),
                );

                acc_min = _mm_min_ps(_mm_sub_ps(world_ctr, world_ext), acc_min);
                acc_max = _mm_max_ps(_mm_add_ps(world_ctr, world_ext), acc_max);
                any = true;
            }
        } else {
            let zero = _mm_setzero_ps();
            let neg_half = _mm_set1_ps(-0.5f32);
            let sign_mask = _mm_set1_ps(-0.0f32);
            let fallback_dir = _mm_setr_ps(1.0, 0.0, 0.0, 1.0);
            let mut dir_buf = AlignedVec4([0.0; 4]);
            let mut pt_buf = AlignedVec4([0.0; 4]);

            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn norm_info(
                v: __m128,
                zero: __m128,
                neg_half: __m128,
            ) -> (__m128, __m128) {
                let sq = _mm_mul_ps(v, v);
                let sum = _mm_add_ps(
                    _mm_add_ps(_mm_shuffle_ps(sq, sq, 0x00), _mm_shuffle_ps(sq, sq, 0x55)),
                    _mm_shuffle_ps(sq, sq, 0xaa),
                );
                let y = _mm_rsqrt_ps(sum);
                let nr = _mm_fmadd_ps(
                    _mm_fmsub_ps(_mm_mul_ps(_mm_mul_ps(y, y), sum), neg_half, neg_half),
                    y,
                    y,
                );
                let mask = _mm_cmplt_ps(zero, sum);
                (nr, mask)
            }

            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn query_support(
                child: *const u8,
                support: PhysSupportFn,
                dir: __m128,
                dir_buf: &mut AlignedVec4,
                pt_buf: &mut AlignedVec4,
                c0: __m128,
                c1: __m128,
                c2: __m128,
                c3: __m128,
            ) -> __m128 {
                unsafe {
                    _mm_store_ps(dir_buf.0.as_mut_ptr(), dir);
                    support(child, dir_buf, pt_buf);
                    let margin = _mm_broadcast_ss(&*(child.add(0x2c) as *const f32));
                    let p = _mm_fmadd_ps(dir, margin, _mm_load_ps(pt_buf.0.as_ptr()));
                    _mm_fmadd_ps(
                        c2,
                        _mm_shuffle_ps(p, p, 0xaa),
                        _mm_fmadd_ps(
                            c1,
                            _mm_shuffle_ps(p, p, 0x55),
                            _mm_fmadd_ps(c0, _mm_shuffle_ps(p, p, 0x00), c3),
                        ),
                    )
                }
            }

            let mut i = count;
            while i > 0 {
                i -= 1;
                if i >= 1 {
                    let p_child = child_ptrs.add(i - 1).read();
                    if !p_child.is_null() {
                        _mm_prefetch(p_child as *const i8, _MM_HINT_T0);
                    }
                    _mm_prefetch(child_mats.add((i - 1) * 4) as *const i8, _MM_HINT_T0);
                }

                let child = child_ptrs.add(i).read();
                if child.is_null() {
                    continue;
                }
                let cm = child_mats.add(i * 4);
                let c0 = mul_pt(lm0, lm1, lm2, _mm_load_ps(cm.cast()));
                let c1 = mul_pt(lm0, lm1, lm2, _mm_load_ps(cm.add(1).cast()));
                let c2 = mul_pt(lm0, lm1, lm2, _mm_load_ps(cm.add(2).cast()));
                let c3 = _mm_add_ps(mul_pt(lm0, lm1, lm2, _mm_load_ps(cm.add(3).cast())), lm3);

                let u0 = _mm_unpacklo_ps(c0, c2);
                let u1 = _mm_unpacklo_ps(c1, zero);
                let u2 = _mm_unpackhi_ps(c0, c2);
                let u3 = _mm_unpackhi_ps(c1, zero);
                let row_x = _mm_unpacklo_ps(u0, u1);
                let row_y = _mm_unpackhi_ps(u0, u1);
                let row_z = _mm_unpacklo_ps(u2, u3);

                let (nr_x, mask_x) = norm_info(row_x, zero, neg_half);
                let (nr_y, mask_y) = norm_info(row_y, zero, neg_half);
                let (nr_z, mask_z) = norm_info(row_z, zero, neg_half);

                let vtbl = (child as *const *const usize).read();
                let support: PhysSupportFn = std::mem::transmute(vtbl.add(0xa0 / 8).read());

                let dir_pz = _mm_blendv_ps(fallback_dir, _mm_mul_ps(nr_z, row_z), mask_z);
                let dir_py = _mm_blendv_ps(fallback_dir, _mm_mul_ps(nr_y, row_y), mask_y);
                let dir_px = _mm_blendv_ps(fallback_dir, _mm_mul_ps(nr_x, row_x), mask_x);
                let dir_nz =
                    _mm_blendv_ps(fallback_dir, _mm_mul_ps(_mm_xor_ps(row_z, sign_mask), nr_z), mask_z);
                let dir_ny =
                    _mm_blendv_ps(fallback_dir, _mm_mul_ps(_mm_xor_ps(row_y, sign_mask), nr_y), mask_y);
                let dir_nx =
                    _mm_blendv_ps(fallback_dir, _mm_mul_ps(_mm_xor_ps(row_x, sign_mask), nr_x), mask_x);

                let pz = query_support(child, support, dir_pz, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let py = query_support(child, support, dir_py, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let px = query_support(child, support, dir_px, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let py_dup = _mm_movehdup_ps(py);
                let cand_max = _mm_unpacklo_ps(_mm_insert_ps::<0x9c>(px, pz), py_dup);

                let nz = query_support(child, support, dir_nz, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let ny = query_support(child, support, dir_ny, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let nx = query_support(child, support, dir_nx, &mut dir_buf, &mut pt_buf, c0, c1, c2, c3);
                let ny_dup = _mm_movehdup_ps(ny);
                let cand_min = _mm_unpacklo_ps(_mm_insert_ps::<0x9c>(nx, nz), ny_dup);

                acc_min = _mm_min_ps(cand_min, acc_min);
                acc_max = _mm_max_ps(cand_max, acc_max);
                any = true;
            }
        }

        if !any {
            acc_min = _mm_setzero_ps();
            acc_max = _mm_setzero_ps();
        }
        _mm_store_ps(out_min.cast(), acc_min);
        _mm_store_ps(out_max.cast(), acc_max);
    }
}

/// Replacement for `PHYS_ComputeBoundCompositeAabb` (`+0x5383290`, 2,320 B).
pub extern "win64" fn recomp_phys_compute_bound_composite_aabb(
    inst: *const u8,
    parent_mat: *const [f32; 4],
    out_min: *mut [f32; 4],
    out_max: *mut [f32; 4],
    use_support_mapping: u8,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let fallback_fn: PhysBoundFallbackFn = std::mem::transmute(base + PHYS_BOUND_FALLBACK_AABB_RVA);
        phys_compute_bound_composite_aabb_avx2(
            inst,
            parent_mat,
            out_min,
            out_max,
            use_support_mapping,
            fallback_fn,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (inst, parent_mat, out_min, out_max, use_support_mapping);
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);
    if let Some(tls_idx) = larp_loader::title_tls_index() {
        MT_TLS_INDEX.store(tls_idx as usize, Relaxed);
    }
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
        FunctionTarget {
            name: "GFX_UploadDynamicSrvBuffer",
            offset: GFX_UPLOAD_DYNAMIC_SRV_RVA,
            prologue: GFX_UPLOAD_DYNAMIC_SRV_PROLOGUE,
            replacement: recomp_gfx_upload_dynamic_srv_buffer as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_UpdateSingleBoneWorldTransform",
            offset: ANIM_UPDATE_SINGLE_BONE_WORLD_RVA,
            prologue: ANIM_UPDATE_SINGLE_BONE_WORLD_PROLOGUE,
            replacement: recomp_anim_update_single_bone_world as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_ComputeBoneDeltaQuatTransform",
            offset: ANIM_COMPUTE_BONE_DELTA_QTS_RVA,
            prologue: ANIM_COMPUTE_BONE_DELTA_QTS_PROLOGUE,
            replacement: recomp_anim_compute_bone_delta_qts as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_UpdateBoneChainTransforms",
            offset: ANIM_UPDATE_BONE_CHAIN_RVA,
            prologue: ANIM_UPDATE_BONE_CHAIN_PROLOGUE,
            replacement: recomp_anim_update_bone_chain_transforms as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_ComposeRelativeBoneQuatTransform",
            offset: ANIM_COMPOSE_RELATIVE_BONE_QTS_RVA,
            prologue: ANIM_COMPOSE_RELATIVE_BONE_QTS_PROLOGUE,
            replacement: recomp_anim_compose_relative_bone_qts as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_BinRasterTriangle",
            offset: OCCL_BIN_RASTER_TRIANGLE_RVA,
            prologue: OCCL_BIN_RASTER_TRIANGLE_PROLOGUE,
            replacement: recomp_occl_bin_raster_triangle as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_CullAndBinOcclMeshTriangles",
            offset: OCCL_CULL_AND_BIN_MESH_TRIS_RVA,
            prologue: OCCL_CULL_AND_BIN_MESH_TRIS_PROLOGUE,
            replacement: recomp_occl_cull_and_bin_mesh_tris as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_RasterizeBinnedTriangles",
            offset: OCCL_RASTERIZE_BINNED_TRIS_RVA,
            prologue: OCCL_RASTERIZE_BINNED_TRIS_PROLOGUE,
            replacement: recomp_occl_rasterize_binned_triangles as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_RasterizeSmallBinnedTriangles",
            offset: OCCL_RASTERIZE_SMALL_BINNED_TRIS_RVA,
            prologue: OCCL_RASTERIZE_SMALL_BINNED_TRIS_PROLOGUE,
            replacement: recomp_occl_rasterize_small_binned_triangles as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_CollectVisibleOccluders",
            offset: OCCL_COLLECT_VISIBLE_OCCLUDERS_RVA,
            prologue: OCCL_COLLECT_VISIBLE_OCCLUDERS_PROLOGUE,
            replacement: recomp_occl_collect_visible_occluders as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_CollectVisibleOBBs",
            offset: OCCL_COLLECT_VISIBLE_OBBS_RVA,
            prologue: OCCL_COLLECT_VISIBLE_OBBS_PROLOGUE,
            replacement: recomp_occl_collect_visible_obbs as *const () as usize,
        },
        FunctionTarget {
            name: "AUDIO_LoudnessMeterProcess",
            offset: AUDIO_LOUDNESS_METER_PROCESS_RVA,
            prologue: AUDIO_LOUDNESS_METER_PROCESS_PROLOGUE,
            replacement: recomp_audio_loudness_meter_process as *const () as usize,
        },
        FunctionTarget {
            name: "JOB_WorkStealEntityVFuncLoop",
            offset: JOB_WORK_STEAL_ENTITY_VFUNC_RVA,
            prologue: JOB_WORK_STEAL_ENTITY_VFUNC_PROLOGUE,
            replacement: recomp_job_work_steal_entity_vfunc as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_DecompressQuantizedChannels",
            offset: ANIM_DECOMPRESS_QUANTIZED_CHANNELS_RVA,
            prologue: ANIM_DECOMPRESS_QUANTIZED_CHANNELS_PROLOGUE,
            replacement: recomp_anim_decompress_quantized_channels as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_PushCommandSlot",
            offset: ANIM_PUSH_COMMAND_SLOT_RVA,
            prologue: ANIM_PUSH_COMMAND_SLOT_PROLOGUE,
            replacement: recomp_anim_push_command_slot as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_BuildBoneSkinningMatrices",
            offset: ANIM_BUILD_BONE_SKINNING_MATRICES_RVA,
            prologue: ANIM_BUILD_BONE_SKINNING_MATRICES_PROLOGUE,
            replacement: recomp_anim_build_bone_skinning_matrices as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_EvaluateMotionTree",
            offset: ANIM_EVALUATE_MOTION_TREE_RVA,
            prologue: ANIM_EVALUATE_MOTION_TREE_PROLOGUE,
            replacement: recomp_anim_evaluate_motion_tree as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_InitMotionTreeNodeFrameData",
            offset: ANIM_INIT_MT_NODE_FRAME_DATA_RVA,
            prologue: ANIM_INIT_MT_NODE_FRAME_DATA_PROLOGUE,
            replacement: recomp_anim_init_mt_node_frame_data as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_AllocMotionTreeFrameData",
            offset: ANIM_ALLOC_MT_FRAME_DATA_RVA,
            prologue: ANIM_ALLOC_MT_FRAME_DATA_PROLOGUE,
            replacement: recomp_anim_alloc_mt_frame_data as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_LookupBoneChannelParams",
            offset: ANIM_LOOKUP_BONE_CHANNEL_PARAMS_RVA,
            prologue: ANIM_LOOKUP_BONE_CHANNEL_PARAMS_PROLOGUE,
            replacement: recomp_anim_lookup_bone_channel_params as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_ResetCommandBuffer",
            offset: ANIM_RESET_COMMAND_BUFFER_RVA,
            prologue: ANIM_RESET_COMMAND_BUFFER_PROLOGUE,
            replacement: recomp_anim_reset_command_buffer as *const () as usize,
        },
        FunctionTarget {
            name: "AUDIO_VectorBiquad256",
            offset: AUDIO_VECTOR_BIQUAD_256_RVA,
            prologue: AUDIO_VECTOR_BIQUAD_256_PROLOGUE,
            replacement: recomp_audio_vector_biquad_256 as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_BuildBoneSkinningMatricesEx",
            offset: ANIM_BUILD_BONE_SKINNING_MATRICES_EX_RVA,
            prologue: ANIM_BUILD_BONE_SKINNING_MATRICES_EX_PROLOGUE,
            replacement: recomp_anim_build_bone_skinning_matrices_ex as *const () as usize,
        },
        FunctionTarget {
            name: "TASK_PropagateConflictGraph",
            offset: TASK_PROPAGATE_CONFLICT_GRAPH_RVA,
            prologue: TASK_PROPAGATE_CONFLICT_GRAPH_PROLOGUE,
            replacement: recomp_task_propagate_conflict_graph as *const () as usize,
        },
        FunctionTarget {
            name: "TASK_ReleaseConflictBitSliced7",
            offset: TASK_RELEASE_CONFLICT_BITSLICED7_RVA,
            prologue: TASK_RELEASE_CONFLICT_BITSLICED7_PROLOGUE,
            replacement: recomp_task_release_conflict_bitsliced7 as *const () as usize,
        },
        FunctionTarget {
            name: "ANIM_EvalLinearExpressionBatch",
            offset: ANIM_EVAL_LINEAR_EXPR_BATCH_RVA,
            prologue: ANIM_EVAL_LINEAR_EXPR_BATCH_PROLOGUE,
            replacement: recomp_anim_eval_linear_expr_batch as *const () as usize,
        },
        FunctionTarget {
            name: "COMP_FindExtensionByTypeId",
            offset: COMP_FIND_EXTENSION_BY_TYPE_ID_RVA,
            prologue: COMP_FIND_EXTENSION_BY_TYPE_ID_PROLOGUE,
            replacement: recomp_comp_find_extension_by_type_id as *const () as usize,
        },
        FunctionTarget {
            name: "TASK_DeduplicateAndMergeFlags32",
            offset: TASK_DEDUPLICATE_MERGE_FLAGS32_RVA,
            prologue: TASK_DEDUPLICATE_MERGE_FLAGS32_PROLOGUE,
            replacement: recomp_task_deduplicate_merge_flags32 as *const () as usize,
        },
        FunctionTarget {
            name: "LIGHT_BuildLightDescFromPool",
            offset: LIGHT_BUILD_DESC_FROM_POOL_RVA,
            prologue: LIGHT_BUILD_DESC_FROM_POOL_PROLOGUE,
            replacement: recomp_light_build_desc_from_pool as *const () as usize,
        },
        FunctionTarget {
            name: "OCCL_ProjectBoxSilhouette",
            offset: OCCL_PROJECT_BOX_SILHOUETTE_RVA,
            prologue: OCCL_PROJECT_BOX_SILHOUETTE_PROLOGUE,
            replacement: recomp_occl_project_box_silhouette as *const () as usize,
        },
        FunctionTarget {
            name: "PHYS_ComputeBoundCompositeAabb",
            offset: PHYS_COMPUTE_BOUND_COMPOSITE_AABB_RVA,
            prologue: PHYS_COMPUTE_BOUND_COMPOSITE_AABB_PROLOGUE,
            replacement: recomp_phys_compute_bound_composite_aabb as *const () as usize,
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

    #[test]
    fn dynamic_srv_descs_match_format_0x27_constants() {
        let (res, srv) = build_dynamic_srv_descs(0x80, 0x0000_1234_5678_9ab0);
        assert_eq!(res[0], 1); // BUFFER
        assert_eq!(res[4], 0x80); // Width lo
        assert_eq!(res[5], 0); // Width hi
        assert_eq!(res[6], 1); // Height
        assert_eq!(res[7], 0x0001_0001); // Depth=1, Mips=1
        assert_eq!(res[9], 1); // SampleCount=1
        assert_eq!(res[11], 1); // Layout=ROW_MAJOR
        assert_eq!(srv[0], 0x27);
        assert_eq!(srv[1], 1);
        assert_eq!(srv[2], 0x1688);
        assert_eq!(srv[6], 32); // 0x80 / 4 == 32
        assert_eq!(srv[7], 0);
        assert_eq!(srv[8], 1); // Flags=1
        assert_eq!(srv[10], 0x5678_9ab0);
        assert_eq!(srv[11], 0x0000_1234);
        assert_eq!(srv[12], 22);
    }

    #[test]
    fn anim_mat4_relative_and_compose_qts_match_rotation_and_translation() {
        // Test all 4 Shepperd quaternion branches:
        // identity (trace > 0), 180 deg around X, Y, Z (each diagonal dominant).
        let rot_mats: [[[f32; 4]; 4]; 4] = [
            // Identity (trace = 3)
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 2.0, 3.0, 1.0],
            ],
            // 180 deg around X (r0x = 1, r1y = -1, r2z = -1)
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [4.0, -5.0, 6.0, 1.0],
            ],
            // 180 deg around Y (r0x = -1, r1y = 1, r2z = -1)
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [-2.0, 3.0, 7.0, 1.0],
            ],
            // 180 deg around Z (r0x = -1, r1y = -1, r2z = 1)
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.5, -1.5, 2.5, 1.0],
            ],
        ];
        let id = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let expected_q = [
            [0.0f32, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        for (i, mat) in rot_mats.iter().enumerate() {
            let qts = unsafe { mat4_relative_to_qts(id.as_ptr(), mat.as_ptr()) };
            for k in 0..4 {
                assert!(
                    (qts.q[k] - expected_q[i][k]).abs() < 1e-6,
                    "branch {i} lane {k}: got {:?} expected {:?}",
                    qts.q,
                    expected_q[i]
                );
            }
            for k in 0..3 {
                assert!((qts.t[k] - mat[3][k]).abs() < 1e-6);
                assert!((qts.s[k] - 1.0).abs() < 1e-6);
            }
        }

        // Verify 90-deg Z rotation with non-unit scale and translation composition.
        let m_a = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ];
        let m_b = [
            [0.0f32, 2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [4.0, 5.0, 6.0, 1.0],
        ];
        let qts = unsafe { mat4_relative_to_qts(m_a.as_ptr(), m_b.as_ptr()) };
        assert!((qts.s[0] - 2.0).abs() < 1e-5);
        assert!((qts.s[1] - 2.0).abs() < 1e-5);
        assert!((qts.s[2] - 3.0).abs() < 1e-5);
        // Applying qts.q to (1,0,0) must rotate it to (0,1,0) matching m_b row 0!
        let rx = quat_rotate_vec(qts.q, [1.0, 0.0, 0.0, 0.0]);
        assert!(rx[0].abs() < 1e-5 && (rx[1] - 1.0).abs() < 1e-5 && rx[2].abs() < 1e-5, "rx={rx:?}");

        // Verify compose_qts(identity, x) == x and compose_qts(rotZ90, trans(1,0,0)) -> (0,1,0).
        let rot_z90 = Qts {
            q: [0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2],
            t: [10.0, 20.0, 30.0, 0.0],
            s: [2.0, 2.0, 2.0, 1.0],
        };
        let child = Qts {
            q: [0.0, 0.0, 0.0, 1.0],
            t: [1.0, 0.0, 0.0, 0.0],
            s: [0.5, 0.5, 0.5, 1.0],
        };
        let composed = compose_qts(rot_z90, child);
        assert!((composed.t[0] - 10.0).abs() < 1e-5);
        assert!((composed.t[1] - 22.0).abs() < 1e-5);
        assert!((composed.t[2] - 30.0).abs() < 1e-5);
        assert!((composed.s[0] - 1.0).abs() < 1e-5);

        // End-to-end skeleton test for `ANIM_UpdateBoneChainTransforms`,
        // `ANIM_ComposeRelativeBoneQuatTransform`, `ANIM_ComputeBoneDeltaQuatTransform`,
        // and `ANIM_UpdateSingleBoneWorldTransform` (3 bones: bone 0 active root-child,
        // bone 1 skipped (-1) with bind mat, bone 2 active child of skipped bone 1!).
        #[repr(C, align(16))]
        struct AlignedBuf<const N: usize>([u8; N]);
        let mut skel_buf = AlignedBuf([0u8; 4096]);
        let mut skel = AlignedBuf([0u8; 4096]);
        let mut group0 = AlignedBuf([0u8; 256]);
        let mut defaults = AlignedBuf([0u8; 0x50 * 4]);
        let mut src_buf = AlignedBuf([0u8; 256]);
        let bind_mats: [[[f32; 4]; 4]; 3] = [
            // Bone 0 bind matrix: identity at (0, 0, 0)
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            // Bone 1 bind matrix: identity at (1, 0, 0)
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ],
            // Bone 2 bind matrix: identity at (3, 0, 0)
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [3.0, 0.0, 0.0, 1.0],
            ],
        ];
        let direct_parents: [i16; 3] = [-1, 0, 1];
        let total_bones = 2usize; // 2 active output slots (bone 0 -> slot 0, bone 2 -> slot 1)
        let remap_stride = 4usize;
        unsafe {
            let sb = skel_buf.0.as_mut_ptr();
            // Root world transform at `total_bones * 48`: translation (10, 0, 0), identity rot/scale.
            store_qts(sb.add(total_bones * 48), Qts { q: [0.0, 0.0, 0.0, 1.0], t: [10.0, 0.0, 0.0, 0.0], s: [1.0; 4] });
            // Remap table at `total_bones * 96 + 0x30`: bone 0 -> 0, bone 1 -> -1 (skipped), bone 2 -> 1.
            let remap = sb.add(total_bones * 96 + 0x30) as *mut i16;
            *remap.add(0) = 0;
            *remap.add(1) = -1;
            *remap.add(2) = 1;
            // Remapped parent table at `remap + remap_stride`: bone 0 -> -1, bone 1 -> 0, bone 2 -> 0.
            let ptab = remap.add(remap_stride);
            *ptab.add(0) = -1;
            *ptab.add(1) = 0;
            *ptab.add(2) = 0;

            // Group 0: 3 bones, defaults ptr (+0x28), bind_mats (+0x30), direct_parents (+0x40), count (+0x6c).
            let g0 = group0.0.as_mut_ptr();
            *(g0.add(0x28) as *mut *const u8) = defaults.0.as_ptr();
            *(g0.add(0x30) as *mut *const u8) = bind_mats.as_ptr().cast();
            *(g0.add(0x40) as *mut *const i16) = direct_parents.as_ptr();
            *(g0.add(0x6c) as *mut u16) = 3;

            // Default QTS for each bone in `defaults` (stride 0x50): identity Q, T=(0,5,0), S=1.
            for b in 0..3 {
                store_qts(
                    defaults.0.as_mut_ptr().add(b * 0x50),
                    Qts { q: [0.0, 0.0, 0.0, 1.0], t: [0.0, 5.0, 0.0, 0.0], s: [1.0; 4] },
                );
            }
            // `src_buf`: slot 0 = all 0xffffffff (falls back to default), slot 4 = (2, 0, 0, 0).
            *(src_buf.0.as_mut_ptr() as *mut [u32; 4]) = [u32::MAX; 4];
            *(src_buf.0.as_mut_ptr().add(16) as *mut [f32; 4]) = [2.0, 0.0, 0.0, 0.0];

            // Skeleton header: +0x00=sb, +0x14=num_groups(1), +0x18=g0, +0x1d0=split(3), +0x1d4=remap_stride, +0x1d8=total_bones.
            let sk = skel.0.as_mut_ptr();
            *(sk as *mut *mut u8) = sb;
            *(sk.add(0x14) as *mut u32) = 1;
            *(sk.add(0x18) as *mut *mut u8) = g0;
            *(sk.add(0x1d0) as *mut i32) = 3;
            *(sk.add(0x1d4) as *mut u32) = remap_stride as u32;
            *(sk.add(0x1d8) as *mut u32) = total_bones as u32;

            // idx_buf: 6 u16s per bone -> (t_idx, q_idx, s_idx, ...).
            // Bone 0: t=slot 4 (2,0,0), q=default, s=default.
            // Bone 1: skipped.
            // Bone 2: t=default (0,5,0), q=default, s=default.
            let idx_buf: [u16; 18] = [
                4, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0,
            ];

            recomp_anim_update_bone_chain_transforms(sk, src_buf.0.as_ptr(), idx_buf.as_ptr());

            let world0 = load_qts(sb.add(total_bones * 48 + 0x30));
            let world1 = load_qts(sb.add(total_bones * 48 + 0x30 + 48));
            // Bone 0: root (10,0,0) + local (2,0,0) = (12,0,0).
            assert!((world0.t[0] - 12.0).abs() < 1e-5 && world0.t[1].abs() < 1e-5, "world0={:?}", world0.t);
            // Bone 2's direct parent is skipped bone 1 (`parent_bone=1`, `ptab[1]=0`):
            // rel(m_a=bone1 at (1,0,0), m_b=bone0 at (0,0,0)) -> t_rel = (-1,0,0),
            // parent_world = world0 (12,0,0) + (-1,0,0) = (11,0,0),
            // world1 = (11,0,0) + local (0,5,0) = (11,5,0)!
            assert!(
                (world1.t[0] - 11.0).abs() < 1e-5 && (world1.t[1] - 5.0).abs() < 1e-5,
                "world1={:?}",
                world1.t
            );

            // Also verify `ANIM_UpdateSingleBoneWorldTransform` on bone 2 matches!
            store_qts(sb.add(total_bones * 48 + 0x30 + 48), Qts::IDENTITY);
            recomp_anim_update_single_bone_world(sk, 2);
            let single2 = load_qts(sb.add(total_bones * 48 + 0x30 + 48));
            assert!(
                (single2.t[0] - 11.0).abs() < 1e-5 && (single2.t[1] - 5.0).abs() < 1e-5,
                "single2={:?}",
                single2.t
            );
        }
    }

    #[test]
    fn occl_bin_raster_triangle_culls_and_bins_large_and_small_tris_accurately() {
        unsafe extern "win64" fn accept_small(_tri: *const [f32; 4]) -> u8 {
            1
        }
        unsafe extern "win64" fn reject_small(_tri: *const [f32; 4]) -> u8 {
            0
        }

        // Binner buffer: counters (+0x00 large, +0x30 small), z_thresh (+0xf0), flags (+0xf4),
        // 12 tile lists at 0xfc + t*0xe00 (each 0x700 u16s -> total 0xfc + 12*0xe00 = 0xa8fc).
        let mut binner = vec![0u8; 0xa900];
        let mut tri_out = vec![0u8; 256];
        unsafe {
            // Initialize small-tri counters at +0x30 to 0x6ff (growing downward).
            for t in 0..12 {
                *(binner.as_mut_ptr().add(0x30 + t * 4) as *mut i32) = 0x6ff;
            }
            *(binner.as_mut_ptr().add(0xf0) as *mut f32) = 10.0; // z_thresh
            *(binner.as_mut_ptr().add(0xf4) as *mut u32) = 0x7; // enable depth + subpixel + coverage culls
        }

        // 1. Backface (negative area2 = (10-20)*(20-10) - (10-10)*(10-10) = -100) -> culled (0).
        let bf0 = [10.0f32, 10.0, 2.0, 1.0];
        let bf1 = [20.0f32, 10.0, 2.0, 1.0];
        let bf2 = [10.0f32, 20.0, 2.0, 1.0];
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &bf0,
                    &bf1,
                    &bf2,
                    tri_out.as_mut_ptr(),
                    0,
                    100,
                    accept_small,
                )
            },
            0
        );

        // 1b. Small triangle beyond z_thresh (flags & 1) -> culled (0).
        let far0 = [40.0f32, 30.0, 12.0, 1.0];
        let far1 = [40.0f32, 31.5, 12.0, 1.0];
        let far2 = [41.5f32, 30.0, 12.0, 1.0];
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &far0,
                    &far1,
                    &far2,
                    tri_out.as_mut_ptr(),
                    0,
                    100,
                    accept_small,
                )
            },
            0
        );

        // 1c. Subpixel triangle whose 3 vertices snap to the same pixel (flags & 2) -> culled (0).
        let sub0 = [40.1f32, 30.1, 2.0, 1.0];
        let sub1 = [40.1f32, 30.4, 2.0, 1.0];
        let sub2 = [40.4f32, 30.1, 2.0, 1.0];
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &sub0,
                    &sub1,
                    &sub2,
                    tri_out.as_mut_ptr(),
                    0,
                    100,
                    accept_small,
                )
            },
            0
        );

        // 2. Large front-facing triangle covering tile (col=0, row=0) -> area2 > 0:
        // ex0 = v0.x - v1.x = -10, ey0 = 0; ex2 = v2.x - v0.x = 0, ey2 = 10 -> area2 = -10*10 = -100;
        // swap v1 & v2 for area2 = +100 > 0!
        let lg0 = [5.0f32, 5.0, 2.0, 1.0];
        let lg1 = [5.0f32, 15.0, 2.0, 1.0];
        let lg2 = [15.0f32, 5.0, 4.0, 1.0];
        // area2 = (5-5)*(5-5) - (5-15)*(15-5) = 0 - (-10)*10 = +100!
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &lg0,
                    &lg1,
                    &lg2,
                    tri_out.as_mut_ptr(),
                    0,
                    100,
                    accept_small,
                )
            },
            1
        );
        unsafe {
            assert_eq!(*(binner.as_ptr() as *const i32), 1); // tile 0 large count = 1
            assert_eq!(*(binner.as_ptr().add(4) as *const i32), 0); // tile 1 untouched
            assert_eq!(*(binner.as_ptr().add(0xfc) as *const u16), 100); // tri_id = 0 + 100
            // Untouched tile 1 slot 0 stayed 0 (sparse write!)
            assert_eq!(*(binner.as_ptr().add(0xefc) as *const u16), 0);
        }

        // 3. Small triangle (extent <= 4.0) inside tile (col=1, row=1) -> tile index 5,
        // rejected when small_tri_cb returns 0 and binned downward when it returns 1!
        let sm0 = [40.0f32, 30.0, 2.0, 1.0];
        let sm1 = [40.0f32, 31.8, 2.0, 1.0];
        let sm2 = [41.8f32, 30.0, 2.0, 1.0];
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &sm0,
                    &sm1,
                    &sm2,
                    tri_out.as_mut_ptr(),
                    1,
                    100,
                    reject_small,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                occl_bin_raster_triangle_inner(
                    binner.as_mut_ptr(),
                    &sm0,
                    &sm1,
                    &sm2,
                    tri_out.as_mut_ptr(),
                    1,
                    100,
                    accept_small,
                )
            },
            1
        );
        unsafe {
            // Tile 5 small counter decremented from 0x6ff to 0x6fe, and wrote 101 at slot 0x6ff!
            assert_eq!(*(binner.as_ptr().add(0x30 + 5 * 4) as *const i32), 0x6fe);
            assert_eq!(*(binner.as_ptr().add(0xfc + 5 * 0xe00 + 0x6ff * 2) as *const u16), 101);
        }
    }

    #[test]
    fn job_work_steal_entity_vfunc_visits_every_item_once_with_exact_args() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

        static VISITED_SUM: AtomicU32 = AtomicU32::new(0);
        static VISITED_CNT: AtomicU32 = AtomicU32::new(0);

        unsafe extern "win64" fn mock_vfunc(_rcx: *mut u8, _rdx: *mut u8, param: u32, r9: u64) {
            assert_eq!(param, 0x1337);
            VISITED_SUM.fetch_add(r9 as u32, SeqCst);
            VISITED_CNT.fetch_add(1, SeqCst);
        }

        let vtable: [usize; 3] = [0, 0, mock_vfunc as *const () as usize];
        let comp: *const usize = vtable.as_ptr();
        let mut obj = [0usize; 8];
        obj[0x28 / 8] = (&comp as *const *const usize) as usize;

        const N: usize = 75;
        let mut entries = vec![0u8; N * 32];
        for i in 0..N {
            unsafe {
                let e = entries.as_mut_ptr().add(i * 32);
                *(e as *mut usize) = obj.as_mut_ptr() as usize;
                *e.add(0x0c) = 1; // valid flag
                *(e.add(0x10) as *mut u64) = ((i as u64) + 1) << 8; // r9 = i + 1
            }
        }

        let mut bucket = WorkStealBucket { cur: AtomicU32::new(0), end: N as u32 };
        VISITED_SUM.store(0, SeqCst);
        VISITED_CNT.store(0, SeqCst);

        unsafe {
            job_work_steal_entity_vfunc_inner(
                &mut bucket,
                entries.as_ptr(),
                0x1337,
                mock_vfunc as *const () as usize,
                0,
                0,
            );
        }
        assert_eq!(VISITED_CNT.load(SeqCst), N as u32);
        assert_eq!(VISITED_SUM.load(SeqCst), ((N * (N + 1)) / 2) as u32);
    }

    #[test]
    fn anim_decompress_quantized_channels_avx2_matches_scalar_bit_for_bit() {
        // Construct a synthetic 3-channel stream (channel 0: skipped, channel 1: constant block,
        // channel 2: multi-chunk delta-compressed block across 2 blocks = 128 frames).
        let mut stream = Vec::<u8>::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());

        // Channel 0 (will be skipped via remap_table == skip_val): 4 dwords (16 bytes).
        push_u32(&mut stream, 4);
        push_u32(&mut stream, 0);
        push_u32(&mut stream, 1.0f32.to_bits());
        push_u32(&mut stream, 0.0f32.to_bits());

        // Channel 1 (constant block: block 0 offset == block 1 offset == 0, base_val = 42):
        // 8 dwords (32 bytes): hdr(bits_off=4, bits_base=8, delta_blocks=0), scale=0.5, bias=1.25.
        let ch1_start = stream.len();
        push_u32(&mut stream, 8); // stride = 8 dwords = 32 bytes
        push_u32(&mut stream, (0u32 << 16) | (8u32 << 8) | 4u32);
        push_u32(&mut stream, 0.5f32.to_bits());
        push_u32(&mut stream, 1.25f32.to_bits());
        // Bitstream starts at bit 0x80 (byte 16):
        // num_blocks=2 -> offsets take 2*4=8 bits (both 0), then bases take 2*8=16 bits (42, 77).
        let bits_ch1: u64 = (42u64 << 8) | (77u64 << 16);
        stream.extend_from_slice(&bits_ch1.to_le_bytes());
        stream.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(stream.len() - ch1_start, 32);

        // Channel 2 (active delta-compressed block, 2 blocks = 128 frames, 16-dword stream + 256B delta tail):
        // bits_off=8, bits_base=8, delta_blocks=4 (4 * 32 = 128 bytes at end of channel).
        let ch2_start = stream.len();
        let ch2_dwords = 6 + 32; // 24B header/bitstream + 128B delta plane = 152B = 38 dwords
        push_u32(&mut stream, ch2_dwords as u32);
        push_u32(&mut stream, (4u32 << 16) | (8u32 << 8) | 8u32);
        push_u32(&mut stream, 0.25f32.to_bits());
        push_u32(&mut stream, (-3.0f32).to_bits());
        // Bitstream at byte 16 (bit 0x80):
        // offsets[0] = 0 (8b), offsets[1] = 15 (8b) -> non-constant!
        // bases[0] = 10 (8b), bases[1] = 20 (8b).
        // unary starts at bit 0x80 + 32 + 0 = 0xa0 (byte 20):
        // encode bit-widths: bw0=3 (0b1000), bw1=2 (0b100), bw2=4 (0b10000), bw3=0 (0b1)
        // bits: 0001_001_00001_1 -> 0b1_10000_100_1000 = 0x1848 (LSB first: bw0=3 -> bit3=1; bw1=2 -> bit6=1; bw2=4 -> bit11=1; bw3=0 -> bit12=1)
        let ch2_meta: u32 = 0u32 | (15u32 << 8) | (10u32 << 16) | (20u32 << 24);
        let ch2_unary: u32 = (1u32 << 3) | (1u32 << 6) | (1u32 << 11) | (1u32 << 12);
        push_u32(&mut stream, ch2_meta);
        push_u32(&mut stream, ch2_unary);
        // 128 bytes (32 u32s) of deterministic delta plane data.
        for k in 0..32u32 {
            push_u32(&mut stream, k.wrapping_mul(0x9e37_79b9) ^ 0x1357_9bdf);
        }
        assert_eq!(stream.len() - ch2_start, ch2_dwords * 4);
        // Trailing 8-byte safety pad so unaligned 64-bit `read_bits_u64` never reads past Vec.
        stream.extend_from_slice(&[0u8; 64]);

        let chan_ids: [u16; 3] = [(0 << 2) | 0, (1 << 2) | 2, (2 << 2) | 1];
        let remap_table: [u16; 3] = [0x00ff, 4, 8]; // 0x00ff == skip_sentinel_plus_16 - 16 -> skipped!

        for frame_idx in [0u32, 1, 7, 8, 13, 19, 24, 31] {
            let mut out_scalar = [-999.0f32; 16];
            let mut out_avx2 = [-999.0f32; 16];
            unsafe {
                anim_decompress_quantized_channels_scalar(
                    3,
                    stream.as_ptr(),
                    chan_ids.as_ptr(),
                    frame_idx,
                    0.375,
                    out_scalar.as_mut_ptr(),
                    remap_table.as_ptr(),
                    128,
                    0x010f,
                );
            }
            recomp_anim_decompress_quantized_channels(
                3,
                stream.as_ptr(),
                chan_ids.as_ptr(),
                frame_idx,
                0.375,
                out_avx2.as_mut_ptr(),
                remap_table.as_ptr(),
                128,
                0x010f,
            );
            for slot in 0..16 {
                assert_eq!(
                    out_avx2[slot].to_bits(),
                    out_scalar[slot].to_bits(),
                    "frame {frame_idx} slot {slot} mismatch: avx2={} scalar={}",
                    out_avx2[slot],
                    out_scalar[slot]
                );
            }
            // Verify constant channel 1 output: 42 * 0.5 + 1.25 = 22.25 at slot 4 + 2 = 6.
            assert_eq!(out_avx2[6], 22.25);
        }
    }

    #[test]
    fn anim_push_command_slot_fast_and_grow_paths_match_bit_layout() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        static GROW_CALLS: AtomicU32 = AtomicU32::new(0);
        static mut GROW_BUF: [u8; 256] = [0u8; 256];

        unsafe extern "win64" fn mock_reserve(buf: *mut u8, total_size: u32) {
            GROW_CALLS.fetch_add(1, SeqCst);
            unsafe {
                let cur = *(buf.add(0x26) as *const u16) as u32;
                *(buf.add(0x08) as *mut *mut u8) = std::ptr::addr_of_mut!(GROW_BUF) as *mut u8;
                *(buf.add(0x28) as *mut u16) = 256;
                *(buf.add(0x26) as *mut u16) = (cur + total_size) as u16;
            }
        }

        #[repr(C, align(16))]
        struct Aligned<const N: usize>([u8; N]);
        let mut arena = Aligned([0u8; 64]);
        // Pre-seed upper bits in slot header +0x0c to verify `0xe000` mask preserves bits 13..15 & clears bit 12.
        arena.0[64 - 24 + 0x0c] = 0xff;
        arena.0[64 - 24 + 0x0d] = 0xff;

        let mut header = Aligned([0u8; 0x30]);
        unsafe {
            *(header.0.as_mut_ptr().add(0x08) as *mut *mut u8) = arena.0.as_mut_ptr();
            *(header.0.as_mut_ptr().add(0x26) as *mut u16) = 0; // used
            *(header.0.as_mut_ptr().add(0x28) as *mut u16) = 64; // cap
            *(header.0.as_mut_ptr().add(0x2a) as *mut u16) = 0xa000 | 0x0fff; // wrap seq12 -> 0, keep top nibble 0xa
        }

        GROW_CALLS.store(0, SeqCst);
        // Fast path: payload_size = 8 -> total_size = 24 <= 64.
        let p0 = unsafe { anim_push_command_slot_inner(header.0.as_mut_ptr(), 5, 37, 8, mock_reserve) };
        assert_eq!(GROW_CALLS.load(SeqCst), 0);
        assert_eq!(p0, unsafe { arena.0.as_mut_ptr().add(64 - 24) });
        unsafe {
            assert_eq!(*(header.0.as_ptr().add(0x18) as *const u64), 1u64 << 37);
            assert_eq!(*(header.0.as_ptr().add(0x20) as *const u32), 1u32 << 5);
            assert_eq!(*(header.0.as_ptr().add(0x24) as *const u16), 1);
            assert_eq!(*(header.0.as_ptr().add(0x26) as *const u16), 24);
            assert_eq!(*(header.0.as_ptr().add(0x2a) as *const u16), 0xa000); // wrapped 0xfff -> 0x000
            assert_eq!(*(p0 as *const u64), 0);
            assert_eq!(*(p0.add(0x08) as *const u32), 5);
            assert_eq!(*(p0.add(0x0c) as *const u16), 0xe000); // bits 13..15 kept, bit 12 cleared, seq12=0
            assert_eq!(*p0.add(0x0e), 24);
            assert_eq!(*p0.add(0x0f), 37);
        }

        // Slow grow path: used=24, payload_size=32 -> total=48, 24+48=72 > 64.
        let p1 = unsafe { anim_push_command_slot_inner(header.0.as_mut_ptr(), 3, 2, 32, mock_reserve) };
        assert_eq!(GROW_CALLS.load(SeqCst), 1);
        assert_eq!(p1, unsafe { (std::ptr::addr_of_mut!(GROW_BUF) as *mut u8).add(256 - 72) });
        unsafe {
            assert_eq!(*(header.0.as_ptr().add(0x2a) as *const u16), 0xa001);
            assert_eq!(*(p1.add(0x0c) as *const u16) & 0x1fff, 1);
            assert_eq!(*p1.add(0x0e), 48);
            assert_eq!(*p1.add(0x0f), 2);
        }
    }

    #[test]
    fn anim_build_bone_skinning_matrices_matches_scalar_and_collapsed_zero_scale() {
        // 3 bones total (`total_bones = 3`, `split = 3`, `remap_stride = 4`):
        //   bone 0: root (slot 0), identity rot, t=(1,2,3), s=(1,1,1)
        //   bone 1: child of 0 (slot 1), 90 deg around Z, t=(4,5,6), s=(2,3,4)
        //   bone 2: child of 1 (slot 2), bitmask bit SET -> collapsed to bone 2's (q, t) with s=0!
        #[repr(C, align(16))]
        struct Aligned<const N: usize>([u8; N]);

        let total_bones = 3usize;
        let remap_stride = 4usize;
        // Layout inside `buf_base`:
        //   [0 .. 144): local QTS (3*48)
        //   [144 .. 192): root QTS (48)
        //   [192 .. 336): world QTS (3*48) -> world_base = 192 = total_bones*48 + 0x30
        //   [336 .. 344): remap_base (4*i16) -> total_bones*96 + 0x30 = 288+48 = 336
        //   [344 .. 352): parent_table (4*i16)
        //   [352 .. 368): bitmask (u32s)
        let mut buf = Aligned([0u8; 512]);
        let buf_ptr = buf.0.as_mut_ptr();
        let world_base = unsafe { buf_ptr.add(total_bones * 48 + 0x30) };
        let remap_base = unsafe { buf_ptr.add(total_bones * 96 + 0x30) as *mut i16 };
        let parent_table = unsafe { remap_base.add(remap_stride) };
        let bitmask = unsafe { parent_table.add(remap_stride) as *mut u32 };

        let s2 = std::f32::consts::FRAC_1_SQRT_2;
        let qts0 = Qts { q: [0.0, 0.0, 0.0, 1.0], t: [1.0, 2.0, 3.0, 0.0], s: [1.0, 1.0, 1.0, 0.0] };
        let qts1 = Qts { q: [0.0, 0.0, s2, s2], t: [4.0, 5.0, 6.0, 0.0], s: [2.0, 3.0, 4.0, 0.0] };
        let qts2 = Qts { q: [0.0, 0.0, 0.0, 1.0], t: [7.0, 8.0, 9.0, 0.0], s: [1.0, 1.0, 1.0, 0.0] };
        unsafe {
            store_qts(world_base, qts0);
            store_qts(world_base.add(48), qts1);
            store_qts(world_base.add(96), qts2);
            *remap_base = 0;
            *remap_base.add(1) = 1;
            *remap_base.add(2) = 2;
            *parent_table = -1;
            *parent_table.add(1) = 0;
            *parent_table.add(2) = 1;
            *bitmask = 1u32 << 2; // collapse bone 2
        }

        // Inverse bind-pose matrices (4x4 column-major, 64 B each).
        let mut inv_binds = Aligned([0u8; 3 * 64]);
        let mats_f32 = inv_binds.0.as_mut_ptr() as *mut f32;
        let m0: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -1.0, -2.0, -3.0, 1.0,
        ];
        let m1: [f32; 16] = [
            0.5, 0.25, -0.5, 0.0,
            -0.25, 1.0, 0.5, 0.0,
            0.5, -0.5, 0.75, 0.0,
            1.0, -2.0, 0.5, 1.0,
        ];
        let m2 = m0;
        unsafe {
            std::ptr::copy_nonoverlapping(m0.as_ptr(), mats_f32, 16);
            std::ptr::copy_nonoverlapping(m1.as_ptr(), mats_f32.add(16), 16);
            std::ptr::copy_nonoverlapping(m2.as_ptr(), mats_f32.add(32), 16);
        }

        // Direct parents array (`group + 0x40`) and inv_bind_lo (`group + 0x30`).
        let direct_parents: [i16; 3] = [-1, 0, 1];
        let mut group = Aligned([0u8; 0x80]);
        let mut skel = Aligned([0u8; 0x200]);
        unsafe {
            *(group.0.as_mut_ptr().add(0x30) as *mut *const u8) = inv_binds.0.as_ptr();
            *(group.0.as_mut_ptr().add(0x40) as *mut *const i16) = direct_parents.as_ptr();
            *(skel.0.as_mut_ptr() as *mut *const u8) = buf_ptr;
            *(skel.0.as_mut_ptr().add(0x18) as *mut *const u8) = group.0.as_ptr();
            *(skel.0.as_mut_ptr().add(0x1d0) as *mut i32) = 3; // split
            *(skel.0.as_mut_ptr().add(0x1d4) as *mut u32) = remap_stride as u32;
            *(skel.0.as_mut_ptr().add(0x1d8) as *mut i32) = total_bones as i32;
        }

        let indices: [u16; 3] = [0, 1, 2];
        let mut out = Aligned([0u8; 3 * 48]);
        recomp_anim_build_bone_skinning_matrices(
            skel.0.as_ptr(),
            out.0.as_mut_ptr(),
            3,
            indices.as_ptr(),
        );

        let out_f32 = unsafe { std::slice::from_raw_parts(out.0.as_ptr() as *const f32, 3 * 12) };
        // Bone 0: world = T(1,2,3), inv_bind = T(-1,-2,-3) -> identity 3x4!
        let exp0 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for k in 0..12 {
            assert!((out_f32[k] - exp0[k]).abs() < 1e-5, "bone 0[{k}]: got {} exp {}", out_f32[k], exp0[k]);
        }
        // Bone 1: world rot90Z * diag(2,3,4) -> col0=(0,2,0), col1=(-3,0,0), col2=(0,0,4), t=(4,5,6).
        // Column j of W*M1: col_j = M1[4j]*c0 + M1[4j+1]*c1 + M1[4j+2]*c2 (+ t for j=3).
        let c0 = [0.0f32, 2.0, 0.0];
        let c1 = [-3.0f32, 0.0, 0.0];
        let c2 = [0.0f32, 0.0, 4.0];
        let t1 = [4.0f32, 5.0, 6.0];
        for row in 0..3 {
            for col in 0..4 {
                let mut exp = m1[col * 4] * c0[row] + m1[col * 4 + 1] * c1[row] + m1[col * 4 + 2] * c2[row];
                if col == 3 {
                    exp += t1[row];
                }
                let got = out_f32[12 + row * 4 + col];
                assert!((got - exp).abs() < 1e-4, "bone 1 r{row}c{col}: got {got} exp {exp}");
            }
        }
        // Bone 2: collapsed (bit 2 set, parent 1 clear -> uses bone 2's t=(7,8,9) with scale=0!).
        let exp2 = [0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 9.0];
        for k in 0..12 {
            assert!((out_f32[24 + k] - exp2[k]).abs() < 1e-5, "bone 2[{k}]: got {} exp {}", out_f32[24 + k], exp2[k]);
        }
    }

    #[test]
    fn anim_alloc_mt_frame_data_zeroes_exact_51_bytes_and_refills() {
        let mut chunk = vec![0xaau8; 0x88 * 4];
        let mut pool = MtFramePool { ptr: chunk.as_mut_ptr(), used: 0, cap: 2 };
        let mut tls_slot: *mut MtFramePool = &mut pool;
        static SLOW_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe fn fake_slow(slot: *mut *mut MtFramePool) -> *mut u8 {
            SLOW_HITS.fetch_add(1, Relaxed);
            unsafe {
                let p = *slot;
                (*p).cap = 4;
                let s = (*p).ptr.add((*p).used as usize * 0x88);
                anim_zero_mt_frame_slot(s);
                (*p).used += 1;
                s
            }
        }
        unsafe {
            let s0 = anim_alloc_mt_frame_data_fast(&mut tls_slot, fake_slow);
            assert_eq!(s0, chunk.as_mut_ptr());
            assert_eq!(pool.used, 1);
            assert_eq!(SLOW_HITS.load(Relaxed), 0);
            // Exact bytes zeroed: [0x00..0x19), [0x20..0x39), [0x80]; all others stay 0xaa.
            for i in 0..0x88 {
                let expect = if i < 0x19 || (0x20..0x39).contains(&i) || i == 0x80 { 0x00 } else { 0xaa };
                assert_eq!(chunk[i], expect, "byte {i:#x}");
            }
            let s1 = anim_alloc_mt_frame_data_fast(&mut tls_slot, fake_slow);
            assert_eq!(s1, chunk.as_mut_ptr().add(0x88));
            assert_eq!(SLOW_HITS.load(Relaxed), 0);
            // 3rd alloc hits cap == 2 -> invokes slow path.
            let s2 = anim_alloc_mt_frame_data_fast(&mut tls_slot, fake_slow);
            assert_eq!(s2, chunk.as_mut_ptr().add(0x88 * 2));
            assert_eq!(SLOW_HITS.load(Relaxed), 1);
            assert_eq!(pool.used, 3);
        }
    }

    #[test]
    fn anim_lookup_bone_channel_params_covers_all_six_branches() {
        // Set up synthetic table for indices 0..5.
        let mut tbl = vec![0u8; 5 * 24];
        let mut group = vec![0u8; 128];
        let mut base0 = vec![0u8; 64];
        let mut arr16 = [0u32; 8];
        let mut arr32 = [0u32; 16];
        arr16[1] = 0x1111_0004;
        arr16[2] = 0x2222_0008;
        arr32[1] = 0x3333_0004;
        arr32[2] = 0x4444_0008;
        arr32[3] = 0x5555_000c;
        arr32[4] = 0x6666_0010;
        arr32[5] = 0x7777_0014;
        arr32[7] = 0x8888_001c;
        unsafe {
            *(group.as_mut_ptr().add(0x08) as *mut *const u8) = arr16.as_ptr() as *const u8;
            *(group.as_mut_ptr().add(0x18) as *mut *const u8) = arr32.as_ptr() as *const u8;
            *(base0.as_mut_ptr().add(0x08) as *mut *const u8) = group.as_ptr();
        }
        // idx 0: flags = 0 (inactive)
        tbl[0x14] = 0x00;
        // idx 1: flags = 0x03 ((flags & 6) == 2 -> arr16 path)
        tbl[24 + 0x14] = 0x03;
        // idx 2: flags = 0x07 (flags & 6 == 6 != 2, flags & 2 != 0 -> arr32 v4/vc, out_d=0)
        tbl[48 + 0x14] = 0x07;
        // idx 3: flags = 0x09 (flags & 2 == 0, flags & 8 != 0 -> 1.0f, vc/vc, v14, v1c)
        tbl[72 + 0x14] = 0x09;
        // idx 4: flags = 0x01 (full 6 fields from arr32)
        tbl[96 + 0x14] = 0x01;

        let run = |idx: u32| -> [u32; 6] {
            let mut o = [0xdead_beefu32; 6];
            unsafe {
                anim_lookup_bone_channel_params_inner(
                    5,
                    tbl.as_ptr(),
                    base0.as_ptr(),
                    idx,
                    &mut o[0],
                    &mut o[1],
                    &mut o[2],
                    &mut o[3],
                    &mut o[4],
                    &mut o[5],
                );
            }
            o
        };
        // Out of range: out_f untouched!
        assert_eq!(run(5), [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0xdead_beef]);
        // Inactive
        assert_eq!(run(0), [0, 0, 0, 0, 0, 0]);
        // (flags & 6) == 2
        assert_eq!(run(1), [0x1111_0004, 0x1111_0004, 0, 0, 0x2222_0008, 0x2222_0008]);
        // flags & 6 == 6, flags & 2 != 0
        assert_eq!(run(2), [0x3333_0004, 0x3333_0004, 0x7777_0014, 0, 0x5555_000c, 0x5555_000c]);
        // flags & 8 != 0
        assert_eq!(run(3), [0x3f80_0000, 0x3f80_0000, 0x7777_0014, 0x8888_001c, 0x5555_000c, 0x5555_000c]);
        // Default full 6-field read
        assert_eq!(run(4), [0x3333_0004, 0x4444_0008, 0x7777_0014, 0x8888_001c, 0x5555_000c, 0x6666_0010]);
    }

    #[test]
    fn anim_evaluate_motion_tree_traverses_children_siblings_and_collects() {
        // Node pool: 3 nodes at offsets 0x80 (root), 0x100 (child0), 0x180 (child1).
        let mut pool0_mem = vec![0u8; 0x300];
        let pool0_base = pool0_mem.as_mut_ptr() as usize;
        let pool1_base = pool0_base;
        #[repr(C, align(16))]
        struct Aligned<const N: usize>([u8; N]);
        let mut node_data = [Aligned([0u8; 0x40]), Aligned([0u8; 0x40]), Aligned([0u8; 0x40])];
        let mut fchunk = vec![0u8; 0x88 * 8];
        let mut fpool = MtFramePool { ptr: fchunk.as_mut_ptr(), used: 0, cap: 8 };
        let mut tls_slot: *mut MtFramePool = &mut fpool;

        static EVAL_ORDER: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        extern "win64" fn fake_eval(_iter: *mut u8, node: *mut u8) {
            unsafe {
                let tag = *node.add(0x15);
                EVAL_ORDER.lock().unwrap().push(tag);
                // Mark child frame slot active (`[fslot+0x14] & 0x7fff != 0`) for child0, inactive for child1.
                let data = *(node.add(0x28) as *const *mut u8);
                let fslot = *(data.add(0x10) as *const *mut u8);
                if tag == 1 {
                    *(fslot.add(0x14) as *mut u32) = 1;
                }
            }
        }
        extern "win64" fn noop2(_a: *mut u8, _b: *mut u8) {}
        extern "win64" fn noop3(_a: *mut u8, _b: *const u8, _c: u8) {}
        unsafe fn panic_slow(_: *mut *mut MtFramePool) -> *mut u8 {
            panic!("unexpected refill")
        }

        let r = unsafe { pool0_mem.as_mut_ptr().add(0x80) };
        let c0 = unsafe { pool0_mem.as_mut_ptr().add(0x100) };
        let c1 = unsafe { pool0_mem.as_mut_ptr().add(0x180) };
        unsafe {
            for (i, n) in [r, c0, c1].iter().enumerate() {
                *(n.add(0x0a) as *mut u16) = 1; // keep refcount > 0 so dtor not called
                *n.add(0x14) = 0x05; // default child collector
                *n.add(0x15) = i as u8; // test identifier
                *(n.add(0x28) as *mut *mut u8) = node_data[i].0.as_mut_ptr();
                *(node_data[i].0.as_mut_ptr().add(0x08) as *mut *mut u8) = *n;
            }
            // root -> child0 -> sibling child1
            *(r.add(0x18) as *mut u32) = 0x100;
            *(c0.add(0x1c) as *mut u32) = 0x180;
        }

        let mut stack = vec![0u8; 0x200];
        let weights: [u64; 1] = [0x1234_5678_9abc_def0];
        let mut iter = Aligned([0u8; 0x40]);
        let mut desc = Aligned([0u8; 0x40]);
        let mut complete = 0u8;
        unsafe {
            *(stack.as_mut_ptr() as *mut *mut u8) = r;
            *(desc.0.as_mut_ptr().add(0x08) as *mut *mut u8) = stack.as_mut_ptr();
            *(desc.0.as_mut_ptr().add(0x18) as *mut *const u64) = weights.as_ptr();
            *(desc.0.as_mut_ptr().add(0x20) as *mut u16) = 1;
            *desc.0.as_mut_ptr().add(0x22) = 0x77; // frame_tag
        }
        EVAL_ORDER.lock().unwrap().clear();
        let cb = MtEvalCallbacks {
            pool0_ptr: &pool0_base,
            pool1_ptr: &pool1_base,
            tls_slot: &mut tls_slot,
            alloc_slow: panic_slow,
            eval_weights: fake_eval,
            node26_pre: noop2,
            node26_post: noop2,
            post_finalize: noop3,
        };
        let ret = unsafe {
            anim_evaluate_motion_tree_inner(iter.0.as_mut_ptr(), desc.0.as_mut_ptr(), &mut complete, &cb)
        };
        assert_eq!(ret, 0);
        assert_eq!(complete, 1);
        assert_eq!(*EVAL_ORDER.lock().unwrap(), vec![1, 2, 0]);
        assert_eq!(fpool.used, 3);
        // Root's frame slot should have collected 2 children: [child0_slot, null]
        unsafe {
            let root_slot = *(node_data[0].0.as_ptr().add(0x10) as *const *const u8);
            let c0_slot = *(node_data[1].0.as_ptr().add(0x10) as *const *const u8);
            assert_eq!(*root_slot.add(0x80), 2);
            let collected = root_slot.add(0x40) as *const *const u8;
            assert_eq!(*collected, c0_slot);
            assert!((*collected.add(1)).is_null());
            // Weights top propagated into node_data[i]+0x1c, state finished == 1.
            assert_eq!(std::ptr::read_unaligned(node_data[0].0.as_ptr().add(0x1c) as *const u64), weights[0]);
            assert_eq!(node_data[0].0[0x18], 1);
        }
    }

    #[test]
    fn anim_reset_command_buffer_handles_fast_and_cleanup_paths() {
        static FREED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static CLEANED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        extern "win64" fn fake_free(_: *mut u8) {
            FREED.fetch_add(1, Relaxed);
        }
        extern "win64" fn fake_cleanup(_: *mut u8) {
            CLEANED.fetch_add(1, Relaxed);
        }

        // Fast path: head == null, flags = 0x4123 (no 0x1000 bit)
        #[repr(C, align(16))]
        struct AlignedBuf([u8; 0x30]);
        let mut buf = AlignedBuf([0xffu8; 0x30]);
        unsafe {
            *(buf.0.as_mut_ptr() as *mut u64) = 0;
            *(buf.0.as_mut_ptr().add(0x2a) as *mut u16) = 0x4123;
            anim_reset_command_buffer_inner(buf.0.as_mut_ptr(), fake_free, fake_cleanup);
            assert_eq!(FREED.load(Relaxed), 0);
            assert_eq!(CLEANED.load(Relaxed), 0);
            assert_eq!(*(buf.0.as_ptr().add(0x2a) as *const u16), 0x4000);
            assert!(buf.0[0x10..0x28].iter().all(|&b| b == 0));
        }

        // Slow path: non-null head + 2 slots (1 with 0x10 bit set)
        let mut backing = [0u8; 64];
        backing[16 + 0x0d] = 0x10;
        backing[16 + 0x0e] = 24;
        backing[40 + 0x0d] = 0x00;
        backing[40 + 0x0e] = 24;
        let mut dummy_head = 0u8;
        unsafe {
            *(buf.0.as_mut_ptr() as *mut *mut u8) = &mut dummy_head;
            *(buf.0.as_mut_ptr().add(0x08) as *mut *mut u8) = backing.as_mut_ptr();
            *(buf.0.as_mut_ptr().add(0x24) as *mut u16) = 2; // count
            *(buf.0.as_mut_ptr().add(0x26) as *mut u16) = 48; // used
            *(buf.0.as_mut_ptr().add(0x28) as *mut u16) = 64; // cap -> start = 64 - 48 = 16
            *(buf.0.as_mut_ptr().add(0x2a) as *mut u16) = 0x5fff;
            anim_reset_command_buffer_inner(buf.0.as_mut_ptr(), fake_free, fake_cleanup);
            assert_eq!(FREED.load(Relaxed), 1);
            assert_eq!(CLEANED.load(Relaxed), 1);
            assert_eq!(*(buf.0.as_ptr() as *const u64), 0);
            assert_eq!(*(buf.0.as_ptr().add(0x2a) as *const u16), 0x4000);
            assert!(buf.0[0x10..0x28].iter().all(|&b| b == 0));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn audio_vector_biquad_256_matches_scalar_reference_and_state() {
        if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        // Test both gentle lowpass and high-Q resonant filter across 256 samples.
        for &(b0, b1, b2, a1, a2) in &[
            (0.067455f32, 0.134911, 0.067455, -1.14298, 0.41280),
            (0.020083f32, 0.040167, 0.020083, -1.561018, 0.641352),
        ] {
            let mut input = [0.0f32; 256];
            for (i, x) in input.iter_mut().enumerate() {
                *x = ((i as f32 * 0.37).sin() * 0.7) + ((i as f32 * 1.13).cos() * 0.25);
            }
            let mut ref_buf = input;
            let mut simd_buf = input;
            let mut ref_st = [0.15f32, -0.08, 0.22, -0.11];
            let mut simd_st = ref_st;

            let (mut y1, mut y2, mut x1, mut x2) = (ref_st[0], ref_st[1], ref_st[2], ref_st[3]);
            for s in &mut ref_buf {
                let x = *s;
                let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                *s = y;
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = y;
            }
            ref_st = [y1, y2, x1, x2];

            unsafe {
                audio_vector_biquad_256_simd(
                    simd_buf.as_mut_ptr(),
                    b0,
                    b1,
                    b2,
                    a1,
                    a2,
                    &mut simd_st,
                );
            }

            let max_diff = ref_buf
                .iter()
                .zip(simd_buf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "biquad max_diff={max_diff}");
            for k in 0..4 {
                assert!(
                    (ref_st[k] - simd_st[k]).abs() < 1e-5,
                    "state[{k}] mismatch: ref={} simd={}",
                    ref_st[k],
                    simd_st[k]
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn task_bitsliced7_add_and_release_are_bit_exact_across_all_128_values() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Build a synthetic scheduler (`0x1b40` bytes) + 4-row conflict matrix (`4 * 0x220`).
        #[repr(C, align(32))]
        struct AlignedSched([u8; 0x1c00]);
        #[repr(C, align(32))]
        struct AlignedMatrix([u8; 4 * 0x220]);

        let mut sched = AlignedSched([0u8; 0x1c00]);
        let mut matrix = AlignedMatrix([0u8; 4 * 0x220]);
        let mut ref_counters = [0u8; 4352];

        // Seed counters with every possible value 0..128 across bit positions (including
        // sparse zero 32-byte regions and dense wrap-around 127 -> 0 boundaries).
        let set_counter = |buf: &mut [u8], bit: usize, val: u8| {
            let byte = bit >> 3;
            let mask = 1u8 << (bit & 7);
            for p in 0..7 {
                let off = 0x310 + p * 0x220 + byte;
                if ((val >> p) & 1) != 0 {
                    buf[off] |= mask;
                } else {
                    buf[off] &= !mask;
                }
            }
            let nz_off = 0x11f0 + byte;
            if (val & 0x7f) != 0 {
                buf[nz_off] |= mask;
            } else {
                buf[nz_off] &= !mask;
            }
        };
        let get_counter = |buf: &[u8], bit: usize| -> (u8, bool) {
            let byte = bit >> 3;
            let mask = 1u8 << (bit & 7);
            let mut val = 0u8;
            for p in 0..7 {
                if (buf[0x310 + p * 0x220 + byte] & mask) != 0 {
                    val |= 1u8 << p;
                }
            }
            let nz = (buf[0x11f0 + byte] & mask) != 0;
            (val, nz)
        };

        for bit in 0..512 {
            let v = (bit % 128) as u8;
            ref_counters[bit] = v;
            set_counter(&mut sched.0, bit, v);
        }
        // Row 0: sparse (only bytes 0..32 and 320..352 non-zero -> tests zero-skip + carry stop + wrap)
        for b in 0..32 {
            matrix.0[b] = 0xa5;
        }
        matrix.0[15] = 0xff; // includes bit 127 (counter == 127 -> wraps to 0!)
        for b in 320..352 {
            matrix.0[b] = 0x3c;
        }
        // Row 1: dense all-ones across first 64 bytes
        for b in 0..64 {
            matrix.0[0x220 + b] = 0xff;
        }

        unsafe {
            *(sched.0.as_mut_ptr().add(0x1aa0) as *mut *const u8) = matrix.0.as_ptr();

            // Apply row 0 add twice, then row 1 add once, then row 0 release once, then row 1 release once.
            for &(row_idx, is_add) in &[(0usize, true), (0, true), (1, true), (0, false), (1, false)] {
                if is_add {
                    task_bitsliced7_add_row_avx2(
                        sched.0.as_mut_ptr(),
                        matrix.0.as_ptr().add(row_idx * 0x220),
                    );
                } else {
                    task_release_conflict_bitsliced7_avx2(sched.0.as_mut_ptr(), row_idx as i16);
                }
                for bit in 0..4352 {
                    let m = (matrix.0[row_idx * 0x220 + (bit >> 3)] >> (bit & 7)) & 1;
                    if m != 0 {
                        ref_counters[bit] = if is_add {
                            ref_counters[bit].wrapping_add(1) & 0x7f
                        } else {
                            ref_counters[bit].wrapping_sub(1) & 0x7f
                        };
                    }
                    let (got, nz) = get_counter(&sched.0, bit);
                    assert_eq!(got, ref_counters[bit], "bit {bit} counter mismatch");
                    assert_eq!(nz, ref_counters[bit] != 0, "bit {bit} nz mismatch");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn task_propagate_conflict_graph_dispatches_in_msb_order_and_refreshes_mask() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        #[repr(C, align(32))]
        struct AlignedSched([u8; 0x1c00]);
        #[repr(C, align(32))]
        struct AlignedMatrix([u8; 4 * 0x220]);

        let mut sched = AlignedSched([0u8; 0x1c00]);
        let mut matrix = AlignedMatrix([0u8; 4 * 0x220]);
        let mut task0 = [0u8; 0x100];
        let mut task1 = [0u8; 0x100];
        task0[0x73] = 3; // want_cat match
        task0[0xc8] = 5; // prio >= min_prio
        task1[0x73] = 2; // goes to out_list
        task1[0xc8] = 4;

        let task_ptrs = [task0.as_mut_ptr(), task1.as_mut_ptr()];
        let mut out_list = [0u8; 64];
        let mut out_first: *mut u8 = std::ptr::null_mut();

        // Task 0 conflicts with Task 1 (bit 1 -> MSB bit 62 of u64 word 0!).
        // Set bit 62 in matrix row 0: byte 7 bit 6 in little-endian u64!
        let bit_for = |idx: usize| -> u64 { 1u64 << (63 - (idx & 63)) };
        unsafe {
            *(matrix.0.as_mut_ptr() as *mut u64) = bit_for(1);
            // Enable mask refresh mode (`+0x1851 = 1`, `+0x1850 = 1`) and pending bits 0 & 1.
            sched.0[0x1851] = 1;
            sched.0[0x1850] = 1;
            sched.0[0x1b38] = 0xff; // negative -> read per-task prio from task[0xc8]
            *(sched.0.as_mut_ptr().add(0x1870) as *mut u64) = bit_for(0) | bit_for(1);
            *(sched.0.as_mut_ptr().add(0x1a90) as *mut u16) = 0;
            *(sched.0.as_mut_ptr().add(0x1a92) as *mut u16) = 1;
            *(sched.0.as_mut_ptr().add(0x1a94) as *mut u16) = 2;
            *(sched.0.as_mut_ptr().add(0x1aa0) as *mut *const u8) = matrix.0.as_ptr();
            *(sched.0.as_mut_ptr().add(0x1ab0) as *mut *const *mut u8) = task_ptrs.as_ptr();

            extern "win64" fn noop_notify(_: *mut u8, _: *mut u8) {}
            extern "win64" fn noop_init(_: *mut u8, _: *mut u8, _: u64) {}
            extern "win64" fn noop_exec(_: *mut u8, _: u64, _: u32, _: u32) {}
            extern "win64" fn noop_done(_: *mut u8) {}

            // First propagate: dispatches task0 into out_first, adds row 0 -> blocks task1!
            task_propagate_conflict_graph_avx2(
                sched.0.as_mut_ptr(),
                out_list.as_mut_ptr(),
                &mut out_first,
                3,
                3,
                noop_notify,
                noop_init,
                noop_exec,
                noop_done,
            );
            assert_eq!(out_first, task0.as_mut_ptr());
            assert_eq!(task0[0x74], 5);
            assert_eq!(*(out_list.as_ptr().add(4) as *const u32), 0);
            assert_eq!(*(sched.0.as_ptr().add(0x1a94) as *const u16), 1);

            // Release task0 conflict -> task1 becomes unblocked, next propagate queues &task1[0x68].
            task_release_conflict_bitsliced7_avx2(sched.0.as_mut_ptr(), 0);
            out_first = std::ptr::null_mut();
            task_propagate_conflict_graph_avx2(
                sched.0.as_mut_ptr(),
                out_list.as_mut_ptr(),
                &mut out_first,
                3,
                3,
                noop_notify,
                noop_init,
                noop_exec,
                noop_done,
            );
            assert!(out_first.is_null());
            assert_eq!(*(out_list.as_ptr().add(4) as *const u32), 1);
            assert_eq!(
                *(out_list.as_ptr().add(8) as *const *mut u8),
                task1.as_mut_ptr().add(0x68)
            );
            assert_eq!(*(sched.0.as_ptr().add(0x1a94) as *const u16), 0);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn anim_build_bone_skinning_matrices_ex_matches_base_and_prepend_zero() {
        if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        #[repr(C, align(16))]
        struct Aligned<const N: usize>([u8; N]);

        // 2 bones, split = 2, remap = [0, 1], bitmask = 0
        let mut skel = Aligned([0u8; 0x200]);
        let mut buf = Aligned([0u8; 4096]);
        let mut first_group = Aligned([0u8; 0x40]);
        let mut inv_binds = Aligned([0u8; 2 * 64]);
        let mut out_base = Aligned([0u8; 2 * 48]);
        let mut out_ex = Aligned([0xffu8; 3 * 48]);
        let mut cfg = Aligned([0u8; 0x30]);

        unsafe {
            let total_bones = 2isize;
            *(skel.0.as_mut_ptr() as *mut *mut u8) = buf.0.as_mut_ptr();
            *(skel.0.as_mut_ptr().add(0x18) as *mut *mut u8) = first_group.0.as_mut_ptr();
            *(skel.0.as_mut_ptr().add(0x1d0) as *mut i32) = 2; // split
            *(skel.0.as_mut_ptr().add(0x1d4) as *mut u32) = 2; // remap_stride
            *(skel.0.as_mut_ptr().add(0x1d8) as *mut i32) = total_bones as i32;
            *(first_group.0.as_mut_ptr().add(0x30) as *mut *mut u8) = inv_binds.0.as_mut_ptr();

            // Write 2 world QTS transforms at buf + total_bones*48 + 0x30
            let w0 = buf.0.as_mut_ptr().offset(total_bones * 48 + 0x30) as *mut f32;
            // Bone 0: 90 deg around Z, trans (1, 2, 3), scale (2, 2, 2)
            let s45 = std::f32::consts::FRAC_1_SQRT_2;
            for (k, v) in [0.0f32, 0.0, s45, s45, 1.0, 2.0, 3.0, 0.0, 2.0, 2.0, 2.0, 0.0]
                .iter()
                .enumerate()
            {
                *w0.add(k) = *v;
            }
            // Bone 1: identity quat, trans (-4, 5, -6), scale (1, 0.5, 3)
            let w1 = w0.add(12);
            for (k, v) in [0.0f32, 0.0, 0.0, 1.0, -4.0, 5.0, -6.0, 0.0, 1.0, 0.5, 3.0, 0.0]
                .iter()
                .enumerate()
            {
                *w1.add(k) = *v;
            }

            // Remap = [0, 1]
            let remap = buf.0.as_mut_ptr().offset(total_bones * 96 + 0x30) as *mut i16;
            *remap.add(0) = 0;
            *remap.add(1) = 1;

            // Identity inv-bind matrices with small translations
            for b in 0..2 {
                let m = inv_binds.0.as_mut_ptr().add(b * 64) as *mut f32;
                *m.add(0) = 1.0;
                *m.add(5) = 1.0;
                *m.add(10) = 1.0;
                *m.add(12) = (b as f32) + 0.5;
                *m.add(13) = -0.25;
                *m.add(14) = 0.75;
                *m.add(15) = 1.0;
            }

            let indices = [0u16, 1u16];
            anim_build_bone_skinning_matrices_simd(
                skel.0.as_ptr(),
                out_base.0.as_mut_ptr(),
                2,
                indices.as_ptr(),
            );

            // Configure Ex with bone_indices = NULL (iterate 0..remap_stride) + prepend_zero = 1
            *(cfg.0.as_mut_ptr() as *mut *const u8) = skel.0.as_ptr();
            *(cfg.0.as_mut_ptr().add(0x08) as *mut *mut u8) = out_ex.0.as_mut_ptr();
            *(cfg.0.as_mut_ptr().add(0x10) as *mut u32) = 1;
            *(cfg.0.as_mut_ptr().add(0x18) as *mut *const u16) = std::ptr::null();
            *(cfg.0.as_mut_ptr().add(0x20) as *mut u16) = 0;
            cfg.0[0x22] = 0;
            cfg.0[0x23] = 1;

            extern "win64" fn noop_attach(_: *const u8, _: i32, _: *mut i32) -> i32 {
                0
            }
            extern "win64" fn noop_fallback(_: *const u8, _: i32, _: *mut u8) {}

            anim_build_bone_skinning_matrices_ex_simd(cfg.0.as_ptr(), noop_attach, noop_fallback);

            // First 48 bytes must be all zero; next 96 bytes must match `out_base` bit-for-bit!
            assert!(out_ex.0[..48].iter().all(|&b| b == 0));
            assert_eq!(&out_ex.0[48..144], &out_base.0[..96]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn anim_eval_linear_expr_batch_matches_scalar_reference() {
        let mut batch = Vec::<u8>::new();
        let (c0, c1, c2, c3) = (2u16, 2u16, 3u16, 2u16);
        for c in [c0, c1, c2, c3] {
            batch.extend_from_slice(&c.to_le_bytes());
        }
        // Ops: (src_idx, w_idx, dst_idx)
        let ops: [(u16, u16, u16); 9] = [
            // Group 0 (Vec3 add): non-aliasing & in-place aliasing (writes 3,4,5; sentinel at 6)
            (0, 32, 3),
            (3, 33, 3),
            // Group 1 (Vec3 scale-add): non-aliasing & in-place (writes 10,11,12; sentinel at 13)
            (7, 34, 10),
            (10, 35, 10),
            // Group 2 (Quat nlerp * src_q): positive q.w, negative q.w, in-place
            (16, 36, 20),
            (20, 37, 24),
            (24, 38, 24),
            // Group 3 (Scalar FMA)
            (28, 39, 29),
            (29, 40, 29),
        ];
        for (s, w, d) in ops {
            batch.extend_from_slice(&s.to_le_bytes());
            batch.extend_from_slice(&w.to_le_bytes());
            batch.extend_from_slice(&d.to_le_bytes());
        }
        let g0_data: [[f32; 3]; 2] = [[1.5, -2.25, 0.75], [-0.5, 4.0, 1.25]];
        let g1_data: [[f32; 3]; 2] = [[0.25, -0.5, 2.0], [1.0, 0.125, -0.75]];
        // Include positive w, negative w (shortest-arc flip), and near-identity
        let g2_data: [[f32; 4]; 3] = [
            [0.3, -0.4, 0.5, 0.70710677],
            [0.5, 0.5, -0.5, -0.5],
            [-0.1, 0.2, -0.3, 0.92736185],
        ];
        let g3_data: [f32; 2] = [3.5, -1.25];
        for v in g0_data.iter().chain(g1_data.iter()) {
            for f in v {
                batch.extend_from_slice(&f.to_le_bytes());
            }
        }
        for q in &g2_data {
            for f in q {
                batch.extend_from_slice(&f.to_le_bytes());
            }
        }
        for k in &g3_data {
            batch.extend_from_slice(&k.to_le_bytes());
        }

        let mut buf_got = vec![0.0f32; 48];
        buf_got[0..3].copy_from_slice(&[1.0, 2.0, -3.0]);
        buf_got[7..10].copy_from_slice(&[4.0, -2.0, 0.5]);
        // Unit starting quaternion at 16..20
        let q0 = [0.2f32, -0.3, 0.4, (1.0f32 - 0.04 - 0.09 - 0.16).sqrt()];
        buf_got[16..20].copy_from_slice(&q0);
        buf_got[28] = 2.25;
        buf_got[32..41].copy_from_slice(&[0.5, -0.75, 0.4, 0.25, 0.6, 0.85, 0.35, -2.0, 0.5]);
        // Sentinel guards right after 12-byte Vec3 destinations to ensure zero 4th-lane clobber
        buf_got[6] = 777.0;
        buf_got[13] = 888.0;

        let mut buf_ref = buf_got.clone();

        // Scalar reference matching exact algebra
        for (idx, &(s, w_i, d)) in ops[0..2].iter().enumerate() {
            let w = buf_ref[w_i as usize];
            for c in 0..3 {
                buf_ref[d as usize + c] = g0_data[idx][c] * w + buf_ref[s as usize + c];
            }
        }
        for (idx, &(s, w_i, d)) in ops[2..4].iter().enumerate() {
            let w = buf_ref[w_i as usize];
            for c in 0..3 {
                let sv = buf_ref[s as usize + c];
                buf_ref[d as usize + c] = (g1_data[idx][c] * sv) * w + sv;
            }
        }
        for (idx, &(s, w_i, d)) in ops[4..7].iter().enumerate() {
            let w = buf_ref[w_i as usize];
            let mut q = g2_data[idx];
            if q[3].is_sign_negative() {
                for c in 0..4 {
                    q[c] = -q[c];
                }
            }
            let dv = [w * q[0], w * q[1], w * q[2], w * (q[3] - 1.0) + 1.0];
            let inv = 1.0 / (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + dv[3] * dv[3]).sqrt();
            let dq = [dv[0] * inv, dv[1] * inv, dv[2] * inv, dv[3] * inv];
            let sq = [
                buf_ref[s as usize],
                buf_ref[s as usize + 1],
                buf_ref[s as usize + 2],
                buf_ref[s as usize + 3],
            ];
            // dst = sq * dq (Hamilton product)
            let out = [
                sq[3] * dq[0] + sq[0] * dq[3] + sq[1] * dq[2] - sq[2] * dq[1],
                sq[3] * dq[1] - sq[0] * dq[2] + sq[1] * dq[3] + sq[2] * dq[0],
                sq[3] * dq[2] + sq[0] * dq[1] - sq[1] * dq[0] + sq[2] * dq[3],
                sq[3] * dq[3] - sq[0] * dq[0] - sq[1] * dq[1] - sq[2] * dq[2],
            ];
            buf_ref[d as usize..d as usize + 4].copy_from_slice(&out);
        }
        for (idx, &(s, w_i, d)) in ops[7..9].iter().enumerate() {
            buf_ref[d as usize] = g3_data[idx] * buf_ref[w_i as usize] + buf_ref[s as usize];
        }

        let mut ptr = buf_got.as_mut_ptr();
        unsafe {
            anim_eval_linear_expr_batch_avx(batch.as_ptr(), &mut ptr as *const *mut f32);
        }

        // Sentinels untouched (strict 12-byte stores)
        assert_eq!(buf_got[6], 777.0);
        assert_eq!(buf_got[13], 888.0);

        for i in 0..buf_got.len() {
            let diff = (buf_got[i] - buf_ref[i]).abs();
            assert!(
                diff < 1e-5,
                "lane {i} mismatch: got={}, ref={}, diff={diff}",
                buf_got[i],
                buf_ref[i]
            );
        }

        // Empty batch must not dereference ctx
        let empty = [0u8; 8];
        unsafe {
            anim_eval_linear_expr_batch_avx(empty.as_ptr(), std::ptr::null());
        }
    }

    #[test]
    fn comp_find_extension_by_type_id_handles_mask_shift_and_hits() {
        let mut objs = [[0u8; 32]; 12];
        for (i, o) in objs.iter_mut().enumerate() {
            let id = (i as u32) * 2 + 1;
            o[0x10..0x14].copy_from_slice(&id.to_le_bytes());
        }
        let mut ptrs: Vec<*mut u8> = objs.iter_mut().map(|o| o.as_mut_ptr()).collect();
        let mut container = [0u8; 0x20];
        let mut bitmask = 0u32;
        for i in 0..12u32 {
            bitmask |= 1u32 << (i * 2 + 1);
        }
        unsafe {
            *(container.as_mut_ptr().add(0x04) as *mut u32) = ptrs.len() as u32;
            *(container.as_mut_ptr().add(0x08) as *mut *mut *mut u8) = ptrs.as_mut_ptr();
            *(container.as_mut_ptr().add(0x10) as *mut u64) = u64::from(bitmask) << 31;

            // Hit each present ID
            for i in 0..12 {
                let id = (i as u32) * 2 + 1;
                let got = comp_find_extension_by_type_id_inner(container.as_ptr(), id);
                assert_eq!(got, ptrs[i], "mismatch for id={id}");
            }
            // Bit not set in mask
            assert!(comp_find_extension_by_type_id_inner(container.as_ptr(), 2).is_null());
            // Shift >= 32 must produce low-32 mask 0 (`shlx r8, r8, rdx` + `test r8d, eax`), NOT wrap!
            assert!(comp_find_extension_by_type_id_inner(container.as_ptr(), 33).is_null());
            // Bit set in mask but absent from array
            *(container.as_mut_ptr().add(0x10) as *mut u64) = u64::from(bitmask | (1 << 2)) << 31;
            assert!(comp_find_extension_by_type_id_inner(container.as_ptr(), 2).is_null());
        }
    }

    #[test]
    fn task_deduplicate_merge_flags32_matches_quadratic_reference_small_and_large() {
        // Test across small (<24), medium (24..=256), and large (>256) paths
        for &n in &[0usize, 1, 2, 15, 64, 300] {
            let mut targets = [[0u8; 32]; 40];
            for (k, t) in targets.iter_mut().enumerate() {
                // Half negative (< 0 -> mergeable), half non-negative (>= 0 -> untouched)
                let flag: i16 = if k % 2 == 0 { -1 } else { 7 };
                t[0x14..0x16].copy_from_slice(&flag.to_le_bytes());
            }

            let mut buf_got = vec![0u8; n.max(1) * 32];
            for i in 0..n {
                let e = &mut buf_got[i * 32..(i + 1) * 32];
                let ptr = if i % 11 == 0 {
                    0u64
                } else {
                    targets[(i * 7 + 3) % targets.len()].as_mut_ptr() as u64
                };
                e[0x08..0x10].copy_from_slice(&ptr.to_le_bytes());
                let f12 = ((i as u16).wrapping_mul(13) & 0x0fff) | 1;
                let f14 = (i as u32).wrapping_mul(0x10101);
                let f1c = ((i as u16) << 3) ^ 0x55;
                let f1e = ((i as u16) * 19) | 0x80e0; // upper bits must NOT be OR'd!
                e[0x12..0x14].copy_from_slice(&f12.to_le_bytes());
                e[0x14..0x18].copy_from_slice(&f14.to_le_bytes());
                e[0x1c..0x1e].copy_from_slice(&f1c.to_le_bytes());
                e[0x1e..0x20].copy_from_slice(&f1e.to_le_bytes());
            }
            let mut buf_ref = buf_got.clone();

            // Exact O(N^2) reference matching +0x50a1190
            unsafe {
                if n >= 2 {
                    let arr = buf_ref.as_mut_ptr();
                    for i in 0..(n - 1) {
                        let di = arr.add(i * 32);
                        let p = *(di.add(0x08) as *const u64);
                        if p == 0 || *((p as *const u8).add(0x14) as *const i16) >= 0 {
                            continue;
                        }
                        for j in (i + 1)..n {
                            let dj = arr.add(j * 32);
                            if *(dj.add(0x08) as *const u64) == p {
                                *(di.add(0x12) as *mut u16) |= *(dj.add(0x12) as *const u16);
                                *(di.add(0x14) as *mut u32) |= *(dj.add(0x14) as *const u32);
                                *(di.add(0x1c) as *mut u16) |= *(dj.add(0x1c) as *const u16);
                                *(di.add(0x1e) as *mut u16) |= *(dj.add(0x1e) as *const u16) & 0x1f;
                                *(dj.add(0x08) as *mut u64) = 0;
                            }
                        }
                    }
                }

                let mut list = [0u8; 0x30];
                *(list.as_mut_ptr().add(0x24) as *mut u32) = n as u32;
                *(list.as_mut_ptr().add(0x28) as *mut *mut u8) = buf_got.as_mut_ptr();
                task_deduplicate_merge_flags32_inner(list.as_mut_ptr());
            }

            assert_eq!(buf_got, buf_ref, "dedup mismatch for n={n}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn light_build_desc_from_pool_covers_point_spot_capsule_area_and_zero_exit() {
        #[repr(align(16))]
        struct A16([u8; 0x100]);

        let mut g = A16([0u8; 0x100]);
        let mut extra = A16([0u8; 0x100]);
        let mut pool = A16([0u8; 0x100]);
        let mut out = A16([0u8; 0x100]);

        let pos = [10.0f32, -20.0, 30.0, 1.0, 2.0, 3.0];
        let dir = [0.0f32, 3.0, 4.0, 1.0, 0.0, 0.0];
        let colors = [0xff80_4020u32, 0x00ff_8000u32];
        let intens = [4.0f32, 0.0f32];
        let radii = [5.0f32, 8.0f32];
        let flags = [3u32 << 22, 0u32];
        let types = [2u8, 0x20u8];
        let inner = [40u8, 100u8];
        let outer = [80u8, 200u8];
        // Packed FP16 (0.5, 0.5) = 0x3800_3800 -> octahedral (0, 0, 1)
        let tangs = [0x3800_3800u32, 0x3800_3800u32];

        static SPOT_CALLED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        extern "win64" fn fake_spot(dst: *mut u8, inner_v: f32, outer_v: f32, _one: f32) {
            SPOT_CALLED.fetch_add(1, Relaxed);
            unsafe {
                *(dst.add(0x58) as *mut f32) = inner_v;
                *(dst.add(0x5c) as *mut f32) = outer_v;
            }
        }

        unsafe {
            let gp = g.0.as_mut_ptr();
            // color_scale_0 = [2, 2, 2, 2], inten_mult_0 = 1.5
            *(gp as *mut [f32; 4]) = [2.0, 2.0, 2.0, 1.5];
            // color_scale_1 = [1, 1, 1, 1], inten_mult_1 = 2.0
            *(gp.add(0x10) as *mut [f32; 4]) = [1.0, 1.0, 1.0, 2.0];
            *(gp.add(0x20) as *mut [f32; 4]) = [0.1, 0.2, 0.3, 0.4];
            *(gp.add(0x30) as *mut [f32; 4]) = [0.0, 0.0, 0.0, 0.0];
            *(gp.add(0x40) as *mut f32) = 2.0; // rad_mult
            *(gp.add(0x44) as *mut f32) = 0.5; // rad_flag_scale
            *(gp.add(0x48) as *mut f32) = 0.0; // force_emit = 0
            *(gp.add(0x54 + 3 * 4) as *mut f32) = 3.0; // alt_rad_table[3]

            *(pool.0.as_mut_ptr() as *mut *const f32) = pos.as_ptr();
            *(pool.0.as_mut_ptr().add(0x10) as *mut *const u32) = colors.as_ptr();
            *(pool.0.as_mut_ptr().add(0x20) as *mut *const f32) = intens.as_ptr();
            *(pool.0.as_mut_ptr().add(0x40) as *mut *const u32) = flags.as_ptr();
            *(pool.0.as_mut_ptr().add(0x90) as *mut *const u8) = types.as_ptr();

            *(extra.0.as_mut_ptr() as *mut *const f32) = dir.as_ptr();
            *(extra.0.as_mut_ptr().add(0x10) as *mut *const f32) = radii.as_ptr();
            *(extra.0.as_mut_ptr().add(0x40) as *mut *const u8) = inner.as_ptr();
            *(extra.0.as_mut_ptr().add(0x50) as *mut *const u8) = outer.as_ptr();
            *(extra.0.as_mut_ptr().add(0x60) as *mut *const u32) = tangs.as_ptr();
            *(extra.0.as_mut_ptr().add(0x68) as *mut u16) = 2;

            SPOT_CALLED.store(0, Relaxed);
            let ret = light_build_desc_from_pool_avx(
                extra.0.as_ptr(),
                pool.0.as_ptr(),
                0,
                1, // use_alt -> inten_mult_1=2.0, alt_rad_table[3]=3.0
                out.0.as_mut_ptr(),
                0.5, // intensity_scale -> 2.0 * 0.5 * 4.0 = 4.0
                1,   // flag_rad -> rad_flag_scale = 0.5 -> radius = (2.0*3.0*0.5)*5.0 = 15.0
                g.0.as_ptr(),
                fake_spot,
            );
            assert!((ret - 4.0).abs() < 1e-6);
            assert_eq!(SPOT_CALLED.load(Relaxed), 1);
            let op = out.0.as_ptr();
            assert_eq!(*(op as *const [f32; 4]), [10.0, -20.0, 30.0, 10.0]);
            let d = *(op.add(0x20) as *const [f32; 3]);
            assert!((d[0] - 0.0).abs() < 1e-5 && (d[1] - 0.6).abs() < 1e-5 && (d[2] - 0.8).abs() < 1e-5);
            let t = *(op.add(0x30) as *const [f32; 3]);
            assert!(t[0].abs() < 1e-5 && t[1].abs() < 1e-5 && (t[2] - 1.0).abs() < 1e-5);
            assert!((*(op.add(0x40) as *const f32) - 15.0).abs() < 1e-5);
            assert_eq!(*(op.add(0x7c) as *const u32), 0x2000);
            assert_eq!(*(op.add(0x84) as *const u32), 2);

            // Zero intensity + force_emit==0 -> early exit returning 0.0 without touching radius/flags
            out.0.fill(0);
            let ret0 = light_build_desc_from_pool_avx(
                extra.0.as_ptr(),
                pool.0.as_ptr(),
                1,
                0,
                out.0.as_mut_ptr(),
                1.0,
                0,
                g.0.as_ptr(),
                fake_spot,
            );
            assert_eq!(ret0, 0.0);
            assert_eq!(*(op.add(0x7c) as *const u32), 0);

            // Force emit on idx=1 (type 0x20 area light)
            *(gp.add(0x48) as *mut f32) = 1.0;
            let _ = light_build_desc_from_pool_avx(
                extra.0.as_ptr(),
                pool.0.as_ptr(),
                1,
                0,
                out.0.as_mut_ptr(),
                1.0,
                0,
                g.0.as_ptr(),
                fake_spot,
            );
            let k_area = f32::from_bits(0x3e00_8081);
            assert!((*(op.add(0x6c) as *const f32) - 100.0 * k_area).abs() < 1e-5);
            assert!((*(op.add(0x70) as *const f32) - 200.0 * k_area).abs() < 1e-5);
            assert_eq!(*(op.add(0x7c) as *const u32), 0x2000);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn occl_project_box_silhouette_projects_unclipped_and_rejects_correctly() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }

        // Identity-like projection matrix placing a box well inside 64x36 with w=2.0.
        let mat = [
            AlignedVec4([2.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 2.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([20.0, 16.0, 10.0, 2.0]),
        ];
        let box_verts = [
            AlignedVec4([0.0, 0.0, 0.0, 1.0]),
            AlignedVec4([4.0, 0.0, 0.0, 1.0]),
            AlignedVec4([4.0, 3.0, 0.0, 1.0]),
            AlignedVec4([0.0, 3.0, 0.0, 1.0]),
            AlignedVec4([0.0, 0.0, 5.0, 1.0]),
            AlignedVec4([4.0, 0.0, 5.0, 1.0]),
            AlignedVec4([4.0, 3.0, 5.0, 1.0]),
            AlignedVec4([0.0, 3.0, 5.0, 1.0]),
        ];
        // Silhouette row 0: 1 front face (n_front_faces=1), center vertex = 0, silhouette = [0, 1, 2, 3]
        let mut sil_table = [0u8; 34];
        sil_table[1] = 0;
        sil_table[2] = 1;
        sil_table[3] = 2;
        sil_table[4] = 3;
        sil_table[7] = 1;
        sil_table[11] = 0;
        let face_verts = [0u8; 16];
        let depth_scale = AlignedVec4([1.0, 1.0, 0.5, 1.0]);
        let mut out_min = AlignedVec4([0.0; 4]);
        let mut out_max = AlignedVec4([0.0; 4]);
        let mut out_min_z = AlignedVec4([0.0; 4]);
        let mut out_verts = [AlignedVec4([0.0; 4]); 12];
        let mut out_count = -1i32;

        let ret = unsafe {
            occl_project_box_silhouette_avx2(
                mat[0].0.as_ptr().cast(),
                box_verts[0].0.as_ptr().cast(),
                (4u16 << 8) | 0u16,
                depth_scale.0.as_ptr().cast(),
                1.0,
                out_min.0.as_mut_ptr().cast(),
                out_max.0.as_mut_ptr().cast(),
                out_min_z.0.as_mut_ptr().cast(),
                out_verts[0].0.as_mut_ptr().cast(),
                &mut out_count,
                sil_table.as_ptr(),
                face_verts.as_ptr(),
            )
        };
        assert_eq!(ret, 1);
        assert_eq!(out_count, 4);
        // x in [20/2, 28/2] = [10, 14], y in [16/2, 22/2] = [8, 11], z*0.5 = 5.0
        assert!((out_min.0[0] - 10.0).abs() < 1e-5);
        assert!((out_min.0[1] - 8.0).abs() < 1e-5);
        assert!((out_max.0[0] - 14.0).abs() < 1e-5);
        assert!((out_max.0[1] - 11.0).abs() < 1e-5);
        assert!((out_min_z.0[0] - 5.0).abs() < 1e-5);

        // Trivial reject behind near plane only (near_z = 20.0 > z=10.0) -> count=0, ret=1
        let ret_near = unsafe {
            occl_project_box_silhouette_avx2(
                mat[0].0.as_ptr().cast(),
                box_verts[0].0.as_ptr().cast(),
                (4u16 << 8) | 0u16,
                depth_scale.0.as_ptr().cast(),
                20.0,
                out_min.0.as_mut_ptr().cast(),
                out_max.0.as_mut_ptr().cast(),
                out_min_z.0.as_mut_ptr().cast(),
                out_verts[0].0.as_mut_ptr().cast(),
                &mut out_count,
                sil_table.as_ptr(),
                face_verts.as_ptr(),
            )
        };
        assert_eq!(ret_near, 1);
        assert_eq!(out_count, 0);
        assert_eq!(out_min_z.0, [0.0; 4]);

        // Trivial reject off-screen left (x < 0) -> count=0, ret=0
        let mat_left = [
            AlignedVec4([2.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 2.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([-50.0, 16.0, 10.0, 2.0]),
        ];
        let ret_left = unsafe {
            occl_project_box_silhouette_avx2(
                mat_left[0].0.as_ptr().cast(),
                box_verts[0].0.as_ptr().cast(),
                (4u16 << 8) | 0u16,
                depth_scale.0.as_ptr().cast(),
                1.0,
                out_min.0.as_mut_ptr().cast(),
                out_max.0.as_mut_ptr().cast(),
                out_min_z.0.as_mut_ptr().cast(),
                out_verts[0].0.as_mut_ptr().cast(),
                &mut out_count,
                sil_table.as_ptr(),
                face_verts.as_ptr(),
            )
        };
        assert_eq!(ret_left, 0);
        assert_eq!(out_count, 0);

        // Straddling box across ALL 5 frustum planes (left, right, top, bottom, near)
        let mat_clip = [
            AlignedVec4([50.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 40.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 4.0, 0.0]),
            AlignedVec4([-20.0, -10.0, 0.5, 2.0]),
        ];
        let ret_clip = unsafe {
            occl_project_box_silhouette_avx2(
                mat_clip[0].0.as_ptr().cast(),
                box_verts[0].0.as_ptr().cast(),
                (4u16 << 8) | 0u16,
                depth_scale.0.as_ptr().cast(),
                0.25,
                out_min.0.as_mut_ptr().cast(),
                out_max.0.as_mut_ptr().cast(),
                out_min_z.0.as_mut_ptr().cast(),
                out_verts[0].0.as_mut_ptr().cast(),
                &mut out_count,
                sil_table.as_ptr(),
                face_verts.as_ptr(),
            )
        };
        assert_eq!(ret_clip, 1);
        assert_eq!(out_count, 4);
        assert!(out_min.0[0].abs() < 1e-4, "left clipped to 0, got {}", out_min.0[0]);
        assert!(out_min.0[1].abs() < 1e-4, "top clipped to 0, got {}", out_min.0[1]);
        assert!((out_max.0[0] - 64.0).abs() < 1e-3, "right clipped to 64, got {}", out_max.0[0]);
        assert!((out_max.0[1] - 36.0).abs() < 1e-3, "bottom clipped to 36, got {}", out_max.0[1]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn occl_clip_poly_planes_match_scalar_reference() {
        use core::arch::x86_64::_mm_set1_ps;
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        fn scalar_clip(src: &[[f32; 4]], plane: u8, param: f32) -> Vec<[f32; 4]> {
            let dist = |v: [f32; 4]| -> f32 {
                match plane {
                    0 => v[0],
                    1 => param.mul_add(v[3], -v[0]),
                    2 => v[1],
                    3 => param.mul_add(v[3], -v[1]),
                    _ => v[2] - param,
                }
            };
            let n = src.len();
            if n == 0 {
                return Vec::new();
            }
            let mut out = Vec::new();
            let mut prev_v = src[n - 1];
            let mut prev_d = dist(prev_v);
            let mut prev_in = !prev_d.is_sign_negative();
            for &cur_v in src {
                let cur_d = dist(cur_v);
                let cur_in = !cur_d.is_sign_negative();
                if out.len() < 12 && prev_in != cur_in {
                    let den = cur_d - prev_d;
                    let mut p = [0.0f32; 4];
                    for k in 0..4 {
                        p[k] = (prev_v[k] * cur_d - cur_v[k] * prev_d) / den;
                    }
                    out.push(p);
                }
                if cur_in && out.len() < 12 {
                    out.push(cur_v);
                }
                prev_v = cur_v;
                prev_d = cur_d;
                prev_in = cur_in;
            }
            out
        }

        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f = |lo: f32, hi: f32| -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        };

        for trial in 0..1000 {
            let n = 3 + (trial % 7);
            let mut src = [AlignedVec4([0.0; 4]); 12];
            let mut dst = [AlignedVec4([0.0; 4]); 12];
            for i in 0..n {
                src[i] = AlignedVec4([
                    next_f(-50.0, 180.0),
                    next_f(-40.0, 120.0),
                    next_f(-2.0, 20.0),
                    next_f(0.5, 4.0),
                ]);
            }
            let src_slice: Vec<[f32; 4]> = src[..n].iter().map(|v| v.0).collect();
            for (plane, param) in [(0u8, 0.0f32), (1, 64.0), (2, 0.0), (3, 36.0), (4, 1.25)] {
                let expected = scalar_clip(&src_slice, plane, param);
                let got_cnt = unsafe {
                    let vp = _mm_set1_ps(param);
                    match plane {
                        0 => occl_clip_poly_plane_avx2::<0>(src.as_ptr(), dst.as_mut_ptr(), n as i32, vp),
                        1 => occl_clip_poly_plane_avx2::<1>(src.as_ptr(), dst.as_mut_ptr(), n as i32, vp),
                        2 => occl_clip_poly_plane_avx2::<2>(src.as_ptr(), dst.as_mut_ptr(), n as i32, vp),
                        3 => occl_clip_poly_plane_avx2::<3>(src.as_ptr(), dst.as_mut_ptr(), n as i32, vp),
                        _ => occl_clip_poly_plane_avx2::<4>(src.as_ptr(), dst.as_mut_ptr(), n as i32, vp),
                    }
                } as usize;
                assert_eq!(got_cnt, expected.len(), "trial {trial} plane {plane} count mismatch");
                for i in 0..got_cnt {
                    for k in 0..4 {
                        let tol = 1e-4 * expected[i][k].abs().max(1.0);
                        assert!(
                            (dst[i].0[k] - expected[i][k]).abs() <= tol,
                            "trial {trial} plane {plane} vert {i}[{k}]: got {} expected {}",
                            dst[i].0[k],
                            expected[i][k]
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn phys_compute_bound_composite_aabb_handles_sector_offset_and_children() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        unsafe extern "win64" fn panic_fallback(
            _: *const u8,
            _: *const [AlignedVec4; 4],
            _: *mut [f32; 4],
            _: *mut [f32; 4],
            _: u8,
        ) {
            panic!("unexpected fallback");
        }

        #[repr(C, align(16))]
        struct AlignedBuf([u8; 0x100]);

        let mut child0 = AlignedBuf([0; 0x100]);
        let mut child1 = AlignedBuf([0; 0x100]);
        let mut bound = AlignedBuf([0; 0x100]);
        let mut arch = AlignedBuf([0; 0x100]);
        let mut inst = AlignedBuf([0; 0x100]);

        // child0: local AABB [-1, -2, -3] .. [1, 2, 3]
        // child1: local AABB [0, 0, 0] .. [2, 4, 6]
        let c_mats = [
            // child0 at (+5, 0, 0)
            AlignedVec4([1.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 1.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([5.0, 0.0, 0.0, 1.0]),
            // child1 at (0, +10, 0), rotated 90 deg around Z: (x, y) -> (-y, x)
            AlignedVec4([0.0, 1.0, 0.0, 0.0]),
            AlignedVec4([-1.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([0.0, 10.0, 0.0, 1.0]),
            // child2 null slot
            AlignedVec4([1.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 1.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([0.0, 0.0, 0.0, 1.0]),
        ];
        let c_ptrs: [*const u8; 3] = [child0.0.as_ptr(), child1.0.as_ptr(), std::ptr::null()];

        unsafe {
            (child0.0.as_mut_ptr().add(0x20) as *mut [f32; 4]).write([1.0, 2.0, 3.0, 0.0]);
            (child0.0.as_mut_ptr().add(0x30) as *mut [f32; 4]).write([-1.0, -2.0, -3.0, 0.0]);
            (child1.0.as_mut_ptr().add(0x20) as *mut [f32; 4]).write([2.0, 4.0, 6.0, 0.0]);
            (child1.0.as_mut_ptr().add(0x30) as *mut [f32; 4]).write([0.0, 0.0, 0.0, 0.0]);

            bound.0[0x10] = 6; // phBoundComposite
            (bound.0.as_mut_ptr().add(0x9a) as *mut u16).write(3);
            (bound.0.as_mut_ptr().add(0x70) as *mut *const *const u8).write(c_ptrs.as_ptr());
            (bound.0.as_mut_ptr().add(0x78) as *mut *const [f32; 4]).write(c_mats[0].0.as_ptr().cast());

            (arch.0.as_mut_ptr().add(0x20) as *mut *const u8).write(bound.0.as_ptr());
            (inst.0.as_mut_ptr().add(0x08) as *mut *const u8).write(arch.0.as_ptr());
            // Identity rotation, pos=(2, 3, 4) with sector (sx=1, sy=-1) -> world=(34, -29, 4)
            (inst.0.as_mut_ptr().add(0x50) as *mut [f32; 4]).write([1.0, 0.0, 0.0, 0.0]);
            (inst.0.as_mut_ptr().add(0x60) as *mut [f32; 4]).write([0.0, 1.0, 0.0, 0.0]);
            (inst.0.as_mut_ptr().add(0x70) as *mut [f32; 4]).write([0.0, 0.0, 1.0, 0.0]);
            (inst.0.as_mut_ptr().add(0x80) as *mut [f32; 4]).write([2.0, 3.0, 4.0, 0.0]);
            (inst.0.as_mut_ptr().add(0x8c) as *mut i16).write(1);
            (inst.0.as_mut_ptr().add(0x8e) as *mut i16).write(-1);
        }

        // Parent frame at (30, -30, 0) -> local_pos = (4, 1, 4)
        let parent_mat = [
            AlignedVec4([1.0, 0.0, 0.0, 0.0]),
            AlignedVec4([0.0, 1.0, 0.0, 0.0]),
            AlignedVec4([0.0, 0.0, 1.0, 0.0]),
            AlignedVec4([30.0, -30.0, 0.0, 1.0]),
        ];
        let mut out_min = AlignedVec4([0.0; 4]);
        let mut out_max = AlignedVec4([0.0; 4]);

        unsafe {
            phys_compute_bound_composite_aabb_avx2(
                inst.0.as_ptr(),
                parent_mat[0].0.as_ptr().cast(),
                out_min.0.as_mut_ptr().cast(),
                out_max.0.as_mut_ptr().cast(),
                0,
                panic_fallback,
            );
        }
        // child0 world in parent: ctr=(9,1,4), ext=(1,2,3) -> [8,-1,1]..[10,3,7]
        // child1 world in parent: m0=(0,1,0), m1=(-1,0,0), ctr_l=(1,2,3), pos=(4,11,4)
        //   world_ctr = (4-2, 11+1, 4+3) = (2, 12, 7), world_ext = (2, 1, 3) -> [0,11,4]..[4,13,10]
        // Combined: [0, -1, 1] .. [10, 13, 10]
        assert!((out_min.0[0] - 0.0).abs() < 1e-5);
        assert!((out_min.0[1] - (-1.0)).abs() < 1e-5);
        assert!((out_min.0[2] - 1.0).abs() < 1e-5);
        assert!((out_max.0[0] - 10.0).abs() < 1e-5);
        assert!((out_max.0[1] - 13.0).abs() < 1e-5);
        assert!((out_max.0[2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn occl_mesh_outcodes_and_backface_det_match_reference() {
        let mut verts = [[0.0f32; 4]; 35];
        let mut seed = 0xabcd_ef01_2345_6789u64;
        let next_f = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + (((*s >> 32) as u32 & 0xffff) as f32 / 65535.0) * (hi - lo)
        };
        for v in &mut verts {
            let w = next_f(&mut seed, 0.2, 5.0);
            *v = [
                next_f(&mut seed, -2.0 * w, 150.0 * w),
                next_f(&mut seed, -2.0 * w, 90.0 * w),
                next_f(&mut seed, -0.01, 2.0),
                w,
            ];
        }
        // Boundary vertices hitting every exact bit: 0x01, 0x02, 0x04, 0x08, 0x10.
        verts[0] = [-2.0, 10.0, 1.0, 2.0]; // x <= -w -> 0x01
        verts[1] = [258.0, 10.0, 1.0, 2.0]; // 129*w <= x -> 0x02
        verts[2] = [10.0, -2.0, 1.0, 2.0]; // y <= -w -> 0x04
        verts[3] = [10.0, 146.0, 1.0, 2.0]; // 73*w <= y -> 0x08
        verts[4] = [10.0, 10.0, 1e-4, 2.0]; // z <= 1e-4 -> 0x10
        verts[5] = [10.0, 10.0, 1.0, 2.0]; // strictly inside -> 0x00

        let mut avx_codes = [0u8; 256];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            unsafe { occl_mesh_compute_outcodes_avx2(verts.as_ptr(), verts.len(), &mut avx_codes) };
            assert_eq!(avx_codes[0], 0x01);
            assert_eq!(avx_codes[1], 0x02);
            assert_eq!(avx_codes[2], 0x04);
            assert_eq!(avx_codes[3], 0x08);
            assert_eq!(avx_codes[4], 0x10);
            assert_eq!(avx_codes[5], 0x00);
            for i in 0..verts.len() {
                assert_eq!(avx_codes[i], occl_mesh_vertex_outcode_scalar(verts[i]), "vertex {i}");
            }
        }

        // Front-facing vs back-facing 3x3 determinant sign test (`w = 1`):
        // v0=(0,0,1,1), v1=(0,1,1,1), v2=(1,0,1,1): det_a = 0, det_b = 1*1*1 = 1 -> 0 < 1 (front).
        assert!(occl_mesh_tri_front_facing(
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
        ));
        assert!(!occl_mesh_tri_front_facing(
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
        ));
    }

    #[test]
    fn occl_rasterize_binned_triangles_matches_scalar_reference() {
        // Exact instruction-for-instruction scalar translation of `+0x5283bf0`.
        fn reference_raster(
            indices: &[u16],
            tris: &[[[f32; 4]; 4]],
            zbuf: &mut [f32; 3072],
            tile_origin: [f32; 4],
        ) {
            let tx = tile_origin[0];
            let ty = tile_origin[1];
            let x_off = [0.0f32, 0.5, 0.0, 0.5];
            let y_neg_off = [-0.0f32, -0.0, -0.5, -0.5];

            for &idx in indices {
                let tri = &tris[idx as usize];
                let c = tri[0];
                let b = tri[1];
                let a = tri[2];
                let bbox = tri[3];
                let (min_x, max_x, min_y, max_y) = (bbox[0], bbox[1], bbox[2], bbox[3]);

                let mut active_subs = Vec::new();
                for sy in 0..4usize {
                    let row_ok = min_y < ty + (((sy + 1) * 6) as f32) && ty + ((sy * 6) as f32) < max_y;
                    for sx in 0..4usize {
                        let col_ok =
                            min_x < tx + (((sx + 1) * 8) as f32) && tx + ((sx * 8) as f32) < max_x;
                        if !(row_ok && col_ok) {
                            continue;
                        }
                        let mut edge_ok = true;
                        for k in 0..3 {
                            let dx_c = if a[k] < -a[k] { 8.0f32 } else { 0.0f32 };
                            let dy_c = if !(b[k] < -b[k]) { 6.0f32 } else { 0.0f32 };
                            let mut corner = a[k] * tx;
                            corner = (-b[k]).mul_add(ty, corner);
                            corner = (-b[k]).mul_add(dy_c, corner);
                            corner = a[k].mul_add(dx_c, corner);
                            let lhs = (b[k] * 6.0f32).mul_add(-(sy as f32), corner);
                            let rhs = (-a[k]).mul_add((sx * 8) as f32, c[k]);
                            if !(lhs < rhs) {
                                edge_ok = false;
                                break;
                            }
                        }
                        if edge_ok {
                            active_subs.push((sx, sy));
                        }
                    }
                }
                if active_subs.is_empty() {
                    continue;
                }

                let mut rows = [[[0.0f32; 4]; 4]; 6];
                for k in 0..4 {
                    for s in 0..4 {
                        rows[0][k][s] = b[k].mul_add(y_neg_off[s] - ty, a[k] * (tx + x_off[s]));
                    }
                    for r in 1..6 {
                        for s in 0..4 {
                            rows[r][k][s] = rows[r - 1][k][s] + (-b[k]);
                        }
                    }
                }

                for (sx, sy) in active_subs {
                    let sub_x_rel = (sx * 8) as f32;
                    let sub_y_rel = (sy * 6) as f32;
                    let mut sub_base = [0.0f32; 4];
                    for k in 0..4 {
                        sub_base[k] = (-a[k]).mul_add(sub_x_rel, b[k].mul_add(sub_y_rel, c[k]));
                    }
                    let base_off = sy * 768 + sx * 32;
                    for r in 0..6 {
                        for q in 0..8 {
                            let mut rhs = [0.0f32; 4];
                            for k in 0..4 {
                                rhs[k] = (-a[k]).mul_add(q as f32, sub_base[k]);
                            }
                            for s in 0..4 {
                                let inside = rows[r][0][s] < rhs[0]
                                    && rows[r][1][s] < rhs[1]
                                    && rows[r][2][s] < rhs[2];
                                let z = if inside { rhs[3] - rows[r][3][s] } else { 0.0f32 };
                                let dst = base_off + r * 128 + q * 4 + s;
                                let old = zbuf[dst];
                                zbuf[dst] = if old > z { old } else { z };
                            }
                        }
                    }
                }
            }
        }

        // Build a valid 64-byte `OcclTri` using the exact same equations as `OCCL_BinRasterTriangle`.
        fn make_occl_tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Option<[[f32; 4]; 4]> {
            let area2 = (v0[0] - v1[0]) * (v2[1] - v0[1]) - (v0[1] - v1[1]) * (v2[0] - v0[0]);
            if !(area2 > 1e-4) {
                return None;
            }
            let ex = [v0[0] - v1[0], v1[0] - v2[0], v2[0] - v0[0], 0.0];
            let ey = [v0[1] - v1[1], v1[1] - v2[1], v2[1] - v0[1], 0.0];
            let vx = [v0[0], v1[0], v2[0], 0.0];
            let vy = [v0[1], v1[1], v2[1], 0.0];
            let inv_area = 1.0 / area2;
            let inv_z0 = v0[2];
            let inv_z1 = v1[2];
            let inv_z2 = v2[2];
            let dz_dx = ((inv_z1 - inv_z0) * (v2[1] - v0[1]) - (inv_z2 - inv_z0) * (v1[1] - v0[1]))
                * inv_area;
            let dz_dy = ((inv_z2 - inv_z0) * (v1[0] - v0[0]) - (inv_z1 - inv_z0) * (v2[0] - v0[0]))
                * inv_area;
            let z_const = inv_z0 - dz_dx * v0[0] - dz_dy * v0[1];
            let mut r0 = [0.0f32; 4];
            let mut r1 = [0.0f32; 4];
            let mut r2 = [0.0f32; 4];
            for k in 0..3 {
                r0[k] = ey[k] * vx[k] - ex[k] * vy[k];
                r1[k] = ex[k];
                r2[k] = ey[k];
            }
            r0[3] = z_const;
            r1[3] = -dz_dy;
            r2[3] = dz_dx;
            let min_x = v0[0].min(v1[0]).min(v2[0]).floor();
            let max_x = v0[0].max(v1[0]).max(v2[0]);
            let min_y = v0[1].min(v1[1]).min(v2[1]).floor();
            let max_y = v0[1].max(v1[1]).max(v2[1]);
            Some([r0, r1, r2, [min_x, max_x, min_y, max_y]])
        }

        let mut seed = 0x51a7_9b23_c0de_f00du64;
        let next_f = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + (((*s >> 32) as u32 & 0xffff) as f32 / 65535.0) * (hi - lo)
        };

        let tile_origins = [
            [0.0f32, 0.0, 0.0, 0.0],
            [32.0, 0.0, 32.0, 32.0],
            [64.0, 24.0, 64.0, 64.0],
            [96.0, 48.0, 96.0, 96.0],
        ];

        let mut tris = Vec::new();
        // Edge-aligned, full-tile, half-subtile-straddling, and off-tile triangles.
        let special = [
            ([0.0, 0.0, 2.0], [0.0, 24.0, 3.0], [32.0, 0.0, 4.0]),
            ([3.5, 5.5, 5.0], [3.5, 18.5, 6.0], [28.5, 12.0, 7.0]),
            ([4.0, 0.0, 2.5], [4.0, 6.0, 3.5], [8.0, 3.0, 4.5]),
            ([36.0, 2.0, 8.0], [36.0, 14.0, 9.0], [44.0, 8.0, 10.0]),
            ([120.0, 60.0, 1.5], [120.0, 70.0, 2.5], [127.0, 65.0, 3.5]),
            ([10.0, 10.0, 2.0], [10.2, 22.0, 2.5], [10.4, 10.1, 3.0]), // needle-thin
        ];
        for (a, b, c) in special {
            if let Some(t) = make_occl_tri(a, b, c) {
                tris.push(t);
            }
        }
        // 600 randomized triangles covering all shapes, depths, and screen locations.
        while tris.len() < 600 {
            let cx = next_f(&mut seed, -4.0, 132.0);
            let cy = next_f(&mut seed, -4.0, 76.0);
            let span = next_f(&mut seed, 1.0, 40.0);
            let v0 = [
                cx + next_f(&mut seed, -span, span),
                cy + next_f(&mut seed, -span, span),
                next_f(&mut seed, 1.05, 50.0),
            ];
            let v1 = [
                cx + next_f(&mut seed, -span, span),
                cy + next_f(&mut seed, -span, span),
                next_f(&mut seed, 1.05, 50.0),
            ];
            let v2 = [
                cx + next_f(&mut seed, -span, span),
                cy + next_f(&mut seed, -span, span),
                next_f(&mut seed, 1.05, 50.0),
            ];
            if let Some(t) = make_occl_tri(v0, v1, v2).or_else(|| make_occl_tri(v0, v2, v1)) {
                tris.push(t);
            }
        }

        // Non-sequential index order to exercise prefetch + indexing.
        let indices: Vec<u16> = (0..tris.len() as u16).rev().collect();

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut total_modified = 0usize;
            for origin in tile_origins {
                let mut ref_z = [1.0f32; 3072];
                let mut avx_z = [1.0f32; 3072];
                reference_raster(&indices, &tris, &mut ref_z, origin);
                unsafe {
                    occl_rasterize_binned_tris_avx2(
                        indices.as_ptr(),
                        indices.len() as i32,
                        tris.as_ptr().cast(),
                        avx_z.as_mut_ptr(),
                        &origin,
                    );
                }
                for (k, (&a, &b)) in ref_z.iter().zip(avx_z.iter()).enumerate() {
                    if a != 1.0 {
                        total_modified += 1;
                    }
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "tile origin {origin:?} pixel {k}: ref={a} ({:#x}) vs avx={b} ({:#x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                }
            }
            // Verify the test actually rasterized thousands of pixels across tiles.
            assert!(total_modified > 4000, "too few rasterized pixels: {total_modified}");

            // Zero / negative count must be a no-op.
            let mut untouched = [1.0f32; 3072];
            unsafe {
                occl_rasterize_binned_tris_avx2(
                    indices.as_ptr(),
                    0,
                    tris.as_ptr().cast(),
                    untouched.as_mut_ptr(),
                    &tile_origins[0],
                );
                occl_rasterize_binned_tris_avx2(
                    indices.as_ptr(),
                    -5,
                    tris.as_ptr().cast(),
                    untouched.as_mut_ptr(),
                    &tile_origins[0],
                );
            }
            assert!(untouched.iter().all(|&v| v.to_bits() == 1.0f32.to_bits()));
        }
    }

    #[test]
    fn occl_rasterize_small_binned_triangles_matches_scalar_reference() {
        // Exact instruction-for-instruction scalar translation of `+0x52836e0`.
        fn reference_small_raster(
            indices: &[u16],
            tris: &[[[f32; 4]; 4]],
            zbuf: &mut [f32; 3072],
            tile_origin: [f32; 4],
        ) {
            let tx = tile_origin[0];
            let ty = tile_origin[1];
            let x_sub = [0.0f32, 0.5, 0.0, 0.5];
            let y_sub = [0.0f32, 0.0, 0.5, 0.5];

            for &idx in indices {
                let tri = &tris[idx as usize];
                let c = tri[0];
                let b = tri[1];
                let a = tri[2];
                let bbox = tri[3];

                let cx = bbox[0].max(tx).min(tx + 28.0);
                let cy = bbox[2].max(ty).min(ty + 20.0);
                let qx = (cx - tx).trunc() as usize;
                let qy = (cy - ty).trunc() as usize;

                let mut sub = [[0.0f32; 4]; 4];
                for k in 0..4 {
                    for s in 0..4 {
                        sub[k][s] = (-a[k]).mul_add(x_sub[s], b[k] * y_sub[s]);
                    }
                }
                let mut base = [0.0f32; 4];
                for k in 0..4 {
                    base[k] = (-a[k]).mul_add(cx, b[k].mul_add(cy, c[k]));
                }
                let base_off = qy * 128 + qx * 4;
                for r in 0..4usize {
                    for q in 0..4usize {
                        let mut rhs = [0.0f32; 4];
                        for k in 0..4 {
                            rhs[k] = (-a[k]).mul_add(q as f32, base[k]);
                        }
                        for s in 0..4 {
                            let mut lhs = [0.0f32; 4];
                            for k in 0..4 {
                                lhs[k] = if r == 0 {
                                    -sub[k][s]
                                } else {
                                    let mut v = (-b[k]) - sub[k][s];
                                    for _ in 1..r {
                                        v += -b[k];
                                    }
                                    v
                                };
                            }
                            let inside = lhs[0] < rhs[0] && lhs[1] < rhs[1] && lhs[2] < rhs[2];
                            let z = if inside {
                                if r == 0 {
                                    rhs[3] + sub[3][s]
                                } else {
                                    rhs[3] - lhs[3]
                                }
                            } else {
                                0.0f32
                            };
                            let dst = base_off + r * 128 + q * 4 + s;
                            let old = zbuf[dst];
                            zbuf[dst] = if old > z { old } else { z };
                        }
                    }
                }
            }
        }

        fn make_small_tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Option<[[f32; 4]; 4]> {
            let area2 = (v0[0] - v1[0]) * (v2[1] - v0[1]) - (v0[1] - v1[1]) * (v2[0] - v0[0]);
            if !(area2 > 1e-4) {
                return None;
            }
            let ex = [v0[0] - v1[0], v1[0] - v2[0], v2[0] - v0[0], 0.0];
            let ey = [v0[1] - v1[1], v1[1] - v2[1], v2[1] - v0[1], 0.0];
            let vx = [v0[0], v1[0], v2[0], 0.0];
            let vy = [v0[1], v1[1], v2[1], 0.0];
            let inv_area = 1.0 / area2;
            let dz_dx = ((v1[2] - v0[2]) * (v2[1] - v0[1]) - (v2[2] - v0[2]) * (v1[1] - v0[1])) * inv_area;
            let dz_dy = ((v2[2] - v0[2]) * (v1[0] - v0[0]) - (v1[2] - v0[2]) * (v2[0] - v0[0])) * inv_area;
            let z_const = v0[2] - dz_dx * v0[0] - dz_dy * v0[1];
            let mut r0 = [0.0f32; 4];
            let mut r1 = [0.0f32; 4];
            let mut r2 = [0.0f32; 4];
            for k in 0..3 {
                r0[k] = ey[k] * vx[k] - ex[k] * vy[k];
                r1[k] = ex[k];
                r2[k] = ey[k];
            }
            r0[3] = z_const;
            r1[3] = -dz_dy;
            r2[3] = dz_dx;
            let min_x = v0[0].min(v1[0]).min(v2[0]).floor();
            let max_x = v0[0].max(v1[0]).max(v2[0]);
            let min_y = v0[1].min(v1[1]).min(v2[1]).floor();
            let max_y = v0[1].max(v1[1]).max(v2[1]);
            Some([r0, r1, r2, [min_x, max_x, min_y, max_y]])
        }

        let mut seed = 0x5283_6e00_cafe_babe_u64;
        let mut next_f = |lo: f32, hi: f32| -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        };

        let tile_origins = [
            [0.0f32, 0.0, 0.0, 0.0],
            [32.0, 0.0, 32.0, 32.0],
            [0.0, 24.0, 0.0, 0.0],
            [64.0, 48.0, 64.0, 64.0],
        ];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut total_modified = 0usize;
            for origin in tile_origins {
                let mut tris = Vec::new();
                while tris.len() < 500 {
                    let cx = origin[0] + next_f(-1.0, 32.0);
                    let cy = origin[1] + next_f(-1.0, 24.0);
                    let span = next_f(0.2, 3.8);
                    let v0 = [cx + next_f(0.0, span), cy + next_f(0.0, span), next_f(1.05, 50.0)];
                    let v1 = [cx + next_f(0.0, span), cy + next_f(0.0, span), next_f(1.05, 50.0)];
                    let v2 = [cx + next_f(0.0, span), cy + next_f(0.0, span), next_f(1.05, 50.0)];
                    if let Some(t) = make_small_tri(v0, v1, v2).or_else(|| make_small_tri(v0, v2, v1)) {
                        tris.push(t);
                    }
                }
                let indices: Vec<u16> = (0..tris.len() as u16).rev().collect();
                let mut ref_z = [1.0f32; 3072];
                let mut avx_z = [1.0f32; 3072];
                reference_small_raster(&indices, &tris, &mut ref_z, origin);
                unsafe {
                    occl_rasterize_small_binned_tris_avx2(
                        indices.as_ptr(),
                        indices.len() as u32,
                        tris.as_ptr().cast(),
                        avx_z.as_mut_ptr(),
                        &origin,
                    );
                }
                for (k, (&a, &b)) in ref_z.iter().zip(avx_z.iter()).enumerate() {
                    if a != 1.0 {
                        total_modified += 1;
                    }
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "small tile origin {origin:?} pixel {k}: ref={a} ({:#x}) vs avx={b} ({:#x})",
                        a.to_bits(),
                        b.to_bits()
                    );
                }
            }
            assert!(total_modified > 1000, "too few rasterized small-tri pixels: {total_modified}");
        }
    }

    #[test]
    fn occl_collect_visible_occluders_matches_scalar_reference() {
        #[repr(C, align(16))]
        struct TestCtx {
            m: [[f32; 4]; 4],
            cam_pos: [f32; 4],
            pad: [f32; 4],
            screen_dims: [f32; 4],
        }

        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct TestBox {
            bmin: [f32; 4],
            bmax: [f32; 4],
            payload: [u32; 8],
        }

        #[repr(C, align(16))]
        struct TestBucket {
            boxes: *const TestBox,
            count: i32,
            _pad: [u32; 5],
            bmin: [f32; 4],
            bmax: [f32; 4],
        }
        assert_eq!(std::mem::size_of::<TestBox>(), 64);
        assert_eq!(std::mem::size_of::<TestBucket>(), 64);

        fn project_corners(m: &[[f32; 4]; 4], bmin: [f32; 4], bmax: [f32; 4]) -> [[f32; 4]; 8] {
            let mut out = [[0.0f32; 4]; 8];
            let xs = [bmin[0], bmax[0], bmin[0], bmax[0]];
            let ys = [bmin[1], bmin[1], bmax[1], bmax[1]];
            let zs = [bmin[2], bmax[2]];
            for zi in 0..2 {
                for ci in 0..4 {
                    let mut p = [0.0f32; 4];
                    for k in 0..4 {
                        p[k] = m[0][k].mul_add(
                            xs[ci],
                            m[1][k].mul_add(ys[ci], m[2][k].mul_add(zs[zi], m[3][k])),
                        );
                    }
                    out[zi * 4 + ci] = p;
                }
            }
            out
        }

        fn frustum_visible(corners: &[[f32; 4]; 8], sw: f32, sh: f32) -> bool {
            if corners.iter().all(|c| c[0] <= 0.0) {
                return false;
            }
            if corners.iter().all(|c| c[1] <= 0.0) {
                return false;
            }
            if corners.iter().all(|c| c[2] <= 0.0) {
                return false;
            }
            if corners.iter().all(|c| sh * c[3] < c[1]) {
                return false;
            }
            if corners.iter().all(|c| sw * c[3] < c[0]) {
                return false;
            }
            true
        }

        fn ref_collect(
            ctx: &TestCtx,
            buckets: &[TestBucket],
            min_area: f32,
        ) -> (Vec<[u8; 64]>, Vec<u8>, Vec<u32>) {
            let sw = ctx.screen_dims[0];
            let sh = ctx.screen_dims[1];
            let z_scale = ctx.screen_dims[3];
            let scr_area = sw * sh;
            let z_near_thresh = 5.0 * z_scale;
            let clamp_lo = [0.0f32, 0.0, -100.0, 0.0];

            let mut out_boxes = vec![[0u8; 64]; 512];
            let mut out_flags = vec![0u8; 512];
            let mut out_keys = vec![0u32; 512];
            let mut count = 0usize;
            let mut min_slot_area = f32::MAX;
            let mut min_slot_idx = 0usize;

            for bucket in buckets {
                let bc = project_corners(&ctx.m, bucket.bmin, bucket.bmax);
                if !frustum_visible(&bc, sw, sh) || bucket.count <= 0 {
                    continue;
                }
                let slice = unsafe { std::slice::from_raw_parts(bucket.boxes, bucket.count as usize) };
                for b in slice {
                    let c = project_corners(&ctx.m, b.bmin, b.bmax);
                    if !frustum_visible(&c, sw, sh) {
                        continue;
                    }
                    let all_w_pos = c.iter().all(|p| p[3] > 0.0);
                    let mut z_min = f32::INFINITY;
                    let mut z_max = f32::NEG_INFINITY;
                    for p in &c {
                        let zs = p[2] * z_scale;
                        z_min = z_min.min(zs);
                        z_max = z_max.max(zs);
                    }
                    let (scr_min, scr_max) = if all_w_pos {
                        let mut x_min = f32::INFINITY;
                        let mut y_min = f32::INFINITY;
                        let mut x_max = f32::NEG_INFINITY;
                        let mut y_max = f32::NEG_INFINITY;
                        for p in &c {
                            let inv_w = 1.0 / p[3];
                            x_min = x_min.min(p[0] * inv_w);
                            y_min = y_min.min(p[1] * inv_w);
                            x_max = x_max.max(p[0] * inv_w);
                            y_max = y_max.max(p[1] * inv_w);
                        }
                        ([x_min, y_min, z_min, z_min], [x_max, y_max, z_max, z_max])
                    } else {
                        ([0.0, 0.0, z_min, 0.0], [sw, sh, z_max, ctx.screen_dims[3]])
                    };
                    let mut cmin = [0.0f32; 4];
                    let mut cmax = [0.0f32; 4];
                    for k in 0..4 {
                        cmin[k] = scr_min[k].max(clamp_lo[k]).min(ctx.screen_dims[k]);
                        cmax[k] = scr_max[k].max(clamp_lo[k]).min(ctx.screen_dims[k]);
                    }
                    let cam_in = (0..3).all(|k| b.bmin[k] < ctx.cam_pos[k] && ctx.cam_pos[k] < b.bmax[k]);
                    let area = if cam_in {
                        scr_area
                    } else {
                        (cmax[0] - cmin[0]) * (cmax[1] - cmin[1])
                    };
                    if !(cmax[2] > 0.0 && area > min_area) {
                        continue;
                    }
                    let flag = u8::from(cmin[2] <= z_near_thresh);
                    let area_u32 = (area as i32) as u32;
                    let raw: [u8; 64] = unsafe { std::mem::transmute_copy(b) };
                    if count < 512 {
                        if min_slot_area > area {
                            min_slot_area = area;
                            min_slot_idx = count;
                        }
                        out_flags[count] = flag;
                        out_boxes[count] = raw;
                        out_keys[count] = (area_u32 << 16) | (count as u32);
                        count += 1;
                    } else if !(min_slot_area > area) {
                        let idx = min_slot_idx;
                        out_flags[idx] = flag;
                        out_boxes[idx] = raw;
                        out_keys[idx] = (area_u32 << 16) | (idx as u32);
                        let mut cm = area;
                        let mut ci = idx;
                        for k in 0..512 {
                            let v = (out_keys[k] >> 16) as f32;
                            if cm > v {
                                cm = v;
                                ci = k;
                            }
                        }
                        min_slot_area = cm;
                        min_slot_idx = ci;
                    }
                }
            }
            out_boxes.truncate(count);
            out_flags.truncate(count);
            out_keys.truncate(count);
            (out_boxes, out_flags, out_keys)
        }

        let ctx = TestCtx {
            m: [
                [32.0, 0.0, 0.0, 0.0],
                [0.0, 18.0, 0.0, 0.0],
                [32.0, 18.0, 1.0, 1.0],
                [0.0, 0.0, -0.5, 0.0],
            ],
            cam_pos: [0.0, 0.0, 0.0, 1.0],
            pad: [0.0; 4],
            screen_dims: [64.0, 36.0, 1000.0, 1.0],
        };

        let mut seed = 0x55d3_3e00_1234_5678_u64;
        let mut next_f = |lo: f32, hi: f32| -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        };

        // 2 visible buckets totaling 900 boxes (triggering >512 eviction + straddling + cam-inside)
        // plus 1 completely off-screen culled bucket.
        let mut b0 = Vec::with_capacity(500);
        let mut b1 = Vec::with_capacity(400);
        let mut b2 = Vec::with_capacity(20);
        for i in 0..900u32 {
            let z = next_f(-2.0, 40.0);
            let cx = next_f(-30.0, 30.0);
            let cy = next_f(-20.0, 20.0);
            let sx = next_f(0.5, 5.0);
            let sy = next_f(0.5, 5.0);
            let sz = next_f(0.5, 5.0);
            let tb = TestBox {
                bmin: [cx - sx, cy - sy, z - sz, 0.0],
                bmax: [cx + sx, cy + sy, z + sz, 0.0],
                payload: [i, i ^ 0xaa, i * 3, 7, 1, 2, 3, 4],
            };
            if i < 500 { b0.push(tb); } else { b1.push(tb); }
        }
        // Explicitly add camera-inside box and near-plane-straddling box.
        b0[0] = TestBox { bmin: [-2.0, -2.0, -2.0, 0.0], bmax: [2.0, 2.0, 2.0, 0.0], payload: [999; 8] };
        b0[1] = TestBox { bmin: [-1.0, -1.0, -0.5, 0.0], bmax: [1.0, 1.0, 3.0, 0.0], payload: [888; 8] };
        for i in 0..20u32 {
            b2.push(TestBox { bmin: [100.0, 100.0, -50.0, 0.0], bmax: [110.0, 110.0, -40.0, 0.0], payload: [i; 8] });
        }

        let buckets = [
            TestBucket { boxes: b0.as_ptr(), count: b0.len() as i32, _pad: [0; 5], bmin: [-40.0, -30.0, -10.0, 0.0], bmax: [40.0, 30.0, 50.0, 0.0] },
            TestBucket { boxes: b2.as_ptr(), count: b2.len() as i32, _pad: [0; 5], bmin: [90.0, 90.0, -60.0, 0.0], bmax: [120.0, 120.0, -30.0, 0.0] },
            TestBucket { boxes: b1.as_ptr(), count: b1.len() as i32, _pad: [0; 5], bmin: [-40.0, -30.0, -10.0, 0.0], bmax: [40.0, 30.0, 50.0, 0.0] },
        ];

        let min_area = [1.5f32; 4];
        let (ref_boxes, ref_flags, ref_keys) = ref_collect(&ctx, &buckets, min_area[0]);
        assert_eq!(ref_boxes.len(), 512, "expected top-512 eviction to trigger");

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut avx_boxes = vec![[0u8; 64]; 512];
            let mut avx_flags = vec![0u8; 512];
            let mut avx_keys = vec![0u32; 512];
            let got = unsafe {
                occl_collect_visible_occluders_avx2(
                    (&ctx as *const TestCtx).cast(),
                    buckets.as_ptr().cast(),
                    avx_boxes.as_mut_ptr().cast(),
                    avx_flags.as_mut_ptr(),
                    buckets.len(),
                    &min_area,
                    avx_keys.as_mut_ptr(),
                )
            } as usize;
            assert_eq!(got, ref_boxes.len());
            assert_eq!(&avx_flags[..got], &ref_flags[..]);
            assert_eq!(&avx_keys[..got], &ref_keys[..]);
            assert_eq!(&avx_boxes[..got], &ref_boxes[..]);
        }
    }

    #[test]
    fn audio_loudness_meter_process_matches_reference() {
        #[cfg(target_arch = "x86_64")]
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        // 1) Exhaustive zero-division ring sum check across wrapping & non-wrapping boundaries.
        let mut ring = [0.0f32; 563];
        for (i, v) in ring.iter_mut().enumerate() {
            *v = ((i * 37 + 11) % 97) as f32 * 0.013 + 0.001;
        }
        for &ring_len in &[1usize, 7, 32, 64, 100, 563] {
            for &start in &[0usize, 1, ring_len / 2, ring_len - 1] {
                for &win_len in &[0usize, 1, 5, 31, 32, 33, 64, ring_len.min(120), ring_len] {
                    let mut ref_sum = 0.0f64;
                    for k in 0..win_len {
                        let idx = (start + ring_len - (k % ring_len)) % ring_len;
                        ref_sum += ring[idx] as f64;
                    }
                    let got = unsafe { audio_sum_ring_avx2(ring.as_ptr(), ring_len, start, win_len) };
                    let tol = 1e-4 * (ref_sum.abs() as f32).max(1.0);
                    assert!(
                        (got - ref_sum as f32).abs() <= tol,
                        "ring_len={ring_len} start={start} win={win_len}: got={got} ref={ref_sum}"
                    );
                }
            }
        }

        // 2) Full 8-channel 2-stage biquad + LUFS + gating verification against exact scalar reference.
        fn ref_biquad(st: &mut [f32; 0xb0 / 4], x: [f32; 4]) -> [f32; 4] {
            let mut s0 = [st[0], st[1], st[2], st[3]];
            let mut s1 = [st[4], st[5], st[6], st[7]];
            let mut t = [0.0f32; 4];
            for k in 0..4 {
                t[k] = st[0x50 / 4 + k] * x[3]
                    + st[0x60 / 4 + k] * x[2]
                    + st[0x70 / 4 + k] * x[1]
                    + st[0x80 / 4 + k] * x[0]
                    + st[0x90 / 4 + k] * s0[k]
                    + st[0xa0 / 4 + k] * s1[k];
            }
            let d2 = [s0[0], t[0], t[1], t[2]];
            let d1 = [s1[0], s0[0], t[0], t[1]];
            let mut y = [0.0f32; 4];
            for k in 0..4 {
                y[k] = st[0x30 / 4 + k] * d2[k] + st[0x40 / 4 + k] * d1[k] + st[0x20 / 4 + k] * t[k];
            }
            s1 = [t[2]; 4];
            s0 = [t[3]; 4];
            st[0..4].copy_from_slice(&s0);
            st[4..8].copy_from_slice(&s1);
            y
        }

        let mut buf_ref = vec![0u8; 0xb000];
        let mut buf_avx = vec![0u8; 0xb000];
        // Enable filters, set window_len = 75, gating enabled.
        unsafe {
            *(buf_ref.as_mut_ptr().add(0x9894) as *mut i32) = 1;
            *(buf_ref.as_mut_ptr().add(0x8d84) as *mut i32) = 1;
            *(buf_ref.as_mut_ptr().add(0xa3a0) as *mut i32) = 75;
            *buf_ref.as_mut_ptr().add(0xa3b8) = 1;
        }
        // Populate realistic channel ring buffers & biquad filter coefficients for 8 channels.
        for ch in 0..8usize {
            let ch_off = ch * 0x8d4;
            unsafe {
                let rp = buf_ref.as_mut_ptr().add(ch_off) as *mut f32;
                for k in 0..100usize {
                    rp.add(k).write(0.05 * ((k + ch) as f32 + 1.0));
                }
                *(buf_ref.as_mut_ptr().add(ch_off + 0x8cc) as *mut u32) = (ch as u32 * 13 + 98) % 100;
                *(buf_ref.as_mut_ptr().add(ch_off + 0x8d0) as *mut u32) = 100;
                for &base_off in &[0x8d90usize, 0x98a0usize] {
                    let st = buf_ref.as_mut_ptr().add(base_off + ch * 0xb0) as *mut f32;
                    for k in 0..(0xb0 / 4) {
                        st.add(k).write(0.02 * ((k % 7) as f32 - 3.0) + if k >= 8 && k < 12 { 0.8 } else { 0.0 });
                    }
                }
            }
        }
        buf_avx.copy_from_slice(&buf_ref);

        let mut pcm = [[0.0f32; 256]; 8];
        for ch in 0..8usize {
            for s in 0..256usize {
                pcm[ch][s] = ((s as f32 * 0.17 + ch as f32).sin()) * 0.3;
            }
        }
        let ch_ptrs: [*const f32; 8] = std::array::from_fn(|i| pcm[i].as_ptr());
        let weights = [1.0f32, 1.0, 1.41, 1.41, 1.0, 0.0, 1.41, 1.41];

        // Run scalar reference for 3 consecutive frames (exercises wrap-around and gate push).
        for _ in 0..3 {
            let win_len = unsafe { *(buf_ref.as_ptr().add(0xa3a0) as *const i32) };
            for ch in 0..8usize {
                let mut st_a = [0.0f32; 0xb0 / 4];
                let mut st_b = [0.0f32; 0xb0 / 4];
                unsafe {
                    std::ptr::copy_nonoverlapping(buf_ref.as_ptr().add(0x8d90 + ch * 0xb0) as *const f32, st_a.as_mut_ptr(), 0xb0 / 4);
                    std::ptr::copy_nonoverlapping(buf_ref.as_ptr().add(0x98a0 + ch * 0xb0) as *const f32, st_b.as_mut_ptr(), 0xb0 / 4);
                }
                let mut energy = 0.0f32;
                for blk in 0..64usize {
                    let x = [pcm[ch][blk * 4], pcm[ch][blk * 4 + 1], pcm[ch][blk * 4 + 2], pcm[ch][blk * 4 + 3]];
                    let y1 = ref_biquad(&mut st_a, x);
                    let y2 = ref_biquad(&mut st_b, y1);
                    energy += y2[0] * y2[0] + y2[1] * y2[1] + y2[2] * y2[2] + y2[3] * y2[3];
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(st_a.as_ptr(), buf_ref.as_mut_ptr().add(0x8d90 + ch * 0xb0) as *mut f32, 0xb0 / 4);
                    std::ptr::copy_nonoverlapping(st_b.as_ptr(), buf_ref.as_mut_ptr().add(0x98a0 + ch * 0xb0) as *mut f32, 0xb0 / 4);
                    let ch_off = ch * 0x8d4;
                    let rp = buf_ref.as_mut_ptr().add(ch_off) as *mut f32;
                    let w = *(buf_ref.as_ptr().add(ch_off + 0x8cc) as *const u32);
                    let len = *(buf_ref.as_ptr().add(ch_off + 0x8d0) as *const u32);
                    rp.add(w as usize).write(energy);
                    let nw = if w + 1 >= len { 0 } else { w + 1 };
                    *(buf_ref.as_mut_ptr().add(ch_off + 0x8cc) as *mut u32) = nw;
                    let mut sum = 0.0f32;
                    let mut idx = nw + len;
                    for _ in 0..win_len {
                        sum += *rp.add((idx % len) as usize);
                        idx -= 1;
                    }
                    *(buf_ref.as_mut_ptr().add(0x8d40 + ch * 4) as *mut f32) = sum / ((win_len << 8) as f32);
                }
            }
            let mut ws = 0.0f32;
            for ch in 0..8usize {
                ws += unsafe { *(buf_ref.as_ptr().add(0x8d40 + ch * 4) as *const f32) } * weights[ch];
            }
            let lufs = (10.0 * ws.log10() - 0.691).max(-100.0);
            unsafe {
                *(buf_ref.as_mut_ptr().add(0xa3a4) as *mut f32) = lufs;
                if lufs > -70.0 {
                    let c = *(buf_ref.as_ptr().add(0xadb8) as *const i32);
                    *(buf_ref.as_mut_ptr().add(0xadb8) as *mut i32) = c + 1;
                    *(buf_ref.as_mut_ptr().add(0xac8c + (c as usize) * 4) as *mut f32) = lufs;
                }
                audio_loudness_meter_process_avx2(buf_avx.as_mut_ptr(), ch_ptrs.as_ptr(), 1, 8, weights.as_ptr(), None);
            }
        }

        let ref_lufs = unsafe { *(buf_ref.as_ptr().add(0xa3a4) as *const f32) };
        let avx_lufs = unsafe { *(buf_avx.as_ptr().add(0xa3a4) as *const f32) };
        assert!((ref_lufs - avx_lufs).abs() < 1e-4, "LUFS mismatch: ref={ref_lufs} avx={avx_lufs}");
        let ref_cnt = unsafe { *(buf_ref.as_ptr().add(0xadb8) as *const i32) };
        let avx_cnt = unsafe { *(buf_avx.as_ptr().add(0xadb8) as *const i32) };
        assert_eq!(ref_cnt, avx_cnt);
        assert_eq!(ref_cnt, 3);
        for ch in 0..8usize {
            let rm = unsafe { *(buf_ref.as_ptr().add(0x8d40 + ch * 4) as *const f32) };
            let am = unsafe { *(buf_avx.as_ptr().add(0x8d40 + ch * 4) as *const f32) };
            assert!((rm - am).abs() < 1e-5 * rm.abs().max(1.0), "ch {ch} mean mismatch: ref={rm} avx={am}");
        }

        // 3) Verify cnt == 75 invokes flush_gate_fn and silence clamps to -100.0 LUFS.
        static FLUSH_CALLED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "win64" fn test_flush(_self: *mut u8) {
            FLUSH_CALLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe {
            *(buf_avx.as_mut_ptr().add(0xadb8) as *mut i32) = 75;
            audio_loudness_meter_process_avx2(buf_avx.as_mut_ptr(), ch_ptrs.as_ptr(), 1, 8, weights.as_ptr(), Some(test_flush));
            assert_eq!(FLUSH_CALLED.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(*(buf_avx.as_ptr().add(0xadb8) as *const i32), 75);

            // Silence (num_channels = 0) -> weighted_sum = 0 -> log10(0) = -inf -> clamped to -100.0.
            audio_loudness_meter_process_avx2(buf_avx.as_mut_ptr(), ch_ptrs.as_ptr(), 1, 0, weights.as_ptr(), Some(test_flush));
            assert_eq!(*(buf_avx.as_ptr().add(0xa3a4) as *const f32), -100.0);
            assert_eq!(FLUSH_CALLED.load(std::sync::atomic::Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn occl_collect_visible_obbs_matches_scalar_reference() {
        #[repr(C, align(16))]
        struct TestObbCtx {
            m: [[f32; 4]; 4],
            cam_pos: [f32; 4],
            cam_fwd: [f32; 4],
            screen_dims: [f32; 4],
            _pad: [f32; 4],
            near_radius: f32,
            _pad2: [f32; 3],
        }

        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct TestObb {
            lo: [f32; 4],
            hi: [f32; 4],
            ax: [f32; 4],
            ay: [f32; 4],
            az: [f32; 4],
        }

        #[repr(C, align(16))]
        struct TestObbBucket {
            obbs: *const TestObb,
            _pad0: u64,
            bmin: [f32; 4],
            bmax: [f32; 4],
            count: i32,
            _pad1: [u32; 3],
        }

        assert_eq!(std::mem::size_of::<TestObb>(), 0x50);
        assert_eq!(std::mem::size_of::<TestObbBucket>(), 0x40);

        fn ref_obb_corners(o: &TestObb) -> [[f32; 4]; 8] {
            let xs = [o.lo[0], o.hi[0]];
            let ys = [o.lo[1], o.hi[1]];
            let zs = [o.lo[2], o.hi[2]];
            let mut out = [[0.0f32; 4]; 8];
            let mut idx = 0;
            for &z in &zs {
                for &y in &ys {
                    for &x in &xs {
                        for k in 0..4 {
                            out[idx][k] = x * o.ax[k] + y * o.ay[k] + z * o.az[k];
                        }
                        idx += 1;
                    }
                }
            }
            out
        }

        fn ref_collect(
            ctx: &TestObbCtx,
            buckets: &[TestObbBucket],
            min_area: f32,
        ) -> (Vec<[u8; 80]>, Vec<u8>, Vec<u32>) {
            let sw = ctx.screen_dims[0];
            let sh = ctx.screen_dims[1];
            let z_scale = ctx.screen_dims[3];
            let scr_area = sw * sh;
            let z_near_thresh = 5.0 * z_scale;
            let near_r_sq = ctx.near_radius * ctx.near_radius;
            let clamp_lo = [0.0f32, 0.0, -100.0, 0.0];

            let mut out_obbs = Vec::new();
            let mut out_flags = Vec::new();
            let mut out_keys = Vec::new();

            'outer: for bucket in buckets {
                // Bucket frustum test (same 5 planes).
                let xs = [bucket.bmin[0], bucket.bmax[0], bucket.bmin[0], bucket.bmax[0]];
                let ys = [bucket.bmin[1], bucket.bmin[1], bucket.bmax[1], bucket.bmax[1]];
                let zs = [bucket.bmin[2], bucket.bmax[2]];
                let mut bc = [[0.0f32; 4]; 8];
                for zi in 0..2 {
                    for ci in 0..4 {
                        for k in 0..4 {
                            bc[zi * 4 + ci][k] = ctx.m[0][k] * xs[ci]
                                + ctx.m[1][k] * ys[ci]
                                + ctx.m[2][k] * zs[zi]
                                + ctx.m[3][k];
                        }
                    }
                }
                if bc.iter().all(|c| c[0] <= 0.0)
                    || bc.iter().all(|c| c[1] <= 0.0)
                    || bc.iter().all(|c| c[2] <= 0.0)
                    || bc.iter().all(|c| sh * c[3] < c[1])
                    || bc.iter().all(|c| sw * c[3] < c[0])
                    || bucket.count <= 0
                {
                    continue;
                }
                let slice = unsafe { std::slice::from_raw_parts(bucket.obbs, bucket.count as usize) };
                for o in slice {
                    let corners = ref_obb_corners(o);
                    let mut aabb_min = [f32::INFINITY; 4];
                    let mut aabb_max = [f32::NEG_INFINITY; 4];
                    for c in &corners {
                        for k in 0..4 {
                            aabb_min[k] = aabb_min[k].min(c[k]);
                            aabb_max[k] = aabb_max[k].max(c[k]);
                        }
                    }
                    let d_min: f32 = (0..3).map(|k| (aabb_min[k] - ctx.cam_pos[k]) * ctx.cam_fwd[k]).sum();
                    let d_max: f32 = (0..3).map(|k| (aabb_max[k] - ctx.cam_pos[k]) * ctx.cam_fwd[k]).sum();
                    if !(d_min > 0.0 || d_max > 0.0) {
                        continue;
                    }
                    let (flag, key_hi) = if !(d_min > 5.0 && d_max > 5.0) {
                        let dist_sq: f32 = (0..3)
                            .map(|k| {
                                let cl = ctx.cam_pos[k].max(aabb_min[k]).min(aabb_max[k]);
                                let d = ctx.cam_pos[k] - cl;
                                d * d
                            })
                            .sum();
                        if !(near_r_sq >= dist_sq) {
                            continue;
                        }
                        (1u8, ((scr_area as i32) as u32) << 16)
                    } else {
                        let mut mn = [f32::INFINITY; 3];
                        let mut mx = [f32::NEG_INFINITY; 3];
                        for c in &corners {
                            let mut p = [0.0f32; 4];
                            for k in 0..4 {
                                p[k] = ctx.m[0][k] * c[0]
                                    + ctx.m[1][k] * c[1]
                                    + ctx.m[2][k] * c[2]
                                    + ctx.m[3][k];
                            }
                            let sx = p[0] / p[3];
                            let sy = p[1] / p[3];
                            let sz = p[2] * z_scale;
                            mn[0] = mn[0].min(sx);
                            mn[1] = mn[1].min(sy);
                            mn[2] = mn[2].min(sz);
                            mx[0] = mx[0].max(sx);
                            mx[1] = mx[1].max(sy);
                            mx[2] = mx[2].max(sz);
                        }
                        let mut cmin = [0.0f32; 3];
                        let mut cmax = [0.0f32; 3];
                        for k in 0..3 {
                            cmin[k] = mn[k].max(clamp_lo[k]).min(ctx.screen_dims[k]);
                            cmax[k] = mx[k].max(clamp_lo[k]).min(ctx.screen_dims[k]);
                        }
                        let area = (cmax[0] - cmin[0]) * (cmax[1] - cmin[1]);
                        if !(area >= min_area) {
                            continue;
                        }
                        (u8::from(cmin[2] < z_near_thresh), 0u32)
                    };
                    let idx = out_obbs.len() as u32;
                    let raw: [u8; 80] = unsafe { std::mem::transmute_copy(o) };
                    out_obbs.push(raw);
                    out_flags.push(flag);
                    out_keys.push(key_hi | idx);
                    if out_obbs.len() == 512 {
                        break 'outer;
                    }
                }
            }
            (out_obbs, out_flags, out_keys)
        }

        let ctx = TestObbCtx {
            m: [
                [32.0, 0.0, 0.0, 0.0],
                [0.0, 18.0, 0.0, 0.0],
                [32.0, 18.0, 1.0, 1.0],
                [0.0, 0.0, -0.5, 0.0],
            ],
            cam_pos: [0.0, 0.0, 0.0, 1.0],
            cam_fwd: [0.0, 0.0, 1.0, 0.0],
            screen_dims: [64.0, 36.0, 1000.0, 1.0],
            _pad: [0.0; 4],
            near_radius: 12.0,
            _pad2: [0.0; 3],
        };

        let mut seed = 0x12a6_2b00_cafe_babe_u64;
        let mut next_f = |lo: f32, hi: f32| -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        };

        // 2 visible buckets (450 + 450 = 900 OBBs, triggering 512 cap, behind-cam,
        // near-sphere accept/reject, rotated axes, and normal screen-area culling) + 1 culled bucket.
        let mut b0 = Vec::with_capacity(450);
        let mut b1 = Vec::with_capacity(450);
        let mut b2 = Vec::with_capacity(16);
        for i in 0..900usize {
            let ang = next_f(0.0, 6.28318);
            let (s, c) = (ang.sin(), ang.cos());
            let cx = next_f(-25.0, 25.0);
            let cy = next_f(-15.0, 15.0);
            let cz = next_f(-8.0, 45.0);
            let hx = next_f(0.8, 4.5);
            let hy = next_f(0.8, 4.5);
            let hz = next_f(0.8, 4.5);
            // Express OBB around (cx, cy, cz) using rotated orthonormal basis (ax, ay, az).
            let ax = [c, s, 0.0, 0.0];
            let ay = [-s, c, 0.0, 0.0];
            let az = [0.0, 0.0, 1.0, 0.0];
            let lx = cx * ax[0] + cy * ax[1];
            let ly = cx * ay[0] + cy * ay[1];
            let lz = cz;
            let o = TestObb {
                lo: [lx - hx, ly - hy, lz - hz, 0.0],
                hi: [lx + hx, ly + hy, lz + hz, 0.0],
                ax,
                ay,
                az,
            };
            if i < 450 { b0.push(o); } else { b1.push(o); }
        }
        // Explicit near-sphere accepted and near-sphere rejected OBBs.
        b0[0] = TestObb {
            lo: [-1.0, -1.0, 1.0, 0.0],
            hi: [1.0, 1.0, 3.0, 0.0],
            ax: [1.0, 0.0, 0.0, 0.0],
            ay: [0.0, 1.0, 0.0, 0.0],
            az: [0.0, 0.0, 1.0, 0.0],
        };
        b0[1] = TestObb {
            lo: [40.0, 40.0, 1.0, 0.0],
            hi: [42.0, 42.0, 3.0, 0.0],
            ax: [1.0, 0.0, 0.0, 0.0],
            ay: [0.0, 1.0, 0.0, 0.0],
            az: [0.0, 0.0, 1.0, 0.0],
        };
        for _ in 0..16 {
            b2.push(b0[0]);
        }

        let buckets = [
            TestObbBucket { obbs: b0.as_ptr(), _pad0: 0, bmin: [-40.0, -30.0, -15.0, 0.0], bmax: [40.0, 30.0, 60.0, 0.0], count: b0.len() as i32, _pad1: [0; 3] },
            TestObbBucket { obbs: b2.as_ptr(), _pad0: 0, bmin: [100.0, 100.0, -50.0, 0.0], bmax: [120.0, 120.0, -30.0, 0.0], count: b2.len() as i32, _pad1: [0; 3] },
            TestObbBucket { obbs: b1.as_ptr(), _pad0: 0, bmin: [-40.0, -30.0, -15.0, 0.0], bmax: [40.0, 30.0, 60.0, 0.0], count: b1.len() as i32, _pad1: [0; 3] },
        ];

        let min_area = 2.0f32;
        let (ref_obbs, ref_flags, ref_keys) = ref_collect(&ctx, &buckets, min_area);
        assert_eq!(ref_obbs.len(), 512, "expected 512 early-exit cap to trigger");
        assert!(ref_keys.iter().any(|&k| (k >> 16) > 0), "expected near-sphere path to trigger");
        assert!(ref_keys.iter().any(|&k| (k >> 16) == 0), "expected projected-area path to trigger");

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut avx_obbs = vec![[0u8; 80]; 512];
            let mut avx_flags = vec![0u8; 512];
            let mut avx_keys = vec![0u32; 512];
            let got = unsafe {
                occl_collect_visible_obbs_avx2(
                    (&ctx as *const TestObbCtx).cast(),
                    buckets.as_ptr().cast(),
                    avx_obbs.as_mut_ptr().cast(),
                    avx_flags.as_mut_ptr(),
                    buckets.len(),
                    &min_area,
                    avx_keys.as_mut_ptr(),
                )
            } as usize;
            assert_eq!(got, ref_obbs.len());
            assert_eq!(&avx_flags[..got], &ref_flags[..]);
            assert_eq!(&avx_keys[..got], &ref_keys[..]);
            assert_eq!(&avx_obbs[..got], &ref_obbs[..]);
        }
    }
}
