
use cg_ffi::{
    CG_CODEC_ABI_VERSION, CG_ERR_HESSIAN_REQUIRED, CG_ERR_OK,
    CG_BASIS_NONE, CG_LAYOUT_DEFAULT,
    CgCodecLib, CgRequantDesc, CgRequantStats, CgWeightDesc,
};
use core::mem::size_of;
use std::path::Path;

fn main() {
    let so_path = std::env::args().nth(1).expect("so path");
    let lib = CgCodecLib::open(Path::new(&so_path)).expect("open libcg_runtime.so");
    let fp8 = lib.codec_from_name("fp8_e4m3_b128").expect("fp8");
    let int4 = lib.codec_from_name("int4_g128").expect("int4");
    let bf16 = lib.codec_from_name("bf16").expect("bf16");
    let bf16_tca = lib.codec_from_name("bf16_tca_tbe").expect("bf16_tca_tbe");

    let mut desc = CgRequantDesc::default();
    desc.struct_size = size_of::<CgRequantDesc>() as u32;
    desc.abi_version = CG_CODEC_ABI_VERSION;
    desc.src_codec_id = fp8;
    desc.dst_codec_id = int4;
    desc.n_rows = 256;
    desc.k_cols = 256;
    desc.slab_rows = 128;

    // Offline workspace sizing with NULL ctx
    let req = lib.requant_workspace_bytes(core::ptr::null(), &desc).expect("workspace bytes");
    assert!(req.scratch_bytes > 0);
    assert_eq!(req.alignment_bytes, 256);
    assert!(req.hessian_bytes > 0);

    // Fail-closed Hessian requirement on FP8 -> INT4
    let mut src = CgWeightDesc::new(fp8, 256, 256);
    src.data_ptr = 0x10000;
    let mut dst = CgWeightDesc::new(int4, 256, 256);
    dst.data_ptr = 0x20000;
    let mut stats = CgRequantStats::default();
    stats.struct_size = size_of::<CgRequantStats>() as u32;
    stats.abi_version = CG_CODEC_ABI_VERSION;
    let ctx_ptr = 0x1usize as *const core::ffi::c_void;
    let err = lib.requant_slab(
        ctx_ptr, &desc, &src, &dst, None, 0, 128, 0x30000, req.scratch_bytes, Some(&mut stats), core::ptr::null_mut(),
    );
    assert_eq!(err, Err(cg_ffi::CgError::Code(CG_ERR_HESSIAN_REQUIRED)));

    // Entropy lossless bf16 -> bf16_tca_tbe succeeds via Rust wrapper
    let mut edesc = CgRequantDesc::default();
    edesc.struct_size = size_of::<CgRequantDesc>() as u32;
    edesc.abi_version = CG_CODEC_ABI_VERSION;
    edesc.src_codec_id = bf16;
    edesc.dst_codec_id = bf16_tca;
    edesc.src_basis_id = CG_BASIS_NONE;
    edesc.dst_basis_id = CG_BASIS_NONE;
    edesc.dst_layout_id = CG_LAYOUT_DEFAULT;
    edesc.n_rows = 256;
    edesc.k_cols = 256;
    edesc.slab_rows = 128;
    let ereq = lib.requant_workspace_bytes(core::ptr::null(), &edesc).expect("ereq");
    let mut esrc = CgWeightDesc::new(bf16, 256, 256);
    esrc.data_ptr = 0x10000;
    let mut edst = CgWeightDesc::new(bf16_tca, 256, 256);
    edst.data_ptr = 0x20000;
    // Call with real mock ctx obtained via dlsym
    unsafe extern "C" {
        fn dlopen(filename: *const core::ffi::c_char, flags: core::ffi::c_int) -> *mut core::ffi::c_void;
        fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    }
    let c_so = std::ffi::CString::new(so_path.as_str()).unwrap();
    let h = unsafe { dlopen(c_so.as_ptr(), 2) };
    let sym = unsafe { dlsym(h, c"mock_ctx_ptr".as_ptr()) };
    let mock_fn: unsafe extern "C" fn() -> *const core::ffi::c_void = unsafe { core::mem::transmute(sym) };
    let mctx = unsafe { mock_fn() };
    let sym_reset = unsafe { dlsym(h, c"mock_reset".as_ptr()) };
    let reset_fn: unsafe extern "C" fn(u32) = unsafe { core::mem::transmute(sym_reset) };
    unsafe { reset_fn(0x7fffu32) };

    let mut estats = CgRequantStats::default();
    estats.struct_size = size_of::<CgRequantStats>() as u32;
    estats.abi_version = CG_CODEC_ABI_VERSION;
    let rc = lib.requant_slab(
        mctx, &edesc, &esrc, &edst, None, 0, 128, 0x30000, ereq.scratch_bytes, Some(&mut estats), core::ptr::null_mut(),
    );
    assert_eq!(rc, Ok(()));
    assert_eq!(estats.passed_gate, 1);
    assert_eq!(CG_ERR_OK, 0);
}
