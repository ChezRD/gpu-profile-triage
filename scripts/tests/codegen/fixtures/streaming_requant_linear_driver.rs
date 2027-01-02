
extern crate cg_ffi;
use std::ffi::{CString, c_char, c_void};
use std::{fs, path::Path};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}
type FnOpen = unsafe extern "C" fn(i32, *const c_char, *const c_char, *mut *mut c_void) -> i32;
type FnClose = unsafe extern "C" fn(*mut c_void);
type FnAlloc = unsafe extern "C" fn(*mut c_void, u64, *mut u64) -> i32;
type FnFree = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnZero = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;
type FnH2d = unsafe extern "C" fn(*mut c_void, u64, *const c_void, u64) -> i32;
type FnD2h = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, u64) -> i32;
type FnSc = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type FnSd = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

unsafe fn sym<T: Copy>(h: *mut c_void, name: &'static [u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr().cast::<c_char>()) };
    assert!(!p.is_null(), "missing symbol");
    unsafe { core::mem::transmute_copy::<*mut c_void, T>(&p) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(a.len(), 15);
    let lib = cg_ffi::CgCodecLib::open(Path::new(&a[1])).expect("open");
    let (c_lib, c_bdir) = (CString::new(a[1].as_str()).unwrap(), CString::new(a[2].as_str()).unwrap());
    let (codec_name, m_dim, n_dim, k_dim) = (&a[3], a[4].parse::<i32>().unwrap(), a[5].parse::<i32>().unwrap(), a[6].parse::<i32>().unwrap());
    let (x_b, sa_b, xs_b, w_b, ws_b) = (fs::read(&a[7]).unwrap(), fs::read(&a[8]).unwrap(), fs::read(&a[9]).unwrap(), fs::read(&a[10]).unwrap(), fs::read(&a[11]).unwrap());
    let aux_b = if a[12] == "-" { Vec::new() } else { fs::read(&a[12]).unwrap() };
    let cid = lib.codec_from_name(codec_name).expect("codec_from_name");
    let is_fq = codec_name.starts_with("fq");
    let basis_id = if is_fq { cg_ffi::CG_BASIS_FWHT_128 } else { cg_ffi::CG_BASIS_NONE };
    let layout_id = if is_fq { cg_ffi::CG_LAYOUT_TILE_16X16 } else { cg_ffi::CG_LAYOUT_FLAT_K16B };
    let raw = unsafe { dlopen(c_lib.as_ptr(), 2) };
    assert!(!raw.is_null());
    let (rt_open, rt_close): (FnOpen, FnClose) = unsafe { (sym(raw, b"cg_runtime_open\0"), sym(raw, b"cg_runtime_close\0")) };
    let (rt_alloc, rt_free, rt_zero): (FnAlloc, FnFree, FnZero) = unsafe { (sym(raw, b"cg_runtime_alloc\0"), sym(raw, b"cg_runtime_free\0"), sym(raw, b"cg_runtime_memset_zero\0")) };
    let (rt_h2d, rt_d2h): (FnH2d, FnD2h) = unsafe { (sym(raw, b"cg_runtime_memcpy_h2d\0"), sym(raw, b"cg_runtime_memcpy_d2h\0")) };
    let (rt_sc, rt_sd, rt_sync): (FnSc, FnSd, FnSd) = unsafe { (sym(raw, b"cg_runtime_stream_create\0"), sym(raw, b"cg_runtime_stream_destroy\0"), sym(raw, b"cg_runtime_stream_sync\0")) };
    let (mut ctx, mut stream) = (core::ptr::null_mut(), core::ptr::null_mut());
    unsafe { assert_eq!(rt_open(0, c_bdir.as_ptr(), core::ptr::null(), &mut ctx), 0); assert_eq!(rt_sc(ctx, &mut stream), 0); }
    let (y_qb, y_sb) = ((m_dim * n_dim) as usize, (m_dim * (n_dim / 128) * 2) as usize);
    let (mut dx, mut dsa, mut dxs, mut dw, mut dws, mut daux, mut dy, mut dys) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    unsafe {
        for (p, b) in [(&mut dx, &x_b), (&mut dsa, &sa_b), (&mut dxs, &xs_b), (&mut dw, &w_b), (&mut dws, &ws_b)] {
            assert_eq!(rt_alloc(ctx, b.len() as u64, p), 0); assert_eq!(rt_h2d(ctx, *p, b.as_ptr().cast(), b.len() as u64), 0);
        }
        if !aux_b.is_empty() { assert_eq!(rt_alloc(ctx, aux_b.len() as u64, &mut daux), 0); assert_eq!(rt_h2d(ctx, daux, aux_b.as_ptr().cast(), aux_b.len() as u64), 0); }
        assert_eq!(rt_alloc(ctx, y_qb as u64, &mut dy), 0); assert_eq!(rt_alloc(ctx, y_sb as u64, &mut dys), 0);
        assert_eq!(rt_zero(ctx, dy, y_qb as u64), 0); assert_eq!(rt_zero(ctx, dys, y_sb as u64), 0);
    }
    let x = cg_ffi::CgActDesc { struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, dtype_id: cg_ffi::CG_DTYPE_I8_ROW_F32, basis_id, m_tokens: m_dim, dim: k_dim, data_ptr: dx, scales_ptr: dsa, row_sum_ptr: dxs, ..Default::default() };
    let mut w = cg_ffi::CgWeightDesc::new(cid, n_dim, k_dim);
    w.basis_id = basis_id; w.layout_id = layout_id; w.data_ptr = dw; w.scales_ptr = dws; w.aux_ptr = daux;
    let mut y = cg_ffi::CgActDesc { struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, dtype_id: cg_ffi::CG_DTYPE_I8_UE8M7, m_tokens: m_dim, dim: n_dim, data_ptr: dy, scales_ptr: dys, ..Default::default() };
    let opts = cg_ffi::CgLinearOpts { struct_size: core::mem::size_of::<cg_ffi::CgLinearOpts>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, mix_scale: 1.0, ..Default::default() };
    lib.linear_exec(ctx, &x, &w, None, &mut y, 0, 0, Some(&opts), stream).expect("rust linear_exec");
    let (mut yq, mut ys) = (vec![0u8; y_qb], vec![0u8; y_sb]);
    unsafe {
        assert_eq!(rt_sync(ctx, stream), 0);
        assert_eq!(rt_d2h(ctx, yq.as_mut_ptr().cast(), dy, y_qb as u64), 0);
        assert_eq!(rt_d2h(ctx, ys.as_mut_ptr().cast(), dys, y_sb as u64), 0);
        for p in [dx, dsa, dxs, dw, dws, daux, dy, dys] { if p != 0 { let _ = rt_free(ctx, p); } }
        let _ = rt_sd(ctx, stream); rt_close(ctx); let _ = dlclose(raw);
    }
    fs::write(&a[13], &yq).unwrap(); fs::write(&a[14], &ys).unwrap();
    println!("RUST_LINEAR_OK");
}
