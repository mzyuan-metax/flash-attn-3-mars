// Rust host-side binding to the HPCC HCFLASH attention C API (libhcFlashAttn.so),
// linked dynamically. Host-side FFI only — device kernels live in the SDK library;
// rustc has no Mars ISA target so Rust cannot generate device code.
//
// This program: allocates device buffers via the HPCC runtime (libhcruntime.so),
// builds Tensor_t descriptors with make_tensor4d, and times repeated mha_fwd calls
// to measure the host-seen launch latency of the same C API the Python ctypes path uses.
extern "C" {
    fn compute_num_splits(batch: i32, heads: i32, head_size: i32, sk: i32, sq: i32) -> i32;
    fn make_tensor4d(data: *mut std::ffi::c_void, dtype: i32, d0: i32, d1: i32, d2: i32, d3: i32,
                     s0: i32, s1: i32, s2: i32, s3: i32) -> *mut std::ffi::c_void;
    fn release_tensor(t: *mut std::ffi::c_void);
    fn mha_fwd(b: i64, sq: i64, hq: i64, sk: i64, hk: i64, d: i64,
               q: *mut std::ffi::c_void, k: *mut std::ffi::c_void, v: *mut std::ffi::c_void,
               out: *mut std::ffi::c_void,
               alibi: *mut std::ffi::c_void, mask: *mut std::ffi::c_void,
               lse: *mut std::ffi::c_void, p: *mut std::ffi::c_void, rng: *mut std::ffi::c_void,
               p_dropout: f32, scale: f32, causal: bool, wl: i32, wr: i32,
               stream: *mut std::ffi::c_void, ext: *mut std::ffi::c_void) -> i32;
    fn hcMalloc(ptr: *mut *mut std::ffi::c_void, size: usize) -> i32;
    fn hcFree(ptr: *mut std::ffi::c_void) -> i32;
    fn hcMemset(dst: *mut std::ffi::c_void, val: i32, size: usize) -> i32;
    fn hcStreamCreate(s: *mut *mut std::ffi::c_void) -> i32;
    fn hcStreamSynchronize(s: *mut std::ffi::c_void) -> i32;
}
use std::time::Instant;
fn main() {
    let b: i64 = 4; let s: i64 = 4096; let h: i64 = 16; let d: i64 = 128;
    let iters: usize = 20;
    println!("Rust host wrapper (dynamic link) for HPCC HCFLASH C API");
    println!("  compute_num_splits(1,1,64,32,32) = {}", unsafe { compute_num_splits(1,1,64,32,32) });
    let mut q = std::ptr::null_mut(); let mut k = std::ptr::null_mut();
    let mut v = std::ptr::null_mut(); let mut o = std::ptr::null_mut();
    let n = (b * s * h * d) as usize * 2; // fp16
    unsafe { hcMalloc(&mut q, n); hcMalloc(&mut k, n); hcMalloc(&mut v, n); hcMalloc(&mut o, n);
             hcMemset(q, 0, n); hcMemset(k, 0, n); hcMemset(v, 0, n); }
    let mut stream = std::ptr::null_mut(); unsafe { hcStreamCreate(&mut stream); }
    let dtype_fp16 = 0i32;
    let tq = unsafe { make_tensor4d(q, dtype_fp16, b as i32, s as i32, h as i32, d as i32,
                                    (s*h*d) as i32, (h*d) as i32, d as i32, 1) };
    let tk = unsafe { make_tensor4d(k, dtype_fp16, b as i32, s as i32, h as i32, d as i32,
                                    (s*h*d) as i32, (h*d) as i32, d as i32, 1) };
    let tv = unsafe { make_tensor4d(v, dtype_fp16, b as i32, s as i32, h as i32, d as i32,
                                    (s*h*d) as i32, (h*d) as i32, d as i32, 1) };
    let to = unsafe { make_tensor4d(o, dtype_fp16, b as i32, s as i32, h as i32, d as i32,
                                    (s*h*d) as i32, (h*d) as i32, d as i32, 1) };
    let scale = 1.0f32 / (d as f32).sqrt();
    // lse tensor: [B, H, S] fp32 (kernel requires a valid (non-null) lse descriptor)
    let mut lse = std::ptr::null_mut();
    let lse_n = (b * h * s) as usize * 4;
    unsafe { hcMalloc(&mut lse, lse_n); hcMemset(lse, 0, lse_n); }
    let tlse = unsafe { make_tensor4d(lse, 5, b as i32, h as i32, s as i32, 1,
                                     (h*s) as i32, s as i32, 1, 1) };
    let null = std::ptr::null_mut();
    // warmup
    for _ in 0..2 {
        let rc = unsafe { mha_fwd(b, s, h, s, h, d, tq, tk, tv, to, null, null, tlse, null, null,
                                  0.0, scale, false, -1, -1, stream, null) };
        if rc != 0 { eprintln!("mha_fwd rc={rc}"); }
    }
    unsafe { hcStreamSynchronize(stream); }
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = unsafe { mha_fwd(b, s, h, s, h, d, tq, tk, tv, to, null, null, tlse, null, null,
                                 0.0, scale, false, -1, -1, stream, null) };
    }
    unsafe { hcStreamSynchronize(stream); }
    let dt = t0.elapsed();
    let tflops = 4.0 * (b as f64) * (s as f64) * (s as f64) * (h as f64) * (d as f64)
                  / (dt.as_secs_f64() / iters as f64) / 1e12;
    println!("  mha_fwd B={b} S={s} H={h} D={d} x{iters}: {:.3} ms/iter, {:.1} TFLOPS",
             dt.as_millis() as f64 / iters as f64, tflops);
    unsafe { release_tensor(tq); release_tensor(tk); release_tensor(tv); release_tensor(to);
             release_tensor(tlse);
             hcFree(q); hcFree(k); hcFree(v); hcFree(o); hcFree(lse); }
    println!("  note: Rust is a HOST binding only — device kernels are the SDK's.");
}
