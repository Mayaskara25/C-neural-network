# Rewrites & Benchmarks

- `blood-neural-network/` — exact 1:1 rewrite in Blood (`v0.0.25`)
- `blood-neural-network-idiomatic/` — zero-allocation hot-loop Blood rewrite (pre-allocated buffers, static activation dispatch, `@budget(max_heap_allocs: 0)` + `MemFs` tests)
- `C-neural-network-zero-alloc/` — zero-allocation hot-loop C rewrite (`gcc -O2`)

## Wall Time (Median, Interleaved Runs)

| Benchmark | C Original (`-O2`) | Blood 1:1 | C Zero-Alloc (`-O2`) | Blood Zero-Alloc | Zero-Alloc (Blood / C) |
|---|---:|---:|---:|---:|---:|
| `backprop_test` | 0.0415 s | 0.0496 s | 0.0105 s | 0.0161 s | 1.53× |
| `trainer_test` | 0.9033 s | 1.0860 s | 0.2880 s | 0.4807 s | 1.67× |
| `xor_test` | 1.1278 s | 1.4221 s | 0.2964 s | 0.4741 s | 1.60× |
| `house_price_test` | 1.3757 s | 1.8516 s | 0.2463 s | 0.5184 s | 2.10× |
| `forward_kinematics_test` | 9.1995 s | 12.7449 s | 2.3815 s | 4.1900 s | 1.76× |

## Peak RSS (`vfork` + `wait4`)

| Benchmark | C Original | Blood 1:1 | C Zero-Alloc | Blood Zero-Alloc |
|---|---:|---:|---:|---:|
| `trainer_test` | 2,604 KB | 2,256 KB | 2,764 KB | 2,252 KB |
| `xor_test` | 2,604 KB | 2,288 KB | 2,784 KB | 2,252 KB |
| `house_price_test` | 2,520 KB | 2,252 KB | 2,500 KB | 2,228 KB |
