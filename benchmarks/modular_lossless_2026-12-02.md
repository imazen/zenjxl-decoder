# Modular lossless decode optimization and 8-thread scaling (2026-12-02)

Benchmarked on an AMD Ryzen 9 5900XT (Zen 3, AVX2/BMI2, 16 cores / 32 threads,
pinned to CPUs `0-15` via `taskset -c 0-15`), Rust 1.99.x release build
(`codegen-units = 1`, `lto = "thin"`, `all-simd` + `threads`).

Peers and baseline measured live on the same quiet host in 4-way interleaved
`zenbench` groups with default resource gating enabled (10 rounds at 8 threads,
5–10 rounds at 1 thread for Modular; 10–15 rounds at 8 threads, 5–10 rounds at
1 thread for VarDCT; bit-exact RGB8 output verified against ground truth and
`libjxl v0.13.0` on every Modular stream):

- Baseline: `zenjxl-decoder` `f17f4f52` (`main`)
- Live upstream Rust peer: `libjxl/jxl-rs` `ec28da9a` (`main`)
- Live C++ peer: `libjxl v0.13.0` (built from release tag)
- Resource-gate telemetry: `unreliable = false` on all 22 groups, `0` CPU-load /
  RAM / thermal waits (max foreign CPU load `5.0%` on Modular, `6.6%` on
  VarDCT; `0.0%` on 14/22 groups). Default `max_heavy_processes = 1` (>10% of
  one logical core on a 32-thread host) flagged `37/140` Modular rounds and
  `19/63` VarDCT rounds due to brief background daemon ticks; clean-round-only
  means agree with all-round means within `0.0%–1.5%` (e.g., `bike_web_q85` 8t
  is `+1.4%` all-round vs `+0.5%` clean-only).

## Changes

1. **Optimistic `FastBits` and flattened `AnsCodes` (`bit_reader.rs`, `entropy_coding/`)**
   - Added cold pass-by-value `refill_tail()` and `refill_optimistic()` /
     `consume_optimistic()` on `FastBits` with `bits_in_buf: i32` (preventing
     AVX2 SLP stack spills), eliminating `read_signed_slow` fallbacks near
     section EOF (previously 17.1% of `screen-4000 fd4`).
   - Flattened `AnsCodes::decode` into a single allocation with stack scratch
     buffers, replaced multiply-based selects in `AnsCodes::step` with
     `cmov`-friendly branches, and added const-generic
     `AnsCodes::read_fast_buckets` + `HybridUint::read_config_n00_fast`.
   - Pre-sized and reused the 4 MiB `Lz77State` window across groups via
     `ModularScratch` (avoiding per-group 4 MiB allocations and branchy
     `get_mut`/`push`).
2. **Fast single-gradient ANS & LZ77 + palette lookup (`frame/modular/`)**
   - Added dedicated `decode_single_gradient_ans_inner` and
     `decode_single_gradient_ans_lz77_inner` row loops (`#[attune(_v3, dispatch)]`).
   - Added static `OnceLock` lookup tables for implicit palette colors and a
     single-pass 3-channel RGB loop for `Predictor::Zero` in `palette.rs`.
3. **256-leaf `BitsetTreeView` + flat `WpRowCursor` (`tree.rs`, `predict.rs`, `channel.rs`)**
   - Extended bitset tree evaluation from <=64 leaves to <=256 leaves
     (1-, 2-, and 4-bucket masks) with tightly packed global mask indices
     (`<= 256` total intervals, L1-resident) and reusable `ModularScratch`.
   - Split `WeightedPredictorState` into flat `[[u32; 4]]` + `[i32]` row
     buffers, narrowed weight sums to `u32`, specialized default JXL WP
     constants (`p1c=16, p2c=10, p3c=[7,7,7,0,0], w=[13,12,12,12]`), and added
     a register-carried `WpRowCursor` whose `prev_pred` row is read-only.
   - Split boundary pixels into a cold pass-by-value helper and dispatched
     `decode_bitset_ans_420` and `decode_modular_channel_impl` with
     `#[archmage::attune(_v3, dispatch)]`.
4. **In-register SIMD `i32 -> u8` clamping (`zenjxl-decoder-simd`, `save/identity.rs`)**
   - Added `U8SimdVec::load_i32_clamped` with SSE4.2 / AVX2 / AVX-512
     `packs_epi32` + `packus_epi16` (+ lane permute) overrides, eliminating
     stack spills and store-to-load stalls in `store_modular_rgb8`.
5. **Inline per-group parallel Modular decode & render (`frame/modular/mod.rs`, `frame/render.rs`)**
   - Added `InlineModularPlan` + `InlineModularWorker` for one-shot 3-channel
     Modular frames whose global transforms are strictly per-group (`Rct` or
     `Predictor::Zero` `Palette`).
   - Runs a single unbatched largest-section-first parallel worker loop with
     per-worker scratch and channel-buffer reuse, direct `render_direct_modular_rgb8`
     output into disjoint group fragments while buffers are L2-hot, and no
     inter-batch barriers, global pool locks, or interior buffer zero-fills.

## Modular lossless results (4 x 12 MP RGB8 witnesses, ms, lower is better)

### Single-threaded (1t)

| Witness | Stream | Before (`f17f4f52`) | **After** | `jxl-rs` (`ec28da9a`) | `libjxl v0.13.0` | After vs `jxl-rs` | After vs `libjxl` |
|---|---|---:|---:|---:|---:|---:|---:|
| `photo-4000` | `e7` | 1,309.7 | **1,031.5** | 1,129.6 | 1,545.6 | **-8.7%** | **-33.3%** |
| `photo-4000` | `fd4` | 194.4 | **142.7** | 187.5 | 232.2 | **-23.9%** | **-38.5%** |
| `map-4000` | `e7` | 1,507.4 | **1,205.2** | 1,338.7 | 1,683.3 | **-10.0%** | **-28.4%** |
| `map-4000` | `fd4` | 229.7 | **153.7** | 214.0 | 249.9 | **-28.2%** | **-38.5%** |
| `screen-4000` | `e7` | 723.3 | **647.2** | 709.6 | 849.7 | **-8.8%** | **-23.8%** |
| `screen-4000` | `fd4` | 182.1 | **104.4** | 142.9 | 165.3 | **-27.0%** | **-36.9%** |
| `indexed-4000` | `e7` | 350.2 | **321.6** | 369.8 | 438.4 | **-13.0%** | **-26.6%** |
| `indexed-4000` | `fd4` | 121.6 | **68.5** | 97.4 | 111.4 | **-29.7%** | **-38.5%** |

### Multi-threaded (8t)

| Witness | Stream | Before (`f17f4f52`) | **After** | `jxl-rs` (`ec28da9a`) | `libjxl v0.13.0` | After vs `jxl-rs` | After vs `libjxl` |
|---|---|---:|---:|---:|---:|---:|---:|
| `photo-4000` | `e7` | 207.2 | **145.0** | 157.5 | 211.5 | **-7.9%** | **-31.4%** |
| `photo-4000` | `fd4` | 39.6 | **24.0** | 29.2 | 32.9 | **-17.6%** | **-26.8%** |
| `map-4000` | `e7` | 230.3 | **165.1** | 181.6 | 228.7 | **-9.0%** | **-27.8%** |
| `map-4000` | `fd4` | 44.6 | **26.0** | 33.4 | 35.1 | **-22.4%** | **-26.1%** |
| `screen-4000` | `e7` | 116.3 | **92.5** | 98.6 | 121.1 | **-6.3%** | **-23.7%** |
| `screen-4000` | `fd4` | 38.4 | **18.5** | 22.8 | 25.7 | **-18.8%** | **-28.0%** |
| `indexed-4000` | `e7` | 61.4 | **45.6** | 51.6 | 62.7 | **-11.6%** | **-27.3%** |
| `indexed-4000` | `fd4` | 26.6 | **12.5** | 15.6 | 18.5 | **-19.7%** | **-32.5%** |

## VarDCT non-regression check (4-way paired interleaved, ms)

| Fixture | Threads | Before (`f17f4f52`) | After | Delta | Paired 95% CI | Noisy rounds |
|---|---:|---:|---:|---:|---|---:|
| `bike_web_q85.jxl` | 1t | 87.5 | 88.5 | +1.2% | `[+0.3%, +3.6%]` | 1/10 |
| `bike_web_q85.jxl` | 8t | 23.8 | 24.1 | +1.4% | `[-0.7%, +3.3%]` | 9/15 |
| `city_4k_q90.jxl` | 1t | 195.5 | 194.3 | -0.6% | `[-1.3%, -0.4%]` | 0/8 |
| `city_4k_q90.jxl` | 8t | 43.7 | 43.0 | -1.6% | `[-4.1%, +0.7%]` | 5/15 |
| `portrait_4k_q90.jxl` | 1t | 469.3 | 463.5 | -1.2% | `[-2.9%, -1.4%]` | 0/5 |
| `portrait_4k_q90.jxl` | 8t | 91.6 | 90.5 | -1.3% | `[-5.1%, +1.8%]` | 4/10 |

## Verification

- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: pass
- `cargo clippy --workspace --all-targets --no-default-features -- -D warnings`: pass
- `cargo test --release --workspace` across `--all-features`, `--no-default-features`,
  and `--no-default-features --features threads,all-simd`: pass
- `load_i32_clamped_contract` (scalar, SSE4.2, AVX2, AVX-512) and
  `bitset_view_matches_tree_across_bucket_counts` (16/128/256 leaves): pass
- Bit-exact RGB8 parity vs `libjxl v0.13.0` on all 8 witnesses x 7 archmage
  SIMD token permutations x (1t, 8t) = 112 decodes: 0 pixel differences.
