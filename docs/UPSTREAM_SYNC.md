# Upstream sync ledger — libjxl/jxl-rs → zenjxl-decoder

This is the living record of where this fork stands relative to
[libjxl/jxl-rs](https://github.com/libjxl/jxl-rs): the fork point, which
upstream PRs have been ported, what upstream has changed since, and which of
those changes are worth taking. Update it whenever a port lands.

Per-commit evidence (file:line in both trees, port effort, verification
results) for the 2026-08-22 audit lives in
[`upstream-audit-2026-08-22.md`](upstream-audit-2026-08-22.md). The tools
used are in [`scripts/upstream-audit/`](../scripts/upstream-audit/README.md).

## Upstream audit — 2026-12-10 (through `7fae9ff8`)

Audited `libjxl/jxl-rs` `main` through `7fae9ff8` (2026-12-09) ahead of `0.4.0`:

| Upstream commit | Summary | Status in `zenjxl-decoder` |
|---|---|---|
| `1a5b5d31` | Fix O(k²) dictionary scan in `perform_blending` no-blending fast path | **Ported** (`cc2288a8`, with `test_none_reads_only_its_extra_channels`) |
| `36e789de` | Reject `ExtraChannel::Reserved0..=Reserved7`; check TOC permutation ANS final state | **Ported** (`cc2288a8`, TOC ANS check already present; added `rejects_reserved_extra_channel_types`) |
| `a86e738a` | Decode header `String` names as UTF-8 (`from_utf8_lossy`) | **Ported** (`cc2288a8`, with `header_string_reads_utf8_names`) |
| `ae0e74a3` | Allow `ColorSpace::Unknown` when `want_icc == true` | **Ported** (`cc2288a8`, with `test_icc_with_unknown_color_space`) |
| `06ed615e` | Add `ExtendToImageDimensionsStage` for cropped post-CT `ReferenceOnly` frames | **Ported** (`cc2288a8`, with `cropped_reference_only_post_ct_flush`) |
| `7fae9ff8` | Document post-error drop/rewind contract on `flush_pixels` | **Ported** (`cc2288a8`) |
| `0de63fe6` | Replace & recycle pending pipeline buffer when channel is re-sent | **Ported** (`66f020d6`, both `set_buffer_for_group` and `store_buffer_only`, with unit test) |
| `08bb971f`, `595a05fc`, `d1aefecc`, `7f539c80`, `0222e5bd`, `39d94604`, `a4334410` | VarDCT nonzero overflow, f16 subnormals, non-444 LF smoothing, LZ77 0-rewind, global 1px squeeze tiles, mAB/XYZ HDR LUT | **Already present** (verified against source and fixtures `squeeze_1px_tiles_{wide,tall}.jxl` bit-exact vs `djxl v0.13.0`) |
| `d051d226`, `3b67215d`, `b67e17c7`, `363b8541`, `52919dbe`, `91e82f7b`, `84eaf357`, `3a3cfb66`, `dcefbcf7`, `ec28da9a`, `9804f87e`, `a0ce4cf5`, `f807dd8d`, `19280a9c` | Decode performance optimizations (multi-leaf `GradientOnly` LUT, lock-free `SharedSnapshot`, `SignedSample`, bulk LZ77 copy, VarDCT zeroing/IDCT/LF-smoothing) | **Queued** in dedicated perf track (`perf/decode-swe-20261210`) |

## Regression delta — 2026-11-17

### Consolidated implementation status

| Work | Status and evidence | Remaining limit or decision |
|---|---|---|
| Upstream regression delta | 15 of 15 missing inputs imported and hash-checked; 128 identical core inputs reused. Applicable assertion ports and portable SIMD controls are retained. | Architecture/API-specific exclusions are listed below; this is not a complete assertion-equivalence audit. |
| Selected-level and header guards | Image/frame size, sample precision, Modular buffer declaration, ICC output size, cumulative zero-duration area, MA-tree limits, Black-channel admission and HF coefficient bounds are enforced. | HF range boundaries are exercised at the coefficient step. |
| Prefix entropy | The inclusive 32,768-symbol alphabet decodes the same 36 F32 samples as pinned libjxl. The 32,769-symbol neighbor is rejected. | The encoded control uses a compact simple table. |
| Before-transform EC references | Qualified full-canvas references now work; procedural encoded control matches all 36 v0.12 RGBA8 bytes. | Displaced/undersized planes still reject. |
| Structured color and HDR CMS | XYB implicit descriptor, white-point/determinant checks, DCI ICC tagging and private MoxCMS HDR controls landed. Approved external ICC method and LCMS correction merged through [PR79](https://github.com/imazen/zenjxl-decoder/pull/79). | XYB control establishes header/representation behavior, not whole-image source-XYB accuracy. |
| Seek and progressive input | Live reference replay, exact target/continuation checks and upstream's end-only prefix flush schedule are retained. Self-contained reference replacements shorten the sprite-sheet replay from three decoded frames to two. | Reusing an already decoded reference remains open. |
| Synthesized noise | Fused interpolation and channel updates reproduce all 12 sprite-sheet RGB F32 frames of the pinned libjxl AVX2 build. | Reference coverage is specific to the retained animation and native build. |
| Metadata and JPEG reconstruction | ICC channel-model/Black consistency, gain-map cardinality with seek replay, and missing external JPEG metadata checks landed. Native timecode and solidity controls are retained. | Timecode ordering and spot-color solidity diagnostics need approval. |
| Squeeze | Incoming shift-at-most-30 check and widened inverse intermediates landed; existing empty-tile compaction and partial-recovery controls remain. | Released-versus-draft default/grid policy remains open. The wide arithmetic repair has no conformant-stream witness. |
| Unknown source color | API proposal retains truthful source flags and recommends opt-in unmanaged handling. Native fixed-payload controls cover each Unknown flag and their combination. | Needs a policy/signature decision. |
| Raw/local layer output | Existing source layer geometry is available; local F32 is the proposed first output contract. | `coalescing(false)` still lacks runtime behavior; output extent/CT-state/EC semantics need agreement. |

Add cropping remains an API-contract question. Progressive coefficient omission
may be valid syntax; a decoder cannot recover unrepresented encoder intent.

Cumulative Level 5 zero-duration frame area now has independent stream state.
The exact 2^28/2^28+1 helper controls, duration reset, seek snapshot restoration
and rewind checks pass, along with the existing seek and work-budget controls.
Preview frames do not contribute; Level 10 has no artificial cumulative u64 cap.
The boundary control does not allocate or decode a 2^28-pixel frame sequence.

Core ICC admission now checks grayscale descriptor/profile correspondence and
Black-channel/CMYK-profile correspondence. A header-only Black-without-ICC wire
control returns InvalidColorEncoding; real CMYK and generated RGB/gray profiles
exercise the paired positive/negative controls. This checks channel models,
not every semantic requirement of an ICC profile.

Duplicate gain-map boxes now return InvalidBox before, across or after the
codestream. Tracking uses the box's file position so seeking back to the same
box remains valid even after its payload was taken. JPEG reconstruction now
returns its existing InvalidJbrd error when required external Exif, XMP or ICC
data is absent, preserving present and inline payload bytes. The five focused
metadata controls pass (`just review-metadata-check`).

Squeeze validation now rejects a step whose incoming horizontal or vertical
shift exceeds 30, matching released v0.12 `MetaSqueeze`. Exact 30/31 controls
and the existing three truncated-squeeze flush regressions pass. A separate
candidate zero-group-grid rejection was not landed: it rejects the retained
explicit-squeeze partial-render input (119x33 channel, shifts 2/8, 128-pixel
groups). Released decoding omits zero-sized group rectangles. The existing
partial-render expectation remains intact; a draft-strict admission/default
policy is documented in `DECODER_API_PROPOSALS.md`. This does not prove a
conformant stream reaching the wide-arithmetic squeeze counterexample.

The structured XYB wire descriptor now initializes its implicit gamma
(`have_gamma=true`, gamma 3333333) without consuming transfer-function bits.
Its ten-bit perceptual-intent control previously returned InvalidColorEncoding;
it now parses into the existing public XYB representation. Relative intent is
still rejected. The optional-ICC and explicit-gamma paths no longer validate
an unused transfer-function sentinel. This is a header/representation regression,
not a whole-image XYB-source color accuracy claim. Unknown source descriptions
remain a separate API proposal in `DECODER_API_PROPOSALS.md`.

Before-color-transform extra-channel Add now accepts a full-canvas reference
at origin zero. A procedural two-frame stream reuses the unchanged entropy
payload of upstream's 3x3 RGBA fixture: v0.12 accepts it, while the old fork
returns `BlendingPreColorTransform(1)`. Both renderers now produce exactly
twice the reference alpha with whole-file, one-byte and seven-byte input.
The generated 36-byte RGBA8 output also matches v0.12 exactly. Reference origin
is retained privately; undersized, displaced or missing planes return an error
instead of asserting. Color blending still rejects a before-transform source
when it reads that source; full-canvas color Replace does not read it.
The former EC rejection test injected blending information into an unrelated
header and asserted the over-rejection. It is replaced by valid EC geometry
controls; the color rejection control explicitly uses Add so it reads its source.

The prefix helper follows upstream's `DecodeParams` defaults: no intermediate
flushes, followed by a flush at the supplied prefix end. The first adaptation
incorrectly flushed after every input chunk. CI exposed that mismatch at
`squeeze_empty_residual.jxl`, prefix 470, chunk 217: an earlier LF preview
persisted in the chunked buffer. The corrected harness retains the original
5e-3 bound and recovered-pixel assertions. A deterministic prefix control and
a separate positive preview comparison with matching flush schedules cover
that distinction. The other ARM CI control, grayscale_public_university prefix
58,255/chunk 3,115, is retained under the same end-only schedule. Existing imported flush regressions still request intermediate
flushes explicitly; no production rendering change or relaxed bound is included.

Upstream's partial-prefix comparison now runs over the ordinary fixture sweep,
retaining its frame-count, recovered-pixel and 5e-3 intermediate-pixel bounds.
The existing final-pixel exact comparisons are unchanged. Four named fixtures
also compare sequential/parallel progressive flush counts, consumed offsets,
frame indices and exact f32 bits. The old parallel renderer leaves NaNs in the
29,726-byte bicycle prefix (2,675-byte chunks) where sequential decoding renders
pixels, and differs in intermediate flushes. A frame now selects its rendering
strategy before decoding HF groups: partial input uses the incremental renderer,
while fully buffered input can use the parallel batch renderer. The choice
cannot change after groups have been stored. Modular transforms can still run
in parallel. All fourteen selected prefix/flush and imported corruption controls
pass in release mode. Streaming throughput has not been measured.

Selected-level checks now cover image/frame dimensions and area, channel
precision, the Level 5 modular-buffer flag, and reconstructed ICC output size.
The dimension regression first accepted a dimension above the selected limit;
it now rejects it with caller resource caps disabled. A header-only wire control
accepts a Level 10 image of area 2^31, above the former fixed 2^30 parser cap,
while Level 5 and a smaller caller pixel budget reject it. No pixel allocation
is attempted by that control. ICC output limits are checked from the predictor
preamble before allocating the reconstructed profile; encoded-stream limits
remain separate. Exact limit/limit-plus-one, extra-channel precision and existing
frame-duration controls pass (`just review-level-check`). The PR pixel runner
also explicitly allows Level 10: its `mul_no_extra_channels` and `spot` inputs
otherwise stop at their 32-bit Modular declarations. The corpus selection and
pixel-comparison bounds are unchanged; this is not a selected-level admission
gate. Cumulative area and
the selected metadata rules are covered separately above; level-dependent
entropy bounds and the complete selected-level admission rules are not covered.

The HLG OOTF property control previously compared each fast function with
itself. It now calls the precise reference and retains the 7.2e-7 bound.
Its luminance weights use upstream's positive range; the old generator could
produce a negative power base and a NaN reference, outside this comparison's
real-power domain. The precise black reference now takes the same zero limit
as upstream, with forward/inverse fast/reference black controls. All four
HLG-OOTF-filtered checks pass. Negative-luminance semantics are not established
by this positive-domain comparison.

Upstream's rectangle byte-offset and large-coordinate clipping assertions
are retained. The old release build accepted a wrapped out-of-bounds byte
offset and returned width 0 instead of 90 when clipping the large rectangle.
Checked byte multiplication and saturating ends pass the debug controls.
The `Rect::intersects` assertions are not imported: that production API is
absent here. No new rectangle API is added solely to run an upstream test.

Upstream's patch-delta helper assertions reproduce debug negation overflow
and a release-mode positive-bound failure in the old arithmetic. Checked
signed addition and checked reference/destination ends retain exact valid
deltas and reject both extremes. The direct debug controls pass; the
usize::MAX test is a helper boundary, not a demonstrated encoded-stream value.
The upstream Level 5/10 patch-area controls are adapted to this fork's
existing `JxlCodestreamLevel::patch_area_limit` helper.

Byte-accurate refill exposed a separate incremental-prefix assumption in this
fork's Huffman allocation guard. An alphabet of 520 with only two table bits
buffered produced fatal `AlphabetTooLargeHuff(520)`. The guard now asks for the
one additional byte its allocation policy requires, then retries. Allocation
caps and the hard alphabet error remain intact. A direct prefix regression
and the formerly failing progressive LF header-budget control pass.

ISO/IEC 18181-1:2024 C.2.1 includes 32,768 in the prefix alphabet range.
[Libjxl v0.12's decoder](https://github.com/libjxl/libjxl/blob/v0.12.0/lib/jxl/dec_ans.cc)
accepts that endpoint. `just review-native-oracle` compares complete Modular
RGB streams with alphabet sizes 1, 32,768 and 32,769. The first two decode to
the same 36 F32 samples. Both decoders reject 32,769. The Rust regression
requires those complete pixel bytes with both renderers and whole-file,
1-byte and 7-byte input. Simple prefix tables use fixed-size storage. The
input-proportional guard still applies to complex tables with the same budget,
and the total alphabet cap remains in force. `just review-prefix-alphabet-check`
exercises the wire and allocation regressions in both feature configurations.

Upstream's `test_out_of_bounds_reports_bytes` reproduced a unit mismatch in
`BitReader::skip_bits`: nine missing bits were reported as nine bytes instead
of two. Skip and optimistic-error paths now ceil-divide missing bits by eight,
matching ordinary reads and the refill API. All seven bit-reader-filtered
checks pass. Both upstream f16 denormal tests are also retained; all eighteen
local f16 checks pass, including this fork's independent IEEE controls.

Upstream's frame-dimension regression exposed missing header-local checks.
Zero dimensions, dimensions above 2^30 and area above 2^40 are now rejected
before frame setup. The original negatives and exact positive boundaries
pass without allocating those image sizes. These are global frame bounds;
they do not establish every selected-level or cumulative animation limit.

All four `jxl_cms::moxcms` tests are adapted by changing only their crate path.
The HDR PQ test first produced 0.86840016 for 1000-nit white, against its
unchanged 0.01 bound around 1.0. The CMS now passes intensity through a private
profile-generation method; the public no-argument method retains its 10000-nit
default. The upstream mAB/XYZ HDR builder, input shaping, CLUT and vector helpers
replace the older coarse Lab/mft1 profile builder. All four CMS assertions pass.

The upstream `test_hdr_icc_lut` macro control is retained and strengthened from
one-code agreement to exact scalar equality, at both 1000 and 10000 nits.
Native scalar, SSE4.2 and AVX2 pass, including upstream's exact reference points.
AVX512 execution is unavailable on this host. The 27 color/profile checks pass;
the format-specific assertions now require mAB/XYZ. Existing numerical bounds
and the older scalar numerical controls are retained. Strict all-feature,
all-target workspace Clippy passes. This establishes the specified numerical
controls and dispatch consistency, not exhaustive HDR color accuracy.

Additional color controls reproduce three gaps beyond upstream's existing
header tests: invalid grayscale white points, raw custom-primary determinants
below 1e-10, and rejected valid s15Fixed16 endpoints. Header validation uses
the encoded integer coordinates for the determinant, including its inclusive
boundary; the generic matrix inversion epsilon is unchanged. Imaginary XYZ
primaries remain accepted. The API/profile tests and color-header tests pass.

Generated relative DCI profiles now omit their optional CICP tag while keeping
the power-2.6 TRC. [H.273 Table 3](https://www.itu.int/rec/dologin_pub.asp?id=T-REC-H.273-202407-I%21%21PDF-E&lang=e&type=items)
defines CICP17 with an additional 48/52.37 scale. The new tag-table test first
reproduced the contradictory code point, then verifies its omission and the
retained TRC; sRGB/PQ/HLG controls retain their supported CICP values. This is
profile-structure validation, not a measured whole-image color difference.

The two upstream gain-map tests and all five original `.jhgm` inputs now
exercise this fork's retained raw-byte fields. Parsing validates the complete
ColorEncoding/ICC pair: structured linear sRGB, ICC-only and want-ICC controls
pass; malformed color and missing required ICC fail. Additional controls reject
trailing and contradictory fields without requesting bytes beyond the box.
All 19 gain-map tests pass. Previous round-trip tests used arbitrary bytes as
valid profiles; they now use the real want-ICC fixture and retain exact field
comparisons. The 100,000-byte repeated-byte ICC remains a serialization-size
test and is correctly rejected on parse.

CI also exposed two container-positive convenience tests using 64 repeated
0xCC bytes as an ICC. Their exact metadata and pixel assertions now use the
real ICC-only fixture. A separate negative control keeps rejection of those
same invalid bytes before and after the codestream.

Upstream `08bb971ff493cbd77642a7f3de3398a2744c4405` widens the VarDCT
nonzero-count bound to u64 before adding. Its 182-byte
`vardct_num_nonzeros_overflow.jxl` and specific `InvalidNumNonZeros` assertion
are retained in `src/tests/upstream_2026_11.rs`. On native i686, the imported
test first reproduced an addition-overflow panic in the old bound; the repaired
bound returns the required error. The fixture is byte-identical to upstream
`f370be423933628eb7f783f1b61d4c765eca5f79`. This is an executed 32-bit
regression, not an extrapolation from an x86_64 result.

The upstream `empty_jxlp` and `unbounded_box_order` assertions now live in
`src/tests/container_boxes.rs`, with all three original inputs retained.
Both empty-part variants preserve the exact control pixels. Before the order
check, the unbounded-before-codestream case returned `OutOfBounds(0)`;
it now returns `InvalidBox`, while the trailing unbounded Exif control still
recovers its 166-byte payload. All 18 container tests execute and pass.

All five upstream seek-animation inputs are retained. The nine-fixture
`upstream_seek_matches_sequential` adapts reverse and forward seeks on reused
and fresh decoders, followed by sequential playback, with exact samples.
Interrupted seeks, reset after partial input, and scan-only issue 502853162
also have explicit tests. The 85-byte image-integration RGB16 input checks
the original six u16 samples in an unaligned output buffer in both renderers;
the separate image-rs registration API is absent from this workspace.

The seek test first failed with `PatchesInvalidReference(1)` in the noise and
reference animation. Seek replay now restores all live reference and LF
slots, including dictionaries unused by the target but needed by subsequent
frames. Eight `upstream_` checks and eleven existing `test_start_new_frame`
checks pass in release mode. This conservative replay may start earlier than
before. Upstream's exact cached-seek frame-cost assertions are not claimed:
this implementation rebuilds its decoder state rather than retaining the
upstream reference cache. The imported fixture manifest records byte hashes.

### Import coverage and explicit adaptations

The final merged API source (`e0061b70`) passes the native release all-feature
workspace: 1,107 decoder library cases, 29 existing ignores, integrations, CLI,
SIMD and doctests. Rust 1.99.1 executes that gate. The separate Rust 1.100.0
controls pass all 44 selected minimal-feature regressions, the new profile API
checks with and without default features, both ten-case CLI suites, strict
workspace Clippy, scoped formatting and the generated API snapshot check.
The API baseline comparison identifies exactly one added public method.

Six frozen v0.12 RGBA frames retain zero differing bytes, with input/reference
hashes checked. The procedural before-transform EC control separately matches
all 36 RGBA8 bytes. These are finite regression/oracle gates; they do not prove
all ignored conformance cases, every upstream assertion or unavailable CPU
tiers. The full external conformance corpus was not rerun for this bounded
review; its two observed Level 5 admission failures led to the explicit Level 10
pixel-runner setting described above.

The final workspace resource receipt is `run-heavy --mem 14G --jobs 4`:
`rc=0 340s | peak-RSS 8.05GiB | min-avail 14171MiB | peak-load 4.23`.
`just upstream-import-workspace-check`, `just upstream-import-minimal-check`,
`just review-intensity-check`, `just api-doc-check` and
`just upstream-frozen-oracle` reproduce the component gates with the caller's
corpus, reference directory and heavy-job wrapper.

The initial import at `dcf145e2` passes the release all-feature workspace, including 1,088 library
passes and 29 existing ignores, integrations, CLI, SIMD and doctests. Strict
all-feature/all-target Clippy and scoped formatting pass. The minimal-feature
Clippy gate and all 41 selected regressions pass. Six frozen v0.12 RGBA frames
retain zero differing bytes with verified input/reference hashes. These finite
gates do not imply all ignored conformance tests or unavailable CPU tiers ran.

All fifteen missing upstream inputs are retained and hash-checked: nine core
JXL inputs, five gain-map bundles and one RGB16 integration input, 3,676 bytes
in total. The 128 already-identical core inputs are reused. The original LF
chroma-separation assertions now run in `src/tests/upstream_2026_11.rs`.
Context-map and non-LZ77 RLE controls retain the upstream chunked-flush paths.

The source-navigation census recognizes 318 ordinary test functions and 52
named instruction-set macro calls across the six inspected upstream crates.
These are source inventory counts, not executed cases or proof of equivalent
assertions. `scripts/upstream-audit/inventory_tests.py` reproduces the census
and preserves links when listing unmatched names. Important dispositions:

| Upstream family | Downstream disposition |
|---|---|
| Scan/seek/reset, corruption fixtures, orientation, header/profile ordering and ICC rewind | Adapted to typestate and located errors. Existing ports live in `api/decoder.rs`, `tests/jxlrs_testdata_ports.rs`, `tests/jxlrs_regressions.rs`, `tests/orientation_preserve.rs`, `tests/basic_info_profile_guard.rs`, `icc/mod.rs` and `tests/regression_deadlines.rs`. Named seek inputs have explicit reused/fresh/continuation controls. |
| Cached seek frame costs | Pixel and continuation assertions retained. Self-contained dictionary replacement reaches the upstream fresh-seek cost on the sprite-sheet case. The decoder rebuilds reference state, so it still decodes two frames on the reused case where upstream decodes one. |
| Auxiliary-box callbacks, AlphaMode::Unpremultiplied, configurable sample limits and progressive-status milestones | Those public APIs are absent here. Existing Exif/container, alpha, frame-header-budget and flush checks are retained; they are not claimed as equivalent tests of the absent APIs. Adding public APIs is separate work. |
| image-rs adapter registration | No adapter crate exists in this workspace. Retain the new input and exact unaligned decoder-level RGB16 assertion; do not add an integration API merely to compile its tests. |
| i16 modular storage/conversion and i16/i32 dequant comparisons | The fork's modular storage is i32. Upstream storage-specific tests are not drop-in assertions for this implementation. |
| Custom SmallVec, SharedSnapshot, BufferSplitter and ChannelsView/for_each_chunk helpers | Those upstream implementations are absent. Keep tests of the fork's existing containers and render stages; do not import unrelated production helpers solely to run their unit tests. |
| Smooth-squeeze/Jinc preview filters and their fast-math helper | Those implementations are absent; their normalization/accuracy tests need the corresponding feature, rather than an artificial substitute. |
| Rect::intersects and upstream assertion-helper macros | The APIs/helpers differ. Rectangle clipping and byte-overflow controls are retained; an absent intersection method is not created just for the test. Existing exact image assertions remain intact. |
| HDR LUT macro | Explicitly imported, with stricter exact table equality at two intensity targets. Unsupported CPU wrappers are not execution coverage. |
| Partial-prefix and progressive comparisons | Upstream's ordinary-fixture prefix sweep now runs with the original intermediate bounds and recovery assertions. Four additional inputs require exact sequential/parallel flush agreement. Existing final-pixel gates remain exact. |
| Display crop/region of interest | Upstream's `crop_region` API is absent. Encoded cropped-frame regressions do not substitute for its API assertions. |
| Portable SIMD byte/f16 operations | Eight upstream test bodies are retained in `zenjxl-decoder-simd/src/upstream_2026_11.rs`: byte stores, half-float loads/stores, special values, underflow and scalar comparisons. Their original assertions are unchanged. Thirty-two native wrappers pass; unavailable instruction sets are not execution coverage. |
| I16/U64 SIMD and i16/u16 loading or integer interleaved stores | The corresponding vector types/methods are absent. Do not add unused production APIs solely to compile upstream tests. |
| Entropy maximum-bit and row-run helpers | The corresponding helpers/row API are absent; this fork reads samples through its existing decoder. Those helper assertions are excluded, rather than represented by unrelated tests. |
| HLG vector and Xorshift u64-vector helpers | Those entry points are absent. Existing scalar HLG fast/precise controls and scalar64-vector noise goldens remain; they do not establish coverage of absent implementations. |
| Group scheduler boundary assertions | Renamed downstream scheduler controls retain the relevant boundaries and add empty/edge/strip cases. |

This is a bounded regression import with documented implementation/API
differences, not a complete upstream assertion-equivalence or conformance claim.

### Remaining source-review queue

`just review-native-build <source> <build> <binary>` builds the public API
observer against libjxl v0.12.0 (`a7a9c78`). `just review-native-oracle <binary>
<new-directory>` captures the inputs, original color fields, frame geometry
and interleaved F32 pixels with SHA-256 identities. The coalesced Rust check
compares 252 original RGB float samples from solidity 0, 0.5 and 1, an
increasing-timecode animation, and a cropped Add animation. Both renderers
match at whole-file, 1-byte and 7-byte input in all-feature and minimal builds.
The native library also emits and decodes solidity -0.5 and 2, and timecode
sequences 2→1, 2→2 and 2→0→1. Those observations establish reference behavior.
The reviewed format constraints and the proposed decoder diagnostics are
recorded separately in `DECODER_API_PROPOSALS.md`.

Libjxl `JxlDecoderRewind` plus `JxlDecoderSkipFrames(9)` reproduces the
sequential pixels on frames 9–11 of the sprite-sheet fixture. The Rust
regression checks the complete RGB F32 bytes via a hash for both fresh and
reused decoders. The pre-optimization replay decodes three frames to get to
frame 9 in either case. A before-transform, reference-only frame with no
patches or LF source can replace a slot without inheriting its predecessor's
replay origin. The qualified change reduces this cost to two for both cases
and retains the other live-slot dependencies. `just review-seek-check` tests
the native oracle, the cost cap and existing seek/rewind behavior.
Before the noise correction, sequential playback differed at 207 F32
samples in frames 0–5, with a maximum absolute error of
2.384185791015625e-7. Frames 6–11 already matched. The first noise convolution
vector matched at all eight lanes. The remaining mismatch came from rounding
in the noise addition stage. The pinned AVX2 build contracts the red-noise
product into both the sum and the difference after rounding the green
product. The Rust stage now makes those operations explicit, together with
the fused LUT interpolation and channel updates in
[libjxl's noise stage](https://github.com/libjxl/libjxl/blob/v0.12.0/lib/jxl/render_pipeline/stage_noise.cc).
All 147,456 RGB F32 samples across the release-build CLI's 12 frames match the
pinned native output byte for byte. The frame hashes also match with both Rust
renderers and whole-file, 1-byte and 7-byte input. `just review-noise-check`
exercises both feature configurations and the existing noise-stage expectations.

The private fixes above include the encoded before-transform EC control,
implicit XYB descriptor, cumulative animation area and selected metadata rules.
Global and local MA trees now use the selected level's depth bound. The node
cap is inclusive, and the global cap uses coded dimensions and wide arithmetic.
`just review-ma-tree-check` covers a 131-node encoded tree and both depth
boundaries. Level 5 now excludes Black extra channels. The encoded CMYK
control succeeds with Level 10 and valid ICC, and returns the Black-channel
limit error with Level 5. Libjxl v0.12's encoder also requires Level 10 for
Black. CMYK pixel tests select Level 10 and keep their exact checks.
Shifted HF values and the progressive sums are checked against the selected
signed width in both rendering paths. The reviewed 2026 third-edition draft
Annex M states these bounds. Direct coefficient controls cover the exact
16/32-bit boundaries. The published 2024 Annex M text and an encoded stream
that reaches those arithmetic boundaries remain unverified.
Remaining admission work includes timecode ordering and spot-color solidity.
Timecode and solidity diagnostics, Unknown source-color preservation
and local-layer output are described in
[`DECODER_API_PROPOSALS.md`](DECODER_API_PROPOSALS.md). The separately approved
intensity-aware profile method is the one implemented API addition.

The approved `JxlColorProfile::try_as_icc_with_intensity_target` method exposes
the existing private builder to external CMS providers. Existing ICCs remain
borrowed, and no-argument conversion keeps its 10000-nit default. LCMS now uses
the supplied target for both profiles. Its 1000-nit white changes from
`[0.8704195, 0.8705389, 0.87049097]` to
`[0.9999189, 1.000056, 1.0000011]`. All nine original HDR bounds and the existing
exact CMYK whole-image golden pass in both CLI feature configurations.
`just review-intensity-check` includes both configurations, explicit default/
borrowing/error controls, the former failing diagnostic and strict Clippy.

The alpha documentation now states the implemented contract: the default
preserves source association, and `premultiply_output` associates straight
input. There is no explicit unpremultiply-output option. The upstream AlphaMode
test is an API gap, not covered by the existing premultiplication tests.

The explicit squeeze-grid and implicit-default-prefix questions require a
released-versus-draft compatibility contract. Preserve legitimate empty-channel
compaction and the existing partial-recovery control while that remains open.

Calling released libjxl's widened scalar `SmoothTendency` directly with
`(2^30, 0, -2^30)` yields 626349397. A zero residual reconstructs
`(313174698, -313174699)`. The modeled wrapping I32 calculation yields
`(-1073741824, 1073741824)`. Before this repair, Zenjxl used the I32 kernel for
both scalar tails and SIMD bodies. Libjxl uses the widened scalar function for its scalar target
and tails. On its non-scalar targets the horizontal fast path requires a
residual width above 16 and a full eight-row block. The vertical fast path
uses complete eight-column blocks. These paths use 32-bit SIMD operations for
the tendency. Zenjxl now takes a wide scalar lane path outside a conservatively
bounded i32 vector range. Exact witnesses and 4,096 deterministic inputs per
available scalar/SSE4.2/AVX2 tier agree with the specified wide model. AVX-512
compiled but did not execute on this host.
[Libjxl v0.12 inverse squeeze](https://github.com/libjxl/libjxl/blob/v0.12.0/lib/jxl/modular/transform/squeeze.cc)

Encoded reachability is unproved. A witness needs Level 10 with
`modular_16bit_sufficient` clear, a legal declared integer or float bit depth,
and legal transform order and group geometry. Its entropy data must produce
representable transform samples reaching the wide intermediates and the
distinguishing dispatch. The pinned encoder rejects the previously proposed
float32 source at its width check. The standalone arithmetic call establishes
the difference at the kernel boundary.
On 2026-11-30, pinned cjxl v0.12 encoded a 16x8 lossless float candidate with
`-m 1 -d 0 -p -e 9`; djxl and Zenjxl recovered all 384 source float samples.
Decoder transform tracing showed an empty transform list, so that candidate
does not exercise inverse squeeze or close the reachability question.

## Fork PR extractions — 2026-11-05

The [five-PR triage](PR_TRIAGE_2026-11-05.md) distinguishes existing changes,
compatible extractions, and API/performance work still requiring adaptation.
Original PR branches remain preserved.

- Fork PR68: private fallible renderer entry points (`20c0550a`) and existing-API
  CMS error/count/channel/destination contracts (`2a05aafe`). Both renderers
  propagate the original callback error; the shared stage preserves reflectance
  input and the CLI's exact LCMS whole-image reference. Public local-layer,
  metadata, stop and header-count APIs are not included.
- Fork PR65: delay and budget HF section tables, skip scan-only allocation, and
  drain unused codestream payload before collecting valid trailing metadata
  (`eb144e45`). Existing structural and I/O errors remain errors; the broad
  trailing-error recovery is excluded.

## Correctness ports — 2026-11-04

- Additional large-IDCT accuracy repair: the fused-fallback change exposed the
  existing 64-point accuracy test's unchanged 5e-6 bound. Large transforms now
  retain f64 intermediates through the existing factorization, with a private
  f64 adaptation of this fork's generated `idct32.rs` (baseline `afab87c4`,
  original BSD license retained). The ordinary 32-point and smaller kernels
  remain unchanged. New internal archmage/magetypes 0.9.30 dependencies provide
  vector dispatch; no public signature changes. All nine large shapes produce
  identical f32 bits across executed tiers for four deterministic input patterns.
  Original accuracy assertions remain intact. The paired AVX2 64×64 kernel
  measures 9.4 µs versus 3.8 µs; whole-image performance is unmeasured. See
  [`large_idct_vector_f64_2026-11-04.txt`](../benchmarks/large_idct_vector_f64_2026-11-04.txt)
  for the measured cost and
  [`large_idct_scalar_f64_2026-11-04.txt`](../benchmarks/large_idct_scalar_f64_2026-11-04.txt)
  for the rejected scalar prototype's measurements.

- Additional dispatch consistency review: scalar, SSE4.2 and WASM fallbacks use
  single-rounding fused multiply-add semantics, matching the hardware-FMA tiers.
  The native x86 grid changes from three differing bytes across two fixtures
  to zero differences in all 40 fixture/configuration comparisons over seven
  dispatch permutations. ARM64 also matches all 40 configurations across nine
  permutations and retains zero crop-frame differences. The float envelope is
  removed: the gate now requires
  exact bytes for every selected configuration. WASI scalar and SIMD128 pass
  the fused-operation primitive contracts. AVX-512 execution remains unmeasured
  on the local hosts; compiling it is not reported as execution coverage.

- Additional custom-CMS review: compile the CMYK stage independently of optional
  MoxCMS, preserve the public reflectance contract through the stage, and let
  each backend normalize ink. LCMS uses percentage ink, BPC and high-resolution
  precalculation as in libjxl v0.12. The complete CMYK fixture matches the
  independent RGBA reference exactly in default and no-default CLI builds.

- Follow-up crop-coordinate repair wraps vector chunk offsets and bounds dither
  channel-phase arithmetic to its 32-pixel period. Negative canvas coordinates
  no longer overflow in debug builds. The existing palette concurrency test
  and new separate/fused-output checks pass; the full workspace suite passes
  with debug assertions enabled. No test expectation or overflow check changed.

- Exact sRGB transfer thresholds now take the linear branch in both directions,
  matching libjxl v0.12's inclusive comparison. Separate output and both fused
  u8 output stages share the same forward magnitude implementation. Strict
  bit regressions fail before and pass after on scalar, SSE4.2 and AVX2;
  sign and negative-zero behavior are preserved. This was found during the
  final bit-exact review, in addition to the original nine dispositions.

- Retained tiny-tile flushing, squeeze-corner source pixels and reordered
  multiframe coverage. The new reordered fixture explicitly has no seek
  targets for either frame; the ordinary seek sweep still requires targets
  and compares each frame with its sequential decode. All five selected
  coverage checks pass, including the complete fixture seek sweep. Strict
  workspace Clippy passes with all features and targets.
  The preview-disabling tiny-tile guard was not ported: the audit's exhaustive
  1–1024 chunk-size run passes without it. No tolerance or skip was added.

- Nonzero animation durations must be at least 1/120 second at Level 5
  (upstream `22207d9`), using an exact overflow-safe rational comparison.
  Zero-duration compositing frames and Level 10 remain permitted. Errors use
  the existing `LimitExceeded` variant. Boundary tests cover rational clocks,
  long durations and zero duration; an encoded animation with only its clock
  changed from 100 to 1000 ticks/second is rejected at 500 fps by Level 5 and
  decodes to the original pixels at Level 10. Both regressions pass locally.

- Global and local modular transform lists now share the conformance-level
  bounds: eight at Level 5 and 512 at Level 10. Both entry points accept
  the boundary and reject the next count with `LimitExceeded`. The ARM64
  integration batch passed all 20 selected checks and both crop frames
  retained zero different bytes against the independent reference.

- Extra-channel counts now obey the selected conformance level as well as
  caller caps: Level 5 permits four, Level 10 permits 256 (upstream `dd95039`).
  Header checks cover both image and frame sizes. Tests cover 4/5 and 256/257,
  a stricter caller cap, and the real 256-channel header. Correctness corpus
  helpers and the inspector fixture sweep explicitly choose Level 10; default
  API and inspector rejection are tested directly. The inspector suite passes
  all 130 cases after making this corpus policy explicit.
  The ARM64 integration batch passed all 18 selected checks and retained zero
  crop-reference byte differences after this change.

- Extra-channel dim_shift now applies with full-resolution color as well as
  upsampled color (upstream `9f86443`, reviewed `e1d05559`). The valid fixture
  corrects all 355 alpha-byte mismatches against djxl v0.12; the effective-16x
  fixture is rejected with `InvalidEcUpsampling(1, 3, 16)`, as the independent
  decoder also rejects it. Both fixture bytes and the regression were validated
  in the audit. The same implementation was already represented in the paired
  API review; this isolated correctness landing does not merge that API stack.

- Incremental ICC reads now check deferred SymbolReader errors before
  appending a symbol (upstream `7f539c8`, reviewed `38d85e55`). The procedural
  regression reproduces the old successful append of a corrupt zero and
  requires immediate `UnexpectedLz77Repeat` instead. The fixture regression
  requires this error for all 251 chunk sizes; it does not accept completion,
  exhaustion or a stalled reader. Both regressions were executed in the audit.
  This remains independent of main's earlier ICC read-ahead repair.

- Spline dequantization now uses the base/HF zero-adjustment factors rather
  than LF correlation adjustments (upstream `cc83182`, reviewed `2ac8e77d`).
  The procedural LF-invariance regression was compiled and run in the audit:
  it fails before the correction and passes with it. Unlike the older golden
  test, it varies nonzero LF adjustments while keeping base factors fixed.

- Non-444 adaptive LF smoothing now uses each packed channel's valid region
  and gap decision. Ported from upstream `d1aefec` through reviewed `7fc4d361`;
  the fork's packed layout does not need upstream's padded-group mapping.
  The supplied procedural regression reproduced 127.041725 instead of 100
  before the repair and passed after it. The smoothing source is byte-identical
  to the version exercised in the audit export.

- Negative Zero-predictor palette indices now select entry zero. This is a
  lower-bound clamp; high indices can still address implicit cube colors.
  Ported from upstream `f536e2a`, preserving the reviewed `f7ce3085` source.
  The general and one-group procedural regression fails without the clamp
  and passes with it in the audit export. Source bytes were compared before
  landing; no new heavy job was launched during the host reservation.

## Status (audited 2026-08-22)

| | |
|---|---|
| Fork point (merge-base) | upstream `da89c6c` — "Make feature `all-simd` enabled by default", 2026-03-07 (jxl-rs 0.3.0 line, pre-0.4.0) |
| Last port sweep | **2026-08-23** (fork commits `784a545`..`15ccc9e`, see "Port log 2026-08-22/23" below). Before that: 2026-06-01 (`7c7ee08`..`f8b3e85`, upstream through `841842a` / #784). |
| Upstream HEAD audited | `fce6e28` for correctness fixes (2026-09-25; see "Upstream 2fab17c..fce6e28 correctness audit"). The perf and feature sections below still describe the `2fab17c` audit (2026-08-25, release **v0.6.0**); perf comparisons were measured against `088ec7f`. |
| Upstream commits since fork point | **161** (verified with `git merge-base` on a scratch clone) |
| Already ported (cherry-ported, re-implemented) | 24 of them, plus 5 perf items from the never-merged upstream draft PR #705 |
| Fork output vs upstream HEAD | **bit-identical** on all 116 fixtures that both decode (58 small + 22 large + 36 conformance, 16-bit output, 1 thread) — see "Verification" |

Upstream versions vs fork releases:

| fork | date | upstream baseline |
|---|---|---|
| 0.3.0 | 2026-03-06 | fork point `da89c6c` |
| 0.3.3 – 0.3.5 | 2026-03-30 → 04-01 | ports from 0.4.1: #725 #731 #735 #740 #741 #742 + draft-#705 perf items (BitReader 8-byte section padding, property used-mask, HybridUint fast path, inline audit, blending SmallVec). Note: upstream never merged #705; the section padding and HybridUint fast path have **no upstream counterpart**. |
| 0.3.6 – 0.3.8 | 2026-04-10 → 04-17 | 0.4.2: #745, subset of #743 |
| 0.3.9 – 0.3.10 | 2026-06-09 → 06-11 | 0.5.0-era fixes: #738 #749 #756 #757 #766 #774 #775 #776 #784, c60408d (spline SIMD consistency), 83db36f/#751 (PQ/HLG F16 clamp). #758 (drop uninit buffers) benchmarked, **decision still open** (`benchmarks/uninit_buffer_measurement_2026-06-01.md`). |
| main (unreleased) | — | nothing from 0.5.1 / 0.6.0 |

## Port log 2026-08-22/23

What landed from this audit, in push order (all on `main`, CI green unless
noted). Decisions taken with the user: dithering on by default, out-of-order
`jxlp` supported, uninit output buffers kept (#758 not adopted), no `unsafe`,
perf pursued until within 8 % of upstream.

| batch | fork commits | contents |
|---|---|---|
| 1 | `784a545` | CI green: `kernel_tiers.rs` aarch64 gate, #887 `chunks_exact_to_as_chunks` allow; f16 subnormal encode fix (#706 hunk) with IEEE-sweep tests; #858 `Mul` blend without extra channels; #833 modular-XYB overflow; #791 weighted-predictor delta palette (bit-patched `delta_palette.jxl` fixture, hash cross-checked with djxl 0.12 and jxl-rs 0.6); #823–#825 / cflite POCs as `fuzz/regression/` seeds (the #822 POC is 33 KB — over the 8 KB regression-seed ceiling — and the fork rejects it on a path the smaller POCs cover; the 94-byte chromium 541318910 POC joined in `d09682f`'s follow-up) |
| 2 | `1cbb414` | #856 section buffers grown from available input (was a 1 GB allocation on a truncated huge-TOC file), #845 + #873 + 43e2db6 render-edge padding keyed on the rectangle, TOC `check_for_error`, #828 empty/size-0 box acceptance, `restrictive()` ICC cap 16 MiB, `Lz77Params` |
| 3 | `29c6dd4` | parallel-CMS fix (pool-with-return transformers, fail loud on exhaustion; fe3b3c9 idea) + thread-count parity test; #752/#777 out-of-order `jxlp`; blue-noise u8 dithering (#841) on by default, `with_dither_u8(false)`; proc-macro-error2 dropped (#799); benchmark-comment workflow removed |
| 4 | `cddf926` | perf: single-symbol entropy path (#787 + #817), config-420 reader specialisation, `prefault_parallel` gate, `--no-cms` CLI flag, blending bundle (#709 #818 #821: vectorised, allocation-free, in-place) |
| 5 | `728fc6e`, `d588318` | perf: modular palette applied one channel per thread (fork-only; closes the 1.25× MT gap on `delta_palette`); parallel render renders every group once (tiled full-readiness rectangles), pool lock scope, render-context pool |
| 6 | `9b1998f`, `0038580`, `15ccc9e` | perf: f94cc26 `BufferFiller`; **fix** two pre-existing streamed-decode panics (fragment-path band split with overlapping columns; STEP 5 flush of an undecoded neighbour group), parallel/sequential path chosen per frame; fixtures #728 #734 #772, #875 LF-group colour test, e12b99b flush test, `decode_parallel` fuzz target, large-chunk incremental sweep, corpus-wide thread-count / chunked-parallel parity tests |

Perf at the end of the sweep (fork `ceacc3b` vs upstream `088ec7f`, CLI
`--speedtest`, M4 Pro 8P+4E, idle machine, `just speed-compare`; full table
in `benchmarks/upstream_speed_compare_2026-08-23.tsv`). 12 threads, 17
fixtures: fork ahead on 10 (`patches` 1.84×, `bike` 1.41×,
`green_queen_vardct_e3` 1.49×, `delta_palette` 1.26×, `cafe_web_q80` 1.12×),
at parity on 5, behind by 10 % on `cafe` (conformance) and `blendmodes` (a
15 MP/s animation where threads barely matter). 1 thread: within 8 % on 14,
behind by 9–12 % on `multiple_lf_420` (1.10×), `cafe` (1.09×) and the
4:2:2 JPEG transcode `test_600x600_422_libjxl` (1.12×). Where the 1-thread
gap sits (measured by elimination on `multiple_lf_420`, see the batch-5/6
commit messages): the VarDCT coefficient entropy loop (~1.1 ms of 30 ms per
decode; identical source, the fork's `decode_vardct_group` compiles to a
larger function with more spills), and the per-row render glue (save stage,
`run_stage_on` setup; the stage kernels themselves compile to the same inner
loops). Tried and measured as no gain on aarch64: `mimalloc` in the CLI,
an out-of-line coefficient decoder, bulk instead of per-block coefficient
zeroing, force-inlined context helpers, inlining the NEON kernel into the
`simd_function!` dispatcher.

Follow-up sweep 2026-08-23 (`15f332f`, `325cf98` + this docs commit): the
#812 scratch cap is ported; `issue865_large_toc.jxl` lives in `tests/testdata/jxlrs-865/`
with a 64-bit-gated streamed-equals-one-shot test (it stays out of
`resources/test/` so the fixture sweeps do not decode 28 MP on 32-bit CI).
Measured and NOT taken, on top of the earlier list: the #722
`#[inline(always)]` sites (applied 1:1, within measurement noise on the
M4 Pro, reverted); LPT-sorting Phase 2's groups by coded size (no change:
the phase's wall clock is bounded by the densest single group, not by
imbalance); and a full fused decode+render pass for one-shot VarDCT
(per-group `OnceLock` plane publication + atomic 3x3-neighbourhood
counters triggering each group's render on whichever thread completes it,
raster-order work queue, pre-split disjoint output fragments — implemented,
pixel-exact, and **no faster**: the wall stays bounded by the densest
group's decode, the per-group synchronisation costs about what the barrier
did, and a 9-group image paid 1.36x for the setup; reverted, negative
result recorded here so it is not re-attempted without new evidence).

Still open from the audit: #716 flat-tree enum (measured slower on
aarch64, reverted; re-measure on x86 — no x86 box in this environment),
#793 weighted-predictor layout (skipped: the fork's WP decode paths
measure *faster* than upstream's where WP dominates, e.g. cafe's
`WpOnlyLookupConfig420` 0.6 vs 0.73 ms/decode, and upstream's version
needs `get_unchecked`), #797 reader-generic trees (the remaining candidate
for the ~9 % single-thread entropy-decode gap), #888 padding removal
(deferred behind #797: the fork's specialised tree decoders rely on the
padded rows for branch-free `row_top[x + 2]` loads, so removing padding
without the #797 restructure would put edge branches in the hottest loop
for ~3 % of modular-buffer memory), and the depth-first modular transform
engine. The additive API items (`new_with_stride`, `rgb*` helpers) and the
breaking-change batch (`flush_pixels -> bool`, `progressive_mode`/`unconsume`
removal, `rgba*` extra-channel semantics, CMYK output) shipped in the 0.4.0
batch on 2026-08-25. CI also runs
`threads` without `allow-unsafe` (`8b58423`) and wasm32-wasip1 under
wasmtime with and without simd128 (`6051605`,
`.cargo/config.toml` + `.cargo/wasm-runner.sh`).

## What upstream did since the fork point (by theme)

- **0.5.0 (2026-07-28):** out-of-order `jxlp` containers (#752), big modular
  decode speedups (#787 single-symbol path, #716 flat-tree, #793 weighted
  predictor, #797 more fast paths, #812 transform-application rewrite),
  blending made allocation-free / in-place / SIMD (#709 #818 #821), box +
  codestream parser rewrite (#828) with a batch of fuzzer fixes (#829–#834),
  CmsStage removed from the decoder (#754 — opposite of our design),
  smooth progressive previews for modular images, wasm simd128 (#706).
- **0.5.1:** progressive-preview fix (#837).
- **0.6.0 (2026-08-18):** upstream's own multithreading (#849–#854, #862
  shuttle testing, #864), **blue-noise dithering of u8 output, always on**
  (#841), section buffers grown from available input (#856), `Mul` blend
  clamp-bit parse fix (#858), subsampled-frame rendering fix (#875 — upstream
  bug introduced by their MT LF rewrite; our layout is unaffected), modular
  border buffers + eager deallocation (2d0b720..4495876), internal image
  padding removed (#888).

## Verification performed 2026-08-22

All with the fork at `affc97f` and upstream at `088ec7f`, release builds, on
an Apple M-series (aarch64/NEON) machine. Commands are reproducible with
`scripts/upstream-audit/`.

1. **Pixel equality, 1 thread, 16-bit output** (bypasses upstream's new u8
   dithering): every one of the 58 in-tree fixtures, the 22 large
   `*_4k_* / clic_* / *_web_*` fixtures, and the 36 conformance images that
   both decoders accept are **bit-identical**. (`cropped_traffic_light` and the
   5 animation fixtures produce APNG, not compared.) `cmyk_layers` differs by
   design: the fork converts CMYK→RGB in-decoder via CMS, upstream no longer
   has CMS.
2. **Upstream fixtures we lack:** `issue728_minimal`, `strategic_solid_blue`
   (#731/#735 regression cases — ported fixes, fixtures never copied),
   `issue865_large_toc`, `issue772_blendbug`: all decode, bit-identical to
   upstream. **Correction 2026-09-09:** `invalid_animated_ooo_jxlp` is
   rejected by upstream but *decoded* by this fork — verified against a
   pre-fix build at `8e3edef`, so it is a long-standing divergence, not a
   regression from the 2026-09-08 out-of-order fixes. See the testdata sync
   section below.
3. **Upstream's July fuzzer crashes** (#822 #823 #824 #825, POCs downloaded):
   all five are rejected cleanly by the fork with the same error upstream now
   returns. They were introduced by #812, which we do not have.
4. **Regressions found in the fork** (details + repro in the audit file):
   - `Mul` blend mode without extra channels → **"Source file truncated"** on
     a valid 32-byte codestream (conformance PR libjxl/conformance#48
     `mul_no_extra_channels`); upstream and djxl decode it. Fix = upstream #858.
   - **Parallel CMS decode renders most tiles without the colour transform**
     (`threads` + `cms` + an ICC-only profile): 4096×2519 ACEScg-tagged photo,
     `--num-threads 2` → 157/160 groups wrong, `--num-threads 8` → 160/160
     wrong, max error 18818/65535; `--num-threads 1` matches upstream within
     ±1 LSB. Mechanism: `CmsStage`'s transformer pool (`current_num_threads()+2`)
     is popped once per rayon leaf and never returned; leaves without a
     transformer skip the stage silently. Not reachable through `decode()`
     (no CMS by default) or zenjxl (sets no CMS); reachable in the CLI and any
     `with_cms` caller. Fork-only bug.
   - `f32 → f16` conversion halves every f16-subnormal value and flushes the
     smallest ones (`util/float16.rs` and `zenjxl-decoder-simd/src/float16.rs`,
     both copies). Affects `JxlDataFormat::F16` output below ~6.1e-5. Fix =
     upstream #706's `float16.rs` hunk.
   - ClusterFuzzLite batch run 32539550999 (2026-08-22) hit
     `render/stages/convert.rs:114` "attempt to add with overflow" — this is
     upstream #833.
   - CI on `origin/main` has been **red since 2026-08-01**: `benches/kernel_tiers.rs`
     references `NeonDescriptor` unconditionally (x86 clippy job fails) and is
     not `cargo fmt`-clean; stable 1.98 additionally raises
     `clippy::chunks_exact_to_as_chunks` at 53 sites (upstream allowed it in #887).
5. **Rough single-thread speed** (`speed_compare.sh`, CLI `--speedtest`,
   interleaved, NOT a zenbench measurement): VarDCT within 0–8 % of upstream
   (upstream faster); modular: `squeeze_edge` upstream 1.78×, `sunset_logo`
   1.63× (#787's single-symbol path), `issue648_palette0` 1.12×,
   `delta_palette` 1.10×, `green_queen_modular_e3` 1.06×, `lz77_flower` 1.03×.
   With default threads (12) upstream is 2.0× on `squeeze_edge` and 1.5× on
   `sunset_logo` because it parallelises modular transforms; VarDCT is within
   3–8 %. Raw numbers in the audit file.

## Disposition of the 161 upstream commits

Legend: **PORTED** already in the fork · **TAKE** port as-is / adapted ·
**LATER** worth porting, lower priority or needs prerequisites · **N/A** not
applicable (feature absent, design differs, or upstream-only regression fix) ·
**INFRA** CI/build/docs only.

### Correctness, hardening, memory

| upstream | what | disposition |
|---|---|---|
| aed4e9e #858 | parse `Mul` blend `clamp` bit when there are no extra channels | **PORTED** (`784a545`, batch 1; `mul_no_extra_channels.jxl` test) |
| 814612d #791 | DeltaPalette + Weighted predictor: call WP for every pixel, save/restore full WP state across group rows | **PORTED** (`784a545`, batch 1; bit-patched `delta_palette.jxl` fixture, hash cross-checked with djxl 0.12 and jxl-rs 0.6) |
| 204c0d0 #833 | `(b as f32 + y as f32) * scale` in modular-XYB conversion | **PORTED** (`784a545`, batch 1; fuzz seed `modular-xyb-convert-add-overflow-833`) |
| b78c54a #706 (float16 hunk only) | correct f16 subnormal conversion with RNE | **PORTED** (`784a545`, batch 1; both `float16.rs` copies, IEEE sweep tests) |
| 7809f88 #856 | grow section buffers from available input, `try_reserve` | **PORTED** (`1cbb414`, batch 2; `tests/section_buffer_alloc.rs` pins the 1 GB allocation) |
| 5c6d8d6 #845 + a608c0b #873 | clip ready rects to the image, edge padding keyed on `start_of_row/end_of_row`, guard `x1<x0` | **PORTED** (`1cbb414`, batch 2; `jxlrs-845` fixture + `render_edges` tests) |
| 6430786 #813 | ICC size cap 1 MiB → 16 MiB | **PORTED** (`1cbb414`, batch 2) for `restrictive()`. Still to flag: zenjxl's 1 MiB probe cap (other repo) |
| d5c1f17 #828 (items only) | accept empty boxes / size-0-to-EOF for any box type; `br.check_for_error()` after TOC `read_step`/`read_permutation` | **PORTED** (`1cbb414`, batch 2; `container_boxes` tests) |
| 43e2db6 | x-padding keyed on rect position, not group index | **PORTED** (`1cbb414`, batch 2) |
| 57e515e #868 | floor semantics for vertically subsampled border rows | **LATER** (mismatch present, no reachable repro found; bundle with #845) |
| 35fb0ad #829, e749ffd #780, 67cb896 #831, eb60b47 #846, e025e92 #830, 24db91e #832, 452f35e #749, 28ddaeb #745, f1514f1 #743 (non-seek part), 33864e8 #757, 2a6f9ec #774, f20f7d1 #775, c184321 #776, 841842a #784, 81dc81e #766, 0664c90 #756, 159c60b #731, 3d1d0c2 #735, 8de0b29 #740, 1e909aa #741, 226f47e #742, a47d786 #725, 371f033 #738, 83db36f #751, c60408d, a737779 #699 | previously ported or independently fixed | **PORTED** — each re-verified at file:line in the audit file |
| ebeed75 #773 | clipped blending with missing references (copy_from_slice length) | **N/A** — fork's blending is immune; fixture + block-mean test **PORTED** (`0038580`) |
| 365eb80 #875 + 6401d6e | subsampled-frame LF rect | **N/A — do not port**: fixes a bug upstream introduced in 85f23a1; our packed LF layout is self-consistent (bit-identical on `multiple_lf_420`). Pixel test **PORTED** (`0038580`) |
| 57e29ed #861 | allow adaptive LF smoothing on subsampled frames | **N/A** (libjxl still rejects such files; spec clarification pending; would also need a JPEG-reconstruction guard) |
| 3c4f224 #777, 4413527 #866, 4aa221f #834, 2ccf6af #867, 4fde1db #869, 5a689fc, c4d102d #876, b9bb475 #870, 600f977 #863 | fixes to upstream-only code (OOO-jxlp state, #828 parser, MT locks) | **N/A** (verified the fork has no analogous state); the `squeeze_empty_residual` chunk-1..16 flush test from e12b99b is worth adding |

### Features

| upstream | what | disposition |
|---|---|---|
| f694be5 #841 | blue-noise dithering of u8 output (libjxl behaviour, always on upstream) | **DECISION NEEDED** — changes every lossy u8 pixel by ≤1 (lossless 8-bit unchanged); brings `decode()` in line with djxl (fork vs djxl: 25 % of pixels ±1 today, upstream vs djxl: 7 %). Three fork stages need the term (`convert.rs`, `xyb.rs` fused kernels, `from_linear.rs`); recommend a `dither_u8` option — default is the user's call |
| e7405e0 #752 (+3c4f224 #777) | out-of-order `jxlp` boxes (ftyp minor version 1; `cjxl --output_mode 2`) | **PORTED** (`29c6dd4`, batch 3; bounded buffering, `container_boxes` + `jxlrs-752` tests). **Followed up 2026-09-08:** the port had five defects, all fixed here (`0ca74c1`, `ed1fa3d`, `c977405`, `fe2ab2e`) — see CHANGELOG. One of them exists upstream too and we sent the fix back as **libjxl/jxl-rs#956** (empty `jxlp` box read as EOF). The other four are fork-only: our `MAX_BUFFERED_BOXES = 1024` cap (upstream has none; libjxl's is `1 << 20`), the `BufferingOooJxlp` zero-length read, the header refill at input EOF, and sections spanning a `jxlp` box boundary — that last one also broke **in-order** containers with small boxes, which upstream and djxl decode. When #956 lands, our `injected_jxlp` analogue (`try_inject_next_buffered_jxlp`) already carries the same behaviour; do not re-port it. |
| e883140 | safe `JxlOutputBuffer::new_with_stride` | **PORTED** (`b45bec6`, batch 8; safe slice version, stride tests) |
| c5528f6 #767 | `JxlPixelFormat::rgb*` helpers; `rgba*` stop requesting planar extra channels | **PORTED** (`c0c66bd`, batch 8 / 0.4.0 breaking batch) |
| d782c19 #755, 0977812 #880, 1cc9ab7 #820 | `flush_pixels -> bool`, drop no-op `progressive_mode`, drop dead `unconsume` / add `file_length` | **PORTED** (`617ee66`, `f273a2a`, `f8039de`; batch 8 / 0.4.0 breaking batch). The fork keeps the jxli frame-index support that 1cc9ab7 removed upstream (functional and tested here); `file_length` is computed from a `total_file_read` counter on the box parser minus buffered leftovers, since the fork's input plumbing predates upstream's restructure. |
| 035477c #678, 2cddd90 #702 | animation scan/seek API | **PORTED** (issue #11): same public surface as current upstream (`scanned_frames`, `VisibleFrameInfo`, `VisibleFrameSeekTarget`, `start_new_frame` with internal skipping, `scan_frames_only`); the seek internals are the fork's own (per-box `CodestreamBoxRecord` position mapping, dependency slots keyed by file offset, fresh `DecoderState` with restored frame counters) since the fork keeps its pre-#828 parser. Deviations: `file_offset` / `seek_target` are `Option`s (`None` for out-of-order `jxlp` files). |
| 2556ead #732 | 16-bit PPM/PGM in the CLI | **LATER** (cherry-pick) |
| 8b8dd57, 0d75b8f, d8359cf, 6e82649 #779, 6fa7f5c #785, e1fc42e #781, 6cb5810 #788, 245728e #800, c41cbfa #760, 4e43b32 #763, 1f92de5 #764, 3bddd4f #816, f39af49 #835, 15a1e01 #837, 5ad6a8c #883, ad7cbd4 #885, 85aa6ee/d05edc9 #871 | progressive-preview rendering (partial LF-global decode, smooth unsqueeze, Jinc2) | **N/A** — the fork kept the pre-March flush design; only relevant if a progressive-preview UI becomes a requirement |

Upstream 088ec7f..2fab17c (audited 2026-08-25, ported in the same 0.4.0
batch):

| upstream | what | disposition |
|---|---|---|
| 05e72af #898 | doc comment on `JxlParallelRunner::run` requirements | **N/A** — the fork has no `JxlParallelRunner` trait (parallelism is internal, rayon-based) |
| 29a3e5e #891 | CMYK interleaved pixel format (`JxlColorType::Cmyk`, `cmyk8()`, `add_alpha -> Option`) | **PORTED** (`b9c8ca5`; plus fork-specific guard when a CMS 4→3 conversion consumes the K channel) |
| 775837f #903 | premultiply expanded grayscale-as-RGBA channels | **PORTED** (`6dc641c`; failing test first — the fork had the same 1-channel-premultiply bug) |
| 2b4a36a #902 | reject pre-color-transform / undersized blending reference frames | **PORTED** (`da205ec`; `Error::BlendingPreColorTransform` + both unit tests) |
| 2fab17c #904 | `--num_threads` flag in upstream's jxl_cli | **SKIP** — the fork CLI has had `--num-threads` since the fork; only affects the speed-compare script note about pinning upstream with `RAYON_NUM_THREADS` (still works on all upstream versions) |

### Performance / memory

| upstream | what | disposition |
|---|---|---|
| 654a985 #787 + 8e8769b #817 | single-symbol fast path (must ship together) | **PORTED** (`cddf926`, batch 4) — sunset_logo 1T now 1.07× behind, 12T at parity |
| ad5ead5 #716 | enum flat tree + `Box<[i32;256]>` property buffer | **N/A (measured)** — ported and measured slower on aarch64 (2026-08-22), reverted; re-measure on x86 before retrying |
| 4fcfb24 #793 | weighted predictor layout/unrolling | **N/A (measured)** — the fork's WP paths already measure faster than upstream's (2026-08-23), and the upstream version relies on `get_unchecked` |
| afd41c9 #797 | reader-generic flat trees, fast-lossless path | **fast-lossless path PORTED (2026-10-02)** as `frame/modular/decode/rle_gradient.rs`: single Gradient leaves in prefix-coded RLE streams (libjxl e1), read through a register-resident `RleCursor`/`RleCode` instead of upstream's per-stream loop; libjxl e1 photos 49.2 -> 74.8 MP/s 1T (upstream 60, djxl 57). Reader-generic flat trees still **LATER**; `Tree::num_properties` piece is trivial |
| 7f8ee4f #812 (scratch cap only) | `group_scratch_buffers_limit = Some(0)` for modular frames | **PORTED** (`15f332f`) — 300 cached tiles / 78 MB dropped on a 2333x2333 lossless decode, speed unchanged |
| 7f8ee4f #812 (rest), 2d0b720, c066ee2, 07cb870, abf9c4f, 4495876, f76be0c | depth-first transform engine, border buffers, eager dealloc, parallel modular transforms | **LATER** as one project; this is where upstream's 2× MT modular win comes from |
| 088ec7f #888 | remove internal image padding | **LATER, behind #797** — the fork's specialised tree decoders use the padded rows for branch-free `row_top[x + 2]` loads; port only together with the #797 loop restructure |
| f1388c4 #709, 012a292 #818, 7b223de #821, a76e651 #819 | allocation-free → in-place → SIMD blending + bench | **PORTED** (`cddf926`, batch 4; `blendmodes` 1T 1.07×, 12T 1.04×). Bench not ported (criterion); a zenbench bench is still to do |
| fe3b3c9 | pool-with-return `PerThreadStorage` | **PORTED** (`29c6dd4`, batch 3: CMS transformer pool; `d588318`, batch 5: render-context pool) |
| 9d64f77 #722 | 20 `#[inline(always)]` sites (`shrc`, `mirror`, cmap, …) | **N/A (measured)** — applied 1:1 on 2026-08-23, within noise on aarch64 (codegen-units=1 + thin LTO already inline these), reverted |
| 0196204 #720 | `assert!(permutation.len() >= num_coeffs)` before the coefficient loop | **N/A (measured)** — tried inside an out-of-line coefficient decoder on 2026-08-23, no gain on aarch64 |
| 36c9c3b #801, da96606 #710, 6c44dc3 #805 | XYB param precompute (≤0.5 %), SmallVec inlining, LF-image copy removal | **LATER** (the fork uses the `smallvec` crate; `f94cc26` BufferFiller, the bigger per-row item, is **PORTED** in `9b1998f`) |
| bf17fa7 #717, de77265 #721 | property-buffer assert, small inlines | **PORTED** (fork additionally keeps a used-mask gate upstream dropped — A/B it) |
| 625af01, c17fcf3 #872, 032d101 | small-image parallelism limiter | **LATER** — measure tiny/small MT vs ST first |
| 462454f #723, 065f477 #855, 8d16561 #826 | release profile, mimalloc in CLI, reciprocal in dead `ToLinearStage` | **N/A** / skip |

### Multithreading (upstream #849–#854, #860, #862, #864, 8 follow-ups)

**N/A as code.** Upstream built a lock/atomic dataflow scheduler with a
caller-supplied `JxlParallelRunner` (and re-introduced `unsafe` in its buffer
splitter); the fork's rayon design is bulk-synchronous over owned buffers and
stays `#![forbid(unsafe_code)]`. Nothing in the upstream race-fix series has
analogous state here. Borrowed as ideas (2026-08-23): pool-with-return
storage (`29c6dd4`, `d588318`), single-owner rendering of the full-readiness
pass (`d588318`: tiled rectangles when every group renders in one pass —
not for the last batch of an incremental decode, see `0038580`), the
`decode_parallel` fuzz target and the thread-count / chunked-input parity
sweeps (`0038580`). Still to do: a CI job for `threads` without
`allow-unsafe`.

### Infra / deps / CI

| upstream | what | disposition |
|---|---|---|
| e7436b8 #799 | drop `proc-macro-error2` (RUSTSEC-2026-0173) | **PORTED** (`29c6dd4`, batch 3) |
| ae13a2d #887 | `clippy::chunks_exact_to_as_chunks = "allow"` | **PORTED** (`784a545`, batch 1) |
| 9bd5b83 #748 | delete benchmark-comment workflow, pin actions, `persist-credentials: false` | workflow deletion **PORTED** (`29c6dd4`, batch 3); action pinning still open |
| c588001 #882 | rustfmt import grouping (146-file churn) | **skip**; strip `use`-block hunks when porting later commits |
| version bumps, nix flake, cflite timeout, README, clippy/fmt fixups, #694/#727/#790 (jxl_cms crate) | — | **INFRA / N/A** |

## Recommended order

1. Fix CI (`kernel_tiers.rs` aarch64 gate + fmt, #887 allow) — everything
   else is unverifiable while it is red. Push the unpushed `affc97f`.
2. Correctness, smallest first: #858, #833, f16 (#706 hunk), #791 (+ a
   fixture), #856, #845+#873 (+43e2db6), TOC `check_for_error` + empty-box
   acceptance from #828, `restrictive()` ICC cap.
3. Parallel-CMS bug (fork-only): pool-with-return + fail loud + a multi-group
   ICC parity test swept over thread counts; add a `decode_parallel` fuzz target.
4. Fixtures (all ≤ 33 KB, staged in `~/tmp/audit-fixtures/`, re-downloadable):
   `mul_no_extra_channels.jxl` (32 B), `issue728_minimal`, `strategic_solid_blue`,
   `issue772_blendbug`, `issue865_large_toc`, `animated_ooo_jxlp` (#752 original),
   `clusterfuzz_541318910` (94 B), the #822–#825 POCs and our own cflite
   crash (188 B) as `fuzz/regression/` seeds.
5. Features needing a decision: u8 dithering default; #752 OOO jxlp.
6. Perf batch, measured with zenbench per item: blending bundle, #787+#817,
   #716, #888, #812 scratch cap, #720 assert; then the #812/border-buffer
   modular project.
7. Breaking-change batch: DONE — shipped as 0.4.0 (2026-08-25):
   `flush_pixels -> bool` (`617ee66`), drop `progressive_mode` (`f273a2a`)
   and `unconsume`/add `file_length` (`f8039de`), `rgba*` extra-channel
   semantics + `rgb*` helpers (`c0c66bd`), `new_with_stride` (`b45bec6`),
   CMYK (`b9c8ca5`), grayscale-premultiply fix (`6dc641c`), blending
   reference validation (`da205ec`).

## How to redo this audit

```sh
git clone https://github.com/libjxl/jxl-rs ~/tmp/jxl-rs   # scratch clone, never in-repo
cd ~/tmp/jxl-rs && git remote add fork https://github.com/imazen/zenjxl-decoder && git fetch fork main
git merge-base fork/main origin/main                        # fork point
git log --reverse --oneline <fork-point>..origin/main       # everything since
nice -n 19 cargo build --release -j 8 -p jxl_cli            # upstream CLI
cd ~/work/zen/zenjxl-decoder && cargo build --release -p zenjxl-decoder-cli
scripts/upstream-audit/corpus_compare.sh zenjxl-decoder/resources/test/*.jxl \
    zenjxl-decoder/resources/test/conformance_test_images/*.jxl > ~/tmp/cmp.tsv
```

Then, for each unported upstream commit, read `git show <hash>` against the
fork's matching file (`jxl/src/X` ↔ `zenjxl-decoder/src/X`) and record the
disposition here. Upstream release notes:
<https://github.com/libjxl/jxl-rs/releases>.


## testdata sync (2026-09-09)

Upstream keeps regression fixtures in two places. `resources/test/` is swept
automatically here by `all_jxl_fixtures()`, but `tests/testdata/` is not, so
those fixtures need a test each. All 18 missing fixtures were synced and the
upstream tests ported to `src/tests/jxlrs_testdata_ports.rs`, asserting
*upstream's* expectations rather than this fork's behaviour.

Two `resources/test/` fixtures dropped straight in and pass all six sweeps:
`issue865_large_toc.jxl` and `ooo_jxlp_empty_dc_group_boxes.jxl`.

Of the ported `tests/testdata/` tests, **3 pass and 6 fail**. The failures are
real gaps, deliberately left red rather than weakened:

| ported test | upstream expects | outcome |
|---|---|---|
| `ooo_jxlp_with_trailing_bytes_does_not_hang` | `NeedsMoreInput` | **fork bug, FIXED** (`a8e10b2`) — unguarded retry spun forever on 153 bytes |
| `fuzzer_vardct_grayscale_unused_channel` | decodes to a 1x1 frame | **fork bug, FIXED** (`454f86e`) — `Option::unwrap()` on `None` at `render/internal.rs:160` |
| `exif_box_payload_sizes` (6 fixtures) | `Exif` found in all six | **fork bug, FIXED** (`05ded33`) — size-0 ("to end of file") metadata boxes were rejected or skipped |
| ~~`zero_length_skippable_box_is_consumed`~~ | all input consumed | **my port was wrong.** The fixture holds no `jxlc`/`jxlp` at all, so `OutOfBounds` is correct. Upstream's real assertion — draining the box parser terminates — is ported faithfully into `api::inner::box_parser`'s test module, and passes. |
| `fuzzer_patches_ec_upsampling_dim_shift_rejected` | `PatchesUnsupportedMixedUpsampling` | **upstream is the outlier.** `djxl 0.12.0` reports "Input file is truncated (total bytes: 49, processed bytes: 49)" — the same diagnosis this fork gives. The 49-byte file *is* truncated; upstream's patch error is an artifact of its validation order. The port now asserts clean rejection, which is what the fixture guards. |
| ~~`invalid_animated_ooo_jxlp_is_rejected`~~ | `Err(InvalidBox)` | **upstream is stricter than the reference.** `djxl 0.12.0` decodes this file, and this fork's output is **byte-identical** to it (PPM sha256 match). Porting upstream's rejection would reject a file libjxl decodes. The fixture moved to `resources/test/`, where the six automatic sweeps cover it. |

Net: three real parser bugs found and fixed, two of my ports were wrong, and two
upstream assertions turned out to encode upstream-specific behaviour that the
reference implementation contradicts. All nine ported tests now pass.

Method note for future syncs: when a ported assertion fails, check the fixture
against `djxl` before assuming upstream is right. Twice here it was not.

Tests that expect an error must use `decode_with`, not the `decode` helper in
`api::decoder::tests`: that helper `unwrap()`s the `process` result
(`api/decoder.rs:548`), so it panics where upstream's `decode_internal` returns
`Err`, and a test built on it cannot tell a graceful rejection from a crash.


## Upstream 2fab17c..fce6e28 fixture sync (2026-09-24)

Upstream added seven decoder fixtures in this range that the fork lacked.

| upstream | fixture | outcome here |
|---|---|---|
| `5dfeb9e` (#960) + `744d818` | `ec_upsampling8_multi_group.jxl` | **fork bug, FIXED** (`bd4f47e`) — panicked the `compare_incremental` sweep with a slice index out of range; low-memory row buffers were sized to `chunk_size` without the border |
| `450fef0` | `narrow_edge_group.jxl` | passes all six sweeps |
| `96c5dc0` | `upsampling2_permuted_toc.jxl` | passes all six sweeps |
| `45abc97` | `red_420.jxl`, `red_422.jxl`, `red_440.jxl` | pass all six sweeps; committed to `resources/test/` on 2026-09-25 with approval (114-131 KB each, over the 30 KB fixture guideline; byte-identical to upstream `fce6e28`) |
| `82b981a` | `truncated_squeeze_flush_missing_tiles.jxl` | passes; truncated inside the TOC, so neither decoder reaches the frame body (both ask for 291 more bytes) |
| `fce6e28` | `truncated_squeeze_missing_avg.jxl` | passes; reaches the frame body and flushes **after porting `00c67ce`** |

**Correction (same day).** An earlier version of this section called both
truncated-squeeze fixtures "N/A by design", reasoning that the fork stalled
at the frame header because it kept the pre-March flush design. That was
wrong. The stall on `missing_avg` (this fork asked for 167 more bytes where
upstream completed the frame header) was the TOC reader padding its
`OutOfBounds` count by 2 bytes per remaining entry — upstream `00c67ce`,
ported in the same batch. With that fixed the fork reaches the frame body,
flushes, and does not panic; the ported test now requires a flush, so it
guards `00c67ce` as well. Found while porting the fixes below, not by the
fixture sync itself.

## Upstream 2fab17c..fce6e28 correctness audit (2026-09-24/25)

Each correctness or hardening commit in the range was compared against this
fork's source, not by diff application: the code has diverged enough that
"the removed lines are absent here" says nothing on its own. Where a port
lands a test, the test was run against the old code and failed there unless
noted.

**Ported**

| upstream | fork commit | notes |
|---|---|---|
| `21804e1` | `5bae22c` | saturating `get_grid_rect`; zero-size grids get no group data |
| `760c9d6` | `21a32c1` | LF-group upsampling height and edge padding; `45abc97` does not apply (packed LF layout) |
| `8d71a02` | `4740a5e` | `downsampling_bracket` partitions `[0, 3)` |
| `964211a` | `2521979` | monotonic `ready_image_area` strip boundaries |
| `ee7c7c5` | `d1846f0` | saturating spline area estimate; overflow-free `shrc` |
| `29bf689` | `91d6bd4` | wrapping `fast_pow2f`/xorshift; debug asserts |
| `f809996` | `cff9da3` | `skip` counts short reads; no backwards seek |
| `838d865` | `01e12cf` | Huffman duplicates, context-map holes, LZ77 overflow |
| `f809cce` | `c2d7a64` | squeeze of empty channels; zero-grid modulo |
| `00c67ce` + `9763730` | `e584d6d` | exact TOC shortfall with the permutation gate; `fd40f84` without the gate broke 1-byte chunking and was reverted (`736506c`) |
| `c1e2e3d` | `616f308` | duplicate ICC assembly; huge `BufReader` skip seeks to end |
| `a72cbc0` | `c203954` | ICC preamble validated after 20 bytes |
| `0f41860` + `96b0be3` (+ `2f46629`) | `67908db` | colour encodings that cannot yield an ICC profile; ICC tag offsets/sizes not truncated. `0f41860` alone validated custom primaries against an unset white point, so it was ported through `96b0be3` |
| `b0ae00b` | `4ee9702` | `abs()` base-correlation limit; per-channel overrun check. Debug asserts and `lf_preview` unwrap cleanup not ported (fork already checks first) |
| `d71c785` + `ba34f3f` | `2abebee`, `322090c` | restoration-filter validation, Save-stage downsampling check (could never fire before), fallible patch table, simple-pipeline input sizing, `u64` section sums. Also found a fork-only bug: `file_length()` after skipping the last frame (31 instead of 88,995 bytes) |
| `9e7caa4` (part) | `2b238a7` | O(patches + rows) patch row counts; checked spline point total. The Level 5 patch-area limit is pending (below) |
| `3e46b76` | `67d3f5a` | upsampling weights broadcast at use; bit-identical |
| `d13a505` | `8f9cd22` | preview dimensions ≤ 4096; bounded initial TOC reservation. The main-image half was already covered by the 2^30-pixel check |
| `c07c7d5` | `db92c64` | per-frame pixel limit uses the upsampled size |
| `895d743`, `0ed1c44` | `9726eb9` | overlapping VarDCT blocks rejected; Lehmer codes ≤ 2^30. No dedicated tests |
| `75483fc`, `32d61f4` | `1b7f174` | x86 `as_i32` truncates like the other backends; AVX-512 table zero-extends. Tested on Zen 5 (all four x86 tiers) |
| `cc4d214` | `5ea001c` | 64x128..256x256 IDCT rows on the heap |
| `7dad7ef`, `9e7caa4` (area limit), `accec18` | `b150072` | Level 5 bounds by default through one field, `JxlDecoderLimits::max_codestream_level`, instead of upstream's three `force_level5_*` options; palette samples capped at `max_pixels` (upstream: `sample_limit`) |
| `97e233d` | `22bca80` | `Error::UnexpectedCodestreamBoxEnd`, plus an explicit opt-in (`recover_partial_image` + `codestream_ended()`) that keeps the decoder so `flush_pixels` can recover a damaged file's partial image; upstream has no recovery path |

**Already covered or not applicable**

| upstream | reason |
|---|---|
| `1bf44e6` | allocation size arithmetic here was already checked and returns errors |
| `11587ae`, `f7725bc` | every buffered read here truncates to the bytes read; the seek path already subtracts the in-box offset. Checking them found a fork-only bug: metadata boxes were zero-filled to their declared size (`907cf93`) |
| `4a6c614` | Exif/XMP are single `Option`s here; re-reading after a seek rewrites identical data, it cannot duplicate |
| `e937780` | upstream's aux-box API redesign; this fork's metadata API differs |
| `1677f5f` | no buffer recycler here; modular buffers are always zeroed |
| `a5ac008` | the dither table is a `const` here |
| `45abc97` | coordinate remap for upstream's padded LF layout |
| `d7ecec1` | **not ported (by decision, 2026-09-25)**: upstream's panic does not occur here; per-frame format changes decode byte-identically (`pixel_format_can_change_between_frames`). The `Result` signature is listed under queued breaking changes |
| `b76fd14` #940 | **not ported, deliberately (2026-10-02)**: replaces the blue-noise u8 dither table with a different pattern. This fork keeps libjxl's table. Measured against djxl v0.12 u8 output on two cjxl d1 e7 photos (2048x1358, 1365x2048), ImageMagick `compare -metric AE` gives 1.8 and 1.1 here versus 3,518 and 3,595 for upstream `jxl_cli` at `5122960`; 16-bit output is not dithered. Revisit if libjxl adopts the new table |
| `249e8c5` | **not ported, deliberately**: a speed change that keeps 16 of the 23 random noise mantissa bits, moving noise away from libjxl. No correctness fix in it |


