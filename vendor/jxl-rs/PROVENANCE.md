# Decoder Source Provenance

Upstream: https://github.com/libjxl/jxl-rs
Revision: `5ccf8694e3779e2931ca487d46251e3050bf849b`
Package version: 0.8.0
Imported: 2026-10-23

This is maintained decoder source, not an alternative encoder or C++ binding.
The independent encoder remains a direct port of the optimized C++ source.
Original copyright notices, AUTHORS, LICENSE and PATENTS are retained.

Imported crates: jxl, jxl_macros, jxl_simd and jxl_transforms, including their
source and supporting manifests/licenses. Upstream test-image corpora, fuzz
workspaces, Git metadata and build products are excluded. The runtime dither
lookup table is source data, not a generated codec binary. Fixture-dependent
upstream tests require the original corpus from the pinned revision; ordinary
root-workspace tests use independently generated encoder fixtures instead.

The decoder keeps its own nested Cargo workspace and upstream lint settings.
The parent depends on local paths; its lockfile records utility dependencies.
Default parent features enable scalar/x86 SIMD and Brotli box decoding, not
new ARM work. Existing upstream non-x86 source is retained unchanged.

## Local Patch Ledger

- U8 floating-point output quantization: retain upstream jxl-rs DZgas by default
  and expose a per-decoder `Libjxl` option using the C++ libjxl v0.12.0
  `render_pipeline/stage_write.cc` blue-noise constants. Preserve source
  attribution and repeat columns for Rust SIMD widths. Native integer pixels,
  Modular smooth-squeeze, F32 output and JPEG byte
  reconstruction are unchanged. Small upstream floating-point reconstruction
  differences can still cross a quantization threshold; this does not promise
  universal bit-exact agreement with the C++ pixel renderer.
- Workspace import: retain the four decoder crates and exclude unrelated
  upstream CLI/CMS/integration/gain-map packages. No algorithm change.
- Extra-channel API: expose source depth, exponent, name, dimension shift,
  spot color and CFA index already present in decoded headers.
- Header strings: decode UTF-8 byte sequences as UTF-8 instead of converting
  each byte to a character. Invalid UTF-8 produces an explicit error.
- Legacy profile compatibility: an explicit default-off option permits Main10
  complexity in unmarked streams, matching older djxl; budget checks remain.
- F16 conversion/output: retain signaling-NaN sign and payload bits. Finite
  values keep the existing SIMD path; tests cover all 65,536 F16 patterns.
- Spline boundaries: apply the support-radius color floor after multiplying
  intensity, and clip signed horizontal bounds before conversion to usize.
  This matches the C++ reference for zero/low-intensity and off-canvas segments.
- Spline resampling: use libjxl's residual arc-length interpolation instead
  of accumulating a normalized fixed step, reducing long-curve position drift.
- Opt-in JPEG coefficient capture: preserve quantized DC/AC coefficients and
  raw quantization tables before dequantization. Normal pixel output does not
  enable the capture; reconstruction metadata parsing remains in `rs-jxl`.
- Layer/preview API: expose crop, blend/reference, timecode and preview headers;
  allow uncoalesced regular layers, including zero-duration layers. Preview
  rendering uses preview dimensions rather than the main canvas. Header-only
  scanning skips invisible reference/LF sections as well as visible pixels.
- Mixed-resolution patches: allow independent color patches with differently
  upsampled extras; reject cross-resolution extra/alpha blending where libjxl
  does too. Preserve reference storage separately from raw-layer output.
- Progressive quality: select eligible VarDCT HF passes at full canvas size,
  retain full reference frames, and expose actual output progression rather
  than equating the requested ratio with a resized image.
- JPEG capture extensions: decode quantized groups without a pixel/IDCT pipeline,
  accumulate progressive passes with overflow checks, recover exact extra-DC
  precision, and honor compatible non-unit quantizers. Fractional/clamped or
  otherwise unreconstructable data is rejected, not silently rounded.
- JPEG coefficient capture fast paths: compute integer quantization ratios once
  per frame, cache each chroma channel's last-factor CfL scales per group, and
  bypass prediction arithmetic for zero factors. Cache group geometry and move
  group-buffer allocation outside the capture-state mutex. Keep signed division,
  both fixed-point roundings, each checked intermediate, coefficient bounds and
  coefficient-order failures; a cached scale overflow is reported only when that
  AC coefficient is visited. Differential tests cover all i8 factors, extreme
  quantization/residual values, factor changes, transposition and error ordering.
  Completion still validates every DC, but skips the second strided write pass
  when the RGB-offset correction is zero (including all YCbCr captures).
- JPEG capture SIMD: borrow checked i32 scratch blocks instead of copying and
  clearing 192 temporary values per block. An AVX2 kernel in `jxl_simd` transposes
  8x8 integer blocks, restores CfL and narrows only after validating the complete
  output range. Guarded envelopes prove i32 multiplication/addition cannot
  overflow on the committed path; all rejected fast attempts leave output
  untouched and replay the ordered scalar checks. Ignored DC remains unchanged.
  Native Rust intrinsics are isolated in the existing SIMD crate; `jxl` retains
  its unsafe-code prohibition. No new ARM path. No-AVX builds keep scalar capture.
- Optional AVX-512 JPEG capture: a four-register 8x8 transpose uses two-source
  permutations, unsigned interval checks collect compact masks, and 16 checked
  coefficients narrow per store. This is a separate native Rust kernel, not an
  automatic AVX2 width substitution. It retains the same conservative arithmetic
  envelope, signed rounding, DC preservation and no-commit-on-failure contract.
  The parent `decoder-avx512` feature enables runtime dispatch with AVX2/scalar
  fallback; it is not a global CPU-specific compiler flag or an encoder change.
- AVX2 capture range checks translate the accepted signed interval to the
  lowest signed values, replacing two comparisons plus OR with wrapping add
  plus one comparison. Packing retains the original 128-bit stores: the paired
  256-bit-store experiment was slower and was removed.
- JPEG coefficient entropy dispatch: select ANS, Huffman or LZ77 once per
  block rather than per symbol. Cache nonzero contexts and specialize unshifted
  accumulation using checked i32 addition; shifted passes retain checked wide
  arithmetic. Token-zero bypass has the same HybridUint value and consumes no
  extra bits. Differential loop tests preserve contexts, coefficients, partial
  state and overflow/exhaustion failures.
- Noise rendering: use base color correlation rather than LF/DC offsets,
  following libjxl `stage_noise.cc`; retain every encoded 10-bit strength in
  SIMD LUT lookup instead of truncating entries through a BF16 table.
- Rendering arithmetic: align 2x/4x/8x upsampling's three accumulators and final
  sum, Gaborish's shared reciprocal/pairwise sums, and scalar adaptive LF
  smoothing's grouping with the C++ reference. This is source arithmetic
  compatibility, not a relaxed floating-output tolerance or a performance claim.
- XYB Gamma/DCI output: use libjxl's near-black cutoff at linear values `<=1e-5`
  instead of mirroring negative inputs. Native original-color samples bypass
  this stage. This does not resolve the separately documented sRGB residuals.

- Weighted-predictor four-lane errors: keep the per-sub-predictor error history
  as `[i32; 4]` — two's-complement equivalent to the previous `[u32; 4]` wrapping
  arithmetic — and add the four lanes with the new `jxl_simd::wp` helpers, which
  use baseline SSE2 on x86-64 and the scalar spelling elsewhere. The weight lookup
  still consumes the unsigned view; weight floors, signed rounding, the i64
  prediction arithmetic and the tie-breaking order are unchanged. Native
  intrinsics stay inside `jxl_simd`; `jxl` keeps its unsafe-code prohibition.
  The `D` type parameter that A1 first threaded through `WeightedPredictorState`
  only fed a `PhantomData` marker while the helpers are plain functions, so it
  was removed: the struct keeps its lifetime parameter alone and no call site
  changed. Declaration-only cleanup with no intended codegen change.
- Weighted-predictor run-length fast path: when all five causal neighbours
  collapse to the same value and the four error lanes are zero,
  `predict_and_property` now records that the sub-predictions are uniform instead
  of writing `[pred; 4]`. `update_errors` then derives one error from the stored
  prediction and splats it across the lanes, skipping a 32-byte store and three
  per-lane subtractions. Arithmetic, rounding, the error-history layout and the
  `(pred - val) as i32` write are unchanged; the flag only selects an equivalent
  spelling of the same four values.

Update this ledger and docs/DECODER_STATUS.md for behavioral patches. Do not
replace this directory from upstream without reviewing and replaying patches.

## ANS Differential Regression Coverage

`entropy_coding/ans.rs` has additional test-only comparisons against its original
symbol/state update, including short inputs, refill boundaries and continued
reading. The parent `decoder_hybrid_uint` target compiles this actual module and
the actual bit reader, and runs the upstream histogram fuzz test using test-only
`arbtest`. The runtime ANS implementation is unchanged by this test addition.
See the parent `docs/DECODER_ENTROPY_20261025.md` for the rejected experiments.

## Exact Weighted-Predictor Lookup

`frame/modular/predict.rs` uses the private `weighted_weights.rs` helper for
the four error-to-weight calculations. For errors below 256 and header weights
below 16, a shared compile-time 16 KiB table returns the exact original integer
formula, including reciprocal truncation before multiplication. Other inputs
retain that formula across the full u32/u8 domain. Error accumulation still
wraps as before. This adds no unsafe code and removes four unchecked reciprocal
table reads from the predictor. There are no bitstream or rendering changes.

The 2026-10-25 follow-up expands exact-formula regression coverage through
error 1023, the 1024 boundary, and fallback-domain inputs. The experimental
1024-entry table was rejected; the runtime table remains 256 entries/16 KiB.
See the parent `docs/DECODER_THREADS_20261025.md` for measurements. Direct typed
output ownership is implemented in the parent adapter, not a vendored patch.

The parent repository's `decoder_weight_lookup` integration target compiles the
actual helper in isolation because upstream unit-test fixtures are not bundled;
ordinary decoder tests and real-image comparisons exercise it in production.
See `docs/DECODER_SINGLE_20261024.md`, Refinement Masks and Exact Weight Lookup,
for measurements and the explicit upstream test-fixture limitation.

## Optional Decoder Diagnostics

The non-default `decoder-profile` feature adds inclusive channel-route, Modular
substream, palette/RCT and VarDCT group scopes. Periodic narrow-function probes
are diagnostic only, include timer overhead, and do not provide precise CPU
attribution for inlined arithmetic. The parent exposes the same opt-in feature
and appends these counters to `RS_JXL_PROFILE=1` output. Ordinary builds compile
out the module and all hooks. No codec decisions or arithmetic change and no
unsafe code is added. See `docs/DECODER_SINGLE_20261024.md`, Stage Hotspot Audit.

## Native Integer Capture

The public `JxlNativeIntegerCapture` extension intercepts reconstructed Modular
planes before float conversion. It retains integer references, composes exact
Replace/Add/binary-alpha operations, and applies integer-compatible patches.
The ordinary rendered-output path is unchanged when capture is disabled.
Fractional/resampled/VarDCT operations are explicitly rejected by this capture
mode rather than approximated. See `docs/NATIVE_INTEGER_DECODE.md` in the parent
repository for API scope and verification evidence.

## Input Validation and Sequential Containers

- Patch dictionaries now validate the entropy reader's final state, reject
  overflowing coordinates/extents and out-of-range u32 blend symbols before
  conversion, and check reference-slot indexes before access.
- Version-1 out-of-order `jxlp` input can decode sequentially even where a
  physical-file seek checkpoint cannot be represented. New seek entries stop
  at that boundary; version-0 ordering restrictions remain unchanged.

## Per-Decoder Output Dithering

`JxlDecoderOptions::dither` selects `DitherMode::JxlRs` (the unchanged upstream
default) or `DitherMode::Libjxl` for floating-point samples saved as U8. Decoder
state passes the mode to normal/extra-channel save stages and LF previews;
simple and low-memory pipelines share an immutable table reference selected at
stage construction. SIMD loops do not branch on the mode. The original
`dither_32x32.bin` ranks and global `DITHER_TABLE` remain upstream-compatible,
including for Modular smooth-squeeze reconstruction. The separate reference
array is in `util/dither_djxl.rs`; there is no global mode or environment switch.
Floating-point output, native integer output and JPEG-byte capture do not use
this output choice. This is table selection, not a promise of complete pixel
identity with libjxl or a change to rounding arithmetic.

The parent `decoder_dither` target compiles the actual `util/dither.rs` with
minimal `util::box_array` and `api::DitherMode` adapters. `decode_dither` exercises
the production decoder's per-instance state, output orientations, extra planes,
native/float output and JPEG reconstruction. These changes require central
build/test validation; no local verification result is implied by this ledger.

## Decoder Resource Policy

The parent decoder now defaults its caller budgets to `usize::MAX`. Two local
backend corrections support that policy without changing format constraints:

- `api/codestream_parser/mod.rs`: sample-budget comparisons are inclusive.
  Checked channel/sample arithmetic rejects overflow even with an unlimited or
  absent caller budget; overflow is not silently saturated to `usize::MAX`.
  The existing minimum row width and extra-channel accounting are unchanged.
- `icc/mod.rs`: remove the independent 16 MiB encoded-ICC stream cap. Its bound
  is now derived from the retained 2^28 decoded ICC size limit plus the existing
  65536-byte preamble allowance. Encoded bytes are still accumulated gradually
  with fallible reservation; the initial buffer remains at most 64 KiB.

The decoded ICC/geometry/profile limits and malformed-stream rules remain.
Parent decoder unit tests cover large headers and declared ICC stream lengths
without large allocations, exact small sample caps, and the wrapper's metadata,
streaming and reconstruction budget plumbing. Central build/test validation is
required; this change was not locally tested with Cargo.

## Explicit Gradient Property Compatibility

The 2026-11-07 decoder correction follows libjxl
`lib/jxl/modular/encoding/encoding.h` (`TreeToLookupTable`, `kPropRangeFast`)
and `encoding.cc` (`FilterTree`, `DecodeModularChannelMAANS`). After pruning
channel/stream decisions, default decoding selects wide gradient-property
semantics only when every remaining split is property 9 with a threshold in
`[-8193, 8190]` and every leaf uses Gradient, offset 0, multiplier 1. Compute
`W + N - NW` in i64 and clamp to `[-8192, 8191]` before choosing the context.
The threshold bounds deliberately include empty/redundant LUT intervals;
eligibility is not the old Rust LUT's stricter range-subdivision test.

`frame/modular/decode/gradient.rs` performs this semantic classification and
wide property calculation. `specialized_trees.rs` still uses the original
2048-entry LUT where representable, with tree traversal otherwise. The <=64
sample channel shortcut is retained only where it cannot change default
gradient semantics. Generic properties (including non-unit leaves and mixed
properties/predictors), weighted prediction, weighted LUT selection and the
single-leaf gradient predictor arithmetic are unchanged.

`JxlDecoderOptions::legacy_gradient` is an explicit per-decoder bool, default
false. True preserves pre-fix wrapping property-9 arithmetic, the original
`[-1024, 1023]` LUT domain and exact `make_lut` acceptance/rejection, including
generic fallback for redundant thresholds and the original small-channel
shortcut. There is no detection, retry or automatic fallback. The parent
`DecodeOptions::legacy_gradient` forwards this value through its common backend
option adapter. `DecoderState` and `FullModularImage` retain it for frames,
incremental input, global/local LF/HF groups, parallel tasks, VarDCT LF data,
HF metadata and Modular quantization tables. No global mode or environment
variable is introduced.

Unit coverage in `decode/gradient.rs` and `decode/gradient_tests.rs` checks exact
eligibility boundaries, static pruning, empty intervals, non-unit/mixed trees,
positive/negative i32 overflow, clamping before traversal and unchanged legacy
LUT rejection. Adapter/state tests cover false defaults and explicit option
propagation. The motivating words are W=N=`0x40000000`, NW=0; the minimized
source repeats `[0,0,0,0,0,0,0,2,1e-10]` as F32 for 528 samples (16x11 RGB).
Evidence is in `D:/cpp_pj/jxl_python/out/float-interop-20261107`. The parent owns
the encoder correction and frozen official/legacy integration fixtures.
Builds and tests are reserved for central parent validation; no local Cargo
verification is claimed.

## Exact Flat Weighted Prediction (2026-11-09)

`frame/modular/predict.rs` applies the same flat-neighborhood shortcut as the
parent encoder's `modular::weighted::State`, derived from the optimized C++
`PredictWeightedFlat` route. All five neighbors must match and the W/N/NW/NE
signed prediction errors must be zero. Every sub-predictor then equals N, and
the existing final clamp is [N, N], independent of unsigned error history.
The decoder sets all four sub-predictions and the full-width scaled prediction;
the normal per-pixel error update is retained even if the decoded sample differs.

This skips the three unsigned-history loads, weight calculation and weighted
average only in that proven case. It does not narrow samples, change stream
semantics, skip state updates, or add an ISA requirement. The non-flat route
retains its original equations and wrapping arithmetic.

Parent `decoder_weighted_flat` covers original 8/16/31-bit RGBA samples,
invisible RGB, widths 1/17, all five weighted presets, WP-only and mixed trees,
and ANS/prefix streams. `decode_wide_integer`, `decode_lossless_edges` and
`decoder_parallel_pixels` cover the surrounding integer, frame and group paths.
Measured performance and independent official-stream checks are recorded in
the parent's `docs/PIXEL_CODEC_SPEED_20261109.md`, not inferred from the shortcut.

## Modular Reader Dispatch (2026-11-17)

`frame/modular/decode/specialized_trees.rs` reuses the existing constant reader
for single-leaf Gradient and weighted-only trees when every reachable leaf has
the same singleton symbol and no HybridUint extra bits. LZ77 remains excluded.
Single-leaf Gradient also uses the existing `(4,2,0)` reader when all entropy
configs qualify. Predictor arithmetic, weighted error updates and final stream
validation are unchanged; this adds no unsafe code or CPU requirements.

`entropy_coding/ans.rs` exposes an internal normalized-state check, forwarded by
`entropy_coding/decode.rs` and evaluated once per channel in
`frame/modular/decode/channel.rs`. The new constant routes require prefix coding
or a current ANS state of at least 65536. Lower states retain entropy reads:
even a singleton may need a 16-bit renormalization before reaching the expected
final state. Initialization does not impose that lower bound. Existing Zero
and FlatTree shortcuts are outside this change.

Parent `decoder_reader_dispatch` verifies original 8/16/31-bit samples,
invisible RGB, both entropy coders, alternate configs, non-unit leaves and LZ77
inputs. `decoder_hybrid_uint` exercises singleton symbols requiring extra bits,
low initial ANS states, normalization boundaries and truncated reads using the
actual maintained ANS implementation. Measurements and central test
results are in `docs/DECODER_READER_DISPATCH_20261117.md` in the parent repository.

## Fused Native-Endian U16 Output (2026-11-17)

`render/low_memory_pipeline/save/identity.rs` adds an RGB/RGBA U16 store that
reuses the existing `f32_to_u16_simd` quantizer and `U16SimdVec` interleavers.
It avoids converting full planar rows to scratch and reading those rows back
for interleaving. Native-endian, aligned F32 RGB rows qualify, with absent,
opaque or F32 alpha; other channel types, grayscale, unaligned destinations
and non-native endianness retain the existing fallback. The clamp, scaling,
rounding and alpha-channel order are unchanged. Existing SIMD chunk/tail
handling is reused, with no new intrinsics, unsafe blocks or ARM-specific work.

Parent `decoder_parallel_pixels` adds native/explicit U16 RGB/RGBA tail cases,
hidden RGB, authoritative alpha, multiple thread counts and incremental input.
The development example `check_u16_output` compiles the actual maintained
quantizer/store source and explicitly exercises Scalar, SSE4.2 and AVX.
It compares each implementation against its previous planar quantizer and
checks original normalized integer words across implementations. Existing
scalar ties-away versus x86 ties-even behavior for floating-point half-way
values is recorded, not changed by this optimization. Unused buffer glue in
that example is unreachable; end-to-end tests exercise real buffers.

The parent adapter separately moves wide grayscale capture output and skips
equal-depth alpha scaling. A parent JPEG scan-buffer experiment was dropped
after timing regressions. See
`docs/DECODER_OUTPUT_SPEED_20261117.md` for measured scope and limitations.

## Direct Reference Background Copies (2026-11-17)

`render/low_memory_pipeline/mod.rs` recognizes an Extend suffix consisting only
of single-channel, identity-orientation, native-endian F32 saves, with unchanged
channel types, zero downsampling and unique compatible output mappings. It
copies outside-crop background rows directly from each channel's selected
reference into the existing BufferSplitter views. Missing references supply
positive zero. Other suffixes keep the original render stages.

The direct path uses whole-width strips instead of scratch-width strips; the
changed-region coverage is identical, though its subdivision may be coarser.
It avoids the intermediate scratch copy and per-row stage dispatch. Full
reference allocation, frame ordering, reference ownership and flush behavior
are unchanged. No new unsafe code, intrinsics or platform requirements are added.

Parent `decoder_reference_copy` checks an independent original-sample composite
for RGB/RGBA8/16, separate color/alpha sources, absent references, same-slot
overwrites, cross-slot saves and clipped crops; it also covers incremental
input, finite F32 words, rotated output and raw layers. Measurements and
central verification are in `docs/MULTIFRAME_SPEED_20261117.md` in the parent.

## Reuse Hidden Replace Reference Canvases (2026-11-17)

`frame/decode.rs`, `frame/mod.rs`, `frame/render.rs` and
`api/codestream_parser/frame_info.rs` additionally allow a hidden coalesced
Regular Modular frame to take ownership of its same-slot post-transform
reference canvas. Every channel must use Replace from that same slot; the
reference must have the exact canvas dimensions/channel count and unique Arc
ownership. The initial gate permits only RGB integer samples up to 16 bits,
optionally one full-resolution integer alpha, and excludes patches, LF
dependencies, noise, splines, upsampling, XYB/YCbCr and capture paths.

The moved canvas supplies the unchanged outside pixels. Extend still controls
crop coordinates and clipping, but its outside render is skipped. The normal
frame finalizer publishes the updated reference; no layer is reordered. Pre-CT
and incompatible references are checked before taking the slot and use the
existing validation/allocation path. Coalescing is immutable for the decoder;
hidden coalesced frames have no API Save stage, including during explicit flush.
An early hidden flush may no longer mark pixels dirty solely because of an
internal background copy. Visible output and reference data remain the contract.

The parent `decoder_reference_copy` includes a same-slot RGB/RGBA8/16 chain,
incremental input and F32/raw-layer fallbacks, using an independent original-word
compositor. The parent speed report records final validation and measurements.

## Typed Explicit Palette Expansion (2026-11-18)

`jxl/src/frame/modular/transforms/palette.rs` specializes zero-predictor
palette expansion when one scan of the shared index plane proves that every
index, after the existing negative-to-zero clamp, selects an explicit entry.
It reads typed I16/I32 palette rows directly for each output channel, avoiding
repeated byte decoding and explicit/implicit dispatch, as well as initializing
implicit palettes for these groups. The index scan is shared by all channels.
Implicit cube entries, empty palettes and partial-render overshoots retain the
existing general implementation. Valid partial explicit indices use the same
entries as the original clipped lookup. No unsafe code or ISA dependency is
added; this is a portable scalar specialization.

The parent `decoder_parallel_pixels` palette/squeeze hidden-RGB test covers
multigroup U8/U16 explicit palette decoding. Parent-run exact-output benchmarks
and tests determine acceptance; this ledger does not assert measured speedup.

## Raw cropped layer reference buffers (2026-11-18)

`jxl/src/frame/decode.rs` allocates the post-color-transform reference planes
at layer dimensions when raw output needs blending. `jxl/src/frame/render.rs`
finalizes an all-Replace layer over empty reference slots by copying its
visible intersection into zero-initialized canvas planes. Each plane replaces
its layer buffer as soon as the copy finishes. Populated references and other
blend modes continue through the standard extension and blending stages.

## Cached weighted predictor rows (2026-12-29)

`jxl/src/frame/modular/predict.rs` and `weighted_weights.rs` select the four
small-error lookup rows once per weighted predictor state, following the
parent Rust encoder's `modular/weighted.rs`. A joint range check allows
byte-sized indices for table reads. Larger errors and weights outside the
four-bit header range use the original integer formula. The parent
`decoder_weight_lookup` target exercises the lookup against its independent
reciprocal calculation.

## Precomputed HybridUint parameters (2026-12-29)

`jxl/src/entropy_coding/hybrid_uint.rs` stores the retained token-bit count,
extra-bit count bias and bit boundaries in the existing 16-byte configuration.
The split token is divisible by the token bucket width, so its contribution
can be folded into the bias before per-symbol reads. When the token stores
the entire mantissa, the direct range includes the first exponent above the
split. The original split is retained for symbol bounds. The generic reader keeps
the original modulo-32 extra-bit count and combines the three bit fields at
their final positions. The parent `decoder_hybrid_uint` differential tests
cover symbol boundaries, reader positions, truncation and invalid headers.

## Modular reference rows and weighted lookups (2026-12-29)

`jxl/src/frame/modular/decode/common.rs` and `decode/reference_row.rs`
specialize the interior reference-property loop for strides of four and
eight words. The clamped gradient now clamps the upper-left value between
its neighbors before wrapping subtraction. The original first-row and
first-column handling is retained. The parent `decoder_parallel_pixels`
test compares signed 16- and 32-bit extrema and multiple reference counts
against a wide integer implementation.

`jxl/src/frame/modular/weighted_weights.rs` expands the shared exact lookup
to 1,024 errors per header weight (64 KiB total). Larger errors and
non-four-bit header weights still use the integer formula. The parent's
`decoder_weight_lookup` differential tests cover the table and fallback.
