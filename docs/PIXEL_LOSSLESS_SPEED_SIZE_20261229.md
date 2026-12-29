# E9 lossless pixel encoding and decoding, 2026-12-29

## Implementation

- During tree learning, a contiguous node with two predictors can accumulate
  just the two token-count matrices. A node-local check verifies the extra-bit
  widths of HybridUint(4,1,2). Dense matrices then recover the bit totals from
  counts in groups of eight tokens. Sparse matrices, explicit noncanonical
  widths and noncontiguous indices keep the existing paths.
- The default E9 single-pass group has all its literals and LZ77 tokens when
  it builds the final entropy model. It can use the existing Best per-histogram
  HybridUint search here. The source streaming policy previously fixed every
  histogram to (4,2,0). Shared multi-stream models, frozen or injected tables
  and explicit Fixed and Fast policies retain their streaming behavior.
  No new full encode or measured-size fallback is involved.
- The adaptive search uses the Fast stack-based population-cost routine,
  reuses the initial literal counting path and skips equivalent direct mappings
  when both signaling terms cannot improve. ANS cluster refinement checks a
  full-alphabet entropy bound after the existing 16-bin bound. Both bounds use
  the same rounding margin. Surviving pairs still receive exact scoring.
- The Modular decoder selects four small-error weight rows per weighted
  predictor state and retains the original integer formula for large errors.
  See [the local patch ledger](../vendor/jxl-rs/PROVENANCE.md).

## Measurement

Windows x86-64, Ryzen 9 7945HX, Rust 1.97.1 stable, eight threads. Both
libraries used `cargo +stable build --locked --release -p rs-jxl-ffi`.
The baseline is `28918b0`. The corpus contains the 200 PNGs from the
November effort comparison, with 619,577,505 spatial pixels.

Reusable Python Encoder and Decoder instances call the C ABI. The input is
a contiguous native-channel NumPy array with effort 9 and source search off.
Each library gets one timed encode per image after an initial warmup. Order
alternates by image. Each decoder reads both outputs before measurement.
Decode throughput uses four interleaved calls per library per image per
comparison, taking the median per image. The fixed-stream comparison feeds
both decoders the baseline bytes. The own-stream comparison includes the
effect of changing the coding choices. All rates divide total spatial
megapixels by summed seconds. File I/O, PNG expansion, external decoding
and comparisons are outside the timers.

## Results

| Metric | Baseline | Updated | Change |
| --- | ---: | ---: | ---: |
| Total bytes | 424,231,729 | 422,757,768 | −0.3474% |
| Encode MPix/s | 2.2520 | 2.3082 | +2.50% |
| Decode baseline streams MPix/s | 54.4601 | 54.9743 | +0.94% |
| Decode own streams MPix/s | 54.8782 | 54.3285 | −1.00% |
| One encode and one own-stream decode, summed seconds | 286.41 | 279.83 | −2.30% |

The 148 smaller files saved 1,473,961 bytes. The other 52 retained their
sizes. This is an observation for this corpus. Config selection uses a cost
estimate and has no per-image size guarantee.

| Depth | Images | Bytes saved | Size change | Encode MPix/s | Decode own streams MPix/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 bits | 182 | 534,713 | −0.198% | 2.6742 → 2.7107 | 59.0721 → 58.7534 |
| 16 bits | 18 | 939,248 | −0.610% | 1.0941 → 1.1568 | 37.1815 → 36.1014 |

The largest individual reduction was 334,553 bytes on `1546.hdr.png`.
All ten strata shrank in aggregate. Encoding was faster for 129 images.
Manga encoding fell 1.57% in aggregate. The 16-bit subset had the largest
own-stream decode penalty (−2.91%). Mixed configurations can bypass the
dedicated (4,2,0) decoder path. A separate fixed-stream test on 200 archived
E9 streams measured 63.51 → 63.92 MPix/s. Treat small timing changes as
machine- and workload-dependent.

## Checks and local artifacts

Both Rust decoders read both sets of streams and reproduced the input arrays.
Official djxl independently decoded all 200 updated streams. RGBA comparisons
included invisible RGB. For E1, E7 and E8 ten development images per effort
produced identical bytes across versions. The 14-image E9 screening set also
matched the unpruned Best candidate byte for byte after the search shortcuts.
In that screen Fast saved 0.080% and Best saved 0.513% over the fixed mapping.

The focused core, decoder, pixel acceptance and C ABI tests passed (611 total,
two opt-in benchmarks ignored). Local files in `out/e9-20261229/` include
`ab.py`, `final.identity.json`, `final.jsonl`, `pixel-e9-200.csv` and
`pixel-e9-200.png`. Inputs follow the manifest in
`out/static-context-corpus200-20261112/sample200.json`.
