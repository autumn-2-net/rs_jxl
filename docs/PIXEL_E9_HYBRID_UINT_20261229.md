# E9 HybridUint follow-up, 2026-12-29

This follows [the first E9 pass](PIXEL_LOSSLESS_SPEED_SIZE_20261229.md).
The baseline is commit `02985c5`. The corpus, Windows x86-64 host, stable
release build and eight-thread Python API setup are unchanged.

## Changes

- Best search counts literal frequencies directly when a histogram has
  at least 128 values, a maximum below 4096 and at least twice as many
  values as bins. The counts are exact. For fewer than eight occupied
  bins, scalar encoding avoids setting up a SIMD batch.
- Closed single-pass groups can test three more standard mappings,
  (4,4,0), (5,5,0) and (3,3,0), for histograms of at least 1024 literals
  with maximum at least 64. The usual alphabet and LZ77 reservations
  apply. Below 4096 the existing refining histogram preserves full values.
  Above it these candidates use the original literals because the refining
  bins retain just two high bits. All trials share the same predictor,
  LZ77 parse and final write.
- A closed histogram can omit the two bit-count fields when all used
  literal symbols map to themselves. Match lengths use a separate config.
  For k retained mantissa bits, splits k and k+1 give the same symbols
  and extra bits. Use the smaller split when its header is shorter.
  This also applies when the group contains nonzero extra bits.
- The decoder precomputes the token shift, low mask, leading bit and
  extra-bit bias within the same 16-byte configuration. A token that
  carries the full mantissa needs no bit read in its first exponent.
  See the [decoder patch ledger](../vendor/jxl-rs/PROVENANCE.md).

## Measurement

The baseline reproduced every archived E9 file hash before the comparison.
The timed baseline outputs were also compared byte for byte with those
frozen streams. Every image was encoded once per build in alternating order,
after an initial warmup. Both decoders read both outputs before timing.
Each decode rate uses the median of three interleaved calls per image.
The fixed-stream comparison gives both decoders the baseline bytes. The
own-stream comparison includes changes in the emitted configurations.
Rates divide total spatial megapixels by summed per-image times. External
verification and file handling are excluded.

## Results

| Metric | Baseline | Updated | Change |
| --- | ---: | ---: | ---: |
| Total bytes | 422,757,768 | 422,350,827 | −0.0963% |
| Encode MPix/s | 2.3731 | 2.3731 | +0.001% |
| Decode baseline streams MPix/s | 54.7188 | 55.3636 | +1.18% |
| Decode own streams MPix/s | 54.5858 | 55.1934 | +1.11% |

Encoding times totaled 261.084 and 261.081 seconds. This difference is
negligible. On the 14 development crops the updated encoder had measured
5.84% slower. The full-size comparison does not reproduce that slowdown.
Of 200 images, 134 decoded faster on their own streams.

| Depth | Images | Bytes saved | Size change | Encode MPix/s | Decode own streams MPix/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 bits | 182 | 20,736 | −0.0077% | 2.7996 → 2.8024 | 59.4413 → 60.1204 |
| 16 bits | 18 | 386,205 | −0.2523% | 1.1741 → 1.1708 | 35.2712 → 35.6225 |

Across the 200 images, 143 shrank and 57 kept their previous sizes. The
16-bit files contributed 94.9% of the 406,941 saved bytes. The largest
single reduction was 77,807 bytes on `1515.hdr.png`. The new candidates
use an estimate and can increase size on other images.

Both rounds together saved 1,880,902 bytes (0.4434%) relative to `28918b0`
on these same inputs. Only sizes are compared across rounds. Timing deltas
in the table come from the paired comparison within this run.

## Verification

Both Rust decoders reproduced every input from both streams. Official
djxl independently decoded all 200 updated streams. Comparisons included
alpha and invisible RGB. The E1, E7 and E8 controls each reproduced the same
bytes as the baseline on ten development inputs.

The 386 focused tests passed, including HybridUint boundary and truncation
comparisons, multi-frame references, the C ABI, and the real JPEG check.
Three JPEGs were transcoded at efforts 3 and 7 and restored with one and
four threads, matching every original byte. Two optional timing benchmarks
were skipped.

Local data under `out/e9b-20261229/` include `full.py`, `final.identity.json`,
`final.jsonl`, `pixel-e9-200.csv` and `pixel-e9-200.png`.
