# Pixel-lossless E10, 2026-12-29

E9 remains the public default. This experiment builds on
[the E9 HybridUint changes](PIXEL_E9_HYBRID_UINT_20261229.md) at `39a982c`.
It keeps E10's Variable predictor search across 14 predictors and split
threshold of 75. E9 uses Best and 89. The two levels already shared the
19 color transform candidates, five weighted presets, 256 property bins
and Optc256 LZ77 parser.

## What changed

* Ordinary E10 now uses Symmetric MA learning, Half description cost,
  single-pass leaf offsets, previous-channel properties, screened palette
  ordering, flat palette lookup and Sparse LZ77. The same two switches as
  E9 control these defaults. See [encoding parameters](ENCODING_PARAMETERS.md).
* A single-pass Variable model with all of its streams in memory can use
  the expanded HybridUint search and shorter headers. Streaming models
  shared between groups still keep their append policy.
* Shared E10 trees can use sparse channel gathering in bounded waves,
  weighted preset evaluation and parallel subtree training on the caller's
  workers. Explicit gather settings and worker limits are preserved.
* With automatic buffering and ordinary candidate settings, E10 selects
  frame areas for integer images above eight bits with a dimension over
  2048, and for images above 33,554,432 pixels. This bounds the size of a
  single training domain for very large images. The existing requirement
  of more than eight groups still applies. The encoder chooses the route
  from the metadata and encodes once. Forced full-frame buffering and
  explicit patch requests retain their original routing.

## Route experiment

The archived E10 exceeded current E9 by 11,946,267 bytes over 200 PNGs.
Six 16-bit HDR images accounted for 14,672,590 excess bytes. Keeping a
single shared tree after enabling the new tools still cost more than E9
on the three full-resolution HDR development inputs.

| Full-resolution input | E9 bytes | E10 with new tools, shared tree | E10 with new tools, frame areas |
| --- | ---: | ---: | ---: |
| 1492.hdr.png | 25,095,855 | 25,560,796 | 24,831,490 |
| 1546.hdr.png | 24,806,639 | 25,701,103 | 24,392,360 |
| 1491.hdr.png | 14,654,994 | 15,439,899 | 14,255,279 |
| Nuclear_Throne_screenshot_02.png | 309,123 | 270,435 | 307,209 |
| news.ycombinator.com.png | 109,178 | 57,987 | 96,299 |

The two 8-bit screenshots show why ordinary 8-bit images keep a shared
tree. The very large poster (94.83 MP) took the frame-area path and
measured 38,345,905 bytes, down from 41,789,763 bytes on the archived
E10 and 40,085,441 on E9.

## Measurement

The corpus is the fixed 200-image PNG manifest. All inputs were matched
by source hash. Encoding uses eight threads with source search disabled.
Rates divide total spatial megapixels by the sum of per-image times.
File I/O and independent verification are excluded.

* The E9 cache and the new E10 run use the release Python API on Windows
  x86-64 with reusable encoder and decoder contexts. Decoding measures
  each build's own streams using the median of three calls per image.
* The archived E10 run used `portfolio_lab` at `eb868e7` with the direct
  baseline candidate. Its timer includes thread-pool setup. This timing
  is approximate for comparison with the Python API. Compilation and
  regression tests overlapped the early part of the new 200-image run.
* A separate nine-image comparison uses the same Python API for both
  E10 builds, alternating their order. Both builds decode both streams.
  The old E10 produced the same nine file hashes as the archive.

## Results

| 200 images, 619.58 MP | Current E9 | Archived E10 | Updated E10 |
| --- | ---: | ---: | ---: |
| Total bytes | 422,350,827 | 434,297,094 | 411,139,913 |
| Encode seconds | 261.08 | 3,672.17 | 1,482.91 |
| Encode MPix/s | 2.3731 | 0.1687 | 0.4178 |
| Decode own streams MPix/s | 55.1934 | unavailable | 53.8316 |

| Depth | Count | Updated E10 bytes | Change vs E9 | Change vs old E10 | Encode MPix/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 bits | 182 | 260,582,970 | −3.359% | −2.262% | 0.4439 |
| 16 bits | 18 | 150,556,943 | −1.411% | −10.214% | 0.2997 |
| All | 200 | 411,139,913 | −2.654% | −5.332% | 0.4178 |

The update saved 23,157,181 bytes over the earlier E10. Of the 200
images, 178 shrank and 22 grew. The largest increase was 4,556 bytes.
The six HDR files alone saved 16,677,215 bytes.

Compared with E9, 194 files shrank, three were unchanged in size and
three grew. The increases were 14,647 bytes on `0541.png`, six bytes
on `tilemap-backgrounds_packed.png` and one byte on `tile_0148.png`.
The aggregate saving was 11,210,914 bytes. E10 took 5.68 times as
long as E9 to encode, so E9 remains the faster general-purpose choice.

### Paired E10 comparison

The isolated run used nine full-size inputs (14.71 MP) after the larger
run and all compilation had finished. Each build reproduced its respective
archived or full-run hashes on every input.

| Metric | E10 at `39a982c` | Updated E10 |
| --- | ---: | ---: |
| Total bytes | 12,319,085 | 12,093,356 |
| Encode MPix/s | 0.2222 | 0.4809 |
| Decode own streams MPix/s | 52.25 | 56.56 |
| Decode old streams MPix/s | 54.09 | 53.08 |

Encoding throughput was 2.16 times as high and total size fell 1.83%.
The decoder code is unchanged. The two decode comparisons include timing
variation, and the own-stream comparison also reflects the new bitstreams.

## Thread count and verification

The acceptance check compares all original sample values, including RGB
under fully transparent pixels. The new 200-image run uses both the Rust
decoder and official djxl for this check. The Rust library, offset and
tool integration tests, CLI controls and C ABI checks passed (2,737 tests,
15 ignored).

Thread counts can change E10 output bytes. In two synthetic 16-bit cases,
parallel subtree grafting changed node storage order. The existing leaf
offset reservoir uses the node index as its seed. The grayscale-alpha file
kept its size and RGB differed by three bytes. Raising the reservoir to
cover every sample eliminated both differences in a diagnostic run.
The default remains 1,024 samples per leaf. With both automatic switches
disabled, all eight synthetic 8/16-bit integer layouts reproduced the
previous E10 bytes. The same eight E9 controls were byte-identical.

Local logs, plots and per-file data are in `out/e10-20261229/`, including
`comparison.png`, `comparison.csv`, `final.jsonl` and `paired_summary.json`.
