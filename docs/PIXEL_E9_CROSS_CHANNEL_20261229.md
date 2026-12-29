# E9 cross-channel prediction and pixel decoding, 2026-12-29

The baseline is [the E10 update](PIXEL_E10_PREV2_20261229.md) at
`c5df132`. E9 remains the default. These changes use existing Modular
properties and predictors. They require no bitstream or C ABI changes.

## Choosing E9 features

Automatic E9 can now learn from two previous transformed channels. The
training budget remains four reference properties. Where two references
are available, the MA tree gets the signed sample and signed gradient
residual of each (properties 17, 19, 21 and 23). With one available
reference, E9 keeps the two magnitudes as well (16 through 19). E10
keeps all four properties per reference.

The CLI can select the prior E9 reference policy with
`--source-effort 9 --source-max-properties 1`. An explicit count uses
all four features per channel unless overridden by `--source-prev-props`.
Rust `CandidateParams.previous_property_subset` uses 0 for the automatic
choice. Both the main frame and the Patch atlas resolve that choice
before building their sampling policies.

The development set uses the top-left 1024 by 1024 crop of 14 PNGs,
clipped to each image. Each variant uses a single candidate. The
two-reference runs use the same learning fraction as the baseline.

| Development variant | Bytes | Size change |
| --- | ---: | ---: |
| One full reference | 16,625,010 | |
| Two full references | 16,334,297 | −1.749% |
| Two signed pairs | 16,345,992 | −1.678% |
| Two signed residuals only | 16,425,793 | −1.198% |

On 12 full 8-bit images the signed pairs saved 0.458% with a 0.9%
throughput loss. Full references saved 0.527% with a 9.7% loss. On three
full HDR images the two variants saved 1.917% and 1.967%, respectively.
The E10 parallel training experiment changed one of 14 streams with
the original reference policy. Combining it with the two signed pairs
did not improve throughput over the baseline in that trial. E9 retains
its prior training schedule.

## Reusing prediction work

The training loop can use the interior row path when reference planes
are present. Sampling already verifies compatible dimensions. The
single-pass offset fit now reuses weighted predictions and properties
from training in the initial literal walk. The existing 8 MiB allowance
applies across groups sharing a tree or per independent local stream.
The cache is released before fitting and entropy model selection.
Incomplete, ineligible or oversized planes retain normal prediction.

An isolated experiment on 16 full images, holding the experimental
parallel schedule and feature set fixed, produced identical streams
(64,036,198 bytes) and increased throughput from 2.193 to 2.300 MPix/s.
Some development measurements overlapped compilation. Their absolute
rates are only useful within each trial.

## Decoding

The vendored Rust decoder specializes the interior row strides for
one and two previous channels. Clamping the upper-left sample before
subtraction gives the same low 32 bits as subtracting the full-width
clamped gradient. The weighted predictor uses exact table entries for
errors through 1,023 and keeps its integer fallback. See the
[decoder patch ledger](../vendor/jxl-rs/PROVENANCE.md).

For a single decoded plane on a little-endian host, the C result now
owns the original typed allocation, including 16-bit and 32-bit words.
The getter exposes an immutable byte view until the caller frees the
result. Multi-plane and multi-frame outputs retain packed offsets.
Python continues to return an independently owned NumPy array.

## Full-resolution comparison

The fixed set of 200 PNGs contains 619,577,505 spatial pixels. The two
Windows x86-64 release libraries use eight threads with reusable Python
contexts, NumPy HWC arrays, effort 9 and `source_search=False`. Each
image is encoded once by each library, alternating the order by image.
The timed calls exclude file I/O, input preparation and verification.
Throughput divides total spatial megapixels by summed call times.

| Input | Images | Previous bytes | Updated bytes | Size change | Previous encode MPix/s | Updated encode MPix/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit | 182 | 269,639,723 | 268,863,850 | −0.288% | 3.1800 | 3.1514 |
| 16-bit | 18 | 152,711,104 | 150,220,370 | −1.631% | 1.3669 | 1.3372 |
| All | 200 | 422,350,827 | 419,084,220 | −0.773% | 2.7129 | 2.6795 |

The net saving was 3,266,607 bytes, of which 2,490,734 came from 16-bit
images. Among the 200 images, 89 shrank, 46 kept their size and 65 grew.
Increases totaled 103,256 bytes. The largest was 7,472 bytes on
`sublime.png`. The largest saving was 691,735 bytes on `1546.hdr.png`.
Aggregate encoding time rose from 228.38 to 231.22 seconds. Resampling
the 200 image pairs 5,000 times gave a 95% interval of −3.02% to +0.61%
for the change in throughput. It describes sensitivity to the mix of
images. A single timed encode per image cannot estimate run-to-run noise.

### Decoding the saved streams

The output ownership change followed the encoding run. Both decoders
read both sets of saved streams in a separate run. Each combination
used one warmup and the median of three timed calls per image, rotating
and reversing the order. The timer includes the public Python call and
materializing the NumPy array. Each call was verified outside the timer.

| MPix/s | Previous decoder, old streams | Updated decoder, old streams | Previous decoder, new streams | Updated decoder, new streams |
| --- | ---: | ---: | ---: | ---: |
| 8-bit | 73.47 | 74.00 | 71.80 | 71.83 |
| 16-bit | 42.76 | 45.55 | 41.41 | 43.88 |
| All | 67.21 | 68.45 | 65.56 | 66.34 |

Holding the streams fixed, throughput rose 1.85% on the old streams and
1.20% on the new ones. For 16-bit output the increases were 6.52% and
5.94%. A third library with the decoder changes and original C packing
measured 42.83 and 41.79 MPix/s on the same 16-bit streams. Most of the
gain at this depth came from avoiding the intermediate copy.

Both decoders took longer to decode the new E9 streams. Comparing each
version with its own output gives a 1.29% throughput loss overall,
split into a 2.24% loss for 8-bit images and a 2.61% gain for 16-bit
images. The paired 95% resampling intervals are +0.66% to +3.12% on
old streams, +0.02% to +2.32% on new streams and −2.30% to −0.23% on
each version's own streams.

### Other decoder inputs

The existing 29-case decoder manifest was run at eight threads with
three warmups and 20 measured calls after an initial five-call check.
Integer and floating-point words matched their original arrays. The
JPEG tests compared reconstructed bytes, and the VarDCT renders used
saved reference renders.

| Path | Cases | Previous MPix/s | Updated MPix/s |
| --- | ---: | ---: | ---: |
| Pixel output | 11 | 59.32 | 62.61 |
| JPEG reconstruction | 11 | 135.77 | 136.15 |
| VarDCT rendering | 6 | 122.75 | 158.05 |
| Three-frame RGBA16 | 1 | 44.52 | 43.28 |

The single animation initially measured 46.08 and 40.55 MPix/s. A
separate 80-call comparison measured 46.76 and 46.83 MPix/s. The
slowdown did not reproduce consistently. This fixture alone cannot
establish a general multiframe throughput change.

## Verification

All 200 baseline hashes matched the archived E9 outputs. Both Rust
decoders reproduced the original samples for both stream sets, including
RGB under zero alpha. Official djxl also reproduced the samples of all
200 updated streams. The final C ABI build matched all 14 development
E9 output hashes. Fourteen E10 control crops retained their previous
hashes. The selected Rust core, CLI and FFI tests passed (2,851 distinct
checks, 17 ignored). The Python suite excluding packaging passed 214
tests with official djxl enabled. The optional CUDA check was skipped.

Local artifacts live in `out/e9c-20261229/`. The per-image comparison
is in `comparison.csv`, with a chart in `comparison.png`. The paired
encoding and decoding records are `final.jsonl` and `decoded.jsonl`.
The additional decoder checks are in `other-repeat.json` and
`frame-base-typed.json`.
