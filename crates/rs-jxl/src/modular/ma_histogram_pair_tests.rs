use super::*;

#[test]
fn fresh_pair_matches_scalar_with_full_width_extra_counts() {
    fn check<T: PropertyValue>(
        samples: &TreeSamples,
        indices: &[usize],
        values: &[T],
        bins: usize,
    ) {
        let tokens = [&samples.residuals[0][..], &samples.residuals[1][..]];
        let bounds = tokens.map(|tokens| {
            indices
                .iter()
                .map(|&i| u64::from(samples.counts[i]) * u64::from(tokens[i].nbits))
                .sum()
        });
        for strides in [[256, 264], [264, 256]] {
            let [sa, sb] = strides;
            // Sentinel cells also check the borrowed-buffer boundaries.
            let (mut a, mut b) = (vec![0; bins * sa + 2], vec![0; bins * sb + 2]);
            let (mut ea, mut eb) = (vec![0; bins + 2], vec![0; bins + 2]);
            for counts in [&mut a, &mut b] {
                counts[0] = u32::MAX;
                *counts.last_mut().unwrap() = u32::MAX;
            }
            for extra in [&mut ea, &mut eb] {
                extra[0] = u64::MAX;
                *extra.last_mut().unwrap() = u64::MAX;
            }
            let (mut expected_a, mut expected_b) = (a.clone(), b.clone());
            let (mut expected_ea, mut expected_eb) = (ea.clone(), eb.clone());
            collect_fresh_pair(
                samples,
                indices,
                values,
                tokens,
                strides,
                bounds,
                [&mut a[1..bins * sa + 1], &mut b[1..bins * sb + 1]],
                [&mut ea[1..bins + 1], &mut eb[1..bins + 1]],
                ContiguousPair::new(indices)
                    .as_ref()
                    .map(|range| (range, 0)),
            );
            for (token, stride, counts, extra) in [
                (tokens[0], sa, &mut expected_a, &mut expected_ea),
                (tokens[1], sb, &mut expected_b, &mut expected_eb),
            ] {
                collect_mapped::<_, false, false>(
                    samples,
                    indices,
                    values,
                    token,
                    stride,
                    &[],
                    None,
                    &mut counts[1..bins * stride + 1],
                    &mut extra[1..bins + 1],
                );
            }
            assert_eq!(
                (a, b, ea, eb),
                (expected_a, expected_b, expected_ea, expected_eb)
            );
        }
    }
    for bins in [1, 17, 513] {
        for records in [0, 1, 511, 512, 1025] {
            for mode in 0..5 {
                let samples = TreeSamples {
                    properties: Vec::new(),
                    thresholds: Vec::new(),
                    global_max_symbols: 0,
                    counts: (0..records)
                        .map(|i| {
                            if mode == 0 {
                                1
                            } else if mode == 1 {
                                [1, 17, 65535][i % 3]
                            } else {
                                65535
                            }
                        })
                        .collect(),
                    residuals: (0..2)
                        .map(|p| {
                            (0..records)
                                .map(|i| ResidualToken {
                                    token: ((i * 31 + p * 17) % 256) as u8,
                                    nbits: if mode == 4 {
                                        let token = ((i * 31 + p * 17) % 256) as u8;
                                        if token < 16 { 0 } else { 1 + (token - 16) / 8 }
                                    } else if mode == 3 {
                                        // Exactly u32::MAX in each half for 512+ records.
                                        if i < 257 {
                                            255
                                        } else if i == 257 {
                                            2
                                        } else {
                                            0
                                        }
                                    } else {
                                        ((i * 7 + p * 13) % 256) as u8
                                    },
                                })
                                .collect()
                        })
                        .collect(),
                };
                let indices: Vec<_> = (0..records).rev().collect();
                let values: Vec<_> = (0..records).map(|i| (i * 37 % bins) as u32).collect();
                check(&samples, &indices, &values, bins);
                let forward: Vec<_> = (0..records).collect();
                check(&samples, &forward, &values, bins);
                check(&samples, &forward[records.min(7)..], &values, bins);
                if bins < 256 {
                    let bytes: Vec<_> = values.iter().map(|&n| n as u8).collect();
                    check(&samples, &indices, &bytes, bins);
                    check(&samples, &forward, &bytes, bins);
                }
                let filtered: Vec<_> = indices.into_iter().filter(|i| i % 7 != 0).collect();
                check(&samples, &filtered, &values, bins);
            }
        }
    }
}

#[test]
fn derived_extra_bits_include_partial_token_groups() {
    for stride in 1..=264 {
        let counts: Vec<u32> = (0..3 * stride).map(|i| (i * 47 % 2053) as u32).collect();
        let mut actual = [0; 3];
        extra_from_counts(&counts, stride, &mut actual);
        for (row, bits) in counts.chunks_exact(stride).zip(actual) {
            let expected: u64 = row
                .iter()
                .enumerate()
                .map(|(token, &count)| {
                    let nbits = if token < 16 { 0 } else { 1 + (token - 16) / 8 };
                    u64::from(count) * nbits as u64
                })
                .sum();
            assert_eq!(bits, expected);
        }
    }
}

#[test]
fn contiguous_sample_proof_checks_every_index_and_overflow() {
    assert_eq!(contiguous_range(&[]), None);
    assert_eq!(contiguous_range(&(0..511).collect::<Vec<_>>()), None);
    assert_eq!(
        contiguous_range(&(7..519).collect::<Vec<_>>()),
        Some(7..519)
    );
    let mut indices: Vec<_> = (7..519).collect();
    indices.swap(13, 14);
    assert_eq!(contiguous_range(&indices), None);
    indices.swap(13, 14);
    indices[13] = indices[12];
    assert_eq!(contiguous_range(&indices), None);
    assert_eq!(contiguous_range(&vec![usize::MAX; 512]), None);
}
