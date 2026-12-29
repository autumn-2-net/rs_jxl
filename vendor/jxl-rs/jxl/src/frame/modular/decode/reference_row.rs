// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Interior pixels of precompute_channel_refs in common.rs. The first
// column has already been written and is the first window's left input.
pub(super) fn fill<T: Copy + Into<i32>>(
    row: &[T],
    top: &[T],
    dst: &mut [i32],
    offset: usize,
    stride: usize,
) {
    // Keep the one- and two-channel output strides constant in the loop.
    match (stride, offset) {
        (4, 0) => write_refs(row, top, dst, 0, 4),
        (8, 0) => write_refs(row, top, dst, 0, 8),
        (8, 4) => write_refs(row, top, dst, 4, 8),
        _ => write_refs(row, top, dst, offset, stride),
    }
}

#[inline(always)]
fn write_refs<T: Copy + Into<i32>>(
    row: &[T],
    top: &[T],
    dst: &mut [i32],
    offset: usize,
    stride: usize,
) {
    for ((pair, above), out) in row
        .windows(2)
        .zip(top.windows(2))
        .zip(dst.chunks_exact_mut(stride))
    {
        let (l, v) = (pair[0].into(), pair[1].into());
        let (nw, n) = (above[0].into(), above[1].into());
        // Clamping l + n - nw to [min(l,n), max(l,n)] is equivalent
        // to clamping nw first. Only the low 32 bits of the residual are
        // stored, so all arithmetic after the comparisons can wrap.
        let corner = nw.max(l.min(n)).min(l.max(n));
        let diff = v.wrapping_sub(l).wrapping_add(corner.wrapping_sub(n));
        out[offset..offset + 4].copy_from_slice(&[v.wrapping_abs(), v, diff.wrapping_abs(), diff]);
    }
}
