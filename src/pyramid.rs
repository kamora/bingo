//! The picture pyramid: each level a bilinear shrink of the one above.
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `pyramid_size_at_level` in
//! `features/orb/extractor.rs`, and the Q14 bilinear u8 resize in `resize/bilinear.rs` and `resize/kernels.rs`
//! (`bilinear_tap`, `bilinear_axis_lut`, `bilinear_row_u8_scalar`). Modified: one channel only, no row parallelism,
//! rewritten to this package's style; the arithmetic is unchanged.

use crate::Plane;

/// The Q14 fixed-point one.
const ONE: u32 = 1 << 14;

/// The size of level `level`, worked out from level 0 each time with banker's rounding, as ORB-SLAM3 does.
pub(crate) fn size(width: usize, height: usize, scale: f32, level: usize) -> (usize, usize) {
	let f = (scale as f64).powi(-(level as i32));
	((width as f64 * f).round_ties_even() as usize, (height as f64 * f).round_ties_even() as usize)
}

/// The left source pixel and the Q14 weight of its right neighbour for destination pixel `i`, on an axis of `len`
/// pixels sampled at `scale` source pixels a destination pixel.
fn tap(i: usize, scale: f64, len: usize) -> (usize, u32) {
	let s = (i as f64 + 0.5) * scale - 0.5;
	let left = s.floor() as i64;
	let (left, f) = if left < 0 {
		(0, 0.0)
	} else if left >= len as i64 - 1 {
		(len as i64 - 2, 1.0)
	} else {
		(left, s - left as f64)
	};

	(left as usize, ((f * ONE as f64).round() as u32).min(ONE))
}

/// `src` shrunk to `width × height` by bilinear interpolation. Both sides of `src` are at least 2 pixels.
pub(crate) fn shrink(src: &Plane, width: usize, height: usize) -> Plane {
	let xs: Vec<(usize, u32)> = (0..width).map(|x| tap(x, src.width as f64 / width as f64, src.width)).collect();
	let mut px = vec![0u8; width * height];
	for (y, row) in px.chunks_exact_mut(width).enumerate() {
		let (top, fy) = tap(y, src.height as f64 / height as f64, src.height);
		let a = &src.px[top * src.width..(top + 1) * src.width];
		let b = &src.px[(top + 1) * src.width..(top + 2) * src.width];
		for (out, &(x, fx)) in row.iter_mut().zip(&xs) {
			let mix = |r: &[u8]| r[x] as u64 * (ONE - fx) as u64 + r[x + 1] as u64 * fx as u64;
			*out = ((mix(a) * (ONE - fy) as u64 + mix(b) * fy as u64 + (1 << 27)) >> 28) as u8;
		}
	}

	Plane { px, width, height }
}
