//! The 7×7 Gaussian blur (sigma 2) a level gets before its descriptors are taken.
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `gaussian_kernel_1d` in `filter/kernels.rs`, and
//! `quantize_kernel_256`, `gaussian_blur_7x7_sym_u8` and `hpass_sym7_row` in `filter/ops.rs`. Modified: one channel,
//! a fixed 7-tap kernel, plain Rust in place of NEON, no strips across threads, rewritten to this package's style. Each
//! pass rounds to u8 the same way, so the result is the same byte for byte.

use crate::Plane;

/// The 7 weights of a Gaussian with sigma 2, in 256ths: their sum is exactly 256.
fn weights() -> [u32; 7] {
	let mut k = [0f32; 7];
	for (i, w) in k.iter_mut().enumerate() {
		*w = (-((i as f32 - 3.0) * (i as f32 - 3.0)) / (2.0 * 4.0)).exp();
	}

	let mut q = k.map(|w| ((w / k.iter().sum::<f32>()) * 256.0 + 0.5) as u8);
	let sum: u16 = q.iter().map(|&w| w as u16).sum();
	if sum != 256 {
		q[3] = (q[3] as i16 + (256 - sum as i16)).clamp(0, 255) as u8;
	}

	q.map(|w| w as u32)
}

/// One pass over 7 pixels, the middle one weighted most, rounded back to u8.
fn taps(k: &[u32; 7], v: [u8; 7]) -> u8 {
	let pair = |i: usize| v[3 - i] as u32 + v[3 + i] as u32;
	((pair(3) * k[0] + pair(2) * k[1] + pair(1) * k[2] + v[3] as u32 * k[3] + 128) >> 8) as u8
}

/// `src` blurred, its edge pixels repeated outwards.
pub(crate) fn blur(src: &Plane) -> Plane {
	let k = weights();
	let (w, h) = (src.width, src.height);
	let mut across = vec![0u8; w * h];
	let mut padded = vec![0u8; w + 6];
	for (row, out) in src.px.chunks_exact(w).zip(across.chunks_exact_mut(w)) {
		padded[..3].fill(row[0]);
		padded[3..w + 3].copy_from_slice(row);
		padded[w + 3..].fill(row[w - 1]);
		for (x, o) in out.iter_mut().enumerate() {
			*o = taps(&k, std::array::from_fn(|i| padded[x + i]));
		}
	}

	let mut px = vec![0u8; w * h];
	for (y, out) in px.chunks_exact_mut(w).enumerate() {
		let rows: [usize; 7] = std::array::from_fn(|i| (y + i).saturating_sub(3).min(h - 1) * w);
		for (x, o) in out.iter_mut().enumerate() {
			*o = taps(&k, std::array::from_fn(|i| across[rows[i] + x]));
		}
	}

	Plane { px, width: w, height: h }
}
