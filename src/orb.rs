//! ORB: FAST corners on every level of a pyramid, spread out, each given an angle from its patch's centre of
//! brightness and a 256-bit descriptor of brightness comparisons turned by that angle.
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `OrbFeatures`, `OrbDetector` and its u8 path
//! (`detect_and_extract_u8`, `build_pyramid_and_process_u8`, `process_octave_u8`, `detect_octave_u8`,
//! `extract_octave_u8`, `features_per_level`), `mask_border_keypoints_i32`, `UMAX`, `corner_orientations_u8`,
//! `orb_loop_u8`, `rotate_pattern_for_angle` and `compute_brief_descriptor_scalar` in `features/orb/extractor.rs`.
//! Modified: the levels run one after another instead of on rayon tasks; plain Rust in place of NEON and AVX2, with the
//! same integer results; the Harris response, which the u8 path computes but never returns, is left out, and so are
//! the timing traces and the unused `cell_size` and `harris_k` settings; a picture with a side under 2 pixels gives
//! no keypoints instead of a resize error; rewritten to this package's style.

use std::fmt;

use crate::fast;
use crate::pattern::{FIRST, SECOND};
use crate::{Plane, blur, octree, pyramid};

/// How far from a level's edges a corner is looked for.
const EDGE: usize = 19;

/// The half-width of the orientation disk on each row `0..=15` away from its centre, made symmetric across the
/// diagonals as in Rublee et al. 2011.
const DISK: [i32; 16] = [15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 8, 6, 3];

/// ORB settings. The defaults are kornia's, which follow ORB-SLAM3.
#[derive(Clone, Copy, Debug)]
pub struct Orb {
	/// The most keypoints kept (500).
	pub keys: usize,

	/// How many ring pixels in a row make a FAST corner (9).
	pub arc: usize,

	/// The FAST threshold tried first, from 0 to 1 (20/255).
	pub high: f32,

	/// The FAST threshold of a level with fewer than 10 corners at `high` (7/255).
	pub low: f32,

	/// The scale between two pyramid levels (1.2).
	pub scale: f32,

	/// The number of pyramid levels, at least 1 (8).
	pub levels: usize,
}

impl Default for Orb {
	fn default() -> Self {
		Orb { keys: 500, arc: 9, high: 20.0 / 255.0, low: 7.0 / 255.0, scale: 1.2, levels: 8 }
	}
}

/// The keypoints of a picture, level by level, the same index in each list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Features {
	/// Each keypoint's `[x, y]` in the full picture.
	pub xy: Vec<[f32; 2]>,

	/// Each keypoint's angle, in radians.
	pub angles: Vec<f32>,

	/// Each keypoint's 256-bit descriptor.
	pub descriptors: Vec<[u8; 32]>,

	/// The pyramid level each keypoint was found on, 0 the full picture.
	pub levels: Vec<u8>,
}

impl Features {
	/// The number of keypoints.
	pub fn len(&self) -> usize {
		self.xy.len()
	}

	/// Whether there are none.
	pub fn is_empty(&self) -> bool {
		self.xy.is_empty()
	}
}

/// The pixels given don't fill the width times the height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size;

impl fmt::Display for Size {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "the pixels don't fill the picture's width times its height")
	}
}

impl std::error::Error for Size {}

impl Orb {
	/// The keypoints of the grey picture `grey`, `width` pixels a row, row after row.
	pub fn detect(&self, grey: &[u8], width: usize, height: usize) -> Result<Features, Size> {
		if grey.len() != width * height {
			return Err(Size);
		}

		let mut plane = Plane { px: grey.to_vec(), width, height };
		let mut out = Features::default();
		for (level, &share) in self.shares().iter().enumerate() {
			if level > 0 {
				let (w, h) = pyramid::size(width, height, self.scale, level);
				if (w, h) == (plane.width, plane.height) {
					break;
				}

				if w.min(h) == 0 {
					break;
				}

				if plane.width.min(plane.height) < 2 {
					break;
				}

				plane = pyramid::shrink(&plane, w, h);
			}

			self.level(level, &plane, share, &mut out);
		}

		Ok(out)
	}

	/// How many of the keypoints each level may keep: a geometric share, the last level taking what is left.
	fn shares(&self) -> Vec<usize> {
		let f = 1.0f32 / self.scale;
		let mut want = self.keys as f32 * (1.0 - f) / (1.0 - f.powi(self.levels as i32));
		let mut shares = vec![0usize; self.levels];
		let mut sum = 0usize;
		for n in shares.iter_mut().take(self.levels - 1) {
			*n = want.round().max(0.0) as usize;
			sum += *n;
			want *= f;
		}

		shares[self.levels - 1] = self.keys.saturating_sub(sum);
		shares
	}

	/// Adds the keypoints of pyramid level `level`, the picture `img`, keeping at most `share`.
	fn level(&self, level: usize, img: &Plane, share: usize, out: &mut Features) {
		let mut corners = fast::corners(img, self.high, self.arc, EDGE);

		// A flat level gets a second, lower threshold; its corners count only away from the first ones.
		if corners.len() < 10 {
			for c in fast::corners(img, self.low, self.arc, EDGE) {
				if !corners.iter().any(|k| gap(k.0, c.0) <= 3) {
					corners.push(c);
				}
			}
		}

		if corners.is_empty() {
			return;
		}

		let edge = EDGE as i32 - 3;
		let scale = self.scale.powi(level as i32);
		let blurred = blur::blur(img);
		for k in octree::spread(
			&fast::strongest(corners, share.saturating_mul(20).max(512)),
			(edge, img.width as i32 - edge),
			(edge, img.height as i32 - edge),
			share,
		) {
			let [r, c] = k.0;
			let full = (r as f32 * scale, c as f32 * scale);
			let row = (full.0 * (1.0 / scale)).round() as i32;
			let col = (full.1 * (1.0 / scale)).round() as i32;
			if !inside(row, img.height) {
				continue;
			}

			if !inside(col, img.width) {
				continue;
			}

			let a = angle(img, r, c);
			out.xy.push([full.1, full.0]);
			out.angles.push(a);
			out.descriptors.push(descriptor(&blurred, row, col, a));
			out.levels.push(level as u8);
		}
	}
}

/// How many rows or columns apart, whichever is more, the pixels `a` and `b` are.
fn gap(a: [usize; 2], b: [usize; 2]) -> i32 {
	(a[0] as i32 - b[0] as i32).abs().max((a[1] as i32 - b[1] as i32).abs())
}

/// Whether `at` is more than 19 pixels inside a side of `len` pixels, so the descriptor's patch fits.
fn inside(at: i32, len: usize) -> bool {
	19 < at as isize && (at as isize) < len as isize - 19
}

/// The angle of the corner at row `r`, column `c`: from it to the centre of brightness of the disk around it.
fn angle(img: &Plane, r: usize, c: usize) -> f32 {
	let at = |dr: i32, dc: i32| {
		img.px[(r as isize + dr as isize) as usize * img.width + (c as isize + dc as isize) as usize]
	};
	let mut across: i32 = (-15..=15).map(|u| u * at(0, u) as i32).sum();
	let mut down: i32 = 0;
	for v in 1..=15 {
		let d = DISK[v as usize];
		let mut sum: i32 = 0;
		for u in -d..=d {
			let (below, above) = (at(v, u) as i32, at(-v, u) as i32);
			sum += below - above;
			across += u * (below + above);
		}

		down += v * sum;
	}

	(down as f32).atan2(across as f32)
}

/// The descriptor of the keypoint at `row`, `col` with angle `angle`, from the blurred level `img`: bit `i` is set when
/// the first point of pair `i`, turned by the angle, is darker than the second.
fn descriptor(img: &Plane, row: i32, col: i32, angle: f32) -> [u8; 32] {
	let (sin, cos) = (angle.sin(), angle.cos());
	let turn = |p: [i8; 2]| {
		let (r, c) = (p[0] as f32, p[1] as f32);
		((sin * r + cos * c).round_ties_even() as i8 as i32, (cos * r - sin * c).round_ties_even() as i8 as i32)
	};
	let at = |(dr, dc): (i32, i32)| img.px[((row + dr) as isize * img.width as isize + (col + dc) as isize) as usize];
	let mut out = [0u8; 32];
	for (i, byte) in out.iter_mut().enumerate() {
		for bit in 0..8 {
			let j = i * 8 + bit;
			if at(turn(FIRST[j])) < at(turn(SECOND[j])) {
				*byte |= 1 << bit;
			}
		}
	}

	out
}
