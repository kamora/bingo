//! Pairing keypoints between two pictures: each keypoint of the first takes its nearest descriptor in the second when
//! it is near enough and clearly nearer than the next one, and only pairs that turn by one of the three most common
//! angles stay (ORB-SLAM3's rotation histogram).
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `OrbMatchConfig`, `match_orb_descriptors` and
//! `three_maxima` in `features/orb/matcher.rs`, and `hamming_distance` in `features/match.rs`. Modified: takes
//! `Features` instead of separate slices; plain Rust in place of NEON and AVX2; rewritten to this package's style.

use crate::Features;

/// Matching settings. The defaults are kornia's, which follow ORB-SLAM3.
#[derive(Clone, Copy, Debug)]
pub struct Match {
	/// How much nearer the nearest descriptor must be than the next: its distance under this share of the next one's
	/// (0.6).
	pub ratio: f32,

	/// The largest distance, in differing bits, a pair may have (50).
	pub distance: u32,

	/// Whether only pairs turning by one of the three most common angles stay (true).
	pub rotation: bool,

	/// The bins of the rotation histogram (30).
	pub bins: usize,
}

impl Default for Match {
	fn default() -> Self {
		Match { ratio: 0.6, distance: 50, rotation: true, bins: 30 }
	}
}

/// The pairs `(i, j)` of keypoint `i` in `a` with keypoint `j` in `b`, in the order of `i`.
pub fn matches(a: &Features, b: &Features, set: Match) -> Vec<(usize, usize)> {
	if a.is_empty() {
		return Vec::new();
	}

	if b.is_empty() {
		return Vec::new();
	}

	let mut pairs: Vec<Option<usize>> = vec![None; a.len()];
	let mut bins: Vec<Vec<usize>> = vec![Vec::new(); set.bins];
	for (i, d) in a.descriptors.iter().enumerate() {
		let mut best = u32::MAX;
		let mut next = u32::MAX;
		let mut at = 0usize;
		for (j, e) in b.descriptors.iter().enumerate() {
			let n = d.iter().zip(e).map(|(x, y)| (x ^ y).count_ones()).sum::<u32>();
			if n < best {
				next = best;
				best = n;
				at = j;
			} else if n < next {
				next = n;
			}
		}

		if best > set.distance {
			continue;
		}

		if best as f32 >= set.ratio * next as f32 {
			continue;
		}

		pairs[i] = Some(at);
		if set.rotation {
			let mut turn = a.angles[i].to_degrees() - b.angles[at].to_degrees();
			if turn < 0.0 {
				turn += 360.0;
			}

			bins[(turn * (1.0f32 / set.bins as f32)).round() as usize % set.bins].push(i);
		}
	}

	if set.rotation {
		let top = three(&bins);
		for (k, bin) in bins.iter().enumerate() {
			if top.contains(&Some(k)) {
				continue;
			}

			for &i in bin {
				pairs[i] = None;
			}
		}
	}

	pairs.into_iter().enumerate().filter_map(|(i, j)| j.map(|j| (i, j))).collect()
}

/// The three fullest bins, fullest first; the second and third count only with at least a tenth of the first.
fn three(bins: &[Vec<usize>]) -> [Option<usize>; 3] {
	let mut top = [None; 3];
	let mut most = [0usize; 3];
	for (i, bin) in bins.iter().enumerate() {
		let n = bin.len();
		if n > most[0] {
			top = [Some(i), top[0], top[1]];
			most = [n, most[0], most[1]];
		} else if n > most[1] {
			top = [top[0], Some(i), top[1]];
			most = [most[0], n, most[1]];
		} else if n > most[2] {
			top[2] = Some(i);
			most[2] = n;
		}
	}

	let tenth = (most[0] as f32 * 0.1) as usize;
	if most[1] < tenth {
		return [top[0], None, None];
	}

	if most[2] < tenth {
		return [top[0], top[1], None];
	}

	top
}
