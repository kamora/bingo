//! FAST corners: a pixel is a corner when enough pixels in a row on the 16-pixel ring around it are all brighter, or
//! all darker, than the pixel by more than a threshold. A corner's strength is the FAST-9 `cornerScore`.
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `fast_detect_rows_u8_impl`, `fast_score_scalar`,
//! `has_n_consecutive_ones`, `corner_score_9_scalar`, `fast_block_neon_16` and `suppress_direct_standalone` in
//! `features/fast.rs`. Modified: the NEON block of 16 pixels is written as plain Rust with the same integer results; no
//! row parallelism; the suppression keeps only its one-pixel form, the one ORB uses; rewritten to this package's style.

use crate::Plane;

/// A corner: its `[row, column]` and its strength, 0..1.
pub(crate) type Corner = ([usize; 2], f32);

/// The ring of 16 pixels at radius 3, clockwise from the right: row and column offsets.
const ROWS: [isize; 16] = [0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1];
const COLUMNS: [isize; 16] = [3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3];

/// The corners of `img` at `threshold` (0..1) with arcs of `arc` pixels, at least `border` pixels from every edge.
///
/// kornia scores 16 pixels at a time with NEON or AVX2 and the pixels left over at a row's end one by one; the two
/// differ slightly (the block always uses the FAST-9 score, and turns it into a strength another way), and both are
/// kept here so the corners come out the same.
pub(crate) fn corners(img: &Plane, threshold: f32, arc: usize, border: usize) -> Vec<Corner> {
	let w = img.width;
	let t = (threshold * 255.0).round().clamp(1.0, 255.0) as u8;
	let ring: [isize; 16] = std::array::from_fn(|k| ROWS[k] * w as isize + COLUMNS[k]);
	let margin = border.max(3);
	let end = w.saturating_sub(margin);
	let bottom = img.height.saturating_sub(margin);
	let mut out = Vec::new();
	if bottom <= margin {
		return out;
	}

	if end <= margin {
		return out;
	}

	for y in margin..bottom {
		let mut x = margin;
		while x + 16 <= end {
			block(img, y, x, &ring, t, arc, &mut out);
			x += 16;
		}

		while x < end {
			let s = single(&img.px, y * w + x, &ring, t, arc);
			if s > 0.0 {
				out.push(([y, x], s));
			}

			x += 1;
		}
	}

	out
}

/// How many of the 4 cardinal ring pixels around `at` are brighter, or darker, than it by more than `t`, whichever is
/// more.
fn cardinals(px: &[u8], at: usize, ring: &[isize; 16], t: u8) -> usize {
	let c = px[at];
	let ends = [0, 4, 8, 12].map(|k| pixel(px, at, ring[k]));
	let bright = ends.iter().filter(|&&p| p > c.saturating_add(t)).count();
	bright.max(ends.iter().filter(|&&p| p < c.saturating_sub(t)).count())
}

/// The corners among the 16 pixels from `x` on row `y`, as kornia's NEON block finds them.
fn block(img: &Plane, y: usize, x: usize, ring: &[isize; 16], t: u8, arc: usize, out: &mut Vec<Corner>) {
	let at = y * img.width + x;
	let ends: [usize; 16] = std::array::from_fn(|i| cardinals(&img.px, at + i, ring, t));
	if !ends.iter().any(|&n| n >= arc / 4) {
		return;
	}

	// The block takes a pixel whose FAST-9 score is over `t`, which is exactly when 9 ring pixels in a row are past
	// `t`, and those 9 always hold 2 of the 4 cardinal ones: these tests are cheaper, so the score is worked out only
	// for a corner. In wide pictures a corner is compared with its neighbours, but one that is no corner scores at most
	// `t`, under any corner, so it counts as 0.
	let corner: [bool; 16] = std::array::from_fn(|i| ends[i] >= 2 && arcs(sides(&img.px, at + i, ring, t), 9));
	if !corner.contains(&true) {
		return;
	}

	let wide = img.width >= 800;
	let scores: [u8; 16] = std::array::from_fn(|i| {
		if corner[i] {
			score(&img.px, at + i, ring)
		} else {
			0
		}
	});
	for i in (0..16).filter(|&i| corner[i]) {
		// Wide pictures keep only a corner stronger than both its neighbours in the block.
		if wide {
			if scores[i] <= i.checked_sub(1).map_or(0, |j| scores[j]) {
				continue;
			}

			if scores[i] <= scores.get(i + 1).copied().unwrap_or(0) {
				continue;
			}
		}

		out.push(([y, x + i], scores[i] as f32 * (1.0f32 / 255.0)));
	}
}

/// The ring pixel at offset `d` from pixel `at`.
fn pixel(px: &[u8], at: usize, d: isize) -> u8 {
	px[(at as isize + d) as usize]
}

/// The ring pixels around `at` brighter than it by more than `t`, and those darker, as two masks of 16 bits.
fn sides(px: &[u8], at: usize, ring: &[isize; 16], t: u8) -> (u32, u32) {
	let c = px[at];
	let mut lit: u32 = 0;
	let mut shade: u32 = 0;
	for (k, &d) in ring.iter().enumerate() {
		let p = pixel(px, at, d);
		if p > c.saturating_add(t) {
			lit |= 1 << k;
		} else if p < c.saturating_sub(t) {
			shade |= 1 << k;
		}
	}

	(lit, shade)
}

/// Whether either mask of `sides` holds `n` ring pixels in a row.
fn arcs((lit, shade): (u32, u32), n: usize) -> bool {
	[lit, shade].iter().any(|&m| (1..n).fold(m | m << 16, |acc, i| acc & (m | m << 16) >> i) != 0)
}

/// The strength of pixel `at` as kornia's one-pixel path finds it, or 0 when it is no corner.
fn single(px: &[u8], at: usize, ring: &[isize; 16], t: u8, arc: usize) -> f32 {
	if cardinals(px, at, ring, t) < arc / 4 {
		return 0.0;
	}

	if !arcs(sides(px, at, ring, t), arc) {
		return 0.0;
	}

	if arc == 9 {
		return score(px, at, ring) as f32 / 255.0;
	}

	ring.iter().map(|&d| (pixel(px, at, d) as i32 - px[at] as i32).unsigned_abs()).sum::<u32>() as f32 / 255.0
}

/// The FAST-9 `cornerScore` of pixel `at`: over the 16 arcs of 9 ring pixels, the largest of the smallest amount by
/// which an arc is darker, or brighter, than the pixel. Two arcs starting side by side share 8 pixels, so they are taken
/// in pairs, as kornia does.
fn score(px: &[u8], at: usize, ring: &[isize; 16]) -> u8 {
	let c = px[at];
	let mut dark = [0u8; 16];
	let mut bright = [0u8; 16];
	for (k, &d) in ring.iter().enumerate() {
		dark[k] = c.saturating_sub(pixel(px, at, d));
		bright[k] = pixel(px, at, d).saturating_sub(c);
	}

	let mut best = 0u8;
	for d in [dark, bright] {
		for k in (0..16).step_by(2) {
			let core = (2..=8).fold(d[(k + 1) & 15], |m, i| m.min(d[(k + i) & 15]));
			best = best.max(core.min(d[k])).max(core.min(d[(k + 9) & 15]));
		}
	}

	best
}

/// The `most` strongest of `corners`, strongest first, in the order kornia's unstable sorts leave them.
pub(crate) fn strongest(mut corners: Vec<Corner>, most: usize) -> Vec<Corner> {
	let order = |a: &Corner, b: &Corner| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal);
	if most < corners.len() {
		corners.select_nth_unstable_by(most, order);
		corners.truncate(most);
	}

	corners.sort_unstable_by(order);
	corners
}
