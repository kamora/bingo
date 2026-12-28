//! Spreading the keypoints over the picture: the area is split into quarters until there are as many cells as
//! keypoints wanted, and each cell keeps its strongest corner (ORB-SLAM3's `DistributeOctTree`).
//!
//! Derived from kornia-rs v0.2.1, `kornia-imgproc` (Apache-2.0): `ExtractorNode::divide` and `distribute_octree` in
//! `features/orb/extractor.rs`. Modified: rewritten to this package's style; the order of the splits, which decides
//! the result, is unchanged.

use crate::fast::Corner;

/// A cell: its corners as `(left, top)`, `(right, top)`, `(left, bottom)` and `(right, bottom)`, and the corners in it.
#[derive(Clone, Debug)]
struct Cell {
	ul: (i32, i32),
	ur: (i32, i32),
	bl: (i32, i32),
	br: (i32, i32),
	keys: Vec<usize>,
	done: bool,
}

impl Cell {
	fn new(ul: (i32, i32), ur: (i32, i32), bl: (i32, i32), br: (i32, i32)) -> Self {
		Cell { ul, ur, bl, br, keys: Vec::new(), done: false }
	}

	/// The four quarters, the centre line counted to the right and bottom; empty quarters are dropped.
	fn split(&self, corners: &[Corner]) -> Vec<Cell> {
		let x = self.ul.0 + ((self.ur.0 - self.ul.0) as f32 / 2.0).ceil() as i32;
		let y = self.ul.1 + ((self.bl.1 - self.ul.1) as f32 / 2.0).ceil() as i32;
		let mut cells = [
			Cell::new(self.ul, (x, self.ul.1), (self.ul.0, y), (x, y)),
			Cell::new((x, self.ul.1), self.ur, (x, y), (self.ur.0, y)),
			Cell::new((self.ul.0, y), (x, y), self.bl, (x, self.bl.1)),
			Cell::new((x, y), (self.ur.0, y), (x, self.bl.1), self.br),
		];
		for &i in &self.keys {
			let [row, col] = corners[i].0;
			cells[(row as i32 >= y) as usize * 2 + (col as i32 >= x) as usize].keys.push(i);
		}

		cells
			.into_iter()
			.filter(|c| !c.keys.is_empty())
			.map(|mut c| {
				c.done = c.keys.len() == 1;
				c
			})
			.collect()
	}
}

/// Up to `want` of `corners`, spread over the area from `(left, top)` to `(right, bottom)`.
pub(crate) fn spread(
	corners: &[Corner],
	(left, right): (i32, i32),
	(top, bottom): (i32, i32),
	want: usize,
) -> Vec<Corner> {
	if corners.is_empty() {
		return Vec::new();
	}

	if want == 0 {
		return Vec::new();
	}

	let width = (right - left).max(1) as f32;
	let n = ((width / (bottom - top).max(1) as f32).round() as usize).max(1);
	let step = width / n as f32;
	let mut cells: Vec<Cell> = (0..n)
		.map(|i| {
			let a = left + (step * i as f32) as i32;
			let b = left + (step * (i + 1) as f32) as i32;
			Cell::new((a, top), (b, top), (a, bottom), (b, bottom))
		})
		.collect();
	for (i, c) in corners.iter().enumerate() {
		cells[(((c.0[1] as f32 - left as f32) / step) as usize).min(n - 1)].keys.push(i);
	}

	cells.retain(|c| !c.keys.is_empty());
	for c in cells.iter_mut() {
		c.done = c.keys.len() == 1;
	}

	loop {
		if cells.len() >= want {
			break;
		}

		let before = cells.len();

		// Every cell that can still be split is split in one pass.
		let open: Vec<usize> = (0..cells.len()).filter(|&i| !cells[i].done).collect();
		if open.is_empty() {
			break;
		}

		let mut fresh = Vec::new();
		for &i in &open {
			fresh.extend(cells[i].split(corners));
		}

		let mut last = replace(&mut cells, open.clone(), fresh);
		if cells.len() >= want {
			break;
		}

		if cells.len() == before {
			break;
		}

		// When another full pass would overshoot, the biggest new cells are split one at a time until enough.
		if before + open.len() * 3 > want {
			loop {
				let round = cells.len();
				if last.is_empty() {
					break;
				}

				let mut order: Vec<(usize, usize)> = last.iter().map(|&i| (i, cells[i].keys.len())).collect();
				order.sort_by_key(|(_, n)| *n);
				let mut gone = Vec::new();
				let mut fresh = Vec::new();
				for (i, _) in order.into_iter().rev() {
					fresh.extend(cells[i].split(corners));
					gone.push(i);
					if cells.len() - gone.len() + fresh.len() >= want {
						break;
					}
				}

				last = replace(&mut cells, gone, fresh);
				if cells.len() >= want {
					break;
				}

				if cells.len() == round {
					break;
				}
			}

			break;
		}
	}

	cells
		.into_iter()
		.map(|c| {
			let mut best = c.keys[0];
			for &i in &c.keys[1..] {
				if corners[i].1 > corners[best].1 {
					best = i;
				}
			}

			corners[best]
		})
		.collect()
}

/// Takes the cells at `gone` out of `cells` the way kornia does (highest index first, each swapped with the last),
/// appends `fresh`, and returns the positions of the new cells that can still be split.
fn replace(cells: &mut Vec<Cell>, mut gone: Vec<usize>, fresh: Vec<Cell>) -> Vec<usize> {
	gone.sort_unstable_by(|a, b| b.cmp(a));
	for i in gone {
		cells.swap_remove(i);
	}

	let base = cells.len();
	cells.extend(fresh);
	(base..cells.len()).filter(|&i| !cells[i].done).collect()
}
