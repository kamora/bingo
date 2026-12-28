//! Bingo against kornia-rs on generated pictures: the same keypoints, angles, descriptors, levels and pairs, bit for
//! bit.

use kornia_image::{Image, ImageSize};
use kornia_imgproc::features::{OrbDetector, OrbMatchConfig, match_orb_descriptors};

/// A grey picture: its pixels, width and height.
type Shot = (Vec<u8>, usize, usize);

/// A picture of `width × height` whose pixel at `(x, y)` is `f(x, y)`.
fn picture(width: usize, height: usize, f: impl Fn(usize, usize) -> u8) -> Shot {
	((0..width * height).map(|i| f(i % width, i / width)).collect(), width, height)
}

/// Repeatable noise in 0..256.
fn noise(seed: u64) -> impl Fn(usize, usize) -> u8 {
	move |x, y| {
		let mut v =
			seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
		v ^= v >> 31;
		v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
		(v >> 56) as u8
	}
}

/// Shapes on a gradient, with some noise, moved `shift` pixels left: corners at every scale.
fn scene(seed: u64, shift: usize) -> impl Fn(usize, usize) -> u8 {
	move |x, y| {
		let x = x + shift;
		let mut v = (x / 4 + y / 3) as i32 % 200;
		if (x / 37 + y / 23).is_multiple_of(3) {
			v = 230 - v / 2;
		}

		let (dx, dy) = (x as i32 % 150 - 75, y as i32 % 110 - 55);
		if dx * dx + dy * dy < 900 {
			v = 20;
		}

		if (x * 7 + y * 3) % 97 < 9 {
			v = 250;
		}

		(v + noise(seed)(x, y) as i32 / 16).clamp(0, 255) as u8
	}
}

/// The pictures compared: sizes on both sides of kornia's 800-pixel and 1000-row switches, faint ones that need the
/// lower FAST threshold, a flat one, and ones too small for any corner.
fn pictures() -> Vec<(&'static str, Shot)> {
	vec![
		("scene 640×427", picture(640, 427, scene(1, 0))),
		("scene 427×640", picture(427, 640, scene(2, 0))),
		("scene 640×640", picture(640, 640, scene(3, 0))),
		("scene 900×600", picture(900, 600, scene(4, 0))),
		("scene 1100×1000", picture(1100, 1000, scene(5, 0))),
		("noise 640×480", picture(640, 480, noise(6))),
		("noise 333×251", picture(333, 251, noise(7))),
		("faint 640×480", picture(640, 480, |x, y| 100 + scene(11, 0)(x, y) / 16)),
		(
			"faint, two dots 640×480",
			picture(640, 480, |x, y| {
				if (x, y) == (200, 150) {
					return 250;
				}

				if (x, y) == (420, 330) {
					return 0;
				}

				100 + scene(16, 0)(x, y) / 16
			}),
		),
		("scene 97×61", picture(97, 61, scene(12, 0))),
		("scene 211×389", picture(211, 389, scene(13, 0))),
		("scene 801×300", picture(801, 300, scene(14, 0))),
		("noise 799×1003", picture(799, 1003, noise(15))),
		("flat 64×48", picture(64, 48, |_, _| 90)),
		("small 30×30", picture(30, 30, noise(8))),
		("tiny 7×7", picture(7, 7, noise(9))),
	]
}

/// Bingo's features of `shot`.
fn ours((px, w, h): &Shot) -> bingo::Features {
	bingo::Orb::default().detect(px, *w, *h).unwrap()
}

/// Kornia's features of `shot`, as bingo's.
fn kornia((px, width, height): &Shot) -> bingo::Features {
	let f = OrbDetector::default()
		.detect_and_extract_u8(&Image::new(ImageSize { width: *width, height: *height }, px.clone()).unwrap())
		.unwrap();
	bingo::Features { xy: f.keypoints_xy, angles: f.orientations, descriptors: f.descriptors, levels: f.octaves }
}

/// Bingo's pairs between `a` and `b`, checked against kornia's.
fn pairs(a: &bingo::Features, b: &bingo::Features) -> Vec<(usize, usize)> {
	let found = bingo::matches(a, b, bingo::Match::default());
	assert_eq!(
		found,
		match_orb_descriptors(&a.angles, &a.descriptors, &b.angles, &b.descriptors, OrbMatchConfig::default())
	);
	found
}

#[test]
fn same_features() {
	for (name, shot) in pictures() {
		let (mine, theirs) = (ours(&shot), kornia(&shot));
		assert_eq!(mine.len(), theirs.len(), "{name}: keypoints");
		assert_eq!(mine.xy, theirs.xy, "{name}: positions");
		assert_eq!(mine.angles, theirs.angles, "{name}: angles");
		assert_eq!(mine.descriptors, theirs.descriptors, "{name}: descriptors");
		assert_eq!(mine.levels, theirs.levels, "{name}: levels");
		println!("{name}: {} keypoints", mine.len());
	}
}

#[test]
fn a_scene_has_many_keypoints_on_many_levels() {
	let f = ours(&picture(640, 427, scene(1, 0)));
	assert!(f.len() > 400, "{} keypoints", f.len());
	assert!(f.levels.iter().any(|&l| l > 3));
}

#[test]
fn same_pairs() {
	for (a, b) in [
		(picture(640, 427, scene(1, 0)), picture(640, 427, scene(1, 9))),
		(picture(640, 427, scene(1, 0)), picture(600, 400, scene(1, 0))),
		(picture(640, 480, noise(6)), picture(640, 480, noise(10))),
	] {
		println!("{} pairs", pairs(&ours(&a), &ours(&b)).len());
	}
}

#[test]
fn a_shifted_scene_pairs_up() {
	assert!(pairs(&ours(&picture(640, 427, scene(1, 0))), &ours(&picture(640, 427, scene(1, 9)))).len() > 100);
}

#[test]
fn same_pairs_over_three_turns() {
	// Descriptors that differ from their copies by one bit, the copies turned by 0°, 40° or 80°, in shares that put the
	// second and third turns either side of a tenth of the first.
	let one: Vec<[u8; 32]> = (0..400).map(|i| std::array::from_fn(|k| noise(17)(i, k))).collect();
	let angles: Vec<f32> = (0..400).map(|i| (i as f32 * 0.37).sin()).collect();
	for (second, third) in [(60, 30), (30, 15), (12, 6), (8, 50)] {
		let a = bingo::Features {
			xy: vec![[0.0; 2]; 400],
			angles: angles.clone(),
			descriptors: one.clone(),
			levels: vec![0; 400],
		};
		let b = bingo::Features {
			xy: vec![[0.0; 2]; 400],
			angles: (0..400)
				.map(|i| {
					if i < second {
						return angles[i] - 40f32.to_radians();
					}

					if i < second + third {
						return angles[i] - 80f32.to_radians();
					}

					angles[i]
				})
				.collect(),
			descriptors: (0..400)
				.map(|i| {
					let mut d = one[i];
					d[i % 32] ^= 1 << (i % 8);
					d
				})
				.collect(),
			levels: vec![0; 400],
		};
		println!("{second}, {third}: {} pairs", pairs(&a, &b).len());
	}
}

#[test]
fn a_thin_picture_has_no_keypoints() {
	assert!(bingo::Orb::default().detect(&[7u8; 50], 1, 50).unwrap().is_empty());
}

#[test]
fn pixels_must_fill_the_picture() {
	assert_eq!(bingo::Orb::default().detect(&[0u8; 10], 4, 3), Err(bingo::Size));
}
