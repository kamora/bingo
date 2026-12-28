//! Bingo finds ORB keypoints in a grey picture and pairs them up between two pictures.
//!
//! It is a port of the ORB path of kornia-rs v0.2.1 (`kornia-imgproc`, Apache-2.0): the u8 detector
//! (`OrbDetector::detect_and_extract_u8`) and the descriptor matcher (`match_orb_descriptors`). On the same pixels it
//! gives the same keypoints, angles, descriptors and pairs as kornia's NEON and AVX2 builds, bit for bit, in plain
//! Rust with no dependencies. What changed is listed in NOTICE.
//!
//! ```
//! let grey = vec![0u8; 64 * 48];
//! let a = bingo::Orb::default().detect(&grey, 64, 48).unwrap();
//! let pairs = bingo::matches(&a, &a, bingo::Match::default());
//! assert!(pairs.is_empty());
//! ```

mod blur;
mod fast;
mod matcher;
mod octree;
mod orb;
mod pattern;
mod pyramid;

pub use matcher::{Match, matches};
pub use orb::{Features, Orb, Size};

/// A grey picture, one byte a pixel, row after row.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
	pub(crate) px: Vec<u8>,
	pub(crate) width: usize,
	pub(crate) height: usize,
}
