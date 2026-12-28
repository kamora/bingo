# bingo

ORB keypoints in a grey picture, and the pairs between two pictures' keypoints.

A port of the ORB path of [kornia-rs](https://github.com/kornia/kornia-rs) v0.2.1: on the same pixels it gives the
same keypoints, angles, descriptors and pairs as kornia's NEON and AVX2 builds, bit for bit, with no dependencies.

```rust
let a = bingo::Orb::default().detect(&grey, width, height)?;
let b = bingo::Orb::default().detect(&other, w, h)?;
for (i, j) in bingo::matches(&a, &b, bingo::Match::default()) {
	println!("{:?} ~ {:?}", a.xy[i], b.xy[j]);
}
```

`cargo test` compares it with kornia-rs on generated pictures.

Licensed under the Apache License 2.0, as kornia-rs is: see LICENSE and NOTICE.
