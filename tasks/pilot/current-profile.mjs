// An intentionally strict release identity, not the identity of the authoring intermediates.
// Replace only when an independent ordinary-loader audit accepts a new character asset.
export const current = Object.freeze({
  role:'Pilot', sha256:'5877e769d1076a9550120c40a9c3e479d13d406f0cda8a9ba478f32874e7073c', bytes:23122308,
  // A second exact known-good byte identity was reproduced twice from the
  // same original role on Linux arm64 (Node 22.22.1), then matched bit-for-bit
  // after relocation. No arbitrary platform fallback is permitted.
  approvedVariants:Object.freeze([Object.freeze({platform:'linux/arm64 Node 22.22.1',sha256:'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede',bytes:23118640})]),
  meshes:34, clips:29, channels:1171,
});
