# Changelog

## [Unreleased]

## [v0.1.2] (2026-12-24)

### Added

- `dvx.torch.voxelize` accepts `seed` and `seed_grad` parameters passed to the Monte Carlo integrator, making results reproducible (the low-level C++ functions now also accept a seed).
- Importing a debug build prints a performance warning.
- `dvx_ext` stubs for autocompletion.

### Changed

- The bandsaw demo notebook more closely matches the paper visualizations.
- The `dvx_ext` functions no longer convert output arrays implicitly. Previously, outputs could be written to a temporary copy and be lost. Arrays with unsuitable memory layouts or data types are now rejected.
- The filter radius is now an optional parameter for the `dvx_ext` Monte Carlo functions, falling back to a default of half the voxel size.

### Fixed

- The truncated Gaussian filter now uses the correct fall-off and normalization (remains only accessible through the C++ API).

### Removed

- `dvx.half_voxel_size` and the `dvx.common` module are now internal.

## [v0.1.1] (2026-07-20)

### Fixed

- Include `dvx` Python package in the released wheel.

## [v0.1.0] (2026-07-20)

Initial release.

- Differentiable voxelization of closed 2D polygons and 3D triangle meshes on the CPU (closed-form and Monte Carlo integration).
- PyTorch interface (`dvx.torch.voxelize`) with vertex gradients.

[Unreleased]: https://github.com/mworchel/differentiable-voxelization/compare/v0.1.2...HEAD
[v0.1.2]: https://github.com/mworchel/differentiable-voxelization/compare/v0.1.1...v0.1.2
[v0.1.1]: https://github.com/mworchel/differentiable-voxelization/compare/v0.1.0...v0.1.1
[v0.1.0]: https://github.com/mworchel/differentiable-voxelization/releases/tag/v0.1.0
