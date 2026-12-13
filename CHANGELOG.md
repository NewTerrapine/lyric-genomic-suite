# Changelog

## [4.0.0] — 2026-12-13

### Added
- First executable modular release of the Lyric-Genomic Fractal Suite.
- `phonetic_frame_filter()` — phonetic stress → 3 concurrent reading frames with ORF gating and MIDI parameter mapping.
- `text_embedding_cgr_boxcount()` — dual CGR (DNA + text), box-counting fractal dimension $D$, and DFA Hurst exponents $H$.
- Self-contained `run_suite_tests()` that produces a publication dashboard.
- Dashboard plot: frame retention rates + multi-scale box-counting scaling.

### Changed
- Evolved from pure theoretical specification (v3) into runnable code.
- Static example CSV matrix replaced by dynamic event generation.

### Notes
- No public API existed before this release; this is the baseline.
