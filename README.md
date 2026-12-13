# Lyric-Genomic Fractal Modular Suite (v4.0.0)

**Cross-domain fractal analysis and sonification between song lyrics and genomic sequences.**

This package turns the theoretical Lyric-CGR framework into a runnable modular Python suite.

## Overview

Two primary functions:

1. **`phonetic_frame_filter(dna_sequence, lyric_text, stress_pattern=None)`**  
   Maps metric phonetic stress waves onto **three concurrent genomic reading frames**, applying open-reading-frame (ORF) start/stop triggers (`ATG` / `TAA|TAG|TGA`). Returns per-frame retention rates, gated events, and MIDI-style parameters (pitch, velocity). Active ORFs receive an octave boost.

2. **`text_embedding_cgr_boxcount(text_corpus, dna_sequence, grid_resolutions=...)`**  
   Projects both DNA and text into 2-D Chaos Game Representation (CGR) space, then computes multi-scale **box-counting fractal dimensions** ($D$) and **DFA Hurst exponents** ($H$).

## Directory Structure

```
lyric-genomic-suite/
├── modules/
│   └── lyric_genomic_fractal_suite.py   # Core module + embedded tests
├── plots/
│   └── lyric_genomic_suite_dashboard.png
├── docs/                               # Reserved for extended notes
├── README.md
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run the self-contained test suite + generate dashboard
python3 modules/lyric_genomic_fractal_suite.py
```

## Requirements

- Python ≥ 3.9
- `numpy`
- `matplotlib`

## Related

- Theoretical predecessor (v3 docs + example matrix): [lyric-cgr-theoretical-suite](https://github.com/NewTerrapine/lyric-cgr-theoretical-suite)
- Changelog (v3 → v4) available in the companion Notion workspace

## License

MIT — see [LICENSE](LICENSE).
