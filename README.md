# traktorec-deeprhythm-engine

[DeepRhythm](https://github.com/bleugreen/deeprhythm) BPM engine plugin for [TraktoreC](https://github.com/troshab/traktorec).

Provides the highest-accuracy BPM detection engine (96%) using a CNN model with HCQM (Harmonic Constant-Q Modulation) features. Supports CUDA GPU acceleration.

## Installation

```bash
pip install traktorec-deeprhythm-engine
```

TraktoreC automatically discovers this plugin via entry points - no additional configuration needed.

## Requirements

- [TraktoreC](https://github.com/troshab/traktorec) >= 1.0.0
- PyTorch >= 2.0 (CUDA optional, for GPU acceleration)

## License

AGPL-3.0 (inherited from the [deeprhythm](https://github.com/bleugreen/deeprhythm) dependency).

This plugin is licensed separately from TraktoreC (MIT). Installing this plugin does not change the license of TraktoreC itself.
