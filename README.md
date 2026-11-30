# BadApple-TwoState

Renders *Bad Apple!!* in Rust by simulating every video frame as a **coupled 2D Ising Boltzmann lattice** averaged over $N$ independent Monte Carlo ensembles per frame — accelerated via a pure-Rust **`wgpu` Vulkan/DX12/Metal compute shader** and a **256-bit SIMD CPU** fallback.

## Physics Model

Each pixel $i$ carries a two-state spin $\sigma_i \in \{-1, +1\}$ governed by the nearest-neighbor ferromagnetic Ising Hamiltonian with a spatially varying external field $h_i$ derived from the source frame's luminance $I_i \in [0, 1]$:

$$\mathcal{H}(\{\sigma\}) = -J \sum_{\langle i, j \rangle} \sigma_i \sigma_j - \sum_i h_i \sigma_i, \qquad h_i = h_0 (2 I_i - 1)$$

At temperature $T$ ($\beta = 1/T$), checkerboard Glauber/Heat-bath MCMC sweeps update every spin from its exact conditional Boltzmann probability:

$$P(\sigma_i = +1 \mid \sigma_{\partial i}) = \frac{1}{1 + \exp\!\left[-2\beta \left(J \sum_{j \in \partial i} \sigma_j + h_i\right)\right]}$$

For each frame, $N$ independent ensembles start from infinite-temperature random microstates, equilibrate under open boundary conditions, and are averaged into the output pixel intensity $\hat{I}_i = \frac{1}{2}\left(\langle \sigma_i \rangle_N + 1\right)$.

## Performance Architecture

- **GPU Vulkan/DX12/Metal Compute (`src/gpu.rs`, `src/ising.wgsl`)**: `wgpu` compute pipeline packing 32 ensembles per `u32` word (`countOneBits` + `triple32` PRNG), selected automatically via `--backend auto` (or explicitly via `--backend gpu`). Achieves **~240 fps** (`480×360`, $N=4$, `16` sweeps) and **~15 fps / 41 G spin-updates/s** ($N=1000$, `16` sweeps) on an integrated AMD Radeon 660M/680M (RADV REMBRANDT).
- **256-bit SIMD Multi-Spin Coding CPU Fallback (`src/ising.rs`)**: Packs 256 ensembles per lattice site (`[u64; 4]`) using bitwise 4-neighbor adders, 8-bit stochastic binary probability decomposition, and `rayon` parallel batch processing (`--backend cpu`).
- **Parallel Streaming Video Pipeline (`src/video.rs`)**: Decodes raw grayscale frames via `ffmpeg` and encodes the output MP4 with the original audio stream preserved.

## Usage

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Recommended N=4 crunchy 2D Ising domain edition (~27s for full 6,572 frames on GPU)
./target/release/badapple-twostate \
  --input BadApple.mp4 \
  --output BadApple_Boltzmann4.mp4 \
  --backend gpu \
  --ensembles 4 \
  --temperature 2.55 \
  --coupling 1.0 \
  --field 0.75 \
  --sweeps 16

# N=1000 high-ensemble Boltzmann expectation
./target/release/badapple-twostate \
  --input BadApple.mp4 \
  --output BadApple_Boltzmann1000.mp4 \
  --ensembles 1000
```

Optional comparison mode (`--side-by-side`) renders a single thermal realization on the left and the $N$-ensemble Boltzmann average on the right.

## Verification

```bash
cargo clippy -- -D warnings
cargo test
```
