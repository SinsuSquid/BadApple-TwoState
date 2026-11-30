# BadApple-TwoState

Renders *Bad Apple!!* in Rust by simulating every video frame as a **coupled 2D Ising Boltzmann lattice** averaged over $N$ independent Monte Carlo ensembles per frame — accelerated via a pure-Rust **`wgpu` Vulkan/DX12/Metal compute shader** and a **256-bit SIMD CPU** fallback.

![Bad Apple!! 2D Ising Boltzmann Preview (00:05 - 00:10)](assets/badapple_boltzmann4.gif)

**Full Render ($N = 4$ ensembles, 480×360 @ 30fps):** [Watch on YouTube](https://youtu.be/lS44v1ciCcY)

## Physical Details

### 1. Lattice & Two-State Hamiltonian
Each $W \times H$ frame is treated as a 2D square lattice $\Lambda = \{0,\dots,W-1\} \times \{0,\dots,H-1\}$ with **open (free) boundary conditions** (no wrap-around across frame borders). Consequently, the coordination number $z_i = |\partial i|$ is $4$ in the interior, $3$ along edges, and $2$ at the four corners.

Each site $i \in \Lambda$ holds a two-state Ising spin $\sigma_i \in \{-1, +1\}$ (stored in multi-spin bit-packed form as $s_i = (\sigma_i + 1)/2 \in \{0, 1\}$). The source frame's 8-bit luminance $p_i \in \{0, \dots, 255\}$ ($I_i = p_i / 255 \in [0, 1]$) maps linearly to a local external magnetic field:

$$h_i = h_0 (2 I_i - 1) \in [-h_0, +h_0]$$

The system energy is given by the nearest-neighbor ferromagnetic 2D Ising Hamiltonian:

$$\mathcal{H}(\{\sigma\}) = -J \sum_{\langle i, j \rangle} \sigma_i \sigma_j - \sum_{i \in \Lambda} h_i \sigma_i$$

At inverse temperature $\beta = 1/T$ ($k_B \equiv 1$), microstates follow the canonical Boltzmann distribution:

$$P(\{\sigma\}) = \frac{1}{Z} \exp\!\left(-\beta \mathcal{H}(\{\sigma\})\right), \qquad Z = \sum_{\{\sigma\} \in \{-1,+1\}^{|\Lambda|}} e^{-\beta \mathcal{H}(\{\sigma\})}$$

### 2. Critical Scale & Operating Regimes
For the zero-field 2D square-lattice Ising model ($h_0 = 0$), Onsager's exact critical temperature is:

$$\frac{T_c}{J} = \frac{2}{\ln(1 + \sqrt{2})} \approx 2.269185$$

- **Boundary rounding & correlation length ($\xi$)**: Ferromagnetic coupling $J > 0$ creates an energy penalty $2J$ per misaligned bond, introducing effective surface tension along black/white silhouette boundaries and boosting susceptibility $\chi = \partial m / \partial h$ near gray transitions and $T \approx T_c$.
- **Published $N=4$ preset** ($T = 2.55, J = 1.0, h_0 = 0.75$): Sits at $T / T_c \approx 1.124$ with moderate external field, keeping multi-pixel Ising spin correlations active while letting finite-ensemble sampling fluctuations remain visibly expressive.

### 3. Checkerboard Glauber / Heat-Bath MCMC
Because $\Lambda$ is bipartite, sites split into even $\left((x+y) \bmod 2 = 0\right)$ and odd $\left((x+y) \bmod 2 = 1\right)$ sublattices. Updating all spins in one parity sublattice in parallel preserves **exact detailed balance**, since no two simultaneously updated spins are neighbors.

Given the neighbor spin sum $M_i = \sum_{j \in \partial i} \sigma_j = 2n_{\uparrow,i} - z_i$ (where $n_{\uparrow,i} \in \{0,\dots,z_i\}$ is the number of $+1$ neighbors), the conditional Boltzmann (heat-bath / Glauber) probability of spin $\sigma_i$ is:

$$P(\sigma_i' = +1 \mid \sigma_{\partial i}) = \frac{e^{\beta(J M_i + h_i)}}{e^{\beta(J M_i + h_i)} + e^{-\beta(J M_i + h_i)}} = \frac{1}{1 + \exp\!\left[-2\beta\left(J M_i + h_i\right)\right]}$$

Each ensemble initializes independently in an infinite-temperature ($T = \infty$) uniform random microstate ($P(\sigma_i = +1) = \tfrac{1}{2}$) and evolves for $S$ full checkerboard sweeps (`--sweeps`, default `16`).

### 4. Multi-Spin Coding via Stochastic Binary Decomposition
To evaluate dozens or hundreds of ensembles per instruction without floating-point branching, $P(\sigma_i' = +1 \mid \sigma_{\partial i})$ is quantized to $2^8 = 256$ levels, $q = \operatorname{round}(256\,P) \in \{0,\dots,256\}$. For $q < 256$ with binary expansion $q = \sum_{b=0}^{7} c_b 2^b$ ($c_b \in \{0,1\}$), feeding 8 independent fair random bit-words $r_0, \dots, r_7$ into:

$$x_0 = 0, \qquad x_{b+1} = \begin{cases} r_b \lor x_b & \text{if } c_b = 1 \\ r_b \land x_b & \text{if } c_b = 0 \end{cases}$$

yields $\Pr(x_8 = 1) = q / 256$ independently in every bit lane ($q = 256$ sets all bits to `1`). Four-neighbor counts $n_{\uparrow,i}$ are decoded across all packed lanes via branchless bitwise half/full adders (`masks_deg4`, `masks_deg3`, `masks_deg2`).

### 5. Ensemble Averaging & Finite-$N$ Fluctuations
Averaging $N$ independent ensembles $\{\sigma^{(1)}, \dots, \sigma^{(N)}\}$ yields the local magnetization and output pixel intensity:

$$\langle \sigma_i \rangle_N = \frac{1}{N} \sum_{k=1}^{N} \sigma_i^{(k)}, \qquad \hat{I}_i = \frac{\langle \sigma_i \rangle_N + 1}{2} = \frac{1}{N} \sum_{k=1}^{N} s_i^{(k)} \in [0, 1]$$

By the Central Limit Theorem, the pixel-wise standard error scales as $\sigma_{\hat{I}_i} = \sqrt{p_i(1 - p_i)/N}$:
- At **$N = 1000$**, $\sigma_{\hat{I}} \le 0.0158$ ($\lesssim 4$ gray levels out of $255$), converging closely to the smooth deterministic Boltzmann expectation $\langle \sigma_i \rangle$.
- At **$N = 4$**, $\hat{I}_i$ quantizes to $\{0, \tfrac{1}{4}, \tfrac{2}{4}, \tfrac{3}{4}, 1\}$ with $\sigma_{\hat{I}} \le 0.25$, exposing discrete finite-ensemble statistical noise and spatially correlated 2D Ising spin domains.

## Performance Architecture

- **GPU Vulkan/DX12/Metal Compute (`src/gpu.rs`, `src/ising.wgsl`)**: `wgpu` compute pipeline packing 32 ensembles per `u32` word (`countOneBits` + `triple32` PRNG), selected automatically via `--backend auto` (or explicitly via `--backend gpu`). Achieves **~240 fps** (`480×360`, $N=4$, `16` sweeps) and **~15 fps / 41 G spin-updates/s** ($N=1000$, `16` sweeps) on an integrated AMD Radeon 660M/680M (RADV REMBRANDT).
- **256-bit SIMD Multi-Spin Coding CPU Fallback (`src/ising.rs`)**: Packs 256 ensembles per lattice site (`[u64; 4]`) using bitwise neighbor adders, 8-bit stochastic binary probability decomposition, and `rayon` parallel batch processing (`--backend cpu`).
- **Parallel Streaming Video Pipeline (`src/video.rs`)**: Decodes raw grayscale frames via `ffmpeg` and encodes the output MP4 with the original audio stream preserved.

## Usage

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Published N=4 crunchy 2D Ising domain edition (~27s for full 6,572 frames on GPU)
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
