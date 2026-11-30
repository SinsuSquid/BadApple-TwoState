use crate::rng::Wyrand4;

/// 256 ensemble bits packed across 4 `u64` words (auto-vectorizes to AVX2 `ymm`).
type Word4 = [u64; 4];

/// Parameters controlling the coupled 2D Ising Boltzmann lattice simulation.
///
/// Hamiltonian per frame:
///   H(sigma) = -J * sum_{<i,j>} sigma_i * sigma_j - sum_i h_i * sigma_i
/// where sigma_i in {-1, +1}, and h_i = field_strength * (2 * (pixel_i / 255) - 1).
#[derive(Clone, Copy, Debug)]
pub struct IsingParams {
    /// Temperature T (in units where k_B = 1). Critical T_c for 2D Ising (J=1, h=0) is ~2.269185.
    pub temperature: f64,
    /// Nearest-neighbor ferromagnetic coupling J.
    pub coupling: f64,
    /// External field amplitude h_0 mapped from pixel brightness [-h_0, +h_0].
    pub field_strength: f64,
    /// Number of full checkerboard Glauber/Heat-bath MCMC sweeps per ensemble.
    pub sweeps: usize,
    /// Number of independent ensembles averaged per frame.
    pub ensembles: usize,
    /// Base RNG seed for deterministic simulation.
    pub seed: u64,
    /// If true, output side-by-side: [single ensemble | N-ensemble average].
    pub side_by_side: bool,
}

/// Resolution of the stochastic binary probability decomposition (2^8 = 256 levels).
const PROB_BITS: usize = 8;
const PROB_LEVELS: usize = 1 << PROB_BITS;
const EXP_CLAMP: f64 = 60.0;

/// Computes exact Glauber / Heat-bath conditional Boltzmann probability `P(sigma_i = +1 | neighbors)`.
pub(crate) fn boltzmann_prob_up(
    pix: usize,
    n_up: usize,
    degree: usize,
    beta: f64,
    coupling: f64,
    field_strength: f64,
) -> f64 {
    let intensity = pix as f64 / 255.0;
    let h = field_strength * (2.0 * intensity - 1.0);
    let m = 2.0 * (n_up as f64) - (degree as f64);
    let exponent = -2.0 * beta * (coupling * m + h);
    if exponent > EXP_CLAMP {
        0.0
    } else if exponent < -EXP_CLAMP {
        1.0
    } else {
        1.0 / (1.0 + exponent.exp())
    }
}

#[derive(Clone, Debug)]
struct DegreeLut<const K: usize> {
    /// `bit_masks[pix][bit][n_up]` is `!0u64` if bit `bit` of quantized P(+1) is 1, else `0`.
    bit_masks: Box<[[[u64; K]; PROB_BITS]; 256]>,
    /// `p1_masks[pix][n_up]` is `!0u64` if quantized P(+1) == 256 (exact certainty 1.0).
    p1_masks: Box<[[u64; K]; 256]>,
}

impl<const K: usize> DegreeLut<K> {
    fn new(beta: f64, coupling: f64, field_strength: f64) -> Self {
        let degree = K - 1;
        let mut bit_masks = vec![[[0u64; K]; PROB_BITS]; 256];
        let mut p1_masks = vec![[0u64; K]; 256];

        for pix in 0..256 {
            for n_up in 0..K {
                let p = boltzmann_prob_up(pix, n_up, degree, beta, coupling, field_strength);
                let q = ((p * PROB_LEVELS as f64).round() as usize).min(PROB_LEVELS);
                if q == PROB_LEVELS {
                    p1_masks[pix][n_up] = !0u64;
                } else {
                    for (b, bit_row) in bit_masks[pix].iter_mut().enumerate() {
                        if ((q >> b) & 1) != 0 {
                            bit_row[n_up] = !0u64;
                        }
                    }
                }
            }
        }

        Self {
            bit_masks: bit_masks.into_boxed_slice().try_into().unwrap(),
            p1_masks: p1_masks.into_boxed_slice().try_into().unwrap(),
        }
    }
}

/// Precomputed Boltzmann conditional probability tables for interior (degree 4),
/// edge (degree 3), and corner (degree 2) lattice sites under open boundaries.
#[derive(Clone, Debug)]
pub struct BoltzmannLut {
    deg4: DegreeLut<5>,
    deg3: DegreeLut<4>,
    deg2: DegreeLut<3>,
}

impl BoltzmannLut {
    pub fn from_params(params: &IsingParams) -> Self {
        assert!(params.temperature > 0.0, "temperature must be positive");
        let beta = 1.0 / params.temperature;
        Self {
            deg4: DegreeLut::new(beta, params.coupling, params.field_strength),
            deg3: DegreeLut::new(beta, params.coupling, params.field_strength),
            deg2: DegreeLut::new(beta, params.coupling, params.field_strength),
        }
    }
}

/// Reusable per-thread buffers to eliminate heap allocations across frames.
pub struct IsingWorkspace {
    width: usize,
    height: usize,
    spins: Vec<Word4>,
    up_counts: Vec<u16>,
    first_ensemble: Vec<u8>,
}

impl IsingWorkspace {
    pub fn new(width: usize, height: usize) -> Self {
        let len = width * height;
        Self {
            width,
            height,
            spins: vec![[0u64; 4]; len],
            up_counts: vec![0u16; len],
            first_ensemble: vec![0u8; len],
        }
    }
}

/// Evaluates 256 independent Bernoulli trials in parallel using 8-bit binary decomposition.
///
/// `masks[k]` must have exactly one bit set across `k in 0..K` for each of the 256 lanes.
#[inline(always)]
fn sample_from_masks<const K: usize>(
    masks: &[Word4; K],
    bit_lut: &[[u64; K]; PROB_BITS],
    p1_lut: &[u64; K],
    rng: &mut Wyrand4,
) -> Word4 {
    let mut x = [0u64; 4];
    for (b, bit_row) in bit_lut.iter().enumerate() {
        let r = rng.next_u64x4();
        for w in 0..4 {
            let mut use_or = 0u64;
            for k in 0..K {
                use_or |= masks[k][w] & bit_row[k];
            }
            x[w] = if b == 0 {
                r[w] & use_or
            } else {
                (r[w] & x[w]) | (use_or & (r[w] ^ x[w]))
            };
        }
    }
    for w in 0..4 {
        let mut p1 = 0u64;
        for k in 0..K {
            p1 |= masks[k][w] & p1_lut[k];
        }
        x[w] |= p1;
    }
    x
}

/// Decodes 4 neighbor spin-words `(a, b, c, d)` into 5 mutually-exclusive masks
/// `[m0, m1, m2, m3, m4]` across 256 ensembles simultaneously.
#[inline(always)]
fn masks_deg4(a: Word4, b: Word4, c: Word4, d: Word4) -> [Word4; 5] {
    let mut m0 = [0u64; 4];
    let mut m1 = [0u64; 4];
    let mut m2 = [0u64; 4];
    let mut m3 = [0u64; 4];
    let mut m4 = [0u64; 4];
    for w in 0..4 {
        let s1 = a[w] ^ b[w];
        let c1 = a[w] & b[w];
        let s2 = c[w] ^ d[w];
        let c2 = c[w] & d[w];

        let b0 = s1 ^ s2;
        let k0 = s1 & s2;
        let t = c1 ^ c2;
        let b1 = t ^ k0;
        let b2 = (c1 & c2) | (t & k0);

        m4[w] = b2;
        m3[w] = b1 & b0;
        m2[w] = b1 & !b0;
        let z1 = !(b2 | b1);
        m1[w] = z1 & b0;
        m0[w] = z1 & !b0;
    }
    [m0, m1, m2, m3, m4]
}

/// Decodes 3 neighbor spin-words `(a, b, c)` into 4 mutually-exclusive masks `[m0, m1, m2, m3]`.
#[inline(always)]
fn masks_deg3(a: Word4, b: Word4, c: Word4) -> [Word4; 4] {
    let mut m0 = [0u64; 4];
    let mut m1 = [0u64; 4];
    let mut m2 = [0u64; 4];
    let mut m3 = [0u64; 4];
    for w in 0..4 {
        let t = a[w] ^ b[w];
        let s = t ^ c[w];
        let carry = (a[w] & b[w]) | (c[w] & t);
        m0[w] = !carry & !s;
        m1[w] = !carry & s;
        m2[w] = carry & !s;
        m3[w] = carry & s;
    }
    [m0, m1, m2, m3]
}

/// Decodes 2 neighbor spin-words `(a, b)` into 3 mutually-exclusive masks `[m0, m1, m2]`.
#[inline(always)]
fn masks_deg2(a: Word4, b: Word4) -> [Word4; 3] {
    let mut m0 = [0u64; 4];
    let mut m1 = [0u64; 4];
    let mut m2 = [0u64; 4];
    for w in 0..4 {
        let carry = a[w] & b[w];
        let s = a[w] ^ b[w];
        m0[w] = !(carry | s);
        m1[w] = !carry & s;
        m2[w] = carry;
    }
    [m0, m1, m2]
}

#[inline(always)]
fn update_boundary_site(
    x: usize,
    y: usize,
    dims: (usize, usize),
    pix: usize,
    spins: &mut [Word4],
    lut: &BoltzmannLut,
    rng: &mut Wyrand4,
) {
    let (width, height) = dims;
    let idx = y * width + x;
    let mut nbrs = [[0u64; 4]; 4];
    let mut count = 0usize;
    if x > 0 {
        nbrs[count] = spins[idx - 1];
        count += 1;
    }
    if x + 1 < width {
        nbrs[count] = spins[idx + 1];
        count += 1;
    }
    if y > 0 {
        nbrs[count] = spins[idx - width];
        count += 1;
    }
    if y + 1 < height {
        nbrs[count] = spins[idx + width];
        count += 1;
    }

    spins[idx] = match count {
        2 => {
            let masks = masks_deg2(nbrs[0], nbrs[1]);
            sample_from_masks(
                &masks,
                &lut.deg2.bit_masks[pix],
                &lut.deg2.p1_masks[pix],
                rng,
            )
        }
        3 => {
            let masks = masks_deg3(nbrs[0], nbrs[1], nbrs[2]);
            sample_from_masks(
                &masks,
                &lut.deg3.bit_masks[pix],
                &lut.deg3.p1_masks[pix],
                rng,
            )
        }
        4 => {
            let masks = masks_deg4(nbrs[0], nbrs[1], nbrs[2], nbrs[3]);
            sample_from_masks(
                &masks,
                &lut.deg4.bit_masks[pix],
                &lut.deg4.p1_masks[pix],
                rng,
            )
        }
        _ => unreachable!("lattice dimensions must be at least 2x2"),
    };
}

/// Runs one checkerboard half-sweep (`parity` 0 = even sites, 1 = odd sites) across all 256
/// ensembles packed in `spins`.
fn checkerboard_half_sweep(
    frame: &[u8],
    width: usize,
    height: usize,
    parity: usize,
    spins: &mut [Word4],
    lut: &BoltzmannLut,
    rng: &mut Wyrand4,
) {
    // Top row (y = 0)
    let mut x = parity & 1;
    while x < width {
        update_boundary_site(x, 0, (width, height), frame[x] as usize, spins, lut, rng);
        x += 2;
    }

    // Interior rows (1..height-1)
    for y in 1..height.saturating_sub(1) {
        let row_off = y * width;

        // Left border (x = 0)
        if (y & 1) == parity {
            update_boundary_site(
                0,
                y,
                (width, height),
                frame[row_off] as usize,
                spins,
                lut,
                rng,
            );
        }

        // Branchless interior (1..width-1)
        let mut x = 1 + ((1 + y + parity) & 1);
        let x_end = width - 1;
        while x < x_end {
            let idx = row_off + x;
            let masks = masks_deg4(
                spins[idx - 1],
                spins[idx + 1],
                spins[idx - width],
                spins[idx + width],
            );
            let pix = frame[idx] as usize;
            spins[idx] = sample_from_masks(
                &masks,
                &lut.deg4.bit_masks[pix],
                &lut.deg4.p1_masks[pix],
                rng,
            );
            x += 2;
        }

        // Right border (x = width - 1)
        if width > 1 && (((width - 1 + y) & 1) == parity) {
            let rx = width - 1;
            update_boundary_site(
                rx,
                y,
                (width, height),
                frame[row_off + rx] as usize,
                spins,
                lut,
                rng,
            );
        }
    }

    // Bottom row (y = height - 1)
    if height > 1 {
        let by = height - 1;
        let row_off = by * width;
        let mut x = (by ^ parity) & 1;
        while x < width {
            update_boundary_site(
                x,
                by,
                (width, height),
                frame[row_off + x] as usize,
                spins,
                lut,
                rng,
            );
            x += 2;
        }
    }
}

/// Simulates `params.ensembles` independent 2D Ising Boltzmann systems for `frame`,
/// averages the resulting spin states into `[0..=255]`, and writes the output image into `out`.
pub fn simulate_frame(
    frame_idx: usize,
    frame: &[u8],
    params: &IsingParams,
    lut: &BoltzmannLut,
    ws: &mut IsingWorkspace,
    out: &mut [u8],
) {
    let width = ws.width;
    let height = ws.height;
    let len = width * height;
    assert!(width >= 2 && height >= 2, "frame must be at least 2x2");
    assert_eq!(frame.len(), len);
    let expected_out = if params.side_by_side { len * 2 } else { len };
    assert_eq!(out.len(), expected_out);

    ws.up_counts.fill(0);

    let chunks = params.ensembles.div_ceil(256);
    let frame_seed = params.seed ^ (frame_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);

    for chunk_idx in 0..chunks {
        let chunk_seed = frame_seed ^ (chunk_idx as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut rng = Wyrand4::from_seed(chunk_seed);

        // Initialize all 256 ensembles in an infinite-temperature random microstate (50/50).
        for s in ws.spins.iter_mut() {
            *s = rng.next_u64x4();
        }

        // Run coupled 2D Ising checkerboard Glauber MCMC sweeps.
        for _ in 0..params.sweeps {
            checkerboard_half_sweep(frame, width, height, 0, &mut ws.spins, lut, &mut rng);
            checkerboard_half_sweep(frame, width, height, 1, &mut ws.spins, lut, &mut rng);
        }

        if params.side_by_side && chunk_idx == 0 {
            for (dst, &word) in ws.first_ensemble.iter_mut().zip(ws.spins.iter()) {
                *dst = if (word[0] & 1) != 0 { 255 } else { 0 };
            }
        }

        let remaining = params.ensembles - chunk_idx * 256;
        let mut active_mask = [0u64; 4];
        for (w, mask) in active_mask.iter_mut().enumerate() {
            let lane_rem = remaining.saturating_sub(w * 64);
            *mask = if lane_rem >= 64 {
                !0u64
            } else if lane_rem == 0 {
                0
            } else {
                (1u64 << lane_rem) - 1
            };
        }

        for (count, &word) in ws.up_counts.iter_mut().zip(ws.spins.iter()) {
            let mut sum = 0u32;
            for w in 0..4 {
                sum += (word[w] & active_mask[w]).count_ones();
            }
            *count += sum as u16;
        }
    }

    let n = params.ensembles as u32;
    let half_n = n / 2;

    if params.side_by_side {
        for y in 0..height {
            let src_row = y * width;
            let dst_row = y * (width * 2);
            out[dst_row..dst_row + width]
                .copy_from_slice(&ws.first_ensemble[src_row..src_row + width]);
            for x in 0..width {
                let c = ws.up_counts[src_row + x] as u32;
                out[dst_row + width + x] = ((c * 255 + half_n) / n) as u8;
            }
        }
    } else {
        for (dst, &c) in out.iter_mut().zip(ws.up_counts.iter()) {
            *dst = (((c as u32) * 255 + half_n) / n) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xoshiro256PlusPlus;

    /// Direct scalar f64 reference implementation for verifying the bit-packed MSC solver.
    fn simulate_frame_scalar_reference(
        frame: &[u8],
        width: usize,
        height: usize,
        params: &IsingParams,
    ) -> Vec<f64> {
        let len = width * height;
        let beta = 1.0 / params.temperature;
        let mut rng = Xoshiro256PlusPlus::from_seed(params.seed ^ 0x1234_5678_9abc_def0);
        let mut spins = vec![0i8; len];
        let mut sums = vec![0u32; len];

        for _ in 0..params.ensembles {
            for s in spins.iter_mut() {
                *s = if (rng.next_u64() & 1) != 0 { 1 } else { -1 };
            }
            for _ in 0..params.sweeps {
                for parity in 0..2 {
                    for y in 0..height {
                        for x in 0..width {
                            if ((x + y) & 1) != parity {
                                continue;
                            }
                            let idx = y * width + x;
                            let mut nbr_sum = 0i32;
                            if x > 0 {
                                nbr_sum += spins[idx - 1] as i32;
                            }
                            if x + 1 < width {
                                nbr_sum += spins[idx + 1] as i32;
                            }
                            if y > 0 {
                                nbr_sum += spins[idx - width] as i32;
                            }
                            if y + 1 < height {
                                nbr_sum += spins[idx + width] as i32;
                            }
                            let intensity = frame[idx] as f64 / 255.0;
                            let h = params.field_strength * (2.0 * intensity - 1.0);
                            let p = 1.0
                                / (1.0
                                    + (-2.0 * beta * (params.coupling * (nbr_sum as f64) + h))
                                        .exp());
                            let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                            spins[idx] = if u < p { 1 } else { -1 };
                        }
                    }
                }
            }
            for (sum, &s) in sums.iter_mut().zip(spins.iter()) {
                if s > 0 {
                    *sum += 1;
                }
            }
        }

        sums.into_iter()
            .map(|c| c as f64 / params.ensembles as f64)
            .collect()
    }

    #[test]
    fn test_zero_coupling_exact_boltzmann_analytic() {
        let width = 16;
        let height = 16;
        let mut frame = vec![0u8; width * height];
        for (i, px) in frame.iter_mut().enumerate() {
            *px = ((i * 17) % 256) as u8;
        }

        let params = IsingParams {
            temperature: 2.0,
            coupling: 0.0,
            field_strength: 1.5,
            sweeps: 2,
            ensembles: 4000,
            seed: 777,
            side_by_side: false,
        };
        let lut = BoltzmannLut::from_params(&params);
        let mut ws = IsingWorkspace::new(width, height);
        let mut out = vec![0u8; width * height];
        simulate_frame(0, &frame, &params, &lut, &mut ws, &mut out);

        let beta = 1.0 / params.temperature;
        let mut max_err = 0.0f64;
        for (idx, &pix) in frame.iter().enumerate() {
            let intensity = pix as f64 / 255.0;
            let h = params.field_strength * (2.0 * intensity - 1.0);
            let p_exact = 1.0 / (1.0 + (-2.0 * beta * h).exp());
            let p_emp = ws.up_counts[idx] as f64 / params.ensembles as f64;
            let err = (p_emp - p_exact).abs();
            max_err = max_err.max(err);
            assert!(
                err < 0.04,
                "idx={idx} pix={pix}: p_emp={p_emp:.4} vs p_exact={p_exact:.4}"
            );
        }
        assert!(max_err < 0.04);
    }

    #[test]
    fn test_msc_matches_scalar_coupled_ising_boltzmann() {
        let width = 12;
        let height = 10;
        let mut frame = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                frame[y * width + x] = if x + y < 10 { 230 } else { 25 };
            }
        }

        let params = IsingParams {
            temperature: 2.35,
            coupling: 1.0,
            field_strength: 1.1,
            sweeps: 20,
            ensembles: 2000,
            seed: 99,
            side_by_side: false,
        };

        let lut = BoltzmannLut::from_params(&params);
        let mut ws = IsingWorkspace::new(width, height);
        let mut out = vec![0u8; width * height];
        simulate_frame(0, &frame, &params, &lut, &mut ws, &mut out);

        let ref_probs = simulate_frame_scalar_reference(&frame, width, height, &params);

        let mut max_diff = 0.0f64;
        for idx in 0..width * height {
            let msc_prob = ws.up_counts[idx] as f64 / params.ensembles as f64;
            let diff = (msc_prob - ref_probs[idx]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < 0.075,
                "pixel {idx} diverged: msc={msc_prob:.4}, scalar={:.4}",
                ref_probs[idx]
            );
        }
        assert!(max_diff < 0.075);
    }

    #[test]
    fn test_high_temperature_symmetric_limit() {
        let width = 8;
        let height = 8;
        let frame = vec![128u8; width * height];
        let params = IsingParams {
            temperature: 1000.0,
            coupling: 1.0,
            field_strength: 1.0,
            sweeps: 4,
            ensembles: 1000,
            seed: 1234,
            side_by_side: false,
        };
        let lut = BoltzmannLut::from_params(&params);
        let mut ws = IsingWorkspace::new(width, height);
        let mut out = vec![0u8; width * height];
        simulate_frame(3, &frame, &params, &lut, &mut ws, &mut out);

        let mean_p: f64 = ws
            .up_counts
            .iter()
            .map(|&c| c as f64 / params.ensembles as f64)
            .sum::<f64>()
            / (width * height) as f64;
        assert!(
            (mean_p - 0.5).abs() < 0.01,
            "expected ~0.5 at T=1000, got {mean_p}"
        );
    }

    #[test]
    fn test_side_by_side_dimensions_and_non_multiple_of_256_ensembles() {
        let width = 6;
        let height = 4;
        let frame = vec![255u8; width * height];
        let params = IsingParams {
            temperature: 0.5,
            coupling: 1.0,
            field_strength: 2.0,
            sweeps: 6,
            ensembles: 1000,
            seed: 55,
            side_by_side: true,
        };
        let lut = BoltzmannLut::from_params(&params);
        let mut ws = IsingWorkspace::new(width, height);
        let mut out = vec![0u8; width * 2 * height];
        simulate_frame(0, &frame, &params, &lut, &mut ws, &mut out);

        for y in 0..height {
            for x in 0..width {
                let left = out[y * (2 * width) + x];
                assert!(left == 0 || left == 255);
                let right = out[y * (2 * width) + width + x];
                assert!(right >= 245, "expected high brightness, got {right}");
            }
        }
    }
}
