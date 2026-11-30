const PROB_BITS: u32 = 8u;
const PROB_LEVELS: u32 = 256u;
const LUT_DEG3_OFFSET: u32 = 256u * 5u;
const LUT_DEG2_OFFSET: u32 = 256u * (5u + 4u);
const RNG_STRIDE: u32 = 0x9e3779b9u;

struct Uniforms {
    width: u32,
    height: u32,
    batch_frames: u32,
    chunks: u32,
    ensembles: u32,
    parity: u32,
    step_seed: u32,
    frame_offset: u32,
    side_by_side: u32,
    out_width: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> frames_packed: array<u32>;
@group(0) @binding(2) var<storage, read> q_lut: array<u32>;
@group(0) @binding(3) var<storage, read_write> spins: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_pixels: array<u32>;

fn triple32(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 17u;
    x *= 0xed5ad4bbu;
    x ^= x >> 11u;
    x *= 0xac4c1b51u;
    x ^= x >> 15u;
    x *= 0x31848babu;
    x ^= x >> 14u;
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn init_spins(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixels = u.width * u.height;
    let p_idx = gid.x;
    if p_idx >= pixels {
        return;
    }
    let c_idx = gid.y;
    let f_idx = gid.z;
    if c_idx >= u.chunks || f_idx >= u.batch_frames {
        return;
    }
    let global_frame = u.frame_offset + f_idx;
    let s_idx = ((f_idx * u.chunks + c_idx) * pixels) + p_idx;
    let seed = (p_idx * 0x9e3779b9u) ^ (c_idx * 0x85ebca6bu) ^ (global_frame * 0xc2b2ae35u) ^ u.step_seed;
    spins[s_idx] = triple32(seed);
}

fn bit_mask_u32(bit_val: u32) -> u32 {
    return 0u - (bit_val & 1u);
}

@compute @workgroup_size(16, 16, 1)
fn checkerboard_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let y = gid.y;
    if y >= u.height {
        return;
    }
    let x = gid.x * 2u + ((y + u.parity) & 1u);
    if x >= u.width {
        return;
    }

    let z = gid.z;
    let f_idx = z / u.chunks;
    if f_idx >= u.batch_frames {
        return;
    }
    let c_idx = z % u.chunks;

    let pixels = u.width * u.height;
    let p_idx = y * u.width + x;
    let base = z * pixels;

    let f_p = f_idx * pixels + p_idx;
    let pix = (frames_packed[f_p >> 2u] >> ((f_p & 3u) * 8u)) & 0xffu;

    var rng_ctr = (p_idx * 0x9e3779b9u) ^ (c_idx * 0x85ebca6bu) ^ ((u.frame_offset + f_idx) * 0xc2b2ae35u) ^ u.step_seed;

    if x > 0u && x + 1u < u.width && y > 0u && y + 1u < u.height {
        let a = spins[base + p_idx - 1u];
        let b = spins[base + p_idx + 1u];
        let c = spins[base + p_idx - u.width];
        let d = spins[base + p_idx + u.width];

        let s1 = a ^ b;
        let c1 = a & b;
        let s2 = c ^ d;
        let c2 = c & d;

        let b0 = s1 ^ s2;
        let k0 = s1 & s2;
        let t = c1 ^ c2;
        let b1 = t ^ k0;
        let b2 = (c1 & c2) | (t & k0);

        let m4 = b2;
        let m3 = b1 & b0;
        let m2 = b1 & ~b0;
        let z1 = ~(b2 | b1);
        let m1 = z1 & b0;
        let m0 = z1 & ~b0;

        let lut_base = pix * 5u;
        let q0 = q_lut[lut_base];
        let q1 = q_lut[lut_base + 1u];
        let q2 = q_lut[lut_base + 2u];
        let q3 = q_lut[lut_base + 3u];
        let q4 = q_lut[lut_base + 4u];

        var res = 0u;
        for (var bit = 0u; bit < PROB_BITS; bit = bit + 1u) {
            let r = triple32(rng_ctr);
            rng_ctr = rng_ctr + RNG_STRIDE;
            let use_or = (m0 & bit_mask_u32(q0 >> bit))
                | (m1 & bit_mask_u32(q1 >> bit))
                | (m2 & bit_mask_u32(q2 >> bit))
                | (m3 & bit_mask_u32(q3 >> bit))
                | (m4 & bit_mask_u32(q4 >> bit));
            if bit == 0u {
                res = r & use_or;
            } else {
                res = (r & res) | (use_or & (r ^ res));
            }
        }
        let p1 = (m0 & bit_mask_u32(u32(q0 >= PROB_LEVELS)))
            | (m1 & bit_mask_u32(u32(q1 >= PROB_LEVELS)))
            | (m2 & bit_mask_u32(u32(q2 >= PROB_LEVELS)))
            | (m3 & bit_mask_u32(u32(q3 >= PROB_LEVELS)))
            | (m4 & bit_mask_u32(u32(q4 >= PROB_LEVELS)));
        spins[base + p_idx] = res | p1;
    } else {
        var nbrs = array<u32, 4>(0u, 0u, 0u, 0u);
        var count = 0u;
        if x > 0u {
            nbrs[count] = spins[base + p_idx - 1u];
            count = count + 1u;
        }
        if x + 1u < u.width {
            nbrs[count] = spins[base + p_idx + 1u];
            count = count + 1u;
        }
        if y > 0u {
            nbrs[count] = spins[base + p_idx - u.width];
            count = count + 1u;
        }
        if y + 1u < u.height {
            nbrs[count] = spins[base + p_idx + u.width];
            count = count + 1u;
        }

        var masks = array<u32, 4>(0u, 0u, 0u, 0u);
        var lut_base = 0u;
        if count == 2u {
            let carry = nbrs[0] & nbrs[1];
            let s = nbrs[0] ^ nbrs[1];
            masks[0] = ~(carry | s);
            masks[1] = ~carry & s;
            masks[2] = carry;
            lut_base = LUT_DEG2_OFFSET + pix * 3u;
        } else {
            let t = nbrs[0] ^ nbrs[1];
            let s = t ^ nbrs[2];
            let carry = (nbrs[0] & nbrs[1]) | (nbrs[2] & t);
            masks[0] = ~carry & ~s;
            masks[1] = ~carry & s;
            masks[2] = carry & ~s;
            masks[3] = carry & s;
            lut_base = LUT_DEG3_OFFSET + pix * 4u;
        }

        let q0 = q_lut[lut_base];
        let q1 = q_lut[lut_base + 1u];
        let q2 = q_lut[lut_base + 2u];
        let q3 = select(0u, q_lut[lut_base + 3u], count == 3u);

        var res = 0u;
        for (var bit = 0u; bit < PROB_BITS; bit = bit + 1u) {
            let r = triple32(rng_ctr);
            rng_ctr = rng_ctr + RNG_STRIDE;
            let use_or = (masks[0] & bit_mask_u32(q0 >> bit))
                | (masks[1] & bit_mask_u32(q1 >> bit))
                | (masks[2] & bit_mask_u32(q2 >> bit))
                | (masks[3] & bit_mask_u32(q3 >> bit));
            if bit == 0u {
                res = r & use_or;
            } else {
                res = (r & res) | (use_or & (r ^ res));
            }
        }
        let p1 = (masks[0] & bit_mask_u32(u32(q0 >= PROB_LEVELS)))
            | (masks[1] & bit_mask_u32(u32(q1 >= PROB_LEVELS)))
            | (masks[2] & bit_mask_u32(u32(q2 >= PROB_LEVELS)))
            | (masks[3] & bit_mask_u32(u32(q3 >= PROB_LEVELS)));
        spins[base + p_idx] = res | p1;
    }
}

@compute @workgroup_size(16, 16, 1)
fn reduce_frames(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let f_idx = gid.z;
    if x >= u.width || y >= u.height || f_idx >= u.batch_frames {
        return;
    }

    let pixels = u.width * u.height;
    let p_idx = y * u.width + x;

    var sum = 0u;
    for (var c = 0u; c < u.chunks; c = c + 1u) {
        let rem = u.ensembles - c * 32u;
        var mask = 0xffffffffu;
        if rem < 32u {
            mask = (1u << rem) - 1u;
        }
        let word = spins[(f_idx * u.chunks + c) * pixels + p_idx];
        sum = sum + countOneBits(word & mask);
    }

    let avg = (sum * 255u + (u.ensembles / 2u)) / u.ensembles;

    if u.side_by_side != 0u {
        let first = (spins[f_idx * u.chunks * pixels + p_idx] & 1u) * 255u;
        let row_base = f_idx * (u.out_width * u.height) + y * u.out_width;
        out_pixels[row_base + x] = first;
        out_pixels[row_base + u.width + x] = avg;
    } else {
        out_pixels[f_idx * pixels + p_idx] = avg;
    }
}
