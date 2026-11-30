/// SplitMix64 generator used to seed PRNG states deterministically.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Four parallel independent WyRand 64-bit streams packed into `[u64; 4]` for
/// high-throughput 256-bit SIMD multi-spin coding.
#[derive(Clone, Debug)]
pub struct Wyrand4 {
    s: [u64; 4],
}

impl Wyrand4 {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    #[inline(always)]
    pub fn next_u64x4(&mut self) -> [u64; 4] {
        let mut out = [0u64; 4];
        for i in 0..4 {
            self.s[i] = self.s[i].wrapping_add(0xa076_1d64_78bd_642f);
            let t = (self.s[i] as u128).wrapping_mul((self.s[i] ^ 0xe703_7ed1_a0b4_28db) as u128);
            out[i] = (t as u64) ^ ((t >> 64) as u64);
        }
        out
    }
}

/// High-quality, fast 64-bit PRNG (`xoshiro256++`) used by scalar reference tests.
#[cfg(test)]
#[derive(Clone, Debug)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

#[cfg(test)]
impl Xoshiro256PlusPlus {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }
}
