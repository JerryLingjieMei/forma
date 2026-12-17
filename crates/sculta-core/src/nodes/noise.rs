//! The Noise and White Noise textures as Geometry Nodes fields, ported from Blender's `BLI_noise`
//! (`noise.cc`: Jenkins lookup3 hashes, Perlin noise in one to four dimensions, its fractal modes
//! and distortion) in float32 and compared with Blender 5.2 dumps (`tests/gn_nodes.rs`).

type P = [f32; 4];

fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

fn bit_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= rot(*c, 16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rot(*a, 19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rot(*b, 4);
    *b = b.wrapping_add(*a);
}

fn bit_final(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 14));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 11));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 25));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 16));
    *a ^= *c;
    *a = a.wrapping_sub(rot(*c, 4));
    *b ^= *a;
    *b = b.wrapping_sub(rot(*a, 14));
    *c ^= *b;
    *c = c.wrapping_sub(rot(*b, 24));
}

/// `noise::hash` of one to four integers.
pub(super) fn hash(k: &[u32]) -> u32 {
    let n = k.len() as u32;
    let seed = 0xdeadbeefu32.wrapping_add(n << 2).wrapping_add(13);
    let (mut a, mut b, mut c) = (seed, seed, seed);
    match k {
        [x] => a = a.wrapping_add(*x),
        [x, y] => {
            b = b.wrapping_add(*y);
            a = a.wrapping_add(*x);
        }
        [x, y, z] => {
            c = c.wrapping_add(*z);
            b = b.wrapping_add(*y);
            a = a.wrapping_add(*x);
        }
        [x, y, z, w] => {
            a = a.wrapping_add(*x);
            b = b.wrapping_add(*y);
            c = c.wrapping_add(*z);
            bit_mix(&mut a, &mut b, &mut c);
            a = a.wrapping_add(*w);
        }
        _ => unreachable!("hash of one to four integers"),
    }
    bit_final(&mut a, &mut b, &mut c);
    c
}

pub(super) fn hash_float(k: &[f32]) -> u32 {
    let bits: Vec<u32> = k.iter().map(|x| x.to_bits()).collect();
    hash(&bits)
}

pub(super) fn uint_to_float_01(k: u32) -> f32 {
    k as f32 / 0xFFFF_FFFFu32 as f32
}

pub(super) fn hash_float_to_float(k: &[f32]) -> f32 {
    uint_to_float_01(hash_float(k))
}

/// `hash_float_to_float3` of one to four floats.
pub(super) fn hash_float_to_float3(k: &[f32]) -> [f32; 3] {
    let n = k.len();
    let with = |extra: &[f32]| hash_float_to_float(&[k, extra].concat());
    debug_assert!((1..=3).contains(&n));
    [hash_float_to_float(k), with(&[1.0]), with(&[2.0])]
}

pub(super) fn hash_float_to_float3_4(k: [f32; 4]) -> [f32; 3] {
    [hash_float_to_float(&k), hash_float_to_float(&[k[2], k[0], k[3], k[1]]), hash_float_to_float(&[k[3], k[2], k[1], k[0]])]
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn negate_if(value: f32, condition: u32) -> f32 {
    if condition != 0 { -value } else { value }
}

fn select(condition: bool, t: f32, f: f32) -> f32 {
    let c = condition as u8 as f32;
    c * t + (1.0 - c) * f
}

fn grad(dim: usize, h: u32, p: &[f32]) -> f32 {
    match dim {
        1 => {
            let h = h & 15;
            let g = (1 + (h & 7)) as f32;
            negate_if(g, h & 8) * p[0]
        }
        2 => {
            let h = h & 7;
            let u = select(h < 4, p[0], p[1]);
            let v = 2.0 * select(h < 4, p[1], p[0]);
            negate_if(u, h & 1) + negate_if(v, h & 2)
        }
        3 => {
            let h = h & 15;
            let u = select(h < 8, p[0], p[1]);
            let vt = select((h & 13) == 12, p[0], p[2]);
            let v = select(h < 4, p[1], vt);
            negate_if(u, h & 1) + negate_if(v, h & 2)
        }
        _ => {
            let h = h & 31;
            let u = select(h < 24, p[0], p[1]);
            let v = select(h < 16, p[1], p[2]);
            let s = select(h < 8, p[2], p[3]);
            negate_if(u, h & 1) + negate_if(v, h & 2) + negate_if(s, h & 4)
        }
    }
}

fn floor_to_int(x: f32) -> i32 {
    let i = x as i32;
    i - (x < i as f32) as i32
}

fn lerp(a: f32, b: f32, x: f32) -> f32 {
    (1.0 - x) * a + x * b
}

/// `perlin_noise` of the first `dim` components of `p`.
fn perlin_noise(dim: usize, p: P) -> f32 {
    let cells: Vec<i32> = (0..dim).map(|k| floor_to_int(p[k])).collect();
    let frac: Vec<f32> = (0..dim).map(|k| p[k] - cells[k] as f32).collect();
    let u: Vec<f32> = frac.iter().map(|f| fade(*f)).collect();
    // corner `c` (bit k set: the upper cell along axis k): its hashed gradient against the offset to it
    let corner = |c: usize| {
        let keys: Vec<u32> = (0..dim).map(|k| (cells[k] + (c >> k & 1) as i32) as u32).collect();
        let offset: Vec<f32> = (0..dim).map(|k| if c >> k & 1 == 1 { frac[k] - 1.0 } else { frac[k] }).collect();
        grad(dim, hash(&keys), &offset)
    };
    match dim {
        1 => lerp(corner(0), corner(1), u[0]),
        2 => {
            let (x, y) = (u[0], u[1]);
            let x1 = 1.0 - x;
            (1.0 - y) * (corner(0) * x1 + corner(1) * x) + y * (corner(2) * x1 + corner(3) * x)
        }
        3 => tri(&corner, 0, u[0], u[1], u[2]),
        _ => lerp(tri(&corner, 0, u[0], u[1], u[2]), tri(&corner, 8, u[0], u[1], u[2]), u[3]),
    }
}

fn tri(corner: &impl Fn(usize) -> f32, at: usize, x: f32, y: f32, z: f32) -> f32 {
    let (x1, y1, z1) = (1.0 - x, 1.0 - y, 1.0 - z);
    let v: Vec<f32> = (0..8).map(|c| corner(at + c)).collect();
    z1 * (y1 * (v[0] * x1 + v[1] * x) + y * (v[2] * x1 + v[3] * x)) + z * (y1 * (v[4] * x1 + v[5] * x) + y * (v[6] * x1 + v[7] * x))
}

fn precision_correction(x: f32) -> f32 {
    let correction = 0.5 * (x.abs() >= 1_000_000.0) as u8 as f32;
    x % 100_000.0 + correction
}

fn perlin_scale(dim: usize) -> f32 {
    [0.2500, 0.6616, 0.9820, 0.8344][dim - 1]
}

fn map(dim: usize, p: P, g: impl Fn(f32) -> f32) -> P {
    let mut out = p;
    for k in 0..dim {
        out[k] = g(p[k]);
    }
    out
}

fn perlin_signed(dim: usize, p: P) -> f32 {
    perlin_noise(dim, map(dim, p, precision_correction)) * perlin_scale(dim)
}

fn scaled(dim: usize, p: P, s: f32) -> P {
    map(dim, p, |x| s * x)
}

fn add(dim: usize, p: P, q: P) -> P {
    let mut out = p;
    for k in 0..dim {
        out[k] = p[k] + q[k];
    }
    out
}

pub struct Noise {
    pub dim: usize,
    pub kind: String,
    pub normalize: bool,
    pub scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub offset: f32,
    pub gain: f32,
    pub distortion: f32,
}

fn fbm(dim: usize, p: P, detail: f32, roughness: f32, lacunarity: f32, normalize: bool) -> f32 {
    let (mut fscale, mut amp, mut maxamp, mut sum) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for _ in 0..(detail + 1.0) as i64 {
        let t = perlin_signed(dim, scaled(dim, p, fscale));
        fscale *= lacunarity;
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let t = perlin_signed(dim, scaled(dim, p, fscale));
        let sum2 = sum + t * amp;
        return if normalize { lerp(0.5 * sum / maxamp + 0.5, 0.5 * sum2 / (maxamp + amp) + 0.5, rmd) } else { lerp(sum, sum2, rmd) };
    }
    if normalize { 0.5 * sum / maxamp + 0.5 } else { sum }
}

fn multi_fractal(dim: usize, mut p: P, detail: f32, roughness: f32, lacunarity: f32) -> f32 {
    let (mut value, mut pwr) = (1.0f32, 1.0f32);
    for _ in 0..(detail + 1.0) as i64 {
        value *= pwr * perlin_signed(dim, p) + 1.0;
        pwr *= roughness;
        p = scaled(dim, p, lacunarity);
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        value *= rmd * pwr * perlin_signed(dim, p) + 1.0;
    }
    value
}

fn hetero_terrain(dim: usize, mut p: P, detail: f32, roughness: f32, lacunarity: f32, offset: f32) -> f32 {
    let mut pwr = roughness;
    let mut value = offset + perlin_signed(dim, p);
    p = scaled(dim, p, lacunarity);
    for _ in 1..=detail as i64 {
        let increment = (perlin_signed(dim, p) + offset) * pwr * value;
        value += increment;
        pwr *= roughness;
        p = scaled(dim, p, lacunarity);
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let increment = (perlin_signed(dim, p) + offset) * pwr * value;
        value += rmd * increment;
    }
    value
}

fn hybrid_multi_fractal(dim: usize, mut p: P, detail: f32, roughness: f32, lacunarity: f32, offset: f32, gain: f32) -> f32 {
    let (mut pwr, mut value, mut weight) = (1.0f32, 0.0f32, 1.0f32);
    let mut i = 0;
    while weight > 0.001 && i <= detail as i64 {
        weight = weight.min(1.0);
        let signal = (perlin_signed(dim, p) + offset) * pwr;
        pwr *= roughness;
        value += weight * signal;
        weight *= gain * signal;
        p = scaled(dim, p, lacunarity);
        i += 1;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 && weight > 0.001 {
        weight = weight.min(1.0);
        let signal = (perlin_signed(dim, p) + offset) * pwr;
        value += rmd * weight * signal;
    }
    value
}

fn ridged_multi_fractal(dim: usize, mut p: P, detail: f32, roughness: f32, lacunarity: f32, offset: f32, gain: f32) -> f32 {
    let mut pwr = roughness;
    let mut signal = offset - perlin_signed(dim, p).abs();
    signal *= signal;
    let mut value = signal;
    for _ in 1..=detail as i64 {
        p = scaled(dim, p, lacunarity);
        let weight = (signal * gain).clamp(0.0, 1.0);
        signal = offset - perlin_signed(dim, p).abs();
        signal *= signal;
        signal *= weight;
        value += signal * pwr;
        pwr *= roughness;
    }
    value
}

fn random_offset(dim: usize, seed: f32) -> P {
    let mut out = [0.0; 4];
    for k in 0..dim {
        out[k] = 100.0 + if dim == 1 { hash_float_to_float(&[seed]) } else { hash_float_to_float(&[seed, k as f32]) } * 100.0;
    }
    out
}

fn distortion(dim: usize, p: P, strength: f32) -> P {
    let mut out = [0.0; 4];
    for k in 0..dim {
        let seed = if dim == 1 { 0.0 } else { k as f32 };
        let shifted = if dim == 1 { add(dim, p, random_offset(1, 0.0)) } else { add(dim, p, random_offset(dim, seed)) };
        out[k] = perlin_signed(dim, shifted) * strength;
    }
    out
}

impl Noise {
    fn select(&self, p: P) -> Result<f32, String> {
        let detail = if self.detail.is_nan() { 0.0 } else { self.detail.clamp(0.0, 15.0) };
        let roughness = self.roughness.max(0.0);
        let dim = self.dim;
        Ok(match self.kind.as_str() {
            "FBM" => fbm(dim, p, detail, roughness, self.lacunarity, self.normalize),
            "MULTIFRACTAL" => multi_fractal(dim, p, detail, roughness, self.lacunarity),
            "HETERO_TERRAIN" => hetero_terrain(dim, p, detail, roughness, self.lacunarity, self.offset),
            "HYBRID_MULTIFRACTAL" => hybrid_multi_fractal(dim, p, detail, roughness, self.lacunarity, self.offset, self.gain),
            "RIDGED_MULTIFRACTAL" => ridged_multi_fractal(dim, p, detail, roughness, self.lacunarity, self.offset, self.gain),
            other => return Err(format!("noise type {other}")),
        })
    }

    /// The factor and colour of the texture at `p` (the first `dim` components are read).
    pub fn eval(&self, p: P) -> Result<(f32, [f32; 3]), String> {
        let dim = self.dim;
        let mut position = scaled(dim, p, self.scale);
        if self.distortion != 0.0 {
            position = add(dim, position, distortion(dim, position, self.distortion));
        }
        let channel = |k: usize| -> P {
            match k {
                0 => [0.0; 4],
                _ => {
                    let seed = match dim {
                        1 => k as f32,
                        2 => k as f32 + 1.0,
                        3 => k as f32 + 2.0,
                        _ => k as f32 + 3.0,
                    };
                    random_offset(dim, seed)
                }
            }
        };
        let color = [self.select(add(dim, position, channel(0)))?, self.select(add(dim, position, channel(1)))?, self.select(add(dim, position, channel(2)))?];
        Ok((color[0], color))
    }
}

/// White Noise of the first `dim` components of `p` (`dim` 1 reads `p[3]`'s slot as `w`, so callers
/// pass the components in order): the value and the colour.
pub fn white_noise(dim: usize, p: P) -> (f32, [f32; 3]) {
    let k = &p[..dim];
    let value = hash_float_to_float(k);
    let color = if dim == 4 { hash_float_to_float3_4(p) } else { hash_float_to_float3(k) };
    (value, color)
}
