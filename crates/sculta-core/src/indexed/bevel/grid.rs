//! The profile and vertex-mesh grids of the Mesh Bevel node's multi-segment bevel
//! (`mesh_bevel.cc`: superellipse profile spacing, `calculate_profile`, the `VMesh` grid, cubic
//! subdivision, resampling and the cube corner), in float32 with the doubles Blender uses for the
//! chord search.

use super::{add, angle_between, cross, dot, is_zero, length, normalize, scale, sub, EPSILON_ANG, EPSILON_D, F3};

pub(super) const LINE_R: f32 = 1.0;
pub(super) const CIRCLE_R: f32 = 2.0;
pub(super) const SQUARE_R: f32 = 1e4;
pub(super) const SQUARE_IN_R: f32 = 0.0;

/// `ProfileSpacing`: the evenly spaced points of the unit superellipse at `segments` and at the
/// power of two `seg_2` the vertex mesh subdivides to.
#[derive(Default)]
pub(super) struct Spacing {
    pub seg_2: usize,
    xvals: Vec<f64>,
    yvals: Vec<f64>,
    xvals_2: Vec<f64>,
    yvals_2: Vec<f64>,
    pub fullness: f32,
}

/// `Profile`: the curve between two boundary vertices and its sampled points.
#[derive(Clone, Default)]
pub(super) struct Profile {
    pub super_r: f32,
    pub start: F3,
    pub middle: F3,
    pub end: F3,
    pub plane_no: F3,
    pub plane_co: F3,
    pub proj_dir: F3,
    pub prof_co: Vec<F3>,
    pub prof_co_2: Vec<F3>,
    pub special_params: bool,
}

fn superellipse_co(x: f64, r: f32, rbig: bool) -> f64 {
    let dr = r as f64;
    if rbig {
        (1.0 - x.powf(dr)).powf(1.0 / dr)
    } else {
        1.0 - (1.0 - (1.0 - x).powf(dr)).powf(1.0 / dr)
    }
}

fn chord_endpoint(x0: f64, dtarget: f64, r: f32, rbig: bool) -> f64 {
    let y0 = superellipse_co(x0, r, rbig);
    let tol = 1e-13;
    let mut xmin = (x0 + std::f64::consts::SQRT_2 / 2.0 * dtarget).min(1.0);
    let mut xmax = (x0 + dtarget).min(1.0);
    let mut ymin = superellipse_co(xmin, r, rbig);
    let mut ymax = superellipse_co(xmax, r, rbig);
    let dist = |x: f64, y: f64| ((x - x0).powf(2.0) + (y - y0).powf(2.0)).sqrt();
    let mut dmaxerr = dist(xmax, ymax) - dtarget;
    let mut dminerr = dist(xmin, ymin) - dtarget;
    let mut xnew = xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr);
    let mut lastupdated_upper = true;
    for _ in 0..10 {
        let ynew = superellipse_co(xnew, r, rbig);
        let dnewerr = dist(xnew, ynew) - dtarget;
        if dnewerr.abs() < tol {
            break;
        }
        if dnewerr < 0.0 {
            xmin = xnew;
            ymin = ynew;
            dminerr = dnewerr;
            xnew = if !lastupdated_upper { (dmaxerr / 2.0 * xmin - dminerr * xmax) / (dmaxerr / 2.0 - dminerr) } else { xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr) };
            lastupdated_upper = false;
        } else {
            xmax = xnew;
            ymax = ynew;
            dmaxerr = dnewerr;
            xnew = if lastupdated_upper { (dmaxerr * xmin - dminerr / 2.0 * xmax) / (dmaxerr - dminerr / 2.0) } else { xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr) };
            lastupdated_upper = true;
        }
    }
    let _ = (ymin, ymax);
    xnew
}

fn even_chords_general(seg: usize, r: f32, xvals: &mut [f64], yvals: &mut [f64]) {
    let smoothitermax = 10;
    let error_tol = 1e-7;
    let imax = (seg + 1) / 2 - 1;
    let seg_odd = seg % 2 == 1;
    let (rbig, mx) = if r > 1.0 { (true, 0.5f64.powf(1.0 / r as f64)) } else { (false, 1.0 - 0.5f64.powf(1.0 / r as f64)) };
    for i in 0..=imax {
        xvals[i] = i as f64 * mx / seg as f64 * 2.0;
        yvals[i] = superellipse_co(xvals[i], r, rbig);
    }
    yvals[0] = 1.0;
    for _ in 0..smoothitermax {
        let mut sum = 0.0;
        let mut dmin = 2.0f64;
        let mut dmax = 0.0f64;
        for i in 0..imax {
            let d = ((xvals[i + 1] - xvals[i]).powf(2.0) + (yvals[i + 1] - yvals[i]).powf(2.0)).sqrt();
            sum += d;
            dmax = d.max(dmax);
            dmin = d.min(dmin);
        }
        let davg;
        if seg_odd {
            sum += std::f64::consts::SQRT_2 / 2.0 * (yvals[imax] - xvals[imax]);
            davg = sum / (imax as f64 + 0.5);
        } else {
            sum += ((xvals[imax] - mx).powf(2.0) + (yvals[imax] - mx).powf(2.0)).sqrt();
            davg = sum / (imax as f64 + 1.0);
        }
        let mut precision_reached = true;
        if dmax - davg > error_tol {
            precision_reached = false;
        }
        if dmin - davg < error_tol {
            precision_reached = false;
        }
        if precision_reached {
            break;
        }
        for i in 1..=imax {
            xvals[i] = chord_endpoint(xvals[i - 1], davg, r, rbig);
            yvals[i] = superellipse_co(xvals[i], r, rbig);
        }
    }
    if !seg_odd {
        xvals[imax + 1] = mx;
        yvals[imax + 1] = mx;
    }
    for i in imax + 1..=seg {
        yvals[i] = xvals[seg - i];
        xvals[i] = yvals[seg - i];
    }
    if !rbig {
        for i in 0..=seg {
            let temp = xvals[i];
            xvals[i] = 1.0 - yvals[i];
            yvals[i] = 1.0 - temp;
        }
    }
}

fn even_chords(n: usize, r: f32) -> (Vec<f64>, Vec<f64>) {
    let mut xvals = vec![0.0f64; n + 1];
    let mut yvals = vec![0.0f64; n + 1];
    if r == LINE_R {
        for i in 0..=n {
            xvals[i] = i as f64 / n as f64;
            yvals[i] = 1.0 - i as f64 / n as f64;
        }
    } else if r == CIRCLE_R {
        let temp = std::f64::consts::FRAC_PI_2 / n as f64;
        for i in 0..=n {
            xvals[i] = (i as f64 * temp).sin();
            yvals[i] = (i as f64 * temp).cos();
        }
    } else {
        even_chords_general(n, r, &mut xvals, &mut yvals);
    }
    (xvals, yvals)
}

/// `find_profile_fullness` of a non-custom profile.
fn fullness(segments: usize, r: f32, shape: f32) -> f32 {
    const CIRCLE: [f32; 11] = [0.0, 0.559, 0.642, 0.551, 0.646, 0.624, 0.646, 0.619, 0.647, 0.639, 0.647];
    if r == LINE_R {
        0.0
    } else if r == CIRCLE_R && segments > 0 && segments <= CIRCLE.len() {
        CIRCLE[segments - 1]
    } else if segments % 2 == 0 {
        2.4506 * shape - 0.00000300 * segments as f32 - 0.6266
    } else {
        2.3635 * shape + 0.000152 * segments as f32 - 0.6060
    }
}

/// `set_profile_spacing` and the fullness of `initialize_profile_data`, for more than one segment.
pub(super) fn spacing(segments: usize, r: f32, shape: f32) -> Spacing {
    let seg_2 = segments.next_power_of_two().max(4);
    let (xvals, yvals) = even_chords(segments, r);
    let (xvals_2, yvals_2) = if seg_2 != segments { even_chords(seg_2, r) } else { (xvals.clone(), yvals.clone()) };
    Spacing { seg_2, xvals, yvals, xvals_2, yvals_2, fullness: fullness(segments, r, shape) }
}

/// `initialize_profile_data`: the exponent of the superellipse for `shape`.
pub(super) fn super_r(shape: f32) -> f32 {
    let psr = -std::f32::consts::LN_2 / (if shape > 0.0 { shape } else { 1e-20 }).sqrt().ln();
    if shape >= 0.950 {
        SQUARE_R
    } else if (psr - CIRCLE_R).abs() < 1e-4 {
        CIRCLE_R
    } else if (psr - LINE_R).abs() < 1e-4 {
        LINE_R
    } else if psr.abs() < 1e-4 {
        SQUARE_IN_R
    } else {
        psr
    }
}

type M4 = [[f32; 4]; 4];

/// `transform_point` by a 4x4 matrix of columns: the columns weighted by the point, summed from zero.
pub(super) fn transform_point(m: &M4, p: F3) -> F3 {
    let mut r = [0.0f32; 3];
    for c in 0..3 {
        for i in 0..3 {
            r[i] += p[c] * m[c][i];
        }
    }
    [r[0] + m[3][0], r[1] + m[3][1], r[2] + m[3][2]]
}

/// `make_unit_square_map`: the matrix taking the unit square to the triangle (`va`, `vmid`, `vb`).
pub(super) fn unit_square_map(va: F3, vmid: F3, vb: F3) -> Option<M4> {
    let va_vmid = sub(vmid, va);
    let vb_vmid = sub(vmid, vb);
    if is_zero(va_vmid) || is_zero(vb_vmid) {
        return None;
    }
    if (angle_between(normalize(va_vmid), normalize(vb_vmid)) - std::f32::consts::PI).abs() <= EPSILON_ANG {
        return None;
    }
    let vo = sub(va, vb_vmid);
    let vddir = normalize(cross(vb_vmid, va_vmid));
    let vd = add(vo, vddir);
    let w = |v: F3| [v[0], v[1], v[2], 0.0];
    Some([w(sub(vmid, va)), w(sub(vmid, vb)), w(sub(sub(add(vmid, vd), va), vb)), {
        let c = sub(add(va, vb), vmid);
        [c[0], c[1], c[2], 1.0]
    }])
}

/// `isect_line_plane` (`isect_line_plane_v3`), `None` for a line parallel to the plane.
fn isect_line_plane(l1: F3, l2: F3, plane_co: F3, plane_no: F3) -> Option<F3> {
    let u = sub(l2, l1);
    let h = sub(l1, plane_co);
    let d = dot(plane_no, u);
    if d.abs() > f32::EPSILON {
        let lambda = -dot(plane_no, h) / d;
        return Some(add(l1, scale(u, lambda)));
    }
    None
}

fn interpolate(a: F3, b: F3, t: f32) -> F3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

/// `calculate_profile_segments` of the non-custom profile.
fn profile_points(pro: &Profile, map: Option<M4>, ns: usize, xvals: &[f64], yvals: &[f64]) -> Vec<F3> {
    (0..=ns)
        .map(|k| {
            let co = if k == 0 {
                pro.start
            } else if k == ns {
                pro.end
            } else if let Some(map) = &map {
                transform_point(map, [xvals[k] as f32, yvals[k] as f32, 0.0])
            } else {
                interpolate(pro.start, pro.end, k as f32 / ns as f32)
            };
            if !is_zero(pro.proj_dir) {
                isect_line_plane(co, add(co, pro.proj_dir), pro.plane_co, pro.plane_no).unwrap_or(co)
            } else {
                co
            }
        })
        .collect()
}

/// `calculate_profile`: the profile's points at `segments` and at `seg_2`.
pub(super) fn calculate_profile(pro: &mut Profile, sp: &Spacing, segments: usize) {
    let map = if pro.super_r == LINE_R { None } else { unit_square_map(pro.start, pro.middle, pro.end) };
    pro.prof_co = profile_points(pro, map, segments, &sp.xvals, &sp.yvals);
    pro.prof_co_2 = if segments != sp.seg_2 { profile_points(pro, map, sp.seg_2, &sp.xvals_2, &sp.yvals_2) } else { pro.prof_co.clone() };
}

/// `get_profile_point`: point `i` of `nseg` of the profile.
pub(super) fn profile_point(sp: &Spacing, segments: usize, pro: &Profile, i: usize, nseg: usize) -> F3 {
    if nseg == segments {
        pro.prof_co[i]
    } else {
        pro.prof_co_2[i * (sp.seg_2 / nseg)]
    }
}

/// The vertex mesh `VMesh`: `n` boundary sectors of `(ns / 2 + 1) x (ns + 1)` grid points.
#[derive(Clone)]
pub(super) struct VMesh {
    pub n: usize,
    pub ns: usize,
    pub co: Vec<F3>,
    pub v: Vec<usize>,
}

impl VMesh {
    pub fn new(n: usize, ns: usize) -> Self {
        let len = n * (ns / 2 + 1) * (ns + 1);
        VMesh { n, ns, co: vec![[0.0; 3]; len], v: vec![usize::MAX; len] }
    }

    pub fn at(&self, i: usize, j: usize, k: usize) -> usize {
        let nk = self.ns + 1;
        let nj = self.ns / 2 + 1;
        i * nj * nk + j * nk + k
    }

    /// `mesh_vert_canon`: the stored representative of position (i, j, k).
    pub fn canon(&self, i: usize, j: usize, k: usize) -> usize {
        let (n, ns) = (self.n, self.ns);
        let ns2 = ns / 2;
        let odd = ns % 2;
        if odd == 0 && j == ns2 && k == ns2 {
            return self.at(0, j, k);
        }
        if j + 1 <= ns2 + odd && k <= ns2 {
            return self.at(i, j, k);
        }
        if k <= ns2 {
            return self.at((i + n - 1) % n, k, ns - j);
        }
        self.at((i + 1) % n, ns - k, j)
    }

    pub fn is_canon(&self, i: usize, j: usize, k: usize) -> bool {
        let ns2 = self.ns / 2;
        if self.ns % 2 == 1 {
            j <= ns2 && k <= ns2
        } else {
            (j < ns2 && k <= ns2) || (j == ns2 && k == ns2 && i == 0)
        }
    }

    pub fn copy_equiv(&mut self) {
        let (n, ns) = (self.n, self.ns);
        for i in 0..n {
            for j in 0..=ns / 2 {
                for k in 0..=ns {
                    if self.is_canon(i, j, k) {
                        continue;
                    }
                    let from = self.canon(i, j, k);
                    let to = self.at(i, j, k);
                    self.co[to] = self.co[from];
                    self.v[to] = self.v[from];
                }
            }
        }
    }

    pub fn center(&self) -> F3 {
        let ns2 = self.ns / 2;
        if self.ns % 2 == 1 {
            let mut cent = [0.0f32; 3];
            for i in 0..self.n {
                cent = add(cent, self.co[self.at(i, ns2, ns2)]);
            }
            return scale(cent, 1.0 / self.n as f32);
        }
        self.co[self.at(0, ns2, ns2)]
    }

    fn get(&self, i: usize, j: usize, k: usize) -> F3 {
        self.co[self.at(i, j, k)]
    }

    fn get_canon(&self, i: usize, j: usize, k: usize) -> F3 {
        self.co[self.canon(i, j, k)]
    }

    fn set(&mut self, i: usize, j: usize, k: usize, co: F3) {
        let at = self.at(i, j, k);
        self.co[at] = co;
    }

    fn set_canon(&mut self, i: usize, j: usize, k: usize, co: F3) {
        let at = self.canon(i, j, k);
        self.co[at] = co;
    }
}

fn avg4(a: F3, b: F3, c: F3, d: F3) -> F3 {
    scale(add(add(add(a, b), c), d), 0.25)
}

/// `sabin_gamma`: the Sabin-modified Catmull-Clark weight of the centre of an n-sided corner.
fn sabin_gamma(n: usize) -> f32 {
    match n {
        0..=2 => 0.0,
        3 => 0.065247584,
        4 => 0.25,
        5 => 0.401983447,
        6 => 0.523423277,
        _ => {
            let k = (std::f64::consts::PI / n as f64).cos();
            let k2 = k * k;
            let k4 = k2 * k2;
            let k6 = k4 * k2;
            let sqrt3 = 3.0f64.sqrt();
            let y = (sqrt3 * (64.0 * k6 - 144.0 * k4 + 135.0 * k2 - 27.0).sqrt() + 9.0 * k).powf(1.0 / 3.0);
            let x = 0.480749856769136 * y - (0.231120424783545 * (12.0 * k2 - 9.0)) / y;
            ((k * x + 2.0 * k2 - 1.0) / (x * x * (k * x + 1.0))) as f32
        }
    }
}

fn fracs_of(points: impl Iterator<Item = F3>, ns: usize) -> Vec<f32> {
    let mut frac = vec![0.0f32; ns + 1];
    let mut total = 0.0f32;
    let mut prev: Option<F3> = None;
    for (k, p) in points.enumerate() {
        if let Some(q) = prev {
            total += length(sub(q, p));
            frac[k] = total;
        }
        prev = Some(p);
    }
    if total > 0.0 {
        for k in 1..=ns {
            frac[k] /= total;
        }
    } else {
        frac[ns] = 1.0;
    }
    frac
}

fn interp_range(frac: &[f32], n: usize, f: f32) -> (usize, f32) {
    for i in 0..n {
        if f <= frac[i + 1] {
            let rest = f - frac[i];
            let mut rest = if rest == 0.0 { 0.0 } else { rest / (frac[i + 1] - frac[i]) };
            let mut i = i;
            if i == n - 1 && rest == 1.0 {
                i = n;
                rest = 0.0;
            }
            return (i, rest);
        }
    }
    (n, 0.0)
}

/// `interp_bilinear_quad_v3`.
fn bilinear(quad: [F3; 4], u: f32, v: f32) -> F3 {
    let mut res = scale(quad[0], (1.0 - u) * (1.0 - v));
    res = add(res, scale(quad[1], u * (1.0 - v)));
    res = add(res, scale(quad[2], u * v));
    add(res, scale(quad[3], (1.0 - u) * v))
}

/// The profile data the grid functions read: one profile per boundary sector and the spacing.
pub(super) struct Ring<'a> {
    pub profiles: &'a [Profile],
    pub spacing: &'a Spacing,
    pub segments: usize,
}

impl Ring<'_> {
    fn point(&self, b: usize, i: usize, nseg: usize) -> F3 {
        profile_point(self.spacing, self.segments, &self.profiles[b], i, nseg)
    }

    fn profile_fracs(&self, b: usize, ns: usize) -> Vec<f32> {
        fracs_of(std::iter::once(self.profiles[b].start).chain((1..=ns).map(|k| self.point(b, k, ns))), ns)
    }
}

fn vmesh_fracs(vm: &VMesh, i: usize) -> Vec<f32> {
    fracs_of((0..=vm.ns).map(|k| vm.get(i, 0, k)), vm.ns)
}

/// `interp_vmesh`: the vertex mesh `vm_in` resampled to `nseg` boundary segments.
pub(super) fn interp_vmesh(ring: &Ring, vm_in: &VMesh, nseg: usize) -> VMesh {
    let n = vm_in.n;
    let ns_in = vm_in.ns;
    let nseg2 = nseg / 2;
    let odd = nseg % 2;
    let mut out = VMesh::new(n, nseg);
    let mut prev_frac = vmesh_fracs(vm_in, n - 1);
    let mut prev_new_frac = ring.profile_fracs(n - 1, nseg);
    for i in 0..n {
        let frac = vmesh_fracs(vm_in, i);
        let new_frac = ring.profile_fracs(i, nseg);
        for j in 0..=nseg2 - 1 + odd {
            for k in 0..=nseg2 {
                let (k_in, restk) = interp_range(&frac, ns_in, new_frac[k]);
                let (k_in_prev, restkprev) = interp_range(&prev_frac, ns_in, prev_new_frac[nseg - j]);
                let mut j_in = ns_in - k_in_prev;
                let mut restj = -restkprev;
                if restj > -EPSILON_D {
                    restj = 0.0;
                } else {
                    j_in -= 1;
                    restj += 1.0;
                }
                let co = if restj < EPSILON_D && restk < EPSILON_D {
                    vm_in.get_canon(i, j_in, k_in)
                } else {
                    let j0inc = if restj < EPSILON_D || j_in == ns_in { 0 } else { 1 };
                    let k0inc = if restk < EPSILON_D || k_in == ns_in { 0 } else { 1 };
                    let quad = [
                        vm_in.get_canon(i, j_in, k_in),
                        vm_in.get_canon(i, j_in, k_in + k0inc),
                        vm_in.get_canon(i, j_in + j0inc, k_in + k0inc),
                        vm_in.get_canon(i, j_in + j0inc, k_in),
                    ];
                    bilinear(quad, restk, restj)
                };
                out.set(i, j, k, co);
            }
        }
        prev_frac = frac;
        prev_new_frac = new_frac;
    }
    if odd == 0 {
        out.set(0, nseg2, nseg2, vm_in.center());
    }
    out.copy_equiv();
    out
}

/// `cubic_subdiv`: one Catmull-Clark-like (Levin) step doubling the resolution of `vm_in`.
pub(super) fn cubic_subdiv(ring: &Ring, vm_in: &mut VMesh) -> VMesh {
    let n = vm_in.n;
    let ns_in = vm_in.ns;
    let ns_in2 = ns_in / 2;
    let ns_out = 2 * ns_in;
    let mut out = VMesh::new(n, ns_out);
    let smooth = |co: F3, a: F3, b: F3| -> F3 {
        let mut acc = add(a, b);
        acc = add(acc, scale(co, -2.0));
        add(co, scale(acc, -1.0 / 6.0))
    };
    for i in 0..n {
        out.set(i, 0, 0, vm_in.get(i, 0, 0));
        for k in 1..ns_in {
            let co = smooth(vm_in.get(i, 0, k), vm_in.get(i, 0, k - 1), vm_in.get(i, 0, k + 1));
            out.set_canon(i, 0, 2 * k, co);
        }
    }
    for i in 0..n {
        let mut k = 1;
        while k < ns_out {
            let co = smooth(ring.point(i, k, ns_out), out.get_canon(i, 0, k - 1), out.get_canon(i, 0, k + 1));
            out.set_canon(i, 0, k, co);
            k += 2;
        }
    }
    out.copy_equiv();
    for i in 0..n {
        for k in 0..ns_in {
            let co = out.get(i, 0, 2 * k);
            vm_in.set(i, 0, k, co);
        }
    }
    vm_in.copy_equiv();
    for i in 0..n {
        for j in 0..ns_in2 {
            for k in 0..ns_in2 {
                let co = avg4(vm_in.get(i, j, k), vm_in.get(i, j, k + 1), vm_in.get(i, j + 1, k), vm_in.get(i, j + 1, k + 1));
                out.set(i, 2 * j + 1, 2 * k + 1, co);
            }
        }
    }
    for i in 0..n {
        for j in 0..ns_in2 {
            for k in 1..=ns_in2 {
                let co = avg4(vm_in.get(i, j, k), vm_in.get(i, j + 1, k), out.get_canon(i, 2 * j + 1, 2 * k - 1), out.get_canon(i, 2 * j + 1, 2 * k + 1));
                out.set(i, 2 * j + 1, 2 * k, co);
            }
        }
    }
    for i in 0..n {
        for j in 1..ns_in2 {
            for k in 0..ns_in2 {
                let co = avg4(vm_in.get(i, j, k), vm_in.get(i, j, k + 1), out.get_canon(i, 2 * j - 1, 2 * k + 1), out.get_canon(i, 2 * j + 1, 2 * k + 1));
                out.set(i, 2 * j, 2 * k + 1, co);
            }
        }
    }
    let gamma_interior = 0.25f32;
    let beta_interior = -gamma_interior;
    for i in 0..n {
        for j in 1..ns_in2 {
            for k in 1..=ns_in2 {
                let co1 = avg4(out.get_canon(i, 2 * j, 2 * k - 1), out.get_canon(i, 2 * j, 2 * k + 1), out.get_canon(i, 2 * j - 1, 2 * k), out.get_canon(i, 2 * j + 1, 2 * k));
                let co2 = avg4(out.get_canon(i, 2 * j - 1, 2 * k - 1), out.get_canon(i, 2 * j + 1, 2 * k - 1), out.get_canon(i, 2 * j - 1, 2 * k + 1), out.get_canon(i, 2 * j + 1, 2 * k + 1));
                let co = add(add(co1, scale(co2, beta_interior)), scale(vm_in.get(i, j, k), gamma_interior));
                out.set(i, 2 * j, 2 * k, co);
            }
        }
    }
    out.copy_equiv();
    let gamma_c = sabin_gamma(n);
    let beta_c = -gamma_c;
    let mut co1 = [0.0f32; 3];
    let mut co2 = [0.0f32; 3];
    for i in 0..n {
        co1 = add(co1, out.get(i, ns_in, ns_in - 1));
        co2 = add(co2, out.get(i, ns_in - 1, ns_in - 1));
        co2 = add(co2, out.get(i, ns_in - 1, ns_in + 1));
    }
    let co = add(add(scale(co1, 1.0 / n as f32), scale(co2, beta_c / (2.0 * n as f32))), scale(vm_in.get(0, ns_in2, ns_in2), gamma_c));
    for i in 0..n {
        out.set(i, ns_in, ns_in, co);
    }
    for i in 0..n {
        let inext = (i + 1) % n;
        for k in 0..=ns_out {
            let pco = ring.point(i, k, ns_out);
            out.set(i, 0, k, pco);
            if k >= ns_in && k < ns_out {
                out.set(inext, ns_out - k, 0, pco);
            }
        }
    }
    out
}

/// `snap_to_superellipsoid`: `co` moved onto `x^r + y^r + z^r = 1` (the round and the line profile only).
fn snap_to_superellipsoid(co: F3, r: f32) -> F3 {
    if r == CIRCLE_R {
        return normalize(co);
    }
    let a = co[0].max(0.0);
    let b = co[1].max(0.0);
    let c = co[2].max(0.0);
    let rinv = 1.0 / r;
    let (x, y, z);
    if a == 0.0 {
        if b == 0.0 {
            x = 0.0;
            y = 0.0;
            z = c.powf(rinv);
        } else {
            x = 0.0;
            y = (1.0 / (1.0 + (c / b).powf(r))).powf(rinv);
            z = c * y / b;
        }
    } else {
        x = (1.0 / (1.0 + (b / a).powf(r) + (c / a).powf(r))).powf(rinv);
        y = b * x / a;
        z = c * x / a;
    }
    [x, y, z]
}

/// `make_unit_cube_map`: the matrix taking the unit cube to the tetrahedron (`va`, `vb`, `vc`, `vd`).
pub(super) fn unit_cube_map(va: F3, vb: F3, vc: F3, vd: F3) -> M4 {
    let col = |v: F3| [v[0], v[1], v[2], 0.0];
    let half = |v: F3| scale(v, 0.5);
    let c3 = half(sub(add(add(va, vb), vc), vd));
    [
        col(half(add(sub(sub(va, vb), vc), vd))),
        col(half(add(sub(sub(vb, va), vc), vd))),
        col(half(add(sub(sub(vc, va), vb), vd))),
        [c3[0], c3[1], c3[2], 1.0],
    ]
}

/// `make_cube_corner_adj_vmesh`: the unit octant corner for the round or line profile.
pub(super) fn cube_corner(sp: &Spacing, r: f32, nseg: usize) -> VMesh {
    let mut profiles: Vec<Profile> = Vec::new();
    for i in 0..3 {
        let mut co_start = [0.0f32; 3];
        let mut co_end = [0.0f32; 3];
        let mut co_mid = [0.0f32; 3];
        co_start[i] = 1.0;
        co_end[(i + 1) % 3] = 1.0;
        co_mid[i] = 1.0;
        co_mid[(i + 1) % 3] = 1.0;
        let plane_no = normalize(cross(co_start, co_end));
        let mut pro = Profile { super_r: r, start: co_start, middle: co_mid, end: co_end, plane_co: co_start, plane_no, proj_dir: plane_no, ..Profile::default() };
        let map = if r != LINE_R { unit_square_map(pro.start, pro.middle, pro.end) } else { None };
        pro.prof_co = profile_points(&pro, map, nseg, &sp.xvals, &sp.yvals);
        pro.prof_co_2 = if nseg != sp.seg_2 { profile_points(&pro, map, sp.seg_2, &sp.xvals_2, &sp.yvals_2) } else { pro.prof_co.clone() };
        profiles.push(pro);
    }
    let ring = Ring { profiles: &profiles, spacing: sp, segments: nseg };
    let mut vm0 = VMesh::new(3, 2);
    for i in 0..3 {
        vm0.set(i, 0, 0, profiles[i].start);
        vm0.set(i, 0, 1, ring.point(i, 1, 2));
    }
    let mut cen = [0.577_350_26_f32; 3];
    if nseg > 2 {
        if r > 1.5 {
            cen = scale(cen, 1.4);
        } else if r < 0.75 {
            cen = scale(cen, 0.6);
        }
    }
    vm0.set(0, 1, 1, cen);
    vm0.copy_equiv();
    let mut vm1 = vm0;
    while vm1.ns < nseg {
        vm1 = cubic_subdiv(&ring, &mut vm1);
    }
    if vm1.ns != nseg {
        vm1 = interp_vmesh(&ring, &vm1, nseg);
    }
    for i in 0..3 {
        for j in 0..=nseg / 2 {
            for k in 0..=nseg {
                let co = snap_to_superellipsoid(vm1.get(i, j, k), r);
                vm1.set(i, j, k, co);
            }
        }
    }
    vm1
}

type P4 = [f32; 4];

fn lanes(a: P4, b: P4, f: impl Fn(f32, f32) -> f32) -> P4 {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

fn mul(a: P4, b: P4) -> P4 {
    lanes(a, b, |x, y| x * y)
}

fn minus(a: P4, b: P4) -> P4 {
    lanes(a, b, |x, y| x - y)
}

fn plus(a: P4, b: P4) -> P4 {
    lanes(a, b, |x, y| x + y)
}

/// `vec4f_swizzle2(a, b, p, q, r, s)`: `a[p], a[q], b[r], b[s]`.
fn swizzle(a: P4, b: P4, p: usize, q: usize, r: usize, s: usize) -> P4 {
    [a[p], a[q], b[r], b[s]]
}

fn move_lh(a: P4, b: P4) -> P4 {
    [a[0], a[1], b[0], b[1]]
}

fn move_hl(a: P4, b: P4) -> P4 {
    [b[2], b[3], a[2], a[3]]
}

/// Eigen's float 4x4 inverse as `computeInverseWithCheck` runs it (`InverseSize4.h`, 2x2 blocks A, B, C, D of the matrix
/// and their adjugates), in the same float32 operation order: the inverse of the matrix of columns `m`, `None` for a zero
/// determinant.
fn invert(m: &M4) -> Option<M4> {
    let (a, b) = (move_lh(m[0], m[1]), move_hl(m[1], m[0]));
    let (c, d) = (move_lh(m[2], m[3]), move_hl(m[3], m[2]));
    let adjugate_product = |x: P4, y: P4| minus(mul(swizzle(x, x, 3, 3, 0, 0), y), mul(swizzle(x, x, 1, 1, 2, 2), swizzle(y, y, 2, 3, 0, 1)));
    let (ab, dc) = (adjugate_product(a, b), adjugate_product(d, c));
    let det2 = |x: P4| {
        let p = mul(swizzle(x, x, 3, 3, 1, 1), x);
        minus(p, move_hl(p, p))
    };
    let (da, db, dc_, dd) = (det2(a), det2(b), det2(c), det2(d));
    let mut trace = mul(swizzle(dc, dc, 0, 2, 1, 3), ab);
    trace = plus(trace, move_hl(trace, trace));
    trace = plus(trace, swizzle(trace, trace, 1, 0, 0, 0));
    let det = minus(plus(mul(da, dd), mul(db, dc_)), trace)[0];
    if det == 0.0 {
        return None;
    }
    let rd = 1.0 / det;
    let dup = |x: P4| [x[0]; 4];
    let mut i_d = mul(swizzle(c, c, 0, 0, 2, 2), move_lh(ab, ab));
    i_d = plus(i_d, mul(swizzle(c, c, 1, 1, 3, 3), move_hl(ab, ab)));
    i_d = minus(mul(d, dup(da)), i_d);
    let mut i_a = mul(swizzle(b, b, 0, 0, 2, 2), move_lh(dc, dc));
    i_a = plus(i_a, mul(swizzle(b, b, 1, 1, 3, 3), move_hl(dc, dc)));
    i_a = minus(mul(a, dup(dd)), i_a);
    let mut i_b = mul(d, swizzle(ab, ab, 3, 0, 3, 0));
    i_b = minus(i_b, mul(swizzle(d, d, 1, 0, 3, 2), swizzle(ab, ab, 2, 1, 2, 1)));
    i_b = minus(mul(c, dup(db)), i_b);
    let mut i_c = mul(a, swizzle(dc, dc, 3, 0, 3, 0));
    i_c = minus(i_c, mul(swizzle(a, a, 1, 0, 3, 2), swizzle(dc, dc, 2, 1, 2, 1)));
    i_c = minus(mul(b, dup(dc_)), i_c);
    let signed = [rd, -rd, -rd, rd];
    let [i_a, i_b, i_c, i_d] = [i_a, i_b, i_c, i_d].map(|x| mul(x, signed));
    Some([swizzle(i_a, i_b, 3, 1, 3, 1), swizzle(i_a, i_b, 2, 0, 2, 0), swizzle(i_c, i_d, 3, 1, 3, 1), swizzle(i_c, i_d, 2, 0, 2, 0)])
}

/// `snap_to_pipe_profile` of a non-square profile: `co` moved to the closest point of the profile `pipe` projected onto the
/// plane through `co` perpendicular to the pipe edge `edir`.
fn snap_to_pipe_profile(pipe: &Profile, edir: F3, co: F3) -> F3 {
    if (0..3).all(|i| (pipe.start[i] - pipe.end[i]).abs() < EPSILON_D) {
        return pipe.start;
    }
    let (len_sq, offset) = (dot(edir, edir), -dot(edir, co));
    let onto_plane = |p: F3| {
        let fac = (dot(edir, p) + offset) / len_sq;
        add(p, scale(edir, -fac))
    };
    let (start, middle, end) = (onto_plane(pipe.start), onto_plane(pipe.middle), onto_plane(pipe.end));
    if let Some((m, minv)) = unit_square_map(start, middle, end).and_then(|m| Some((m, invert(&m)?))) {
        let p = snap_to_superellipsoid(transform_point(&minv, co), pipe.super_r);
        return transform_point(&m, p);
    }
    super::closest_to_segment(co, start, end)
}

/// `pipe_adj_vmesh` of a non-custom profile: the `adj_vmesh` with every inner vertex snapped to the pipe profile `pipe` in
/// the plane perpendicular to the pipe edge `edir`.
pub(super) fn pipe_adj_vmesh(ring: &Ring, v_co: F3, nseg: usize, pipe: &Profile, edir: F3) -> VMesh {
    let mut vm = adj_vmesh(ring, v_co, nseg);
    for i in 0..vm.n {
        for j in 1..=nseg / 2 {
            for k in 0..=nseg / 2 {
                if vm.is_canon(i, j, k) {
                    let at = vm.at(i, j, k);
                    vm.co[at] = snap_to_pipe_profile(pipe, edir, vm.co[at]);
                }
            }
        }
    }
    vm
}

/// `adj_vmesh`'s general case: a seed mesh of two segments, subdivided and resampled to `nseg`.
pub(super) fn adj_vmesh(ring: &Ring, v_co: F3, nseg: usize) -> VMesh {
    let n = ring.profiles.len();
    let mut vm0 = VMesh::new(n, 2);
    let mut center = [0.0f32; 3];
    for i in 0..n {
        vm0.set(i, 0, 0, ring.profiles[i].start);
        vm0.set(i, 0, 1, ring.point(i, 1, 2));
        center = add(center, ring.profiles[i].start);
    }
    center = [center[0] / n as f32, center[1] / n as f32, center[2] / n as f32];
    let center_dir = sub(v_co, center);
    if dot(center_dir, center_dir) > 1e-12 {
        vm0.set(0, 1, 1, add(center, scale(center_dir, ring.spacing.fullness)));
    } else {
        vm0.set(0, 1, 1, center);
    }
    vm0.copy_equiv();
    let mut vm1 = vm0;
    loop {
        vm1 = cubic_subdiv(ring, &mut vm1);
        if vm1.ns >= nseg {
            break;
        }
    }
    if vm1.ns != nseg {
        vm1 = interp_vmesh(ring, &vm1, nseg);
    }
    vm1
}
