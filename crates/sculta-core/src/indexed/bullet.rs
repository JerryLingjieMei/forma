//! Bullet's `btConvexHullComputer` (`btConvexHullInternal`, divide and conquer on the points
//! snapped to an integer grid) as Blender's `plConvexHullCompute` reads it: every face is a loop of
//! hull vertices in the order `plConvexHullGetFaceVertices` returns, so `bmo_hull`'s fan
//! triangulation of each loop lands on the same diagonals. Pointers are arena indices
//! (`NONE`: null); the exact integer predicates need only `i64` and `u128` here.

type P = [i64; 3];

const NONE: usize = usize::MAX;

fn psub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn pcross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn pdot(a: P, b: P) -> i64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `Rational64`: a sign and an unsigned fraction (denominator 0 is infinite or NaN).
#[derive(Clone, Copy)]
struct Rational {
    num: u64,
    den: u64,
    sign: i32,
}

impl Rational {
    fn new(numerator: i64, denominator: i64) -> Self {
        let (mut sign, num) = if numerator > 0 { (1, numerator as u64) } else if numerator < 0 { (-1, numerator.unsigned_abs()) } else { (0, 0) };
        let den = if denominator > 0 {
            denominator as u64
        } else if denominator < 0 {
            sign = -sign;
            denominator.unsigned_abs()
        } else {
            0
        };
        Rational { num, den, sign }
    }

    fn is_negative_infinity(&self) -> bool {
        self.sign < 0 && self.den == 0
    }

    fn is_nan(&self) -> bool {
        self.sign == 0 && self.den == 0
    }

    fn compare(&self, b: &Rational) -> i32 {
        if self.sign != b.sign {
            return self.sign - b.sign;
        }
        if self.sign == 0 {
            return 0;
        }
        let (l, r) = (self.num as u128 * b.den as u128, self.den as u128 * b.num as u128);
        self.sign * if l < r { -1 } else if l > r { 1 } else { 0 }
    }
}

#[derive(Clone, Copy)]
struct Hull {
    min_xy: usize,
    max_xy: usize,
    min_yx: usize,
    max_yx: usize,
}

const EMPTY: Hull = Hull { min_xy: NONE, max_xy: NONE, min_yx: NONE, max_yx: NONE };

#[derive(Clone, Copy, PartialEq)]
enum Orientation {
    None,
    Clockwise,
    CounterClockwise,
}

struct Vertex {
    next: usize,
    prev: usize,
    edges: usize,
    point: P,
    index: usize,
    copy: i64,
}

struct Edge {
    next: usize,
    prev: usize,
    reverse: usize,
    target: usize,
    copy: i64,
}

struct Internal {
    v: Vec<Vertex>,
    e: Vec<Edge>,
    merge_stamp: i64,
}

impl Internal {
    fn pt(&self, v: usize) -> P {
        self.v[v].point
    }

    fn target_point(&self, e: usize) -> P {
        self.pt(self.e[e].target)
    }

    fn new_edge_pair(&mut self, from: usize, to: usize) -> usize {
        let a = self.e.len();
        let stamp = self.merge_stamp;
        self.e.push(Edge { next: NONE, prev: NONE, reverse: a + 1, target: to, copy: stamp });
        self.e.push(Edge { next: NONE, prev: NONE, reverse: a, target: from, copy: stamp });
        a
    }

    fn link(&mut self, e: usize, n: usize) {
        self.e[e].next = n;
        self.e[n].prev = e;
    }

    fn remove_edge_pair(&mut self, edge: usize) {
        let n = self.e[edge].next;
        let r = self.e[edge].reverse;
        if n != edge {
            let p = self.e[edge].prev;
            self.e[n].prev = p;
            self.e[p].next = n;
            let rt = self.e[r].target;
            self.v[rt].edges = n;
        } else {
            let rt = self.e[r].target;
            self.v[rt].edges = NONE;
        }
        let n = self.e[r].next;
        if n != r {
            let p = self.e[r].prev;
            self.e[n].prev = p;
            self.e[p].next = n;
            let et = self.e[edge].target;
            self.v[et].edges = n;
        } else {
            let et = self.e[edge].target;
            self.v[et].edges = NONE;
        }
    }

    fn orientation(&self, prev: usize, next: usize, s: P, t: P) -> Orientation {
        if self.e[prev].next == next {
            if self.e[prev].prev == next {
                let n = pcross(t, s);
                let origin = self.pt(self.e[self.e[next].reverse].target);
                let m = pcross(psub(self.target_point(prev), origin), psub(self.target_point(next), origin));
                return if pdot(n, m) > 0 { Orientation::CounterClockwise } else { Orientation::Clockwise };
            }
            Orientation::CounterClockwise
        } else if self.e[prev].prev == next {
            Orientation::Clockwise
        } else {
            Orientation::None
        }
    }

    fn find_max_angle(&self, ccw: bool, start: usize, s: P, rxs: P, sxrxs: P, min_cot: &mut Rational) -> usize {
        let mut min_edge = NONE;
        let first = self.v[start].edges;
        if first != NONE {
            let mut e = first;
            loop {
                if self.e[e].copy > self.merge_stamp {
                    let t = psub(self.target_point(e), self.pt(start));
                    let cot = Rational::new(pdot(t, sxrxs), pdot(t, rxs));
                    if !cot.is_nan() {
                        if min_edge == NONE {
                            *min_cot = cot;
                            min_edge = e;
                        } else {
                            let cmp = cot.compare(min_cot);
                            if cmp < 0 {
                                *min_cot = cot;
                                min_edge = e;
                            } else if cmp == 0 && ccw == (self.orientation(min_edge, e, s, t) == Orientation::CounterClockwise) {
                                min_edge = e;
                            }
                        }
                    }
                }
                e = self.e[e].next;
                if e == first {
                    break;
                }
            }
        }
        min_edge
    }

    fn find_edge_for_coplanar_faces(&self, c0: usize, c1: usize, e0: &mut usize, e1: &mut usize) {
        let (start0, start1) = (*e0, *e1);
        let mut et0 = if start0 != NONE { self.target_point(start0) } else { self.pt(c0) };
        let mut et1 = if start1 != NONE { self.target_point(start1) } else { self.pt(c1) };
        let s = psub(self.pt(c1), self.pt(c0));
        let normal = pcross(psub(self.target_point(if start0 != NONE { start0 } else { start1 }), self.pt(c0)), s);
        let dist = pdot(self.pt(c0), normal);
        let perp = pcross(s, normal);
        let mut max_dot0 = pdot(et0, perp);
        if *e0 != NONE {
            loop {
                let e = self.e[self.e[*e0].reverse].prev;
                if pdot(self.target_point(e), normal) < dist {
                    break;
                }
                if self.e[e].copy == self.merge_stamp {
                    break;
                }
                let dot = pdot(self.target_point(e), perp);
                if dot <= max_dot0 {
                    break;
                }
                max_dot0 = dot;
                *e0 = e;
                et0 = self.target_point(e);
            }
        }
        let mut max_dot1 = pdot(et1, perp);
        if *e1 != NONE {
            loop {
                let e = self.e[self.e[*e1].reverse].next;
                if pdot(self.target_point(e), normal) < dist {
                    break;
                }
                if self.e[e].copy == self.merge_stamp {
                    break;
                }
                let dot = pdot(self.target_point(e), perp);
                if dot <= max_dot1 {
                    break;
                }
                max_dot1 = dot;
                *e1 = e;
                et1 = self.target_point(e);
            }
        }
        let mut dx = max_dot1 - max_dot0;
        if dx > 0 {
            loop {
                let dy = pdot(psub(et1, et0), s);
                if *e0 != NONE {
                    let f0 = self.e[self.e[*e0].next].reverse;
                    if self.e[f0].copy > self.merge_stamp {
                        let d = psub(self.target_point(f0), et0);
                        let (dx0, dy0) = (pdot(d, perp), pdot(d, s));
                        if if dx0 == 0 { dy0 < 0 } else { dx0 < 0 && Rational::new(dy0, dx0).compare(&Rational::new(dy, dx)) >= 0 } {
                            et0 = self.target_point(f0);
                            dx = pdot(psub(et1, et0), perp);
                            *e0 = if *e0 == start0 { NONE } else { f0 };
                            continue;
                        }
                    }
                }
                if *e1 != NONE {
                    let f1 = self.e[self.e[*e1].reverse].next;
                    if self.e[f1].copy > self.merge_stamp {
                        let d1 = psub(self.target_point(f1), et1);
                        if pdot(d1, normal) == 0 {
                            let (dx1, dy1) = (pdot(d1, perp), pdot(d1, s));
                            let dxn = pdot(psub(self.target_point(f1), et0), perp);
                            if dxn > 0 && if dx1 == 0 { dy1 < 0 } else { dx1 < 0 && Rational::new(dy1, dx1).compare(&Rational::new(dy, dx)) > 0 } {
                                *e1 = f1;
                                et1 = self.target_point(f1);
                                dx = dxn;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
        } else if dx < 0 {
            loop {
                let dy = pdot(psub(et1, et0), s);
                if *e1 != NONE {
                    let f1 = self.e[self.e[*e1].prev].reverse;
                    if self.e[f1].copy > self.merge_stamp {
                        let d = psub(self.target_point(f1), et1);
                        let (dx1, dy1) = (pdot(d, perp), pdot(d, s));
                        if if dx1 == 0 { dy1 > 0 } else { dx1 < 0 && Rational::new(dy1, dx1).compare(&Rational::new(dy, dx)) <= 0 } {
                            et1 = self.target_point(f1);
                            dx = pdot(psub(et1, et0), perp);
                            *e1 = if *e1 == start1 { NONE } else { f1 };
                            continue;
                        }
                    }
                }
                if *e0 != NONE {
                    let f0 = self.e[self.e[*e0].reverse].prev;
                    if self.e[f0].copy > self.merge_stamp {
                        let d0 = psub(self.target_point(f0), et0);
                        if pdot(d0, normal) == 0 {
                            let (dx0, dy0) = (pdot(d0, perp), pdot(d0, s));
                            let dxn = pdot(psub(et1, self.target_point(f0)), perp);
                            if dxn < 0 && if dx0 == 0 { dy0 > 0 } else { dx0 < 0 && Rational::new(dy0, dx0).compare(&Rational::new(dy, dx)) < 0 } {
                                *e0 = f0;
                                et0 = self.target_point(f0);
                                dx = dxn;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    /// `mergeProjection`: whether the hulls' projections merged, and the contact vertices.
    fn merge_projection(&mut self, h0: &mut Hull, h1: &mut Hull) -> (bool, usize, usize) {
        let mut v0 = h0.max_yx;
        let mut v1 = h1.min_yx;
        if self.pt(v0)[0] == self.pt(v1)[0] && self.pt(v0)[1] == self.pt(v1)[1] {
            let v1p = self.v[v1].prev;
            if v1p == v1 {
                let c0 = v0;
                if self.v[v1].edges != NONE {
                    v1 = self.e[self.v[v1].edges].target;
                }
                return (false, c0, v1);
            }
            let v1n = self.v[v1].next;
            self.v[v1p].next = v1n;
            self.v[v1n].prev = v1p;
            let (n, p) = (self.pt(v1n), self.pt(v1p));
            if v1 == h1.min_xy {
                h1.min_xy = if n[0] < p[0] || (n[0] == p[0] && n[1] < p[1]) { v1n } else { v1p };
            }
            if v1 == h1.max_xy {
                h1.max_xy = if n[0] > p[0] || (n[0] == p[0] && n[1] > p[1]) { v1n } else { v1p };
            }
        }
        v0 = h0.max_xy;
        v1 = h1.max_xy;
        let (mut v00, mut v10) = (NONE, NONE);
        let mut sign: i64 = 1;
        for side in 0..=1 {
            let mut dx = (self.pt(v1)[0] - self.pt(v0)[0]) * sign;
            if dx > 0 {
                loop {
                    let dy = self.pt(v1)[1] - self.pt(v0)[1];
                    let w0 = if side == 1 { self.v[v0].next } else { self.v[v0].prev };
                    if w0 != v0 {
                        let dx0 = (self.pt(w0)[0] - self.pt(v0)[0]) * sign;
                        let dy0 = self.pt(w0)[1] - self.pt(v0)[1];
                        if dy0 <= 0 && (dx0 == 0 || (dx0 < 0 && dy0 * dx <= dy * dx0)) {
                            v0 = w0;
                            dx = (self.pt(v1)[0] - self.pt(v0)[0]) * sign;
                            continue;
                        }
                    }
                    let w1 = if side == 1 { self.v[v1].next } else { self.v[v1].prev };
                    if w1 != v1 {
                        let dx1 = (self.pt(w1)[0] - self.pt(v1)[0]) * sign;
                        let dy1 = self.pt(w1)[1] - self.pt(v1)[1];
                        let dxn = (self.pt(w1)[0] - self.pt(v0)[0]) * sign;
                        if dxn > 0 && dy1 < 0 && (dx1 == 0 || (dx1 < 0 && dy1 * dx < dy * dx1)) {
                            v1 = w1;
                            dx = dxn;
                            continue;
                        }
                    }
                    break;
                }
            } else if dx < 0 {
                loop {
                    let dy = self.pt(v1)[1] - self.pt(v0)[1];
                    let w1 = if side == 1 { self.v[v1].prev } else { self.v[v1].next };
                    if w1 != v1 {
                        let dx1 = (self.pt(w1)[0] - self.pt(v1)[0]) * sign;
                        let dy1 = self.pt(w1)[1] - self.pt(v1)[1];
                        if dy1 >= 0 && (dx1 == 0 || (dx1 < 0 && dy1 * dx <= dy * dx1)) {
                            v1 = w1;
                            dx = (self.pt(v1)[0] - self.pt(v0)[0]) * sign;
                            continue;
                        }
                    }
                    let w0 = if side == 1 { self.v[v0].prev } else { self.v[v0].next };
                    if w0 != v0 {
                        let dx0 = (self.pt(w0)[0] - self.pt(v0)[0]) * sign;
                        let dy0 = self.pt(w0)[1] - self.pt(v0)[1];
                        let dxn = (self.pt(v1)[0] - self.pt(w0)[0]) * sign;
                        if dxn < 0 && dy0 > 0 && (dx0 == 0 || (dx0 < 0 && dy0 * dx < dy * dx0)) {
                            v0 = w0;
                            dx = dxn;
                            continue;
                        }
                    }
                    break;
                }
            } else {
                let x = self.pt(v0)[0];
                let mut y0 = self.pt(v0)[1];
                let mut w0 = v0;
                loop {
                    let t = if side == 1 { self.v[w0].next } else { self.v[w0].prev };
                    if t != v0 && self.pt(t)[0] == x && self.pt(t)[1] <= y0 {
                        w0 = t;
                        y0 = self.pt(t)[1];
                    } else {
                        break;
                    }
                }
                v0 = w0;
                let mut y1 = self.pt(v1)[1];
                let mut w1 = v1;
                loop {
                    let t = if side == 1 { self.v[w1].prev } else { self.v[w1].next };
                    if t != v1 && self.pt(t)[0] == x && self.pt(t)[1] >= y1 {
                        w1 = t;
                        y1 = self.pt(t)[1];
                    } else {
                        break;
                    }
                }
                v1 = w1;
            }
            if side == 0 {
                v00 = v0;
                v10 = v1;
                v0 = h0.min_xy;
                v1 = h1.min_xy;
                sign = -1;
            }
        }
        self.v[v0].prev = v1;
        self.v[v1].next = v0;
        self.v[v00].next = v10;
        self.v[v10].prev = v00;
        if self.pt(h1.min_xy)[0] < self.pt(h0.min_xy)[0] {
            h0.min_xy = h1.min_xy;
        }
        if self.pt(h1.max_xy)[0] >= self.pt(h0.max_xy)[0] {
            h0.max_xy = h1.max_xy;
        }
        h0.max_yx = h1.max_yx;
        (true, v00, v10)
    }

    fn merge(&mut self, h0: &mut Hull, h1: &mut Hull) {
        if h1.max_xy == NONE {
            return;
        }
        if h0.max_xy == NONE {
            *h0 = *h1;
            return;
        }
        self.merge_stamp -= 1;
        let (mut to_prev0, mut first_new0, mut pending_head0, mut pending_tail0) = (NONE, NONE, NONE, NONE);
        let (mut to_prev1, mut first_new1, mut pending_head1, mut pending_tail1) = (NONE, NONE, NONE, NONE);
        let mut prev_point: P;
        let (joined, mut c0, mut c1) = self.merge_projection(h0, h1);
        if joined {
            let s = psub(self.pt(c1), self.pt(c0));
            let down: P = [0, 0, -1];
            let normal = pcross(down, s);
            let t = pcross(s, normal);
            let mut e = self.v[c0].edges;
            let mut start0 = NONE;
            if e != NONE {
                loop {
                    let d = psub(self.target_point(e), self.pt(c0));
                    if pdot(d, normal) == 0 && pdot(d, t) > 0 && (start0 == NONE || self.orientation(start0, e, s, down) == Orientation::Clockwise) {
                        start0 = e;
                    }
                    e = self.e[e].next;
                    if e == self.v[c0].edges {
                        break;
                    }
                }
            }
            e = self.v[c1].edges;
            let mut start1 = NONE;
            if e != NONE {
                loop {
                    let d = psub(self.target_point(e), self.pt(c1));
                    if pdot(d, normal) == 0 && pdot(d, t) > 0 && (start1 == NONE || self.orientation(start1, e, s, down) == Orientation::CounterClockwise) {
                        start1 = e;
                    }
                    e = self.e[e].next;
                    if e == self.v[c1].edges {
                        break;
                    }
                }
            }
            if start0 != NONE || start1 != NONE {
                self.find_edge_for_coplanar_faces(c0, c1, &mut start0, &mut start1);
                if start0 != NONE {
                    c0 = self.e[start0].target;
                }
                if start1 != NONE {
                    c1 = self.e[start1].target;
                }
            }
            prev_point = self.pt(c1);
            prev_point[2] += 1;
        } else {
            prev_point = self.pt(c1);
            prev_point[0] += 1;
        }
        let (first0, first1) = (c0, c1);
        let mut first_run = true;
        loop {
            let s = psub(self.pt(c1), self.pt(c0));
            let r = psub(prev_point, self.pt(c0));
            let rxs = pcross(r, s);
            let sxrxs = pcross(s, rxs);
            let mut min_cot0 = Rational::new(0, 0);
            let min0 = self.find_max_angle(false, c0, s, rxs, sxrxs, &mut min_cot0);
            let mut min_cot1 = Rational::new(0, 0);
            let min1 = self.find_max_angle(true, c1, s, rxs, sxrxs, &mut min_cot1);
            if min0 == NONE && min1 == NONE {
                let e = self.new_edge_pair(c0, c1);
                self.link(e, e);
                self.v[c0].edges = e;
                let e = self.e[e].reverse;
                self.link(e, e);
                self.v[c1].edges = e;
                return;
            }
            let cmp = if min0 == NONE { 1 } else if min1 == NONE { -1 } else { min_cot0.compare(&min_cot1) };
            if first_run || if cmp >= 0 { !min_cot1.is_negative_infinity() } else { !min_cot0.is_negative_infinity() } {
                let e = self.new_edge_pair(c0, c1);
                if pending_tail0 != NONE {
                    self.e[pending_tail0].prev = e;
                } else {
                    pending_head0 = e;
                }
                self.e[e].next = pending_tail0;
                pending_tail0 = e;
                let e = self.e[e].reverse;
                if pending_tail1 != NONE {
                    self.e[pending_tail1].next = e;
                } else {
                    pending_head1 = e;
                }
                self.e[e].prev = pending_tail1;
                pending_tail1 = e;
            }
            let (mut e0, mut e1) = (min0, min1);
            if cmp == 0 {
                self.find_edge_for_coplanar_faces(c0, c1, &mut e0, &mut e1);
            }
            if cmp >= 0 && e1 != NONE {
                if to_prev1 != NONE {
                    let mut e = self.e[to_prev1].next;
                    while e != min1 {
                        let n = self.e[e].next;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                }
                if pending_tail1 != NONE {
                    if to_prev1 != NONE {
                        self.link(to_prev1, pending_head1);
                    } else {
                        let p = self.e[min1].prev;
                        self.link(p, pending_head1);
                        first_new1 = pending_head1;
                    }
                    self.link(pending_tail1, min1);
                    pending_head1 = NONE;
                    pending_tail1 = NONE;
                } else if to_prev1 == NONE {
                    first_new1 = min1;
                }
                prev_point = self.pt(c1);
                c1 = self.e[e1].target;
                to_prev1 = self.e[e1].reverse;
            }
            if cmp <= 0 && e0 != NONE {
                if to_prev0 != NONE {
                    let mut e = self.e[to_prev0].prev;
                    while e != min0 {
                        let n = self.e[e].prev;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                }
                if pending_tail0 != NONE {
                    if to_prev0 != NONE {
                        self.link(pending_head0, to_prev0);
                    } else {
                        let n = self.e[min0].next;
                        self.link(pending_head0, n);
                        first_new0 = pending_head0;
                    }
                    self.link(min0, pending_tail0);
                    pending_head0 = NONE;
                    pending_tail0 = NONE;
                } else if to_prev0 == NONE {
                    first_new0 = min0;
                }
                prev_point = self.pt(c0);
                c0 = self.e[e0].target;
                to_prev0 = self.e[e0].reverse;
            }
            if c0 == first0 && c1 == first1 {
                if to_prev0 == NONE {
                    self.link(pending_head0, pending_tail0);
                    self.v[c0].edges = pending_tail0;
                } else {
                    let mut e = self.e[to_prev0].prev;
                    while e != first_new0 {
                        let n = self.e[e].prev;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                    if pending_tail0 != NONE {
                        self.link(pending_head0, to_prev0);
                        self.link(first_new0, pending_tail0);
                    }
                }
                if to_prev1 == NONE {
                    self.link(pending_tail1, pending_head1);
                    self.v[c1].edges = pending_tail1;
                } else {
                    let mut e = self.e[to_prev1].next;
                    while e != first_new1 {
                        let n = self.e[e].next;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                    if pending_tail1 != NONE {
                        self.link(to_prev1, pending_head1);
                        self.link(pending_tail1, first_new1);
                    }
                }
                return;
            }
            first_run = false;
        }
    }

    fn compute_internal(&mut self, start: usize, end: usize) -> Hull {
        let n = end - start;
        match n {
            0 => return EMPTY,
            1 => {
                let v = start;
                self.v[v].edges = NONE;
                self.v[v].next = v;
                self.v[v].prev = v;
                return Hull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
            }
            2 => {
                let (mut v, mut w) = (start, start + 1);
                let result;
                if self.pt(v) != self.pt(w) {
                    let dx = self.pt(v)[0] - self.pt(w)[0];
                    let dy = self.pt(v)[1] - self.pt(w)[1];
                    if dx == 0 && dy == 0 {
                        if self.pt(v)[2] > self.pt(w)[2] {
                            std::mem::swap(&mut v, &mut w);
                        }
                        self.v[v].next = v;
                        self.v[v].prev = v;
                        result = Hull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
                    } else {
                        self.v[v].next = w;
                        self.v[v].prev = w;
                        self.v[w].next = v;
                        self.v[w].prev = v;
                        let (min_xy, max_xy) = if dx < 0 || (dx == 0 && dy < 0) { (v, w) } else { (w, v) };
                        let (min_yx, max_yx) = if dy < 0 || (dy == 0 && dx < 0) { (v, w) } else { (w, v) };
                        result = Hull { min_xy, max_xy, min_yx, max_yx };
                    }
                    let e = self.new_edge_pair(v, w);
                    self.link(e, e);
                    self.v[v].edges = e;
                    let e = self.e[e].reverse;
                    self.link(e, e);
                    self.v[w].edges = e;
                } else {
                    self.v[v].edges = NONE;
                    self.v[v].next = v;
                    self.v[v].prev = v;
                    result = Hull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
                }
                return result;
            }
            _ => {}
        }
        let split0 = start + n / 2;
        let p = self.pt(split0 - 1);
        let mut split1 = split0;
        while split1 < end && self.pt(split1) == p {
            split1 += 1;
        }
        let mut result = self.compute_internal(start, split0);
        let mut hull1 = self.compute_internal(split1, end);
        self.merge(&mut result, &mut hull1);
        result
    }
}

/// `btConvexHullInternal::compute`'s quantisation: the points snapped to Bullet's integer grid
/// (extent over 10216, in the double precision Blender builds Bullet with) as `(medium, maximum, minimum)` axes.
fn snapped(points: &[[f32; 3]]) -> Vec<P> {
    let points: Vec<[f64; 3]> = points.iter().map(|p| p.map(f64::from)).collect();
    let (mut min, mut max) = ([1e30f64; 3], [-1e30f64; 3]);
    for p in &points {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    let s = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let max_axis = if s[0] < s[1] { if s[1] < s[2] { 2 } else { 1 } } else if s[0] < s[2] { 2 } else { 0 };
    let mut min_axis = if s[0] < s[1] { if s[0] < s[2] { 0 } else { 2 } } else if s[1] < s[2] { 1 } else { 2 };
    if min_axis == max_axis {
        min_axis = (max_axis + 1) % 3;
    }
    let med_axis = 3 - max_axis - min_axis;
    let mut s = [s[0] / 10216.0, s[1] / 10216.0, s[2] / 10216.0];
    if (med_axis + 1) % 3 != max_axis {
        s = [s[0] * -1.0, s[1] * -1.0, s[2] * -1.0];
    }
    let inverse = s.map(|x| if x != 0.0 { 1.0 / x } else { x });
    let center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
    points
        .iter()
        .map(|p| {
            let q = [(p[0] - center[0]) * inverse[0], (p[1] - center[1]) * inverse[1], (p[2] - center[2]) * inverse[2]];
            [q[med_axis] as i32 as i64, q[max_axis] as i32 as i64, q[min_axis] as i32 as i64]
        })
        .collect()
}

/// `btAlignedObjectArray::quickSort` over `lo..=hi`: unstable, so which of two coincident points
/// comes first, and with it the one the hull keeps, is Bullet's.
fn quick_sort<K: PartialOrd>(items: &mut [usize], key: &impl Fn(usize) -> K, lo: usize, hi: usize) {
    let (mut i, mut j) = (lo as isize, hi as isize);
    let pivot = items[(lo + hi) / 2];
    while i <= j {
        while key(items[i as usize]) < key(pivot) {
            i += 1;
        }
        while key(pivot) < key(items[j as usize]) {
            j -= 1;
        }
        if i <= j {
            items.swap(i as usize, j as usize);
            i += 1;
            j -= 1;
        }
    }
    if (lo as isize) < j {
        quick_sort(items, key, lo, j as usize);
    }
    if i < hi as isize {
        quick_sort(items, key, i as usize, hi);
    }
}

/// The faces of the convex hull of `points` as Blender reads them from Bullet: each a loop of
/// indices into `points`, starting at the target of the face's first edge.
pub fn hull_faces(points: &[[f32; 3]]) -> Vec<Vec<usize>> {
    if points.is_empty() {
        return Vec::new();
    }
    let grid = snapped(points);
    let mut order: Vec<usize> = (0..points.len()).collect();
    if order.len() > 1 {
        let last = order.len() - 1;
        quick_sort(&mut order, &|i| (grid[i][1], grid[i][0], grid[i][2]), 0, last);
    }
    let v = order.iter().map(|&i| Vertex { next: NONE, prev: NONE, edges: NONE, point: grid[i], index: i, copy: -1 }).collect();
    let mut hull = Internal { v, e: Vec::new(), merge_stamp: -3 };
    let result = hull.compute_internal(0, points.len());
    if result.min_xy == NONE {
        return Vec::new();
    }
    // `btConvexHullComputer::compute`: copy the graph in breadth-first order into half-edges.
    let mut old: Vec<usize> = Vec::new();
    let copy_of = |hull: &mut Internal, old: &mut Vec<usize>, v: usize| -> usize {
        if hull.v[v].copy < 0 {
            hull.v[v].copy = old.len() as i64;
            old.push(v);
        }
        hull.v[v].copy as usize
    };
    copy_of(&mut hull, &mut old, result.min_xy);
    let (mut out_next, mut out_target): (Vec<isize>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut copied = 0;
    while copied < old.len() {
        let v = old[copied];
        let first = hull.v[v].edges;
        if first != NONE {
            let (mut first_copy, mut prev_copy) = (usize::MAX, usize::MAX);
            let mut e = first;
            loop {
                if hull.e[e].copy < 0 {
                    let s = out_target.len();
                    let target = hull.e[e].target;
                    let t = copy_of(&mut hull, &mut old, target);
                    out_target.extend([t, copied]);
                    out_next.extend([0, 0]);
                    hull.e[e].copy = s as i64;
                    let r = hull.e[e].reverse;
                    hull.e[r].copy = s as i64 + 1;
                }
                let c = hull.e[e].copy as usize;
                if prev_copy != usize::MAX {
                    out_next[c] = prev_copy as isize - c as isize;
                } else {
                    first_copy = c;
                }
                prev_copy = c;
                e = hull.e[e].next;
                if e == first {
                    break;
                }
            }
            out_next[first_copy] = prev_copy as isize - first_copy as isize;
        }
        copied += 1;
    }
    let mut faces = Vec::new();
    for &v in &old {
        let first = hull.v[v].edges;
        if first == NONE {
            continue;
        }
        let mut e = first;
        loop {
            if hull.e[e].copy >= 0 {
                let start = hull.e[e].copy as usize;
                let mut face = Vec::new();
                let mut c = start;
                loop {
                    face.push(hull.v[old[out_target[c]]].index);
                    let r = c ^ 1;
                    c = (r as isize + out_next[r]) as usize;
                    if c == start {
                        break;
                    }
                }
                faces.push(face);
                let mut f = e;
                loop {
                    hull.e[f].copy = -1;
                    f = hull.e[hull.e[f].reverse].prev;
                    if f == e {
                        break;
                    }
                }
            }
            e = hull.e[e].next;
            if e == first {
                break;
            }
        }
    }
    faces
}
