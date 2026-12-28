//! Large-scale straight-structure rejection (LSPR) on the stacked image.
//!
//! Ported from the upstream `core/lsp.py` algorithm. The detector works on
//! block-averaged high-pass structure, refines candidates with full-resolution
//! strip profiles, and subtracts the fitted per-segment amplitude. The
//! frame-domain gate uses the same forward transforms that produced the
//! Drizzle stack to map each candidate back to selected input frames.

use super::DropProjector;
use crate::frame::Frame;
use crate::pws::{linear_quantile_f64, median_f64_slice, select_median};
use std::collections::HashSet;

const LSP_DS: usize = 4;
const LSP_HP_PX: f64 = 40.0;
const LSP_Q: f64 = 0.86;
const LSP_K: usize = 32;
const LSP_DBIN: f64 = 8.0;
const LSP_TSTEP: f64 = 4.0;
const LSP_DMAX: isize = 40;
const LSP_ZMIN: f64 = 6.0;
const LSP_SEEDS: usize = 80;
const LSP_SCAN_DRHO: f64 = 48.0;
const LSP_SCAN_STEP: f64 = 16.0;
const LSP_COARSE: f64 = 6.0;
const LSP_NMEAS: usize = 12;
const LSP_NZ: usize = 10;
const LSP_SCAN_SEEDS: usize = 160;
const LSP_SAMPLES: f64 = 1.5e6;

const LSP_ZSUM: f64 = 14.0;
const LSP_CV: f64 = 0.45;
const LSP_POS: f64 = 0.90;
const LSP_COVER: f64 = 0.55;
const LSP_WMIN: f64 = 0.9;
const LSP_WMAX: f64 = 8.0;
const LSP_AMP: f64 = 1.0;
const LSP_AMPMAX: f64 = 6.0;
const LSP_STRAIGHT: f64 = 2.0;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LspReport {
    pub structures: usize,
    pub vetoed: usize,
    pub pixels: usize,
}

#[derive(Clone)]
struct Structure {
    theta: f64,
    rho: f64,
    width: f64,
    amp: f64,
    sig: f64,
    zsum: f64,
    cv: f64,
    pos: f64,
    cover: f64,
    straight: f64,
    amp_k: Vec<f64>,
    pos_k: Vec<f64>,
    prof_s: Vec<f64>,
}

#[derive(Clone, Copy)]
struct FieldPoint {
    x: f32,
    y: f32,
    value: f32,
    mask: bool,
}

struct Field {
    points: Vec<FieldPoint>,
}

struct CellMap {
    theta: f64,
    lo: f64,
    dbin: f64,
    srange: f64,
    nb: usize,
    k: usize,
    z: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Candidate {
    theta: f64,
    rho: f64,
    z: f64,
}

#[derive(Clone, Copy)]
struct Peak {
    d0: f64,
    amp: f64,
    sd: f64,
    ok: bool,
    width: f64,
}

struct Follow {
    a: f64,
    b: f64,
    widths: Vec<f64>,
    res_rms: f64,
}

struct Strip {
    values: Vec<f64>,
    d: Vec<f64>,
    s: Vec<f64>,
    ns: usize,
    nd: usize,
}

#[derive(Clone, Copy)]
struct StripSpec {
    theta: f64,
    rho: f64,
    dmax: f64,
    dstep: f64,
    sstep: f64,
}

#[derive(Clone, Copy)]
struct CellParams {
    k: usize,
    dbin: f64,
    pmin: f64,
    pmax: f64,
}

struct CellScratch {
    pr: Vec<f32>,
    ss: Vec<f32>,
}

#[derive(Clone, Copy)]
struct MeasureSpec {
    k: usize,
    iterations: usize,
    sstep: f64,
    dstep: f64,
    dmax: f64,
}

#[derive(Clone, Copy)]
struct GateParams {
    wfac: f64,
    off0: f64,
    off1: f64,
    search: f64,
}

#[derive(Clone, Copy)]
struct GateLine {
    theta: f64,
    rho: f64,
    width: f64,
}

const CELL_PARAMS: CellParams = CellParams {
    k: LSP_K,
    dbin: LSP_DBIN,
    pmin: 0.02,
    pmax: 0.60,
};
const MEASURE_FULL: MeasureSpec = MeasureSpec {
    k: LSP_K,
    iterations: 4,
    sstep: 2.0,
    dstep: 0.5,
    dmax: 12.0,
};

fn quantile_f32(values: &mut [f32], quantile: f64) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let rank = (values.len() - 1) as f64 * quantile.clamp(0.0, 1.0);
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let fraction = (rank - lower as f64) as f32;
    let (_, low, _) = values.select_nth_unstable_by(lower, f32::total_cmp);
    let low = *low;
    if lower == upper {
        return Some(low);
    }
    let (_, high, _) =
        values[lower + 1..].select_nth_unstable_by(upper - lower - 1, f32::total_cmp);
    Some(low + (*high - low) * fraction)
}

fn median_finite(values: &mut [f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    median_f64_slice(&mut finite)
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn stddev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = mean(values);
    (values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

fn median_abs_deviation(values: &mut [f64]) -> f64 {
    let Some(center) = median_f64_slice(values) else {
        return 0.0;
    };
    let mut deviations: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    median_f64_slice(&mut deviations).unwrap_or(0.0) * 1.4826
}

fn pixel_sigma(image: &[f32], width: usize, height: usize) -> f64 {
    let target_samples = 1_000_000.0_f64;
    let stride = ((image.len() as f64 / target_samples).sqrt().ceil() as usize).max(2);
    let mut differences = Vec::new();
    for y in (0..height).step_by(stride) {
        for x in (0..width).step_by(stride) {
            let value = image[y * width + x];
            if !value.is_finite() {
                continue;
            }
            if x + stride < width {
                let other = image[y * width + x + stride];
                if other.is_finite() {
                    differences.push(other - value);
                }
            }
            if y + stride < height {
                let other = image[(y + stride) * width + x];
                if other.is_finite() {
                    differences.push(other - value);
                }
            }
        }
    }
    if differences.len() < 1000 {
        return 1.0e-5;
    }
    let mut working = differences.clone();
    let center = select_median(&mut working).unwrap_or(0.0);
    for value in &mut differences {
        *value = (*value - center).abs();
    }
    let mad = select_median(&mut differences).unwrap_or(0.0) as f64;
    1.4826 * mad / 2.0_f64.sqrt()
}

fn erode_mask(mask: &mut [bool], rows: usize, cols: usize) {
    let source = mask.to_vec();
    for y in 0..rows {
        for x in 0..cols {
            let index = y * cols + x;
            if !source[index] {
                mask[index] = false;
                continue;
            }
            let ok = (x == 0 || source[index - 1])
                && (x + 1 == cols || source[index + 1])
                && (y == 0 || source[index - cols])
                && (y + 1 == rows || source[index + cols]);
            mask[index] = ok;
        }
    }
}

fn box1(src: &[f32], dst: &mut [f32], rows: usize, cols: usize, half: usize, vertical: bool) {
    if vertical {
        let mut prefix = vec![0.0_f64; rows + 1];
        for x in 0..cols {
            prefix[0] = 0.0;
            for y in 0..rows {
                prefix[y + 1] = prefix[y] + f64::from(src[y * cols + x]);
            }
            for y in 0..rows {
                let lo = y.saturating_sub(half);
                let hi = (y + half + 1).min(rows);
                dst[y * cols + x] = ((prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64) as f32;
            }
        }
    } else {
        let mut prefix = vec![0.0_f64; cols + 1];
        for y in 0..rows {
            prefix[0] = 0.0;
            for x in 0..cols {
                prefix[x + 1] = prefix[x] + f64::from(src[y * cols + x]);
            }
            for x in 0..cols {
                let lo = x.saturating_sub(half);
                let hi = (x + half + 1).min(cols);
                dst[y * cols + x] = ((prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64) as f32;
            }
        }
    }
}

fn smooth_box3(field: &[f32], rows: usize, cols: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.3 {
        return field.to_vec();
    }
    let half = ((((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round() as usize).max(1);
    let mut current = field.to_vec();
    let mut buffer = vec![0.0_f32; field.len()];
    for _ in 0..3 {
        box1(&current, &mut buffer, rows, cols, half, false);
        std::mem::swap(&mut current, &mut buffer);
    }
    for _ in 0..3 {
        box1(&current, &mut buffer, rows, cols, half, true);
        std::mem::swap(&mut current, &mut buffer);
    }
    current
}

fn build_field(
    image: &[f32],
    width: usize,
    height: usize,
    ds: usize,
    step: usize,
    hp_px: f64,
    q: f64,
) -> Option<Field> {
    let bw = width / ds;
    let bh = height / ds;
    if bw < 4 || bh < 4 {
        return None;
    }
    let mut blocks = vec![f32::NAN; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for dy in 0..ds {
                for dx in 0..ds {
                    let value = image[(by * ds + dy) * width + bx * ds + dx];
                    if value.is_finite() {
                        sum += f64::from(value);
                        count += 1;
                    }
                }
            }
            if count * 2 >= ds * ds {
                blocks[by * bw + bx] = (sum / count as f64) as f32;
            }
        }
    }
    let mut ok: Vec<bool> = blocks.iter().map(|value| value.is_finite()).collect();
    if ok.iter().any(|value| *value) {
        erode_mask(&mut ok, bh, bw);
    }
    if ok.iter().filter(|value| **value).count() < 100 {
        return None;
    }
    let mut valid: Vec<f32> = blocks
        .iter()
        .zip(&ok)
        .filter_map(|(&value, &use_value)| use_value.then_some(value))
        .collect();
    let fill = select_median(&mut valid)?;
    let mut filled = blocks.clone();
    for (index, value) in filled.iter_mut().enumerate() {
        if !ok[index] {
            *value = fill;
        }
    }
    let background = smooth_box3(&filled, bh, bw, (hp_px / ds as f64).max(1.0));
    let mut highpass = vec![0.0_f32; bw * bh];
    for index in 0..highpass.len() {
        highpass[index] = filled[index] - background[index];
    }
    let mut threshold_values: Vec<f32> = highpass
        .iter()
        .zip(&ok)
        .filter_map(|(&value, &use_value)| use_value.then_some(value))
        .collect();
    let threshold = quantile_f32(&mut threshold_values, q)?;
    let mut points = Vec::new();
    for by in (0..bh).step_by(step) {
        for bx in (0..bw).step_by(step) {
            let index = by * bw + bx;
            if !ok[index] {
                continue;
            }
            let masked = highpass[index] > threshold;
            points.push(FieldPoint {
                x: (bx as f64 + 0.5) as f32 * ds as f32,
                y: (by as f64 + 0.5) as f32 * ds as f32,
                value: highpass[index],
                mask: masked,
            });
        }
    }
    if points.len() < 100 {
        return None;
    }
    Some(Field { points })
}

fn cellmap(
    field: &Field,
    theta: f64,
    params: CellParams,
    scratch: &mut CellScratch,
) -> Option<CellMap> {
    let k = params.k;
    let dbin = params.dbin;
    let pr = &mut scratch.pr;
    let ss = &mut scratch.ss;
    let count = field.points.len();
    if count == 0 {
        return None;
    }
    pr.clear();
    ss.clear();
    pr.reserve(count);
    ss.reserve(count);
    let radians = theta.to_radians();
    let c = radians.cos() as f32;
    let s = radians.sin() as f32;
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut s0, mut s1) = (f32::INFINITY, f32::NEG_INFINITY);
    for point in &field.points {
        let r = point.x * c + point.y * s;
        let t = point.y * c - point.x * s;
        pr.push(r);
        ss.push(t);
        lo = lo.min(r);
        hi = hi.max(r);
        s0 = s0.min(t);
        s1 = s1.max(t);
    }
    let nb = ((f64::from(hi - lo) / dbin).floor() as usize)
        .saturating_add(1)
        .max(1);
    let mut totals = vec![0.0_f64; nb * k];
    let mut masked = vec![0.0_f64; nb * k];
    for index in 0..count {
        let ri =
            (((pr[index] - lo) as f64 / dbin).floor() as isize).clamp(0, nb as isize - 1) as usize;
        let si = (((ss[index] - s0) as f64 * k as f64 / (f64::from(s1 - s0)).max(1.0e-9)).floor()
            as isize)
            .clamp(0, k as isize - 1) as usize;
        let slot = ri * k + si;
        totals[slot] += 1.0;
        if field.points[index].mask {
            masked[slot] += 1.0;
        }
    }
    let mut p = vec![0.0_f64; nb * k];
    let mut v = vec![0.0_f64; nb * k];
    for index in 0..p.len() {
        let probability = masked[index] / totals[index].max(1.0);
        p[index] = probability;
        let clipped = probability.clamp(params.pmin, params.pmax);
        v[index] = clipped * (1.0 - clipped) / totals[index].max(1.0);
    }
    let idx = |row: isize| row.clamp(0, nb as isize - 1) as usize;
    let mut z = vec![f32::NAN; nb * k];
    for row in 0..nb {
        let rows = |shift: isize| idx(row as isize + shift);
        for col in 0..k {
            let mut ok = totals[row * k + col] >= 6.0;
            for shift in [-1_isize, 1, -3, 3, -4, 4] {
                let neighbor = rows(shift) * k + col;
                if totals[neighbor] < 6.0 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let at = |shift: isize| {
                let neighbor = rows(shift) * k + col;
                (p[neighbor], v[neighbor])
            };
            let (left, _) = at(-1);
            let (right, _) = at(1);
            let (far_left3, _) = at(-3);
            let (far_left4, _) = at(-4);
            let (far_right3, _) = at(3);
            let (far_right4, _) = at(4);
            let signal = 0.25 * left + 0.5 * p[row * k + col] + 0.25 * right
                - 0.25 * (far_left3 + far_left4 + far_right3 + far_right4);
            let (_, v_left) = at(-1);
            let (_, v_right) = at(1);
            let (_, v_far_left3) = at(-3);
            let (_, v_far_left4) = at(-4);
            let (_, v_far_right3) = at(3);
            let (_, v_far_right4) = at(4);
            let variance = 0.25 * (0.25 * v_left + v[row * k + col] + 0.25 * v_right)
                + 0.0625 * (v_far_left3 + v_far_left4 + v_far_right3 + v_far_right4);
            z[row * k + col] = (signal / variance.max(1.0e-12).sqrt()) as f32;
        }
    }
    Some(CellMap {
        theta,
        lo: f64::from(lo),
        dbin,
        srange: f64::from(s1 - s0),
        nb,
        k,
        z,
    })
}

fn score_map(cm: &CellMap, dmax: isize, zclip: (f64, f64)) -> Vec<f32> {
    let rows = (2 * dmax + 1) as usize;
    let nb = cm.nb;
    let k = cm.k;
    let mut scores = vec![f32::NAN; rows * nb];
    for di in 0..rows {
        let shear = (di as isize - dmax) as f64;
        for j in 0..nb {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for segment in 0..k {
                let shift = shear * segment as f64 / (k - 1).max(1) as f64;
                let base = shift.floor() as isize;
                let fraction = shift - base as f64;
                let row0 = (j as isize + base).clamp(0, nb as isize - 1) as usize;
                let row1 = (j as isize + base + 1).clamp(0, nb as isize - 1) as usize;
                let z0 = cm.z[row0 * k + segment];
                let z1 = cm.z[row1 * k + segment];
                if z0.is_finite() && z1.is_finite() {
                    let value = (1.0 - fraction) * f64::from(z0) + fraction * f64::from(z1);
                    sum += value.clamp(zclip.0, zclip.1);
                    count += 1;
                }
            }
            if count >= 4.max(k / 2) {
                scores[di * nb + j] = (sum / (count as f64).sqrt()) as f32;
            }
        }
    }
    scores
}

fn locate(cm: &CellMap, j: usize, shear: isize) -> Option<(f64, f64)> {
    let k = cm.k;
    let nb = cm.nb;
    let mut points = Vec::with_capacity(k);
    for segment in 0..k {
        let shift = shear as f64 * segment as f64 / (k - 1).max(1) as f64;
        let base = shift.floor() as isize;
        let fraction = shift - base as f64;
        let row0 = (j as isize + base).clamp(0, nb as isize - 1) as usize;
        let row1 = (j as isize + base + 1).clamp(0, nb as isize - 1) as usize;
        let z0 = cm.z[row0 * k + segment];
        let z1 = cm.z[row1 * k + segment];
        if !(z0.is_finite() && z1.is_finite()) {
            continue;
        }
        let value = (1.0 - fraction) * f64::from(z0) + fraction * f64::from(z1);
        let weight = value.clamp(0.0, 6.0);
        if weight > 0.8 {
            points.push((segment as f64, j as f64 + shift, weight));
        }
    }
    if points.len() < 5 {
        return None;
    }
    let sw: f64 = points.iter().map(|point| point.2).sum();
    let sk: f64 = points.iter().map(|point| point.2 * point.0).sum();
    let sr: f64 = points.iter().map(|point| point.2 * point.1).sum();
    let skk: f64 = points.iter().map(|point| point.2 * point.0 * point.0).sum();
    let skr: f64 = points.iter().map(|point| point.2 * point.0 * point.1).sum();
    let det = sw * skk - sk * sk;
    let (b, a) = if det.abs() < 1.0e-9 {
        (0.0, sr / sw.max(1.0e-9))
    } else {
        let b = (sw * skr - sk * sr) / det;
        let a = (sr - b * sk) / sw;
        (b, a)
    };
    let dth = (-(b * cm.dbin * k as f64 / cm.srange.max(1.0)).atan())
        .to_degrees()
        .clamp(-3.0, 3.0);
    let rho = cm.lo + (a + b * (k - 1) as f64 * 0.5 + 0.5) * cm.dbin;
    Some((cm.theta + dth, rho))
}

fn candidates(field: &Field) -> Vec<Candidate> {
    let mut scratch = CellScratch {
        pr: Vec::new(),
        ss: Vec::new(),
    };
    let mut raw = Vec::new();
    let mut theta = 0.0_f64;
    while theta < 180.0 {
        let Some(cm) = cellmap(field, theta, CELL_PARAMS, &mut scratch) else {
            theta += LSP_TSTEP;
            continue;
        };
        let scores = score_map(&cm, LSP_DMAX, (-2.0, 5.0));
        let rows = (2 * LSP_DMAX + 1) as usize;
        let mut local = Vec::new();
        for row in 0..rows {
            for col in 0..cm.nb {
                let value = scores[row * cm.nb + col];
                if !value.is_finite() || f64::from(value) < LSP_ZMIN {
                    continue;
                }
                let mut is_max = true;
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let rr = row as isize + dy;
                        let cc = col as isize + dx;
                        if rr < 0 || cc < 0 || rr >= rows as isize || cc >= cm.nb as isize {
                            continue;
                        }
                        let neighbor = scores[rr as usize * cm.nb + cc as usize];
                        if neighbor > value {
                            is_max = false;
                        }
                    }
                }
                if is_max {
                    local.push((value, row, col));
                }
            }
        }
        local.sort_by(|left, right| right.0.total_cmp(&left.0));
        for &(value, row, col) in local.iter().take(3) {
            let shear = row as isize - LSP_DMAX;
            if let Some((theta_refined, rho)) = locate(&cm, col, shear) {
                raw.push(Candidate {
                    theta: theta_refined,
                    rho,
                    z: f64::from(value),
                });
            }
        }
        theta += LSP_TSTEP;
    }
    raw.sort_by(|left, right| right.z.total_cmp(&left.z));
    let mut deduped = Vec::new();
    for candidate in raw {
        let duplicate = deduped.iter().any(|other: &Candidate| {
            (candidate.theta - other.theta).abs() <= 1.0
                && (candidate.rho - other.rho).abs() <= 12.0
        });
        if !duplicate {
            deduped.push(candidate);
        }
    }
    deduped
        .into_iter()
        .filter(|candidate| candidate.z >= LSP_ZMIN)
        .take(LSP_SEEDS)
        .collect()
}

/// Global coarse strip projection scan over high-pass block values.
/// Produces supplementary seeds with `z = 0.0` so they compete in coarse `|zs|`
/// ranking without displacing cell-map candidates from the `cell-Z` top-N list.
fn seed_scan(field: &Field) -> Vec<Candidate> {
    let finite_indices: Vec<usize> = field
        .points
        .iter()
        .enumerate()
        .filter_map(|(index, point)| point.value.is_finite().then_some(index))
        .collect();
    if finite_indices.len() < 1000 {
        return Vec::new();
    }
    let mut values: Vec<f64> = finite_indices
        .iter()
        .map(|&index| f64::from(field.points[index].value))
        .collect();
    let Some(med) = median_f64_slice(&mut values) else {
        return Vec::new();
    };
    let mut deviations: Vec<f64> = finite_indices
        .iter()
        .map(|&index| (f64::from(field.points[index].value) - med).abs())
        .collect();
    let mad = median_f64_slice(&mut deviations).unwrap_or(0.0) * 1.4826;
    if !mad.is_finite() || mad <= 0.0 {
        return Vec::new();
    }
    let mut raw = Vec::new();
    let mut theta = 0.0_f64;
    while theta < 180.0 {
        let radians = theta.to_radians();
        let c = radians.cos();
        let s = radians.sin();
        let projections: Vec<f64> = finite_indices
            .iter()
            .map(|&index| {
                let point = field.points[index];
                f64::from(point.x) * c + f64::from(point.y) * s
            })
            .collect();
        let p0 = projections.iter().copied().fold(f64::INFINITY, f64::min);
        let bins: Vec<usize> = projections
            .iter()
            .map(|&p| ((p - p0) / LSP_DBIN).floor().max(0.0) as usize)
            .collect();
        let nb = bins.iter().copied().max().unwrap_or(0) + 1;
        let mut counts = vec![0.0_f64; nb];
        let mut sums = vec![0.0_f64; nb];
        for (&bin, &index) in bins.iter().zip(&finite_indices) {
            counts[bin] += 1.0;
            sums[bin] += f64::from(field.points[index].value);
        }
        let good: Vec<usize> = (0..nb).filter(|&bin| counts[bin] >= 40.0).collect();
        if good.len() >= 8 {
            let mut residuals = vec![0.0_f64; nb];
            let mut good_values = Vec::with_capacity(good.len());
            for &bin in &good {
                let residual = sums[bin] / counts[bin] - med;
                residuals[bin] = residual;
                good_values.push(residual);
            }
            if let Some(gmed) = median_f64_slice(&mut good_values) {
                let mut gdev: Vec<f64> = good
                    .iter()
                    .map(|&bin| (residuals[bin] - gmed).abs())
                    .collect();
                let scale = median_f64_slice(&mut gdev).unwrap_or(0.0) * 1.4826;
                if scale.is_finite() && scale > 0.0 {
                    let mut scores = vec![0.0_f64; nb];
                    for &bin in &good {
                        scores[bin] = residuals[bin] / scale;
                    }
                    let mut order: Vec<usize> = (0..nb).collect();
                    order.sort_by(|&a, &b| scores[b].abs().total_cmp(&scores[a].abs()));
                    for &bin in order.iter().take(12) {
                        if scores[bin].abs() < 4.0 {
                            continue;
                        }
                        raw.push(Candidate {
                            theta,
                            rho: p0 + (bin as f64 + 0.5) * LSP_DBIN,
                            z: scores[bin],
                        });
                    }
                }
            }
        }
        theta += LSP_TSTEP;
    }
    raw.sort_by(|left, right| right.z.abs().total_cmp(&left.z.abs()));
    let mut selected: Vec<Candidate> = Vec::new();
    for candidate in raw {
        let duplicate = selected.iter().any(|other| {
            let mut angular = (candidate.theta - other.theta).abs();
            angular = angular.min(180.0 - angular);
            angular < 3.0 && (candidate.rho - other.rho).abs() < 40.0
        });
        if !duplicate {
            selected.push(Candidate {
                z: 0.0,
                ..candidate
            });
            if selected.len() >= LSP_SCAN_SEEDS {
                break;
            }
        }
    }
    selected
}

/// Selects the union of top `LSP_NMEAS` candidates by coarse `|zs|` and top
/// `LSP_NZ` candidates by `cell-Z`, matching upstream 2.7.117-D so faint long
/// trails with strong cell-map support are not dropped before full measurement.
fn select_union_candidates(screened: &[(f64, f64, f64, f64)]) -> Vec<(f64, f64)> {
    let key = |theta: f64, rho: f64| -> (i64, i64) {
        ((theta * 100.0).round() as i64, (rho * 10.0).round() as i64)
    };
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    for &(_, theta, rho, _) in screened.iter().take(LSP_NMEAS) {
        if seen.insert(key(theta, rho)) {
            selected.push((theta, rho));
        }
    }
    let mut by_cell_z: Vec<&(f64, f64, f64, f64)> = screened.iter().collect();
    by_cell_z.sort_by(|left, right| {
        right
            .3
            .total_cmp(&left.3)
            .then_with(|| right.0.total_cmp(&left.0))
            .then_with(|| right.1.total_cmp(&left.1))
            .then_with(|| right.2.total_cmp(&left.2))
    });
    for &&(_, theta, rho, _) in by_cell_z.iter().take(LSP_NZ) {
        if seen.insert(key(theta, rho)) {
            selected.push((theta, rho));
        }
    }
    selected
}

fn strip_with(
    width: usize,
    height: usize,
    spec: StripSpec,
    sample: impl Fn(usize, usize) -> f64,
) -> Option<Strip> {
    let radians = spec.theta.to_radians();
    let c = radians.cos();
    let s = radians.sin();
    let corners = [
        (0.0, 0.0),
        (width as f64, 0.0),
        (0.0, height as f64),
        (width as f64, height as f64),
    ];
    let mut pr_lo = f64::INFINITY;
    let mut pr_hi = f64::NEG_INFINITY;
    let mut ss_lo = f64::INFINITY;
    let mut ss_hi = f64::NEG_INFINITY;
    for (x, y) in corners {
        let pr = x * c + y * s;
        let ss = -x * s + y * c;
        pr_lo = pr_lo.min(pr);
        pr_hi = pr_hi.max(pr);
        ss_lo = ss_lo.min(ss);
        ss_hi = ss_hi.max(ss);
    }
    if spec.rho < pr_lo - 12.0 || spec.rho > pr_hi + 12.0 {
        return None;
    }
    let s0 = ss_lo - 8.0;
    let s1 = ss_hi + 8.0;
    let ns = (((s1 - s0) / spec.sstep).floor() as usize).max(8);
    let nd = ((2.0 * spec.dmax / spec.dstep).floor() as usize + 1).max(4);
    let mut d = Vec::with_capacity(nd);
    for j in 0..nd {
        d.push(-spec.dmax + j as f64 * spec.dstep);
    }
    let mut s_steps = Vec::with_capacity(ns);
    for i in 0..ns {
        s_steps.push(s0 + (i as f64 + 0.5) * spec.sstep);
    }
    let mut values = vec![f64::NAN; ns * nd];
    for (i, &s_value) in s_steps.iter().enumerate() {
        for (j, &d_value) in d.iter().enumerate() {
            let x = (spec.rho + d_value) * c - s_value * s;
            let y = (spec.rho + d_value) * s + s_value * c;
            if x.is_finite()
                && y.is_finite()
                && x > 0.5
                && y > 0.5
                && x < width as f64 - 1.5
                && y < height as f64 - 1.5
            {
                let x0 = x.floor() as usize;
                let y0 = y.floor() as usize;
                let x1 = (x0 + 1).min(width - 1);
                let y1 = (y0 + 1).min(height - 1);
                let fx = x - x0 as f64;
                let fy = y - y0 as f64;
                let v00 = sample(x0, y0);
                let v10 = sample(x1, y0);
                let v01 = sample(x0, y1);
                let v11 = sample(x1, y1);
                let value = v00 * (1.0 - fx) * (1.0 - fy)
                    + v10 * fx * (1.0 - fy)
                    + v01 * (1.0 - fx) * fy
                    + v11 * fx * fy;
                if value.is_finite() {
                    values[i * nd + j] = value;
                }
            }
        }
    }
    Some(Strip {
        values,
        d,
        s: s_steps,
        ns,
        nd,
    })
}

fn strip(image: &[f32], width: usize, height: usize, spec: StripSpec) -> Option<Strip> {
    strip_with(width, height, spec, |x, y| f64::from(image[y * width + x]))
}

fn strip_frame(frame: &Frame, spec: StripSpec) -> Option<Strip> {
    let width = frame.width();
    strip_with(width, frame.height(), spec, |x, y| {
        f64::from(frame.value_at(y * width + x))
    })
}

fn segment_ranges(ns: usize, k: usize) -> Vec<(usize, usize)> {
    let edge = |index: usize| ((index as f64 * ns as f64) / k as f64).floor() as usize;
    (0..k)
        .map(|index| {
            let start = edge(index);
            let end = edge(index + 1).max(start + 1).min(ns);
            (start, end)
        })
        .collect()
}

fn profiles(strip: &Strip, k: usize) -> Vec<f64> {
    let ranges = segment_ranges(strip.ns, k);
    let mut result = vec![f64::NAN; k * strip.nd];
    let mut scratch = Vec::new();
    for (segment, &(start, end)) in ranges.iter().enumerate() {
        for j in 0..strip.nd {
            scratch.clear();
            for i in start..end {
                let value = strip.values[i * strip.nd + j];
                if value.is_finite() {
                    scratch.push(value);
                }
            }
            result[segment * strip.nd + j] = median_f64_slice(&mut scratch).unwrap_or(f64::NAN);
        }
    }
    result
}

fn peak_of(row: &[f64], d: &[f64], wsearch: f64) -> Peak {
    const OFF_INNER: f64 = 5.0;
    const OFF_OUTER: f64 = 9.0;
    const ON_MIN: f64 = 1.5;
    let default_width = ON_MIN / 0.7;
    let off_indices: Vec<usize> = d
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            ((*value).abs() >= OFF_INNER && (*value).abs() <= OFF_OUTER).then_some(index)
        })
        .collect();
    let mut off_values: Vec<f64> = off_indices
        .iter()
        .filter_map(|&index| row[index].is_finite().then_some(row[index]))
        .collect();
    let search_indices: Vec<usize> = d
        .iter()
        .enumerate()
        .filter_map(|(index, value)| ((*value).abs() <= wsearch).then_some(index))
        .collect();
    if row.iter().all(|value| !value.is_finite()) || search_indices.len() < 5 {
        return Peak {
            d0: 0.0,
            amp: 0.0,
            sd: 1.0,
            ok: false,
            width: default_width,
        };
    }
    let base = if off_indices.is_empty() {
        0.0
    } else {
        median_f64_slice(&mut off_values).unwrap_or(0.0)
    };
    let y: Vec<f64> = search_indices
        .iter()
        .map(|&index| {
            let value = row[index] - base;
            if value.is_finite() {
                value
            } else {
                0.0
            }
        })
        .collect();
    if y.is_empty() {
        return Peak {
            d0: 0.0,
            amp: 0.0,
            sd: 1.0,
            ok: false,
            width: default_width,
        };
    }
    let mut best = 0_usize;
    for index in 1..y.len() {
        if y[index] > y[best] {
            best = index;
        }
    }
    let mut d0 = d[search_indices[best]];
    let mut amp = y[best];
    if best > 0 && best + 1 < y.len() {
        let (left, center, right) = (y[best - 1], y[best], y[best + 1]);
        let denominator = left - 2.0 * center + right;
        if denominator.abs() > 1.0e-30 {
            let shift = 0.5 * (left - right) / denominator;
            if shift.abs() <= 1.0 {
                d0 += shift * (d[1] - d[0]);
                amp = center - 0.25 * (left - right) * shift;
            }
        }
    }
    let half = 0.5 * amp;
    let above: Vec<f64> = search_indices
        .iter()
        .enumerate()
        .filter_map(|(index, &d_index)| {
            (y[index] >= half && (d[d_index] - d0).abs() <= 5.0).then_some((d[d_index] - d0).abs())
        })
        .collect();
    let fwhm = if above.len() >= 2 {
        2.0 * above.iter().copied().fold(0.0_f64, f64::max) + (d[1] - d[0])
    } else {
        2.0 * ON_MIN
    };
    let width = (ON_MIN / 0.7).max(fwhm / 2.355);
    let sd = if off_values.len() > 2 {
        let std = stddev(&off_values);
        let value = 1.2533 * std / (off_values.len() as f64).sqrt();
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    } else {
        1.0
    };
    Peak {
        d0,
        amp,
        sd,
        ok: true,
        width,
    }
}

fn weighted_fit(active: &[usize], d0: &[f64], z: &[f64]) -> (f64, f64) {
    let mut sw = 0.0;
    let mut sk = 0.0;
    let mut sy = 0.0;
    let mut skk = 0.0;
    let mut sky = 0.0;
    for &segment in active {
        let weight = z[segment].clamp(1.0, 6.0);
        let k = segment as f64;
        let value = d0[segment];
        sw += weight;
        sk += weight * k;
        sy += weight * value;
        skk += weight * k * k;
        sky += weight * k * value;
    }
    let det = sw * skk - sk * sk;
    if det.abs() < 1.0e-9 {
        (0.0, sy / sw.max(1.0e-9))
    } else {
        let b = (sw * sky - sk * sy) / det;
        let a = (sy - b * sk) / sw;
        (a, b)
    }
}

fn follow(profile: &[f64], d: &[f64], k_count: usize) -> Follow {
    let nd = d.len();
    let mut d0 = vec![0.0_f64; k_count];
    let mut z = vec![f64::NAN; k_count];
    let mut widths = vec![1.5 / 0.7; k_count];
    let mut valid = vec![false; k_count];
    for segment in 0..k_count {
        let row = &profile[segment * nd..(segment + 1) * nd];
        let peak = peak_of(row, d, 9.0);
        d0[segment] = peak.d0;
        widths[segment] = peak.width;
        valid[segment] = peak.ok;
        if peak.ok {
            z[segment] = peak.amp / peak.sd.max(1.0e-30);
        }
    }
    let mut active: Vec<usize> = (0..k_count)
        .filter(|&segment| valid[segment] && z[segment] >= 2.0)
        .collect();
    let mut a = 0.0;
    let mut b = 0.0;
    let mut res_rms = 9.9;
    if active.len() >= 6 {
        for _ in 0..2 {
            let (fit_a, fit_b) = weighted_fit(&active, &d0, &z);
            a = fit_a;
            b = fit_b;
            let residuals: Vec<f64> = active
                .iter()
                .map(|&segment| d0[segment] - (a + b * segment as f64))
                .collect();
            let mut scratch = residuals.clone();
            let medi = median_f64_slice(&mut scratch).unwrap_or(0.0);
            let mut abs_res: Vec<f64> =
                residuals.iter().map(|value| (value - medi).abs()).collect();
            let scaled = 1.4826 * median_f64_slice(&mut abs_res).unwrap_or(0.0) + 1.0e-9;
            let limit = (2.5 * scaled).max(1.5);
            let next: Vec<usize> = active
                .iter()
                .zip(&residuals)
                .filter_map(|(&segment, &residual)| (residual.abs() <= limit).then_some(segment))
                .collect();
            if next.len() == active.len() || next.len() < 6 {
                break;
            }
            active = next;
        }
        let residuals: Vec<f64> = active
            .iter()
            .map(|&segment| d0[segment] - (a + b * segment as f64))
            .collect();
        let mut scratch = residuals;
        res_rms = median_abs_deviation(&mut scratch);
    }
    Follow {
        a,
        b,
        widths,
        res_rms,
    }
}

fn measure(
    image: &[f32],
    width: usize,
    height: usize,
    theta: f64,
    rho: f64,
    sigma: f64,
    spec: MeasureSpec,
) -> Option<Structure> {
    let k_count = spec.k;
    let mut theta_fit = theta;
    let mut rho_fit = rho;
    for _ in 0..spec.iterations.max(1) {
        let strip_data = strip(
            image,
            width,
            height,
            StripSpec {
                theta: theta_fit,
                rho: rho_fit,
                dmax: spec.dmax,
                dstep: spec.dstep,
                sstep: spec.sstep,
            },
        )?;
        let profile = profiles(&strip_data, k_count);
        let follow_data = follow(&profile, &strip_data.d, k_count);
        let srange = if strip_data.s.len() > 1 {
            (strip_data.s[strip_data.s.len() - 1] - strip_data.s[0]).abs()
        } else {
            strip_data.values.len() as f64
        };
        let dth = (-(follow_data.b * k_count as f64).atan2(srange.max(1.0)))
            .to_degrees()
            .clamp(-3.0, 3.0);
        let drho = follow_data.a;
        theta_fit += dth;
        rho_fit += drho;
        if dth.abs() < 0.02 && drho.abs() < 0.5 {
            break;
        }
    }
    let strip_data = strip(
        image,
        width,
        height,
        StripSpec {
            theta: theta_fit,
            rho: rho_fit,
            dmax: spec.dmax,
            dstep: spec.dstep,
            sstep: spec.sstep,
        },
    )?;
    let profile = profiles(&strip_data, k_count);
    let follow_data = follow(&profile, &strip_data.d, k_count);
    let mut width_candidates: Vec<f64> = follow_data
        .widths
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let sw = median_f64_slice(&mut width_candidates)
        .unwrap_or(1.5 / 0.7)
        .clamp(1.5 / 0.7, 6.0);
    let half_on = (0.7 * sw).max(1.5);
    let off_min = (2.2 * sw).max(5.0);
    let off_max = (2.2 * sw + 4.0).max(9.0);
    let ranges = segment_ranges(strip_data.ns, k_count);
    let mut amp_k = vec![f64::NAN; k_count];
    let mut sdg = vec![f64::NAN; k_count];
    let mut pos_k = vec![0.0_f64; k_count];
    let mut prof_s = vec![0.0_f64; k_count];
    let mut scratch = Vec::new();
    for segment in 0..k_count {
        let (start, end) = ranges[segment];
        let fitted = follow_data.a + follow_data.b * segment as f64;
        pos_k[segment] = fitted;
        if end > start {
            prof_s[segment] = mean(&strip_data.s[start..end]);
        }
        let on: Vec<usize> = strip_data
            .d
            .iter()
            .enumerate()
            .filter_map(|(index, value)| ((*value - fitted).abs() <= half_on).then_some(index))
            .collect();
        let off: Vec<usize> = strip_data
            .d
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                ((*value - fitted).abs() >= off_min && (*value - fitted).abs() <= off_max)
                    .then_some(index)
            })
            .collect();
        if on.is_empty() || off.len() < 3 || end <= start {
            continue;
        }
        scratch.clear();
        for i in start..end {
            for &j in &on {
                let value = strip_data.values[i * strip_data.nd + j];
                if value.is_finite() {
                    scratch.push(value);
                }
            }
        }
        let mut on_copy = scratch.clone();
        let Some(a_on) = median_f64_slice(&mut on_copy) else {
            continue;
        };
        scratch.clear();
        for i in start..end {
            for &j in &on {
                let value = strip_data.values[i * strip_data.nd + j];
                if value.is_finite() {
                    scratch.push((value - a_on).abs());
                }
            }
        }
        let Some(s_on) = median_f64_slice(&mut scratch) else {
            continue;
        };
        let s_on = s_on * 1.4826;
        scratch.clear();
        for i in start..end {
            for &j in &off {
                let value = strip_data.values[i * strip_data.nd + j];
                if value.is_finite() {
                    scratch.push(value);
                }
            }
        }
        let mut off_copy = scratch.clone();
        let Some(a_off) = median_f64_slice(&mut off_copy) else {
            continue;
        };
        scratch.clear();
        for i in start..end {
            for &j in &off {
                let value = strip_data.values[i * strip_data.nd + j];
                if value.is_finite() {
                    scratch.push((value - a_off).abs());
                }
            }
        }
        let Some(s_off) = median_f64_slice(&mut scratch) else {
            continue;
        };
        let s_off = s_off * 1.4826;
        let on_count = ((end - start) * on.len()) as f64;
        let off_count = ((end - start) * off.len()) as f64;
        amp_k[segment] = a_on - a_off;
        sdg[segment] =
            1.2533 * (s_on * s_on / on_count.max(1.0) + s_off * s_off / off_count.max(1.0)).sqrt();
    }
    let mut zm = vec![f64::NAN; k_count];
    for index in 0..k_count {
        if amp_k[index].is_finite() && sdg[index].is_finite() {
            zm[index] = amp_k[index] / sdg[index].max(1.0e-30);
        }
    }
    let good: Vec<usize> = (0..k_count)
        .filter(|&index| {
            zm[index].is_finite() && amp_k[index].is_finite() && pos_k[index].is_finite()
        })
        .collect();
    if good.len() < 4.max(k_count / 2) {
        return None;
    }
    let z_vals: Vec<f64> = good.iter().map(|&index| zm[index]).collect();
    let a_vals: Vec<f64> = good.iter().map(|&index| amp_k[index]).collect();
    let zsum = z_vals.iter().sum::<f64>() / (good.len() as f64).sqrt();
    let mut amp_values = a_vals.clone();
    let amp = median_finite(&mut amp_values).unwrap_or(0.0);
    let cv = if good.len() > 2 {
        stddev(&a_vals) / mean(&a_vals).abs().max(1.0e-30)
    } else {
        9.9
    };
    let pos = z_vals.iter().filter(|value| **value > 0.0).count() as f64 / good.len() as f64;
    Some(Structure {
        theta: theta_fit,
        rho: rho_fit,
        width: sw,
        amp,
        sig: sigma,
        zsum,
        cv,
        pos,
        cover: good.len() as f64 / k_count as f64,
        straight: follow_data.res_rms,
        amp_k,
        pos_k,
        prof_s,
    })
}

fn accept(structure: &Structure) -> bool {
    let amplitude = structure.amp.abs();
    structure.zsum.abs() >= LSP_ZSUM
        && structure.cv <= LSP_CV
        && structure.pos >= LSP_POS
        && structure.cover >= LSP_COVER
        && (LSP_WMIN..=LSP_WMAX).contains(&structure.width)
        && amplitude >= LSP_AMP * structure.sig
        && amplitude <= LSP_AMPMAX * structure.sig
        && structure.straight <= LSP_STRAIGHT
}

fn coarse_rho(
    image: &[f32],
    width: usize,
    height: usize,
    theta: f64,
    rho0: f64,
    sigma: f64,
) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    let steps = (LSP_SCAN_DRHO / LSP_SCAN_STEP).round() as isize;
    for step in -steps..=steps {
        let rho = rho0 + step as f64 * LSP_SCAN_STEP;
        let Some(strip_data) = strip(
            image,
            width,
            height,
            StripSpec {
                theta,
                rho,
                dmax: 12.0,
                dstep: 2.0,
                sstep: 8.0,
            },
        ) else {
            continue;
        };
        let profile = profiles(&strip_data, 16);
        let off_indices: Vec<usize> = strip_data
            .d
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                ((*value).abs() >= 7.0 && (*value).abs() <= 11.0).then_some(index)
            })
            .collect();
        if off_indices.len() < 2 {
            continue;
        }
        let mut amps = Vec::new();
        for segment in 0..16 {
            let row = &profile[segment * strip_data.nd..(segment + 1) * strip_data.nd];
            let peak = peak_of(row, &strip_data.d, 9.0);
            if peak.ok && peak.amp.is_finite() {
                amps.push(peak.amp);
            }
        }
        if amps.len() < 3 {
            continue;
        }
        let mut finite_count = 0_usize;
        for i in 0..strip_data.ns {
            for &j in &off_indices {
                if strip_data.values[i * strip_data.nd + j].is_finite() {
                    finite_count += 1;
                }
            }
        }
        let vof = (finite_count as f64 / 16.0).max(1.0);
        let se = sigma * 1.2533 * (1.0 / vof).sqrt() * 1.5;
        let zs = amps
            .iter()
            .map(|amp| (amp / se.max(1.0e-30)).clamp(-8.0, 8.0))
            .sum::<f64>()
            / (amps.len() as f64).sqrt();
        if best.is_none_or(|(_, best_z)| zs.abs() > best_z.abs()) {
            best = Some((rho, zs));
        }
    }
    best.filter(|(_, zs)| zs.abs() >= LSP_COARSE)
}

fn interp_zero(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || x < xs[0] || x > xs[xs.len() - 1] {
        return 0.0;
    }
    let index = xs.partition_point(|value| *value < x);
    if index == 0 {
        return ys[0];
    }
    if index >= xs.len() {
        return ys[xs.len() - 1];
    }
    let x0 = xs[index - 1];
    let x1 = xs[index];
    if x1 <= x0 {
        return ys[index];
    }
    let fraction = (x - x0) / (x1 - x0);
    ys[index - 1] + fraction * (ys[index] - ys[index - 1])
}

fn apply_band(
    image: &mut [f32],
    width: usize,
    height: usize,
    structure: &Structure,
    wfrac: f64,
) -> usize {
    let mut rows = Vec::new();
    for ((amp, pos), prof) in structure
        .amp_k
        .iter()
        .zip(&structure.pos_k)
        .zip(&structure.prof_s)
    {
        if amp.is_finite() && pos.is_finite() && prof.is_finite() {
            rows.push((*prof, *amp, *pos));
        }
    }
    if rows.len() < 3 {
        return 0;
    }
    let mut amps: Vec<f64> = rows.iter().map(|row| row.1).collect();
    let median_amp = median_f64_slice(&mut amps).unwrap_or(0.0);
    let amplitude_limit = (3.0 * median_amp.abs()).max(1.0e-30);
    for row in &mut rows {
        row.1 = row.1.clamp(-amplitude_limit, amplitude_limit);
    }
    rows.sort_by(|left, right| left.0.total_cmp(&right.0));
    let prof_s: Vec<f64> = rows.iter().map(|row| row.0).collect();
    let amp_k: Vec<f64> = rows.iter().map(|row| row.1).collect();
    let pos_k: Vec<f64> = rows.iter().map(|row| row.2).collect();
    if prof_s.len() >= 2 && prof_s[prof_s.len() - 1] <= prof_s[0] {
        return 0;
    }
    let max_pos = pos_k
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let w = structure.width.max(0.8);
    let band = wfrac * w;
    let prefilter = band + max_pos;
    let theta = structure.theta.to_radians();
    let c = theta.cos();
    let s = theta.sin();
    let mut changed = 0_usize;
    for y in 0..height {
        let mut pr = y as f64 * s - structure.rho;
        let mut ss = y as f64 * c;
        for x in 0..width {
            if pr.abs() <= prefilter {
                let amp = interp_zero(ss, &prof_s, &amp_k);
                let pos = interp_zero(ss, &prof_s, &pos_k);
                let dd = pr - pos;
                if dd.abs() <= band {
                    let correction = amp * (-0.5 * (dd / w) * (dd / w)).exp();
                    image[y * width + x] -= correction as f32;
                    changed += 1;
                }
            }
            pr += c;
            ss -= s;
        }
    }
    changed
}

fn find_auto(
    image: &[f32],
    width: usize,
    height: usize,
    sigma_override: Option<f64>,
) -> Vec<Structure> {
    if width.min(height) < 128 || image.len() < width * height {
        return Vec::new();
    }
    let sigma = sigma_override
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or_else(|| pixel_sigma(image, width, height));
    if !sigma.is_finite() || sigma <= 0.0 {
        return Vec::new();
    }
    let step = ((image.len() as f64 / (LSP_SAMPLES * (LSP_DS * LSP_DS) as f64))
        .sqrt()
        .round() as usize)
        .max(1);
    let Some(field) = build_field(image, width, height, LSP_DS, step, LSP_HP_PX, LSP_Q) else {
        return Vec::new();
    };
    let mut candidates = candidates(&field);
    candidates.extend(seed_scan(&field));
    let mut screened = Vec::new();
    for candidate in candidates {
        if let Some((rho, zs)) =
            coarse_rho(image, width, height, candidate.theta, candidate.rho, sigma)
        {
            screened.push((zs.abs(), candidate.theta, rho, candidate.z));
        }
    }
    screened.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| right.3.total_cmp(&left.3))
            .then_with(|| right.1.total_cmp(&left.1))
            .then_with(|| right.2.total_cmp(&left.2))
    });
    let mut accepted: Vec<Structure> = Vec::new();
    for (theta, rho) in select_union_candidates(&screened) {
        let Some(structure) = measure(image, width, height, theta, rho, sigma, MEASURE_FULL) else {
            continue;
        };
        if !accept(&structure) {
            continue;
        }
        let duplicate = accepted.iter_mut().find(|existing| {
            let mut angular = (structure.theta - existing.theta).abs();
            angular = angular.min(180.0 - angular);
            angular < 0.6 && (structure.rho - existing.rho).abs() < 20.0
        });
        if let Some(existing) = duplicate {
            if structure.zsum.abs() > existing.zsum.abs() {
                *existing = structure;
            }
        } else {
            accepted.push(structure);
        }
    }
    accepted
}

fn line_amp_frame(
    frame: &Frame,
    theta: f64,
    rho: f64,
    width: f64,
    params: GateParams,
) -> Option<(f64, f64, f64)> {
    let dmax = params.search + params.off1 * width + 2.0;
    let strip_data = strip_frame(
        frame,
        StripSpec {
            theta,
            rho,
            dmax,
            dstep: 1.0,
            sstep: width.max(2.0),
        },
    )?;
    let nr = strip_data.ns;
    let kk = 8_usize.min(nr / 6).max(1);
    let profile = profiles(&strip_data, kk);
    let on_width = params.wfac * width;
    let off_inner = params.off0 * width;
    let off_outer = params.off1 * width;
    let search_steps = params.search.round() as isize;
    let mut amps = Vec::new();
    let mut errors = Vec::new();
    let mut shifts = Vec::new();
    for segment in 0..kk {
        let row = &profile[segment * strip_data.nd..(segment + 1) * strip_data.nd];
        let mut best: Option<(f64, f64, f64)> = None;
        for step in -search_steps..=search_steps {
            let shift = step as f64;
            let mut on = Vec::new();
            let mut off = Vec::new();
            for (index, &d_value) in strip_data.d.iter().enumerate() {
                let distance = (d_value - shift).abs();
                if distance <= on_width {
                    if row[index].is_finite() {
                        on.push(row[index]);
                    }
                } else if distance >= off_inner && distance <= off_outer && row[index].is_finite() {
                    off.push(row[index]);
                }
            }
            if on.len() < 2 || off.len() < 3 {
                continue;
            }
            let on_median = median_f64_slice(&mut on)?;
            let off_median = median_f64_slice(&mut off)?;
            let amp = on_median - off_median;
            if !amp.is_finite() {
                continue;
            }
            let mut off_deviations: Vec<f64> = off
                .iter()
                .map(|value| (*value - off_median).abs())
                .collect();
            let scatter = median_f64_slice(&mut off_deviations).unwrap_or(0.0);
            if best.is_none_or(|(best_amp, _, _)| amp.abs() > best_amp.abs()) {
                best = Some((amp, scatter, shift));
            }
        }
        if let Some((amp, scatter, shift)) = best {
            amps.push(amp);
            errors.push(1.2533 * 1.4826 * scatter / (3.0 * on_width).max(1.0).sqrt());
            shifts.push(shift);
        }
    }
    if amps.is_empty() {
        return None;
    }
    let mut z_values: Vec<f64> = amps
        .iter()
        .zip(&errors)
        .map(|(&amp, &error)| amp / error.max(1.0e-12))
        .collect();
    let amp = median_f64_slice(&mut amps)?;
    let z = median_f64_slice(&mut z_values).unwrap_or(0.0);
    let shift = median_f64_slice(&mut shifts)?;
    Some((amp, z, shift))
}

fn chord_points(
    width: usize,
    height: usize,
    theta: f64,
    rho: f64,
    margin: f64,
) -> Option<((f64, f64), (f64, f64))> {
    let radians = theta.to_radians();
    let c = radians.cos();
    let s = radians.sin();
    let ax = rho * c;
    let ay = rho * s;
    let dx = -s;
    let dy = c;
    let w = width as f64;
    let h = height as f64;
    let max_t = 3.0 * (w + h);
    let mut first = None;
    let mut last = None;
    let mut t = -max_t;
    while t <= max_t {
        let x = ax + dx * t;
        let y = ay + dy * t;
        if x >= margin && x < w - margin && y >= margin && y < h - margin {
            if first.is_none() {
                first = Some((x, y));
            }
            last = Some((x, y));
        }
        t += 1.0;
    }
    Some((first?, last?))
}

fn measure_frames(
    line: GateLine,
    width: usize,
    height: usize,
    active: &[(usize, DropProjector)],
    frames: &[Frame],
    slots: &[usize],
    params: GateParams,
) -> (Vec<f64>, Vec<f64>) {
    let Some((start, end)) = chord_points(width, height, line.theta, line.rho, 4.0) else {
        return (Vec::new(), Vec::new());
    };
    let mut amps = Vec::new();
    let mut zs = Vec::new();
    for &slot in slots {
        let (frame_index, projector) = &active[slot];
        if *frame_index >= frames.len() {
            continue;
        }
        let p1 = projector.canvas_point_to_source(start.0, start.1);
        let p2 = projector.canvas_point_to_source(end.0, end.1);
        if !(p1.0.is_finite() && p1.1.is_finite() && p2.0.is_finite() && p2.1.is_finite()) {
            continue;
        }
        let g1 = (p1.0 + 0.2 * (p2.0 - p1.0), p1.1 + 0.2 * (p2.1 - p1.1));
        let g2 = (p1.0 + 0.8 * (p2.0 - p1.0), p1.1 + 0.8 * (p2.1 - p1.1));
        let dl = (g2.0 - g1.0).hypot(g2.1 - g1.1);
        if !dl.is_finite() || dl <= 60.0 {
            continue;
        }
        let ux = (g2.0 - g1.0) / dl;
        let uy = (g2.1 - g1.1) / dl;
        let cth = uy;
        let sth = -ux;
        let theta_frame = sth.atan2(cth).to_degrees();
        let rho_frame = g1.0 * cth + g1.1 * sth;
        let width_frame = (line.width * projector.source_pixels_per_canvas()).max(0.7);
        if let Some((amp, z, _)) = line_amp_frame(
            &frames[*frame_index],
            theta_frame,
            rho_frame,
            width_frame,
            params,
        ) {
            amps.push(amp);
            zs.push(z);
        }
    }
    (amps, zs)
}

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_f64(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.state >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

fn frame_gate(
    structure: &Structure,
    width: usize,
    height: usize,
    active: &[(usize, DropProjector)],
    frames: &[Frame],
    frame_sigma: Option<f64>,
) -> bool {
    if active.len() < 2 {
        return true;
    }
    let sample_count = 10_usize.min(active.len());
    let mut slots = Vec::with_capacity(sample_count);
    for index in 0..sample_count {
        let slot = if sample_count == 1 {
            0
        } else {
            ((index as f64 * (active.len() - 1) as f64) / (sample_count - 1) as f64).round()
                as usize
        };
        if !slots.contains(&slot) {
            slots.push(slot);
        }
    }
    slots.sort_unstable();
    let params = GateParams {
        wfac: (0.65 * structure.width).max(1.5),
        off0: 4.0,
        off1: 8.0,
        search: 8.0,
    };
    let (amps, zs) = measure_frames(
        GateLine {
            theta: structure.theta,
            rho: structure.rho,
            width: structure.width,
        },
        width,
        height,
        active,
        frames,
        &slots,
        params,
    );
    if amps.is_empty() {
        return false;
    }
    let mut abs_amps: Vec<f64> = amps.iter().map(|value| value.abs()).collect();
    let amp_median = median_f64_slice(&mut abs_amps).unwrap_or(0.0);
    let mut z_values = zs;
    let z_median = median_f64_slice(&mut z_values).unwrap_or(f64::NAN);
    let Some(chord) = chord_points(width, height, structure.theta, structure.rho, 4.0) else {
        return false;
    };
    let radians = structure.theta.to_radians();
    let c = radians.cos();
    let s = radians.sin();
    let r0 = chord.0 .0 * c + chord.0 .1 * s;
    let r1 = chord.1 .0 * c + chord.1 .1 * s;
    let span = width as f64 + height as f64;
    let rmin = r0.min(r1) - 0.05 * span;
    let rmax = r0.max(r1) + 0.05 * span;
    let mut rng = Lcg::new(11);
    let mut controls = Vec::with_capacity(5);
    for _ in 0..5 {
        let mut theta_control = 0.0;
        let mut rho_control = 0.0;
        for _ in 0..8 {
            theta_control = rng.next_f64() * 180.0;
            rho_control = rmin + rng.next_f64() * (rmax - rmin);
            if (rho_control - structure.rho).abs() > 20.0 {
                break;
            }
        }
        let (control_amps, _) = measure_frames(
            GateLine {
                theta: theta_control,
                rho: rho_control,
                width: structure.width,
            },
            width,
            height,
            active,
            frames,
            &slots,
            params,
        );
        if control_amps.is_empty() {
            continue;
        }
        let mut control_abs: Vec<f64> = control_amps.iter().map(|value| value.abs()).collect();
        if let Some(value) = median_f64_slice(&mut control_abs) {
            controls.push(value);
        }
    }
    let control_p95 = linear_quantile_f64(&mut controls, 0.95).unwrap_or(0.0);
    let amplitude_sigma = frame_sigma
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(|sigma| amp_median / sigma);
    let z_bad = !z_median.is_finite() || z_median.abs() < 0.8;
    let amplitude_bad = amplitude_sigma.is_some_and(|value| !value.is_finite() || value < 0.06);
    let control_bad = !controls.is_empty() && (!amp_median.is_finite() || amp_median < control_p95);
    !(z_bad || amplitude_bad || control_bad)
}

/// Detect and subtract large-scale straight structures after Drizzle stacking.
pub(crate) fn process_image(
    image: &mut Frame,
    active: &[(usize, DropProjector)],
    frames: &[Frame],
    frame_noise: Option<&[f32]>,
    use_frame_gate: bool,
) -> LspReport {
    let width = image.width();
    let height = image.height();
    if width.min(height) < 128 || width.checked_mul(height).is_none() {
        return LspReport::default();
    }
    let structures = find_auto(image.pixels(), width, height, None);
    let frame_sigma = frame_noise.and_then(|noise| {
        let mut values: Vec<f64> = active
            .iter()
            .filter_map(|(index, _)| noise.get(*index).copied())
            .filter(|value| value.is_finite() && *value > 0.0)
            .map(f64::from)
            .collect();
        median_f64_slice(&mut values)
    });
    let pixels = image.pixels_mut();
    let mut report = LspReport::default();
    for structure in structures {
        if use_frame_gate
            && active.len() > 1
            && !frame_gate(&structure, width, height, active, frames, frame_sigma)
        {
            report.vetoed += 1;
            continue;
        }
        let changed = apply_band(pixels, width, height, &structure, 4.0);
        report.pixels += changed;
        report.structures += 1;
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DrizzleConfig;
    use crate::frame::ImageShape;
    use crate::geometry::SimilarityTransform;

    fn gaussian_noise(rng: &mut Lcg) -> f64 {
        let sum = (0..6).map(|_| rng.next_f64()).sum::<f64>();
        (sum - 3.0) * std::f64::consts::SQRT_2
    }

    fn synthetic_image(
        width: usize,
        height: usize,
        seed: u64,
        line: Option<(f64, f64, f64, f64)>,
    ) -> Vec<f32> {
        let mut pixels = vec![0.0_f32; width * height];
        let mut rng = Lcg::new(seed);
        for y in 0..height {
            for x in 0..width {
                let mut value = 10.0 + gaussian_noise(&mut rng);
                if let Some((theta, rho, amplitude, line_width)) = line {
                    let radians = theta.to_radians();
                    let d = x as f64 * radians.cos() + y as f64 * radians.sin() - rho;
                    value += amplitude * (-0.5 * (d / line_width).powi(2)).exp();
                }
                pixels[y * width + x] = value as f32;
            }
        }
        pixels
    }

    #[test]
    fn detects_and_subtracts_a_faint_straight_structure() {
        let width = 512;
        let height = 512;
        let theta = 25.0_f64;
        let radians = theta.to_radians();
        let rho = 256.0 * (radians.cos() + radians.sin());
        let original = synthetic_image(width, height, 7, Some((theta, rho, 4.0, 1.8)));
        let structures = find_auto(&original, width, height, None);
        assert!(
            !structures.is_empty(),
            "LSPR should detect the synthetic straight structure"
        );
        let mut frame = Frame::new(width, height, original.clone()).unwrap();
        let report = process_image(&mut frame, &[], &[], None, false);
        assert!(report.structures > 0);
        assert!(report.pixels > 0);
        let c = radians.cos();
        let s = radians.sin();
        let mut before = 0.0;
        let mut after = 0.0;
        for x in 80..432 {
            let y = ((rho - x as f64 * c) / s).round() as usize;
            if y < 8 || y >= height - 8 {
                continue;
            }
            before += f64::from(original[y * width + x]);
            after += f64::from(frame.pixels()[y * width + x]);
        }
        assert!(
            after < before - 300.0,
            "line energy should drop after LSPR: before={before}, after={after}"
        );
    }

    #[test]
    fn frame_gate_keeps_common_frame_trails_and_vetoes_noise() {
        let width = 256;
        let height = 256;
        let theta = 25.0_f64;
        let radians = theta.to_radians();
        let rho = 128.0 * (radians.cos() + radians.sin());
        let transform = [Some(SimilarityTransform::identity()); 4];
        let shape = ImageShape::new(width, height).unwrap();
        let plan = super::super::plan_similarity_canvas(shape, &transform, 1.0, 0.0).unwrap();
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let active: Vec<_> = (0..4)
            .map(|index| {
                (
                    index,
                    DropProjector::new(plan, drizzle, SimilarityTransform::identity(), None)
                        .unwrap(),
                )
            })
            .collect();
        let common: Vec<_> = (0..4)
            .map(|seed| {
                Frame::new(
                    width,
                    height,
                    synthetic_image(width, height, 100 + seed, Some((theta, rho, 6.0, 1.8))),
                )
                .unwrap()
            })
            .collect();
        let clean: Vec<_> = (0..4)
            .map(|seed| {
                Frame::new(
                    width,
                    height,
                    synthetic_image(width, height, 200 + seed, None),
                )
                .unwrap()
            })
            .collect();
        let structure = Structure {
            theta,
            rho,
            width: 2.0,
            amp: 6.0,
            sig: 1.0,
            zsum: 20.0,
            cv: 0.1,
            pos: 1.0,
            cover: 1.0,
            straight: 0.2,
            amp_k: vec![6.0; 32],
            pos_k: vec![0.0; 32],
            prof_s: (0..32).map(|index| index as f64).collect(),
        };
        assert!(frame_gate(
            &structure,
            width,
            height,
            &active,
            &common,
            Some(1.0)
        ));
        assert!(!frame_gate(
            &structure,
            width,
            height,
            &active,
            &clean,
            Some(1.0)
        ));
    }

    #[test]
    fn union_candidate_selection_retains_high_cell_z_low_coarse_z_trail() {
        let mut screened = Vec::new();
        for index in 0..20 {
            screened.push((
                40.0 - index as f64,
                index as f64 * 4.0,
                100.0 + index as f64,
                5.0,
            ));
        }
        // Low-contrast long trail ranks below top 12 by |zs|, yet leads cell-Z.
        screened.push((7.5, 156.95, -3484.4, 28.0));
        screened.sort_by(|left, right| right.0.total_cmp(&left.0));
        let selected = select_union_candidates(&screened);
        assert!(
            selected
                .iter()
                .any(|&(theta, rho)| (theta - 156.95).abs() < 1e-6 && (rho + 3484.4).abs() < 1e-6),
            "high cell-Z candidate must be preserved by the union selector"
        );
    }
}
