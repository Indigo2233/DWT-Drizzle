use crate::frame::Frame;
use crate::geometry::SimilarityTransform;
use crate::pws::select_median;
use crate::register::{Star, match_stars};

const MIN_MATCHED_STARS: usize = 20;
const MAX_TREND_FRACTION: f32 = 0.70;
const MAX_SIDE_FRACTION: f32 = 0.85;
const MIN_TRAIL_STARS: usize = 5;
const TRAIL_MOMENT_RADIUS: isize = 12;
const TRAIL_WINDOW_RADIUS: isize = 16;
const TRAIL_PEAK_FRACTION: f64 = 0.15;
const TRAIL_BASELINE_MULTIPLIER: f32 = 1.4;
const TRAIL_MINIMUM_ELONGATION: f32 = 1.5;
const SATELLITE_TRAIL_DS: usize = 2;
const SATELLITE_TRAIL_SIGMA: f64 = 6.0;
const SATELLITE_TRAIL_MIN_LEN: f64 = 400.0;
const SATELLITE_TRAIL_BOX_R: usize = 4;
const SATELLITE_TRAIL_MIN_PIXELS: u64 = 24;
const SATELLITE_TRAIL_MAX_FILL: f64 = 0.45;

pub(super) struct Throughput {
    pub index: usize,
    pub timestamp: i64,
    pub exposure: f32,
    pub flux: f32,
}

/// Stellar aperture flux with a local median sky from the surrounding annulus.
pub(super) fn aperture_flux(frame: &Frame, star: &Star) -> Option<f32> {
    const OUTER: usize = 10;
    const CORE_SQUARED: usize = 36;
    const SKY_INNER_SQUARED: usize = 64;
    let (x, y) = (star.x as usize, star.y as usize);
    if x < OUTER || y < OUTER || x + OUTER >= frame.width() || y + OUTER >= frame.height() {
        return None;
    }
    let mut sky_samples = Vec::new();
    let mut core_sum = 0.0;
    let mut core_count = 0;
    for row in y - OUTER..=y + OUTER {
        for column in x - OUTER..=x + OUTER {
            let radius = row.abs_diff(y).pow(2) + column.abs_diff(x).pow(2);
            let pixel = frame.value_at(row * frame.width() + column);
            if radius <= CORE_SQUARED {
                if !pixel.is_finite() || pixel >= 0.9 {
                    return None;
                }
                core_sum += pixel;
                core_count += 1;
            } else if (SKY_INNER_SQUARED..=OUTER * OUTER).contains(&radius) && pixel.is_finite() {
                sky_samples.push(pixel);
            }
        }
    }
    let sky = select_median(&mut sky_samples)?;
    let flux = core_sum - sky * core_count as f32;
    (flux.is_finite() && flux > 0.0).then_some(flux)
}

pub(super) fn matched_throughput(
    frame: &Frame,
    stars: &[Star],
    reference: &[Star],
    reference_fluxes: &[Option<f32>],
    transform: SimilarityTransform,
    radius: f64,
) -> Option<f32> {
    let mut ratios: Vec<_> = match_stars(reference, stars, transform, radius)
        .into_iter()
        .filter_map(|(source, target)| {
            let ratio = aperture_flux(frame, &stars[source])? / reference_fluxes[target]?;
            (ratio.is_finite() && ratio > 0.0).then_some(ratio)
        })
        .collect();
    if ratios.len() < MIN_MATCHED_STARS {
        return None;
    }
    select_median(&mut ratios)
}

/// Reject isolated throughput dips with two nearby measured exposures on each side.
pub(super) fn throughput_outliers(mut frames: Vec<Throughput>) -> Vec<(usize, f32)> {
    frames.sort_by_key(|frame| frame.timestamp);
    frames
        .windows(5)
        .filter_map(|window| {
            let [left, prior, frame, next, right] = window else {
                return None;
            };
            let max_span_ms = (4.0 * frame.exposure).clamp(60.0, 3600.0) * 1000.0;
            if !window
                .windows(2)
                .all(|pair| pair[0].timestamp < pair[1].timestamp)
                || frame.timestamp.saturating_sub(left.timestamp) as f32 > max_span_ms
                || right.timestamp.saturating_sub(frame.timestamp) as f32 > max_span_ms
            {
                return None;
            }
            let before = (left.flux.ln() + prior.flux.ln()) * 0.5;
            let after = (next.flux.ln() + right.flux.ln()) * 0.5;
            let log_flux = frame.flux.ln();
            let fraction = (log_flux - (before + after) * 0.5).exp();
            let weaker_side_fraction = (log_flux - before.min(after)).exp();
            (fraction <= MAX_TREND_FRACTION && weaker_side_fraction <= MAX_SIDE_FRACTION)
                .then_some((frame.index, fraction))
        })
        .collect()
}

/// Median stellar major/minor axis ratio for positions matched from the
/// reference catalog. Thresholded second moments separate directional
/// trailing from isotropic seeing blur.
pub(super) fn trail_elongation(
    frame: &Frame,
    positions: impl IntoIterator<Item = (usize, usize)>,
) -> Option<f32> {
    let width = frame.width();
    let height = frame.height();
    let half = TRAIL_WINDOW_RADIUS;
    let moment_radius_squared = TRAIL_MOMENT_RADIUS * TRAIL_MOMENT_RADIUS;
    let sky_inner_squared = (TRAIL_MOMENT_RADIUS + 2).pow(2);
    let sky_outer_squared = half * half;
    let mut ratios = Vec::new();
    let mut sky_samples = Vec::with_capacity(256);

    for (x, y) in positions {
        if x < half as usize
            || y < half as usize
            || x + half as usize >= width
            || y + half as usize >= height
        {
            continue;
        }
        let center_x = x as isize;
        let center_y = y as isize;
        sky_samples.clear();
        for dy in -half..=half {
            for dx in -half..=half {
                let distance_squared = dx * dx + dy * dy;
                if !(sky_inner_squared..=sky_outer_squared).contains(&distance_squared) {
                    continue;
                }
                let offset = (center_y + dy) as usize * width + (center_x + dx) as usize;
                let value = frame.value_at(offset);
                if value.is_finite() {
                    sky_samples.push(value);
                }
            }
        }
        let Some(sky) = select_median(&mut sky_samples) else {
            continue;
        };
        let sky = f64::from(sky);

        let mut peak = 0.0_f64;
        for dy in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
            for dx in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
                if dx * dx + dy * dy > moment_radius_squared {
                    continue;
                }
                let offset = (center_y + dy) as usize * width + (center_x + dx) as usize;
                let value = f64::from(frame.value_at(offset));
                if value.is_finite() {
                    peak = peak.max(value - sky);
                }
            }
        }
        if !peak.is_finite() || peak <= 0.0 {
            continue;
        }

        let threshold = peak * TRAIL_PEAK_FRACTION;
        let mut total = 0.0_f64;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for dy in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
            for dx in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
                if dx * dx + dy * dy > moment_radius_squared {
                    continue;
                }
                let offset = (center_y + dy) as usize * width + (center_x + dx) as usize;
                let value = f64::from(frame.value_at(offset));
                if !value.is_finite() {
                    continue;
                }
                let weight = (value - sky - threshold).max(0.0);
                if weight > 0.0 {
                    total += weight;
                    sum_x += weight * dx as f64;
                    sum_y += weight * dy as f64;
                }
            }
        }
        if total <= 0.0 {
            continue;
        }
        let centroid_x = sum_x / total;
        let centroid_y = sum_y / total;
        let (mut xx, mut yy, mut xy) = (0.0_f64, 0.0_f64, 0.0_f64);
        for dy in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
            for dx in -TRAIL_MOMENT_RADIUS..=TRAIL_MOMENT_RADIUS {
                if dx * dx + dy * dy > moment_radius_squared {
                    continue;
                }
                let offset = (center_y + dy) as usize * width + (center_x + dx) as usize;
                let value = f64::from(frame.value_at(offset));
                if !value.is_finite() {
                    continue;
                }
                let weight = (value - sky - threshold).max(0.0);
                if weight > 0.0 {
                    let x = dx as f64 - centroid_x;
                    let y = dy as f64 - centroid_y;
                    xx += weight * x * x;
                    yy += weight * y * y;
                    xy += weight * x * y;
                }
            }
        }
        let trace = xx + yy;
        let discriminant = ((xx - yy) * (xx - yy) + 4.0 * xy * xy).sqrt();
        let major = (trace + discriminant) * 0.5;
        let minor = ((trace - discriminant) * 0.5).max(1.0e-12);
        if major.is_finite() && major > 0.0 {
            ratios.push((major / minor).sqrt() as f32);
        }
    }
    if ratios.len() < MIN_TRAIL_STARS {
        return None;
    }
    select_median(&mut ratios)
}

/// Flag frames whose elongation is clearly above the round-star population.
/// The lower half of measured frames estimates the normal PSF shape so a pair
/// of trailed exposures does not raise the threshold enough to hide itself.
pub(super) fn trail_outliers(elongations: &[Option<f32>]) -> Vec<(usize, f32, f32)> {
    let mut finite: Vec<f32> = elongations
        .iter()
        .flatten()
        .copied()
        .filter(|value| value.is_finite() && *value >= 1.0)
        .collect();
    if finite.is_empty() {
        return Vec::new();
    }
    finite.sort_unstable_by(f32::total_cmp);
    let lower_count = finite.len().div_ceil(2);
    let baseline = select_median(&mut finite[..lower_count]).unwrap_or(1.0);
    let limit = (baseline * TRAIL_BASELINE_MULTIPLIER).max(TRAIL_MINIMUM_ELONGATION);
    elongations
        .iter()
        .enumerate()
        .filter_map(|(index, elongation)| {
            let elongation = (*elongation)?;
            (elongation.is_finite() && elongation > limit).then_some((index, elongation, limit))
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
struct ComponentStats {
    count: u64,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
}

impl ComponentStats {
    fn push(&mut self, x: usize, y: usize) {
        if self.count == 0 {
            self.x0 = x;
            self.x1 = x;
            self.y0 = y;
            self.y1 = y;
        } else {
            self.x0 = self.x0.min(x);
            self.x1 = self.x1.max(x);
            self.y0 = self.y0.min(y);
            self.y1 = self.y1.max(y);
        }
        self.count += 1;
        let xf = x as f64;
        let yf = y as f64;
        self.sx += xf;
        self.sy += yf;
        self.sxx += xf * xf;
        self.syy += yf * yf;
        self.sxy += xf * yf;
    }
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let mid = n / 2;
    values.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        Some(values[mid])
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Some(0.5 * (lower + values[mid]))
    }
}

/// Detects long narrow straight streaks (satellite, meteor, or aircraft trails)
/// in one calibrated frame, matching the upstream 2.7.122-D `trail_pixels`
/// algorithm while reading directly through `Frame::value_at` (compatible with
/// memory-mapped frames) and tolerating isolated non-finite border pixels.
///
/// Returns `(covered_pixels, longest_trail_px)`. Clean frames return `(0, 0.0)`.
pub(super) fn satellite_trail_pixels(frame: &Frame) -> (usize, f32) {
    satellite_trail_pixels_with(
        frame,
        SATELLITE_TRAIL_DS,
        SATELLITE_TRAIL_SIGMA,
        SATELLITE_TRAIL_MIN_LEN,
        SATELLITE_TRAIL_BOX_R,
    )
}

fn satellite_trail_pixels_with(
    frame: &Frame,
    ds: usize,
    sigma: f64,
    min_len: f64,
    box_r: usize,
) -> (usize, f32) {
    let width = frame.width();
    let height = frame.height();
    if width < 64 || height < 64 {
        return (0, 0.0);
    }
    let ds = ds.max(1);
    let hh = (height - 1) / ds + 1;
    let ww = (width - 1) / ds + 1;
    let mut sub = vec![f64::NAN; hh * ww];
    let mut finite_sub = 0_usize;
    for y in 0..hh {
        let row = y * ds * width;
        for x in 0..ww {
            let value = f64::from(frame.value_at(row + x * ds));
            if value.is_finite() {
                sub[y * ww + x] = value;
                finite_sub += 1;
            }
        }
    }
    if finite_sub * 2 < hh * ww {
        return (0, 0.0);
    }

    let r = box_r.max(1);
    let k = 2 * r + 1;
    let hs = hh + 2 * r;
    let ws = ww + 2 * r;
    let stride = ws + 1;
    let mut sum_prefix = vec![0.0_f64; (hs + 1) * stride];
    let mut count_prefix = vec![0_u32; (hs + 1) * stride];
    for y in 0..hs {
        let sy = y.saturating_sub(r).min(hh - 1);
        let mut row_sum = 0.0_f64;
        let mut row_count = 0_u32;
        for x in 0..ws {
            let sx = x.saturating_sub(r).min(ww - 1);
            let value = sub[sy * ww + sx];
            if value.is_finite() {
                row_sum += value;
                row_count += 1;
            }
            let dst = (y + 1) * stride + (x + 1);
            let above = y * stride + (x + 1);
            sum_prefix[dst] = sum_prefix[above] + row_sum;
            count_prefix[dst] = count_prefix[above] + row_count;
        }
    }

    let mut highpass = vec![f64::NAN; hh * ww];
    let mut finite_values = Vec::with_capacity(finite_sub);
    for y in 0..hh {
        for x in 0..ww {
            let sample = sub[y * ww + x];
            if !sample.is_finite() {
                continue;
            }
            let c = count_prefix[(y + k) * stride + (x + k)] + count_prefix[y * stride + x]
                - count_prefix[y * stride + (x + k)]
                - count_prefix[(y + k) * stride + x];
            if c == 0 {
                continue;
            }
            let s = sum_prefix[(y + k) * stride + (x + k)]
                - sum_prefix[y * stride + (x + k)]
                - sum_prefix[(y + k) * stride + x]
                + sum_prefix[y * stride + x];
            let diff = sample - s / f64::from(c);
            if diff.is_finite() {
                highpass[y * ww + x] = diff;
                finite_values.push(diff);
            }
        }
    }
    drop(sub);
    drop(sum_prefix);
    drop(count_prefix);

    let Some(med) = median_f64(&mut finite_values).filter(|value| value.is_finite()) else {
        return (0, 0.0);
    };
    for value in &mut finite_values {
        *value = (*value - med).abs();
    }
    let Some(mad) = median_f64(&mut finite_values)
        .map(|value| 1.4826 * value)
        .filter(|value| value.is_finite() && *value > 0.0)
    else {
        return (0, 0.0);
    };
    drop(finite_values);
    let threshold = sigma * mad;

    let mut labels = vec![0_u32; hh * ww];
    let mut stats = vec![ComponentStats::default()];
    let mut stack = Vec::new();
    for y0 in 0..hh {
        for x0 in 0..ww {
            let start = y0 * ww + x0;
            if labels[start] != 0 || !highpass[start].is_finite() || highpass[start] <= threshold {
                continue;
            }
            let id = stats.len() as u32;
            labels[start] = id;
            stack.clear();
            stack.push(start);
            let mut component = ComponentStats::default();
            while let Some(index) = stack.pop() {
                let x = index % ww;
                let y = index / ww;
                component.push(x, y);
                let xi = x as isize;
                let yi = y as isize;
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = xi + dx;
                        let ny = yi + dy;
                        if nx < 0 || ny < 0 || nx >= ww as isize || ny >= hh as isize {
                            continue;
                        }
                        let next = ny as usize * ww + nx as usize;
                        if labels[next] == 0
                            && highpass[next].is_finite()
                            && highpass[next] > threshold
                        {
                            labels[next] = id;
                            stack.push(next);
                        }
                    }
                }
            }
            stats.push(component);
        }
    }

    let min_bbox = ((min_len / ds as f64 / 2.0) as usize).max(8);
    let min_axis_ratio = 6.0 * ds as f64;
    let mut total_pixels = 0_usize;
    let mut longest = 0.0_f64;
    for component in stats.iter().skip(1) {
        let bw = component.x1 - component.x0 + 1;
        let bh = component.y1 - component.y0 + 1;
        if bw.max(bh) < min_bbox || component.count < SATELLITE_TRAIL_MIN_PIXELS {
            continue;
        }
        let n = component.count as f64;
        let cxx = (component.sxx - component.sx * component.sx / n) / (n - 1.0);
        let cyy = (component.syy - component.sy * component.sy / n) / (n - 1.0);
        let cxy = (component.sxy - component.sx * component.sy / n) / (n - 1.0);
        let trace = cxx + cyy;
        let det = cxx * cyy - cxy * cxy;
        let disc = (trace * trace * 0.25 - det).max(0.0).sqrt();
        let lmax = trace * 0.5 + disc;
        let lmin = trace * 0.5 - disc;
        if lmax <= 0.0 {
            continue;
        }
        let axis_ratio = (lmax / lmin.max(1.0e-9)).sqrt();
        let length = 3.5 * lmax.sqrt() * ds as f64;
        let fill = n / (bw * bh) as f64;
        if axis_ratio >= min_axis_ratio && length >= min_len && fill <= SATELLITE_TRAIL_MAX_FILL {
            total_pixels += component.count as usize * ds * ds;
            longest = longest.max(length);
        }
    }
    (total_pixels, longest as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_only_the_isolated_dip_with_same_session_brackets() {
        let series = |flux: [f32; 5], timestamps: [i64; 5]| {
            flux.into_iter()
                .zip(timestamps)
                .enumerate()
                .rev()
                .map(|(index, (flux, timestamp))| Throughput {
                    index,
                    timestamp,
                    exposure: 600.0,
                    flux,
                })
                .collect()
        };
        let cadence = [0, 600_000, 1_200_000, 1_800_000, 2_400_000];
        let dip = [0.66, 0.60, 0.33, 0.48, 0.43];
        let rejected = throughput_outliers(series(dip, cadence));
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].0, 2);
        assert!((0.60..0.65).contains(&rejected[0].1));
        assert!(throughput_outliers(series([0.66, 0.60, 0.33, 0.31, 0.30], cadence)).is_empty());
        let across_gap = [0, 600_000, 1_200_000, 86_400_000, 87_000_000];
        assert!(throughput_outliers(series(dip, across_gap)).is_empty());
    }

    #[test]
    fn trail_outliers_tolerates_normal_shape_variation_and_rejects_trails() {
        let normal = [Some(1.04), Some(1.10), Some(1.15), Some(1.18), Some(1.24)];
        assert!(trail_outliers(&normal).is_empty());

        let with_trails = [
            Some(1.04),
            Some(1.10),
            Some(2.30),
            Some(1.15),
            Some(2.80),
            Some(1.18),
            Some(1.24),
        ];
        let rejected = trail_outliers(&with_trails);
        assert_eq!(
            rejected
                .iter()
                .map(|&(index, _, _)| index)
                .collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert!(
            rejected
                .iter()
                .all(|&(_, elongation, limit)| elongation > 2.0 && limit < 1.8)
        );
    }

    #[test]
    fn trail_outliers_handle_high_baseline_and_missing_measurements() {
        let elongated_optics = [
            Some(1.35),
            Some(1.40),
            Some(2.20),
            Some(1.38),
            Some(1.42),
            None,
        ];
        let rejected = trail_outliers(&elongated_optics);
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].0, 2);
        assert!(trail_outliers(&[None, None]).is_empty());
    }

    #[test]
    fn trail_elongation_distinguishes_round_and_trailed_stars() {
        fn gaussian_frame(sigma_x: f32, sigma_y: f32) -> Frame {
            let size = 64;
            let mut pixels = vec![10.0_f32; size * size];
            for y in 0..size {
                for x in 0..size {
                    let dx = x as f32 - 32.0;
                    let dy = y as f32 - 32.0;
                    let exponent =
                        -dx * dx / (2.0 * sigma_x * sigma_x) - dy * dy / (2.0 * sigma_y * sigma_y);
                    pixels[y * size + x] += 100.0 * exponent.exp();
                }
            }
            Frame::new(size, size, pixels).unwrap()
        }

        let positions = [(32, 32); MIN_TRAIL_STARS];
        let round = trail_elongation(&gaussian_frame(2.0, 2.0), positions).unwrap();
        assert!((0.95..=1.05).contains(&round), "round ratio: {round}");
        let trailed = trail_elongation(&gaussian_frame(4.5, 1.5), positions).unwrap();
        assert!(trailed > 2.0, "trailed ratio: {trailed}");
    }

    struct TestRng(u64);

    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn uniform(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn gaussian(&mut self) -> f32 {
            let u1 = self.uniform().max(1.0e-12);
            let u2 = self.uniform();
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        }
    }

    fn synthetic_satellite_frame(seed: u64, length: f64, border_nans: bool) -> Frame {
        let size = 512;
        let mut rng = TestRng(seed);
        let mut pixels = vec![0.0_f32; size * size];
        for value in &mut pixels {
            *value = rng.gaussian();
        }
        if length > 0.0 {
            let center = 256.0_f64;
            let half = length * 0.5;
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            for y in 0..size {
                let dy = y as f64 - center;
                for x in 0..size {
                    let dx = x as f64 - center;
                    let along = (dx + dy) * inv_sqrt2;
                    let perp = (dx - dy) * inv_sqrt2;
                    if along.abs() <= half && perp.abs() <= 4.0 {
                        pixels[y * size + x] += 100.0;
                    }
                }
            }
        }
        if border_nans {
            for x in 0..size {
                pixels[x] = f32::NAN;
                pixels[(size - 1) * size + x] = f32::NAN;
            }
        }
        Frame::new(size, size, pixels).unwrap()
    }

    #[test]
    fn satellite_trail_detector_catches_long_streak_and_ignores_noise_and_short_lines() {
        let streaked = synthetic_satellite_frame(7, 600.0, false);
        let (pixels, longest) = satellite_trail_pixels(&streaked);
        assert!(pixels > 0 && longest >= 580.0, "got ({pixels}, {longest})");

        let clean = synthetic_satellite_frame(11, 0.0, false);
        assert_eq!(satellite_trail_pixels(&clean), (0, 0.0));

        let short = synthetic_satellite_frame(13, 200.0, false);
        assert_eq!(satellite_trail_pixels(&short), (0, 0.0));

        let streaked_with_nans = synthetic_satellite_frame(17, 600.0, true);
        let (nan_pixels, nan_longest) = satellite_trail_pixels(&streaked_with_nans);
        assert!(
            nan_pixels > 0 && nan_longest >= 580.0,
            "border NaNs must not hide satellite trail: ({nan_pixels}, {nan_longest})"
        );
    }
}
