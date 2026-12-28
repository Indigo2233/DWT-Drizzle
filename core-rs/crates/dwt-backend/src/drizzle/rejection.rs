use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    sync::mpsc,
    thread,
};

use super::{DrizzleResult, DropProjector, MIN_FRAME_COVERAGE, OutputTile, SimilarityCanvasPlan};
use crate::backend::SimilarityDrizzleRequest;
use crate::config::RejectionConfig;
use crate::error::{BackendError, BackendResult};
use crate::frame::{Frame, ImageShape};
use crate::pws::{
    erf_complement, linear_quantile_f64, median_f64_slice, rejection_sigmas, select_median,
};
use crate::register::FieldCorrection;

const BLOCK: usize = 64;
const ANCHOR_FRAMES: usize = 48;
const DETAIL_CORE_THRESHOLD: f32 = 0.5;
const DETAIL_QUANTILE: f64 = 0.999;
const MIN_DETAIL_SAMPLES: usize = 5;
pub(crate) const MAX_STACK_WORKERS: usize = 8;

struct OutputBand<'a> {
    start_y: usize,
    image: &'a mut [f32],
    neff: &'a mut [f32],
    coverage: &'a mut [f32],
    frame_count: &'a mut [u32],
}

#[derive(Clone, Copy)]
struct OrderedF32(f32);

impl PartialEq for OrderedF32 {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrderedF32 {}

impl PartialOrd for OrderedF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Keeps the largest values needed to recover a high percentile without
/// retaining every core-pixel ratio in a band.
struct TopQuantile {
    heap: BinaryHeap<Reverse<OrderedF32>>,
    seen: usize,
    limit: usize,
}

impl TopQuantile {
    fn new(limit: usize) -> Self {
        Self {
            heap: BinaryHeap::new(),
            seen: 0,
            limit,
        }
    }

    fn push(&mut self, value: f32) {
        self.seen += 1;
        if self.heap.len() < self.limit {
            self.heap.push(Reverse(OrderedF32(value)));
        } else if let Some(&Reverse(smallest)) = self.heap.peek() {
            if value > smallest.0 {
                self.heap.pop();
                self.heap.push(Reverse(OrderedF32(value)));
            }
        }
    }

    fn percentile(&self, quantile: f64) -> Option<f32> {
        if self.seen == 0 || self.heap.is_empty() {
            return None;
        }
        let mut retained: Vec<f32> = self.heap.iter().map(|Reverse(value)| value.0).collect();
        retained.sort_unstable_by(f32::total_cmp);
        let rank = (self.seen - 1) as f64 * quantile;
        let retained_start = self.seen - retained.len();
        let local_rank = (rank - retained_start as f64).max(0.0);
        let lower = (local_rank.floor() as usize).min(retained.len() - 1);
        let upper = (local_rank.ceil() as usize).min(retained.len() - 1);
        let fraction = (local_rank - local_rank.floor()) as f32;
        Some(retained[lower] + (retained[upper] - retained[lower]) * fraction)
    }
}

#[derive(Clone, Copy)]
struct CoreBox {
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
}

#[derive(Clone, Copy)]
struct CoreTile {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

struct CoreScan {
    visited: Vec<bool>,
    stack: Vec<usize>,
    boxes: Vec<CoreBox>,
}

/// Projects bounded tiles, rejects outliers on the output grid, and combines the
/// remaining frame samples with the same drop coverage used for effective depth.
pub(crate) fn stack_winsorized(
    request: SimilarityDrizzleRequest<'_>,
    plan: SimilarityCanvasPlan,
    rejection: RejectionConfig,
    frame_noise: Option<&[f32]>,
    worker_limit: usize,
    corrections: &[Option<FieldCorrection>],
    mut progress: impl FnMut(usize, usize),
) -> BackendResult<DrizzleResult> {
    let SimilarityDrizzleRequest {
        transforms,
        region_scores,
        config: drizzle,
        ..
    } = request;
    drizzle.validate()?;
    rejection.validate()?;
    let shape = ImageShape::new(plan.width, plan.height)?;
    let pixels = shape.pixel_count();
    if pixels != region_scores.len() {
        return Err(BackendError::BufferLengthMismatch {
            name: "region_scores",
            expected: pixels,
            actual: region_scores.len(),
        });
    }
    let active: Vec<_> = transforms
        .iter()
        .enumerate()
        .filter_map(|(index, transform)| transform.map(|transform| (index, transform)))
        .map(|(index, transform)| {
            let field = corrections.get(index).copied().flatten();
            Ok((index, DropProjector::new(plan, drizzle, transform, field)?))
        })
        .collect::<BackendResult<_>>()?;
    if active.is_empty() {
        return Err(BackendError::EmptyFrames);
    }
    let all_sigmas = rejection_sigmas(
        request.frames.len(),
        frame_noise,
        rejection.noise_normalized,
    )?;
    let frame_sigmas: Vec<f64> = active
        .iter()
        .map(|&(frame_index, _)| all_sigmas[frame_index])
        .collect();
    let mut image = vec![0.0; pixels];
    let mut neff = vec![0.0; pixels];
    let mut coverage = vec![0.0; pixels];
    let mut frame_count = vec![0; pixels];

    let band_count = plan.height.div_ceil(BLOCK);
    let worker_limit = if worker_limit == 0 {
        MAX_STACK_WORKERS
    } else {
        worker_limit
    };
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(worker_limit)
        .min(band_count);
    let band_pixels = BLOCK * plan.width;

    // Keep band boundaries on the original tile grid and leave each tile's
    // projection and reduction order intact.
    let bands: Vec<_> = image
        .chunks_mut(band_pixels)
        .zip(neff.chunks_mut(band_pixels))
        .zip(coverage.chunks_mut(band_pixels))
        .zip(frame_count.chunks_mut(band_pixels))
        .enumerate()
        .map(
            |(index, (((image, neff), coverage), frame_count))| OutputBand {
                start_y: index * BLOCK,
                image,
                neff,
                coverage,
                frame_count,
            },
        )
        .collect();
    let mut completed = 0;
    progress(0, plan.height);
    let mut report_rows = |rows| {
        completed += rows;
        progress(completed, plan.height);
    };
    if workers == 1 {
        for band in bands {
            stack_band(
                request,
                plan.width,
                &active,
                rejection,
                &frame_sigmas,
                band,
                &mut report_rows,
            )?;
        }
    } else {
        let mut groups: Vec<Vec<OutputBand<'_>>> = (0..workers).map(|_| Vec::new()).collect();
        for (index, band) in bands.into_iter().enumerate() {
            groups[index % workers].push(band);
        }
        thread::scope(|scope| -> BackendResult<()> {
            let (sender, receiver) = mpsc::channel();
            let active = &active;
            let frame_sigmas = &frame_sigmas;
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let sender = sender.clone();
                    scope.spawn(move || {
                        for band in group {
                            stack_band(
                                request,
                                plan.width,
                                active,
                                rejection,
                                frame_sigmas,
                                band,
                                |rows| {
                                    let _ = sender.send(rows);
                                },
                            )?;
                        }
                        Ok(())
                    })
                })
                .collect();
            drop(sender);
            for rows in receiver {
                report_rows(rows);
            }
            for handle in handles {
                handle.join().unwrap()?;
            }
            Ok(())
        })?;
    }

    let mut image = Frame::new(plan.width, plan.height, image)?;
    let mut large_scale_structures = 0;
    let mut large_scale_pixels = 0;
    if rejection.large_scale && rejection.sigma_multiplier > 0.0 && active.len() >= 3 {
        let report = super::lsp::process_image(
            &mut image,
            &active,
            request.frames,
            frame_noise,
            rejection.large_scale_frame_gate,
        );
        large_scale_structures = report.structures;
        large_scale_pixels = report.pixels;
    }
    Ok(DrizzleResult {
        image,
        neff,
        coverage,
        frame_count,
        large_scale_structures,
        large_scale_pixels,
    })
}

fn stack_band(
    request: SimilarityDrizzleRequest<'_>,
    width: usize,
    active: &[(usize, DropProjector)],
    rejection: RejectionConfig,
    frame_sigmas: &[f64],
    band: OutputBand<'_>,
    mut rows_done: impl FnMut(usize),
) -> BackendResult<()> {
    let SimilarityDrizzleRequest {
        frames,
        region_scores,
        weights,
        ..
    } = request;
    let OutputBand {
        start_y,
        image,
        neff,
        coverage,
        frame_count,
    } = band;
    let height = image.len() / width;
    let band_start = start_y * width;
    let region_scores = &region_scores[band_start..band_start + image.len()];
    let reject = rejection.sigma_multiplier > 0.0 && active.len() >= 3;
    let detail = if reject {
        band_detail_allowance(frames, width, start_y, active, region_scores, rejection.sky)?
    } else {
        0.0
    };
    let frame_total = active.len() as f64;
    let expected = frame_total
        * f64::from(erf_complement(
            rejection.sigma_multiplier / std::f32::consts::SQRT_2,
        ));
    let gate = f64::from((rejection.max_fraction * active.len() as f32).max(1.0));
    let k = f64::from(rejection.sigma_multiplier);

    let mut numerator = vec![0.0; BLOCK * BLOCK];
    let mut areas = vec![0.0; BLOCK * BLOCK];
    let mut samples = vec![vec![Sample::MISSING; active.len()]; BLOCK * BLOCK];
    let mut regions = vec![0.0; BLOCK * BLOCK];
    let mut bad = vec![false; active.len()];
    let mut normalized_deviations = vec![f64::INFINITY; active.len()];
    let mut signed_normalized = Vec::with_capacity(active.len());
    let mut scratch = Vec::with_capacity(active.len());
    for y in (0..height).step_by(BLOCK) {
        let tile_height = BLOCK.min(height - y);
        for x in (0..width).step_by(BLOCK) {
            let tile = OutputTile {
                x,
                y: start_y + y,
                width: BLOCK.min(width - x),
                height: tile_height,
            };
            let size = tile.width * tile.height;
            let samples = &mut samples[..size];
            let regions = &mut regions[..size];
            for (column, (index, projector)) in active.iter().enumerate() {
                numerator[..size].fill(0.0);
                areas[..size].fill(0.0);
                projector.scatter(&frames[*index], tile, &mut numerator, &mut areas);
                for pixel in 0..size {
                    let area = areas[pixel];
                    samples[pixel][column] = if area > MIN_FRAME_COVERAGE {
                        Sample {
                            value: (numerator[pixel] / area) as f32,
                            area: area as f32,
                        }
                    } else {
                        Sample::MISSING
                    };
                }
            }
            let output_index = |pixel| (y + pixel / tile.width) * width + x + pixel % tile.width;
            for (pixel, region) in regions.iter_mut().enumerate() {
                *region = region_scores[output_index(pixel)];
            }
            let anchors = if reject {
                compute_anchors(samples, active.len())
            } else {
                vec![0.0; size]
            };
            let noise = if reject {
                winsor_scale(
                    samples,
                    &anchors,
                    tile.width,
                    rejection.sigma_multiplier,
                    frame_sigmas,
                )
            } else {
                0.0
            };
            for (pixel, row) in samples.iter().enumerate() {
                let output = output_index(pixel);
                let region = regions[pixel];
                let anchor = anchors[pixel];
                let signal = (anchor - rejection.sky).max(0.0);
                bad.fill(false);
                normalized_deviations.fill(f64::INFINITY);
                if reject {
                    signed_normalized.clear();
                    scratch.clear();
                    for (column, sample) in row.iter().enumerate() {
                        if sample.area > 0.0 && sample.value.is_finite() {
                            let sigma = frame_sigmas[column].max(1.0e-12);
                            let normalized = (f64::from(sample.value) - f64::from(anchor)) / sigma;
                            signed_normalized.push(normalized);
                            normalized_deviations[column] = normalized.abs();
                            scratch.push(normalized.abs());
                        }
                    }
                    if signed_normalized.len() >= 3 {
                        if region < 0.1 {
                            scratch.clear();
                            scratch.extend(signed_normalized.iter().copied());
                            let baseline = linear_quantile_f64(&mut scratch, 0.25).unwrap_or(0.0);
                            scratch.clear();
                            scratch.extend(
                                signed_normalized
                                    .iter()
                                    .map(|value| (*value - baseline).abs()),
                            );
                            let spread = median_f64_slice(&mut scratch).unwrap_or(0.0) * 1.4826;
                            let threshold = baseline + k * spread.max(1.0e-12);
                            let mut count = 0;
                            for (column, sample) in row.iter().enumerate() {
                                if sample.area > 0.0 && sample.value.is_finite() {
                                    let sigma = frame_sigmas[column].max(1.0e-12);
                                    let normalized =
                                        (f64::from(sample.value) - f64::from(anchor)) / sigma;
                                    if normalized > threshold {
                                        bad[column] = true;
                                        count += 1;
                                    }
                                }
                            }
                            if count as f64 > 0.8 * frame_total {
                                bad.fill(false);
                            }
                        } else {
                            for (column, sample) in row.iter().enumerate() {
                                if sample.area > 0.0 && sample.value.is_finite() {
                                    let sigma = frame_sigmas[column].max(1.0e-12);
                                    let threshold = k * f64::from(noise)
                                        + f64::from(detail)
                                            * f64::from(region.max(0.0))
                                            * f64::from(signal)
                                            / sigma;
                                    if normalized_deviations[column] > threshold {
                                        bad[column] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                let rejected = bad.iter().filter(|&&bad| bad).count();
                let upper = row
                    .iter()
                    .enumerate()
                    .filter(|(column, sample)| {
                        bad[*column]
                            && sample.area > 0.0
                            && sample.value.is_finite()
                            && sample.value > anchor
                    })
                    .count();
                let lower = rejected - upper;
                let gate_ok = rejected as f64 - expected <= gate;
                let single_sided = lower as f64 <= 0.05 * frame_total
                    && upper as f64 - expected <= 0.7 * frame_total;
                let apply = reject && rejected > 0 && (gate_ok || single_sided);
                // A pixel covered by real samples keeps the closest one if all are outliers.
                let closest = if apply {
                    normalized_deviations
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i)
                } else {
                    None
                };
                let mut pixel_sum = 0.0;
                let mut weight_sum = 0.0;
                let mut weight_square_sum = 0.0;
                for (column, sample) in row.iter().enumerate() {
                    if sample.area == 0.0
                        || !sample.value.is_finite()
                        || (apply && Some(column) != closest && bad[column])
                    {
                        continue;
                    }
                    let weight =
                        weights.weight_at(active[column].0, region)? * f64::from(sample.area);
                    pixel_sum += weight * f64::from(sample.value);
                    weight_sum += weight;
                    weight_square_sum += weight * weight;
                    coverage[output] += sample.area;
                    frame_count[output] += 1;
                }
                if weight_sum > 0.0 {
                    image[output] = (pixel_sum / weight_sum) as f32;
                    neff[output] = (weight_sum * weight_sum / weight_square_sum) as f32;
                }
            }
        }
        rows_done(tile_height);
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct Sample {
    value: f32,
    area: f32,
}

impl Sample {
    const MISSING: Self = Self {
        value: 0.0,
        area: 0.0,
    };
}

fn anchor_indices(frame_count: usize) -> Vec<usize> {
    let count = frame_count.min(ANCHOR_FRAMES);
    if count <= 1 {
        return vec![0];
    }
    (0..count)
        .map(|index| index * (frame_count - 1) / (count - 1))
        .collect()
}

fn anchor_value(row: &[Sample], indices: &[usize], values: &mut Vec<f32>) -> f32 {
    values.clear();
    values.extend(indices.iter().filter_map(|&index| {
        let sample = row[index];
        (sample.area > 0.0 && sample.value.is_finite()).then_some(sample.value)
    }));
    select_median(values).unwrap_or(0.0)
}

fn compute_anchors(samples: &[Vec<Sample>], frame_count: usize) -> Vec<f32> {
    let indices = anchor_indices(frame_count);
    let mut values = Vec::with_capacity(indices.len());
    samples
        .iter()
        .map(|row| anchor_value(row, &indices, &mut values))
        .collect()
}

fn winsor_scale(
    samples: &[Vec<Sample>],
    anchors: &[f32],
    width: usize,
    sigma: f32,
    frame_sigmas: &[f64],
) -> f32 {
    let mut stds = Vec::new();
    let sampled = samples
        .iter()
        .enumerate()
        .filter(|(pixel, _)| (pixel / width) % 3 == 0 && (pixel % width) % 3 == 0);
    for (pixel, row) in sampled.clone() {
        let (mut count, mut mean, mut m2) = (0, 0.0_f64, 0.0);
        for (column, sample) in row
            .iter()
            .enumerate()
            .filter(|(_, sample)| sample.area > 0.0 && sample.value.is_finite())
        {
            count += 1;
            let normalized = (f64::from(sample.value) - f64::from(anchors[pixel]))
                / frame_sigmas[column].max(1.0e-12);
            let delta = normalized - mean;
            mean += delta / f64::from(count);
            m2 += delta * (normalized - mean);
        }
        if m2 > 0.0 {
            stds.push((m2 / f64::from(count)).sqrt() as f32);
        }
    }
    let limit = select_median(&mut stds).map_or(f32::INFINITY, |value| value * sigma.max(2.0));
    let (mut total, mut count) = (0.0_f64, 0);
    for (pixel, row) in sampled {
        for (column, sample) in row
            .iter()
            .enumerate()
            .filter(|(_, sample)| sample.area > 0.0 && sample.value.is_finite())
        {
            let deviation = (f64::from(sample.value) - f64::from(anchors[pixel])).abs()
                / frame_sigmas[column].max(1.0e-12);
            total += deviation.min(f64::from(limit));
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (1.15 * total / f64::from(count)) as f32
    }
}

/// Measures the robust per-frame deviation allowance over the whole output
/// band. Medium star cores can contain fewer than five R > 0.5 pixels in one
/// 64x64 tile; estimating the allowance per tile makes it collapse to zero
/// there and rejects valid frames pixel by pixel, leaving hard edges around
/// those stars. The band pool uses P99.9 because sub-pixel PSF sampling gives
/// real star cores a heavier tail than P99 captures, while genuine single-frame
/// defects remain far above this allowance.
///
/// The returned ratio is measured in raw signal units. `stack_band` divides
/// the allowance by the frame noise sigma when it compares normalized residuals.
fn band_detail_allowance(
    frames: &[Frame],
    width: usize,
    start_y: usize,
    active: &[(usize, DropProjector)],
    region_scores: &[f32],
    sky: f32,
) -> BackendResult<f32> {
    let frame_count = active.len();
    if frame_count < 3 || width == 0 {
        return Ok(0.0);
    }
    let height = region_scores.len() / width;
    let band_pixels = width * height;
    let limit = ((band_pixels as f64 * (1.0 - DETAIL_QUANTILE)).ceil() as usize).saturating_add(2);
    let mut quantiles: Vec<_> = (0..frame_count).map(|_| TopQuantile::new(limit)).collect();
    let indices = anchor_indices(frame_count);
    let mut anchor_values = Vec::with_capacity(indices.len());
    let mut scan = CoreScan {
        visited: vec![false; BLOCK * BLOCK],
        stack: Vec::new(),
        boxes: Vec::new(),
    };
    let mut numerator = vec![0.0_f64; BLOCK * BLOCK];
    let mut areas = vec![0.0_f64; BLOCK * BLOCK];
    let mut samples = vec![vec![Sample::MISSING; frame_count]; BLOCK * BLOCK];

    for y in (0..height).step_by(BLOCK) {
        let tile_height = BLOCK.min(height - y);
        for x in (0..width).step_by(BLOCK) {
            let tile_width = BLOCK.min(width - x);
            collect_core_boxes(
                region_scores,
                width,
                CoreTile {
                    x,
                    y,
                    width: tile_width,
                    height: tile_height,
                },
                &mut scan,
            );
            for core_box in &scan.boxes {
                let box_width = core_box.max_x - core_box.min_x + 1;
                let box_height = core_box.max_y - core_box.min_y + 1;
                let box_pixels = box_width * box_height;
                for row in &mut samples[..box_pixels] {
                    row.fill(Sample::MISSING);
                }
                let tile = OutputTile {
                    x: x + core_box.min_x,
                    y: start_y + y + core_box.min_y,
                    width: box_width,
                    height: box_height,
                };
                for (column, (index, projector)) in active.iter().enumerate() {
                    numerator[..box_pixels].fill(0.0);
                    areas[..box_pixels].fill(0.0);
                    projector.scatter(
                        &frames[*index],
                        tile,
                        &mut numerator[..box_pixels],
                        &mut areas[..box_pixels],
                    );
                    for pixel in 0..box_pixels {
                        let area = areas[pixel];
                        if area > MIN_FRAME_COVERAGE {
                            samples[pixel][column] = Sample {
                                value: (numerator[pixel] / area) as f32,
                                area: area as f32,
                            };
                        }
                    }
                }
                for local_y in 0..box_height {
                    let global_y = y + core_box.min_y + local_y;
                    for local_x in 0..box_width {
                        let global_x = x + core_box.min_x + local_x;
                        if region_scores[global_y * width + global_x] <= DETAIL_CORE_THRESHOLD {
                            continue;
                        }
                        let pixel = local_y * box_width + local_x;
                        let anchor = anchor_value(&samples[pixel], &indices, &mut anchor_values);
                        if anchor <= sky {
                            continue;
                        }
                        let signal = anchor - sky;
                        for (column, quantile) in quantiles.iter_mut().enumerate() {
                            let sample = samples[pixel][column];
                            if sample.area > 0.0 && sample.value.is_finite() {
                                let ratio = (sample.value - anchor).abs() / signal;
                                if ratio.is_finite() {
                                    quantile.push(ratio);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut percentiles = Vec::with_capacity(frame_count);
    for quantile in &quantiles {
        if quantile.seen >= MIN_DETAIL_SAMPLES {
            if let Some(value) = quantile.percentile(DETAIL_QUANTILE) {
                if value.is_finite() {
                    percentiles.push(value);
                }
            }
        }
    }
    Ok(select_median(&mut percentiles).unwrap_or(0.0))
}

fn collect_core_boxes(region_scores: &[f32], width: usize, tile: CoreTile, scan: &mut CoreScan) {
    let visited = &mut scan.visited;
    let stack = &mut scan.stack;
    let boxes = &mut scan.boxes;
    boxes.clear();
    let tile_pixels = tile.width * tile.height;
    visited[..tile_pixels].fill(false);
    for local_y in 0..tile.height {
        for local_x in 0..tile.width {
            let start = local_y * tile.width + local_x;
            if visited[start]
                || region_scores[(tile.y + local_y) * width + tile.x + local_x]
                    <= DETAIL_CORE_THRESHOLD
            {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push(start);
            let (mut min_x, mut max_x) = (local_x, local_x);
            let (mut min_y, mut max_y) = (local_y, local_y);
            while let Some(current) = stack.pop() {
                let current_x = current % tile.width;
                let current_y = current / tile.width;
                min_x = min_x.min(current_x);
                max_x = max_x.max(current_x);
                min_y = min_y.min(current_y);
                max_y = max_y.max(current_y);
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let next_x = current_x as isize + dx;
                        let next_y = current_y as isize + dy;
                        if next_x < 0
                            || next_y < 0
                            || next_x >= tile.width as isize
                            || next_y >= tile.height as isize
                        {
                            continue;
                        }
                        let next_x = next_x as usize;
                        let next_y = next_y as usize;
                        let next = next_y * tile.width + next_x;
                        if visited[next] {
                            continue;
                        }
                        if region_scores[(tile.y + next_y) * width + tile.x + next_x]
                            <= DETAIL_CORE_THRESHOLD
                        {
                            continue;
                        }
                        visited[next] = true;
                        stack.push(next);
                    }
                }
            }
            boxes.push(CoreBox {
                min_x,
                min_y,
                max_x,
                max_y,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DrizzleConfig, PwsConfig};
    use crate::geometry::SimilarityTransform;
    use crate::pws::{FrameMetrics, derive_pws_weights};

    #[test]
    fn top_quantile_matches_linear_percentile_when_capped() {
        let values: Vec<f32> = (0..2000)
            .map(|index| ((index * 37) % 2000) as f32 * 0.013)
            .collect();
        for quantile in [0.99, 0.999] {
            let limit = (values.len() as f64 * (1.0 - quantile)).ceil() as usize + 2;
            let mut quantile_state = TopQuantile::new(limit);
            for &value in &values {
                quantile_state.push(value);
            }
            let actual = quantile_state.percentile(quantile).unwrap();
            let mut sorted = values.clone();
            sorted.sort_unstable_by(f32::total_cmp);
            let rank = (sorted.len() - 1) as f64 * quantile;
            let lower = rank.floor() as usize;
            let upper = rank.ceil() as usize;
            let fraction = (rank - rank.floor()) as f32;
            let expected = sorted[lower] + (sorted[upper] - sorted[lower]) * fraction;
            assert!(
                (actual - expected).abs() < 1.0e-4,
                "quantile={quantile}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn band_detail_allowance_spans_sparse_tiles() -> BackendResult<()> {
        const FRAMES: usize = 7;
        let width = FRAMES * BLOCK;
        let height = BLOCK;
        let shape = ImageShape::new(width, height)?;
        let cores: Vec<_> = (0..FRAMES).map(|star| (star * BLOCK + 32, 32)).collect();
        let mut frames = Vec::with_capacity(FRAMES);
        for frame_index in 0..FRAMES {
            let mut pixels = vec![1.0_f32; width * height];
            for (star_index, &(x, y)) in cores.iter().enumerate() {
                pixels[y * width + x] = if frame_index == star_index { 2.25 } else { 2.0 };
            }
            frames.push(Frame::new(width, height, pixels)?);
        }
        let mut regions = vec![0.0_f32; width * height];
        for &(x, y) in &cores {
            regions[y * width + x] = 1.0;
        }
        let transforms = [Some(SimilarityTransform::identity()); FRAMES];
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let active: Vec<_> = transforms
            .iter()
            .enumerate()
            .map(|(index, transform)| {
                Ok((
                    index,
                    DropProjector::new(plan, drizzle, transform.unwrap(), None)?,
                ))
            })
            .collect::<BackendResult<_>>()?;
        let allowance = band_detail_allowance(&frames, width, 0, &active, &regions, 1.0)?;
        assert!(
            (0.2..0.3).contains(&allowance),
            "sparse tile cores must contribute to the band allowance: {allowance}"
        );
        Ok(())
    }

    #[test]
    fn winsor_rejects_a_hot_pixel_at_a_bright_core() -> BackendResult<()> {
        const FRAMES: usize = 7;
        let width = 5 * BLOCK;
        let height = BLOCK;
        let mut frames = Vec::with_capacity(FRAMES);
        let mut hot_index = None;
        for frame_index in 0..FRAMES {
            let mut pixels = vec![1.0_f32; width * height];
            for tile in 0..5 {
                for y in 30..36 {
                    for x in 30..36 {
                        let x = tile * BLOCK + x;
                        let index = y * width + x;
                        pixels[index] = 2.0 + ((frame_index * 3 + tile + x + y) % 7) as f32 * 0.002;
                        if frame_index == 0 && tile == 2 && x % BLOCK == 32 && y == 32 {
                            pixels[index] = 50.0;
                            hot_index = Some(index);
                        }
                    }
                }
            }
            frames.push(Frame::new(width, height, pixels)?);
        }
        let hot_index = hot_index.unwrap();
        let mut regions = vec![0.0_f32; width * height];
        for tile in 0..5 {
            for y in 30..36 {
                for x in 30..36 {
                    regions[y * width + tile * BLOCK + x] = 1.0;
                }
            }
        }
        let transforms = [Some(SimilarityTransform::identity()); FRAMES];
        let shape = ImageShape::new(width, height)?;
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; FRAMES];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let combined = stack_winsorized(
            SimilarityDrizzleRequest {
                frames: &frames,
                transforms: &transforms,
                region_scores: &regions,
                weights: &weights,
                config: drizzle,
            },
            plan,
            RejectionConfig {
                sigma_multiplier: 3.5,
                max_fraction: 1.0 / 3.0,
                sky: 1.0,
                ..RejectionConfig::default()
            },
            None,
            1,
            &[],
            |_, _| {},
        )?;
        assert_eq!(combined.frame_count[hot_index], FRAMES as u32 - 1);
        assert!(
            combined.image.pixels()[hot_index] < 3.0,
            "hot pixel leaked into stack: {}",
            combined.image.pixels()[hot_index]
        );
        Ok(())
    }

    #[test]
    fn winsor_rejects_a_hot_pixel_beyond_the_first_tile() -> BackendResult<()> {
        let mut frames = vec![Frame::filled(70, 69, 1.0)?; 6];
        let hot_index = 66 * 70 + 67;
        let mut pixels = frames[0].pixels().to_vec();
        pixels[hot_index] = 50.0;
        frames[5] = Frame::new(70, 69, pixels)?;
        let transforms = [Some(SimilarityTransform::identity()); 6];
        let plan = super::super::plan_similarity_canvas(frames[0].shape(), &transforms, 1.0, 0.0)?;
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; 6];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let config = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let regions = vec![0.0; plan.width * plan.height];
        let mut progress = Vec::new();
        let combined = stack_winsorized(
            SimilarityDrizzleRequest {
                frames: &frames,
                transforms: &transforms,
                region_scores: &regions,
                weights: &weights,
                config,
            },
            plan,
            RejectionConfig::default(),
            None,
            0,
            &[],
            |done, total| progress.push((done, total)),
        )?;
        assert_eq!(progress.first(), Some(&(0, plan.height)));
        assert_eq!(progress.last(), Some(&(plan.height, plan.height)));
        assert!(progress.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(combined.image.pixels()[hot_index], 1.0);
        assert_eq!(combined.frame_count[hot_index], 5);
        assert_eq!(combined.neff[hot_index], 5.0);
        assert_eq!(combined.frame_count[hot_index - 1], 6);
        Ok(())
    }

    #[test]
    fn noise_normalization_avoids_rejecting_a_clean_residual() -> BackendResult<()> {
        const FRAMES: usize = 7;
        let width = 64;
        let height = 64;
        let values = [20.0_f32, 9.0, 10.0, 11.0, 9.0, 10.0, 11.0];
        let noise = [10.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let frames: Vec<_> = values
            .iter()
            .map(|&value| Frame::filled(width, height, value))
            .collect::<BackendResult<_>>()?;
        let transforms = [Some(SimilarityTransform::identity()); FRAMES];
        let shape = ImageShape::new(width, height)?;
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let regions = vec![1.0_f32; width * height];
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; FRAMES];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let request = SimilarityDrizzleRequest {
            frames: &frames,
            transforms: &transforms,
            region_scores: &regions,
            weights: &weights,
            config: drizzle,
        };
        let normalized = stack_winsorized(
            request,
            plan,
            RejectionConfig {
                sigma_multiplier: 3.5,
                max_fraction: 1.0 / 3.0,
                sky: 10.0,
                noise_normalized: true,
                large_scale: false,
                large_scale_frame_gate: false,
            },
            Some(&noise),
            1,
            &[],
            |_, _| {},
        )?;
        let unnormalized = stack_winsorized(
            request,
            plan,
            RejectionConfig {
                sigma_multiplier: 3.5,
                max_fraction: 1.0 / 3.0,
                sky: 10.0,
                noise_normalized: false,
                large_scale: false,
                large_scale_frame_gate: false,
            },
            Some(&noise),
            1,
            &[],
            |_, _| {},
        )?;
        assert_eq!(normalized.frame_count[0], FRAMES as u32);
        assert_eq!(unnormalized.frame_count[0], FRAMES as u32 - 1);
        Ok(())
    }

    #[test]
    fn sky_region_allows_one_sided_trails_past_the_normal_gate() -> BackendResult<()> {
        const FRAMES: usize = 10;
        let width = 64;
        let height = 64;
        let frames: Vec<_> = (0..FRAMES)
            .map(|index| Frame::filled(width, height, if index < 4 { 20.0 } else { 10.0 }))
            .collect::<BackendResult<_>>()?;
        let transforms = [Some(SimilarityTransform::identity()); FRAMES];
        let shape = ImageShape::new(width, height)?;
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let regions = vec![0.05_f32; width * height];
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; FRAMES];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let combined = stack_winsorized(
            SimilarityDrizzleRequest {
                frames: &frames,
                transforms: &transforms,
                region_scores: &regions,
                weights: &weights,
                config: drizzle,
            },
            plan,
            RejectionConfig {
                sigma_multiplier: 3.5,
                max_fraction: 1.0 / 3.0,
                sky: 10.0,
                noise_normalized: false,
                large_scale: false,
                large_scale_frame_gate: false,
            },
            None,
            1,
            &[],
            |_, _| {},
        )?;
        assert_eq!(combined.frame_count[0], 6);
        assert!((combined.image.pixels()[0] - 10.0).abs() < 1.0e-4);
        Ok(())
    }

    #[test]
    fn detail_allowance_is_not_double_normalized() -> BackendResult<()> {
        const FRAMES: usize = 7;
        let width = FRAMES * BLOCK;
        let height = BLOCK;
        let mut frames = Vec::with_capacity(FRAMES);
        for frame_index in 0..FRAMES {
            let mut pixels = vec![2.0_f32; width * height];
            for index in (frame_index..pixels.len()).step_by(FRAMES) {
                pixels[index] = if (index / FRAMES) % 2 == 0 { 2.5 } else { 2.4 };
            }
            frames.push(Frame::new(width, height, pixels)?);
        }
        let transforms = [Some(SimilarityTransform::identity()); FRAMES];
        let shape = ImageShape::new(width, height)?;
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let regions = vec![1.0_f32; width * height];
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; FRAMES];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let drizzle = DrizzleConfig {
            scale: 1.0,
            pixfrac: 1.0,
            margin: 0.0,
        };
        let request = SimilarityDrizzleRequest {
            frames: &frames,
            transforms: &transforms,
            region_scores: &regions,
            weights: &weights,
            config: drizzle,
        };
        let rejection = RejectionConfig {
            sigma_multiplier: 3.5,
            max_fraction: 1.0 / 3.0,
            sky: 1.0,
            noise_normalized: true,
            large_scale: false,
            large_scale_frame_gate: false,
        };
        let unit_noise = [1.0_f32; FRAMES];
        let large_noise = [10.0_f32; FRAMES];
        let unit = stack_winsorized(
            request,
            plan,
            rejection,
            Some(&unit_noise),
            1,
            &[],
            |_, _| {},
        )?;
        let scaled = stack_winsorized(
            request,
            plan,
            rejection,
            Some(&large_noise),
            1,
            &[],
            |_, _| {},
        )?;
        assert_eq!(unit.frame_count[0], FRAMES as u32);
        assert_eq!(scaled.frame_count[0], FRAMES as u32);
        assert_eq!(unit.frame_count[7], FRAMES as u32);
        assert_eq!(scaled.frame_count[7], FRAMES as u32);
        assert!((unit.image.pixels()[0] - scaled.image.pixels()[0]).abs() < 1.0e-5);
        Ok(())
    }

    #[test]
    fn non_finite_samples_are_excluded_from_anchor_scale_and_stack() -> BackendResult<()> {
        let row = [
            Sample {
                value: f32::NAN,
                area: 1.0,
            },
            Sample {
                value: 2.0,
                area: 1.0,
            },
            Sample {
                value: 4.0,
                area: 1.0,
            },
            Sample {
                value: f32::INFINITY,
                area: 1.0,
            },
        ];
        let mut values = Vec::new();
        let anchor = anchor_value(&row, &[0, 1, 2, 3], &mut values);
        assert_eq!(anchor, 3.0);

        let scale = winsor_scale(&[row.to_vec()], &[anchor], 1, 3.5, &[1.0; 4]);
        assert!(scale.is_finite() && scale > 0.0);

        let (width, height) = (16, 16);
        let mut frames = Vec::new();
        for i in 0..4 {
            let mut pixels = vec![2.0_f32; width * height];
            if i == 0 {
                pixels[5 * width + 5] = f32::NAN;
                pixels[6 * width + 6] = f32::INFINITY;
            }
            frames.push(Frame::new(width, height, pixels)?);
        }
        let transforms = [Some(SimilarityTransform::identity()); 4];
        let shape = ImageShape::new(width, height)?;
        let plan = super::super::plan_similarity_canvas(shape, &transforms, 1.0, 0.0)?;
        let regions = vec![0.0_f32; width * height];
        let metrics = [FrameMetrics {
            fwhm: 1.0,
            noise: 1.0,
            flux: None,
        }; 4];
        let weights = derive_pws_weights(&metrics, PwsConfig::default())?;
        let request = SimilarityDrizzleRequest {
            frames: &frames,
            transforms: &transforms,
            region_scores: &regions,
            weights: &weights,
            config: DrizzleConfig {
                scale: 1.0,
                pixfrac: 1.0,
                margin: 0.0,
            },
        };
        let result = stack_winsorized(
            request,
            plan,
            RejectionConfig {
                sigma_multiplier: 3.5,
                max_fraction: 1.0 / 3.0,
                sky: 2.0,
                noise_normalized: true,
                large_scale: false,
                large_scale_frame_gate: false,
            },
            None,
            1,
            &[],
            |_, _| {},
        )?;
        for index in [5 * width + 5, 6 * width + 6] {
            assert!((result.image.pixels()[index] - 2.0).abs() < 1.0e-6);
            assert_eq!(result.frame_count[index], 3);
            assert!((result.neff[index] - 3.0).abs() < 1.0e-5);
        }
        Ok(())
    }
}
