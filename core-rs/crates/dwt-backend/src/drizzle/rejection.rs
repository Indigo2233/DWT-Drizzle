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
use crate::pws::{erf_complement, select_median};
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
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let sender = sender.clone();
                    scope.spawn(move || {
                        for band in group {
                            stack_band(request, plan.width, active, rejection, band, |rows| {
                                let _ = sender.send(rows);
                            })?;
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

    Ok(DrizzleResult {
        image: Frame::new(plan.width, plan.height, image)?,
        neff,
        coverage,
        frame_count,
    })
}

fn stack_band(
    request: SimilarityDrizzleRequest<'_>,
    width: usize,
    active: &[(usize, DropProjector)],
    rejection: RejectionConfig,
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
    let expected =
        active.len() as f32 * erf_complement(rejection.sigma_multiplier / std::f32::consts::SQRT_2);
    let gate = (rejection.max_fraction * active.len() as f32).max(1.0) + expected;

    let mut numerator = vec![0.0; BLOCK * BLOCK];
    let mut areas = vec![0.0; BLOCK * BLOCK];
    let mut samples = vec![vec![Sample::MISSING; active.len()]; BLOCK * BLOCK];
    let mut regions = vec![0.0; BLOCK * BLOCK];
    let mut deviations = Vec::with_capacity(active.len());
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
                winsor_scale(samples, &anchors, tile.width, rejection.sigma_multiplier)
            } else {
                0.0
            };
            for (pixel, row) in samples.iter().enumerate() {
                let output = output_index(pixel);
                let region = regions[pixel];
                let anchor = anchors[pixel];
                let threshold = rejection.sigma_multiplier * noise
                    + detail * region * (anchor - rejection.sky).max(0.0);
                deviations.clear();
                if reject {
                    deviations.extend(row.iter().map(|sample| {
                        if sample.area > 0.0 {
                            (sample.value - anchor).abs()
                        } else {
                            f32::INFINITY
                        }
                    }));
                }
                let rejected = deviations
                    .iter()
                    .filter(|value| value.is_finite() && **value > threshold)
                    .count();
                let apply = rejected > 0 && rejected as f32 <= gate;
                // A pixel covered by real samples keeps the closest one if all are outliers.
                let closest = if apply {
                    deviations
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
                        || (apply && Some(column) != closest && deviations[column] > threshold)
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
        (sample.area > 0.0).then_some(sample.value)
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

fn winsor_scale(samples: &[Vec<Sample>], anchors: &[f32], width: usize, sigma: f32) -> f32 {
    let mut stds = Vec::new();
    let sampled = samples
        .iter()
        .enumerate()
        .filter(|(pixel, _)| (pixel / width) % 3 == 0 && (pixel % width) % 3 == 0);
    for (_, row) in sampled.clone() {
        let (mut count, mut mean, mut m2) = (0, 0.0_f64, 0.0);
        for sample in row.iter().filter(|sample| sample.area > 0.0) {
            count += 1;
            let value = f64::from(sample.value);
            let delta = value - mean;
            mean += delta / f64::from(count);
            m2 += delta * (value - mean);
        }
        if m2 > 0.0 {
            stds.push((m2 / f64::from(count)).sqrt() as f32);
        }
    }
    let limit = select_median(&mut stds).map_or(f32::INFINITY, |value| value * sigma.max(2.0));
    let (mut total, mut count) = (0.0_f64, 0);
    for (pixel, row) in sampled {
        for sample in row.iter().filter(|sample| sample.area > 0.0) {
            total += f64::from((sample.value - anchors[pixel]).abs().min(limit));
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
                            if sample.area > 0.0 {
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
            },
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
}
