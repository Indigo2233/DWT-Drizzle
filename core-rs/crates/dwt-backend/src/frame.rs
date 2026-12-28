use std::{path::Path, sync::Arc};

use mmap_guard::{FileData, map_file};

use crate::error::{BackendError, BackendResult};

/// Width and height of a two-dimensional buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageShape {
    pub width: usize,
    pub height: usize,
}

impl ImageShape {
    /// Creates a validated image shape.
    pub fn new(width: usize, height: usize) -> BackendResult<Self> {
        if width == 0 || height == 0 || width.checked_mul(height).is_none() {
            return Err(BackendError::InvalidDimensions { width, height });
        }
        Ok(Self { width, height })
    }

    /// Number of pixels in the image.
    pub fn pixel_count(self) -> usize {
        self.width * self.height
    }
}

/// Owned single-channel frame used by the algorithm layer.
///
/// The GUI and file readers can produce this type after calibration, debayer,
/// or background correction. Values may be NaN; stacking operations skip
/// non-finite frame samples at the affected pixels.
#[derive(Debug)]
enum FrameStorage {
    Owned(Vec<f32>),
    Mapped(Arc<FileData>),
}

/// Single-channel frame used by the algorithm layer.
///
/// Frames may own their pixels or reference a read-only memory-mapped raster.
/// Mapped frames keep exposure scaling and sky offsets as metadata, which lets
/// low-memory runs avoid copying every frame into the process heap.
#[derive(Debug)]
pub struct Frame {
    shape: ImageShape,
    storage: FrameStorage,
    scale: f32,
    offset: f32,
}

impl Frame {
    /// Creates a frame from row-major pixel data.
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> BackendResult<Self> {
        let shape = ImageShape::new(width, height)?;
        if pixels.len() != shape.pixel_count() {
            return Err(BackendError::PixelCountMismatch {
                expected: shape.pixel_count(),
                actual: pixels.len(),
            });
        }
        Ok(Self {
            shape,
            storage: FrameStorage::Owned(pixels),
            scale: 1.0,
            offset: 0.0,
        })
    }

    /// Memory-maps a row-major little-endian float32 raster.
    pub fn mapped_f32(width: usize, height: usize, path: &Path) -> BackendResult<Self> {
        let shape = ImageShape::new(width, height)?;
        let file = map_file(path).map_err(|error| BackendError::Message(error.to_string()))?;
        let expected = shape
            .pixel_count()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(BackendError::InvalidDimensions { width, height })?;
        if file.len() != expected {
            return Err(BackendError::Message(format!(
                "{} has {} bytes; expected {}",
                path.display(),
                file.len(),
                expected
            )));
        }
        Ok(Self {
            shape,
            storage: FrameStorage::Mapped(Arc::new(file)),
            scale: 1.0,
            offset: 0.0,
        })
    }

    /// Creates a frame filled with one value.
    pub fn filled(width: usize, height: usize, value: f32) -> BackendResult<Self> {
        let shape = ImageShape::new(width, height)?;
        Self::new(width, height, vec![value; shape.pixel_count()])
    }

    /// Frame shape.
    pub fn shape(&self) -> ImageShape {
        self.shape
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.shape.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.shape.height
    }

    /// Row-major pixels.
    pub fn pixels(&self) -> &[f32] {
        if self.scale != 1.0 || self.offset != 0.0 {
            panic!("adjusted frame pixels must be accessed through value_at or to_vec_adjusted");
        }
        match &self.storage {
            FrameStorage::Owned(pixels) => pixels,
            FrameStorage::Mapped(file) => bytemuck::cast_slice(file.as_ref()),
        }
    }

    /// Mutable owned pixels. The output raster is always owned and unscaled.
    pub(crate) fn pixels_mut(&mut self) -> &mut [f32] {
        if self.scale != 1.0 || self.offset != 0.0 {
            panic!("adjusted frame pixels must be accessed through value_at or to_vec_adjusted");
        }
        match &mut self.storage {
            FrameStorage::Owned(pixels) => pixels,
            FrameStorage::Mapped(_) => panic!("mapped frames are read-only"),
        }
    }

    /// Pixel value with exposure scaling and sky-offset metadata applied.
    pub fn value_at(&self, index: usize) -> f32 {
        let raw = match &self.storage {
            FrameStorage::Owned(pixels) => pixels[index],
            FrameStorage::Mapped(file) => {
                let start = index * 4;
                f32::from_le_bytes([
                    file[start],
                    file[start + 1],
                    file[start + 2],
                    file[start + 3],
                ])
            }
        };
        raw * self.scale + self.offset
    }

    /// Sets the multiplicative exposure normalization for this frame.
    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    /// Adds a sky-level adjustment for mapped frames.
    pub fn add_offset(&mut self, offset: f32) {
        match &mut self.storage {
            FrameStorage::Owned(pixels) => {
                if offset != 0.0 {
                    for pixel in pixels {
                        *pixel += offset;
                    }
                }
            }
            FrameStorage::Mapped(_) => self.offset += offset,
        }
    }

    /// Returns owned pixel data, materializing adjusted mapped data if needed.
    pub fn to_vec_adjusted(&self) -> Vec<f32> {
        (0..self.shape.pixel_count())
            .map(|index| self.value_at(index))
            .collect()
    }

    /// Returns one pixel when the coordinates are inside the image.
    pub fn pixel(&self, x: usize, y: usize) -> Option<f32> {
        if x >= self.shape.width || y >= self.shape.height {
            return None;
        }
        let index = y * self.shape.width + x;
        (index < self.shape.pixel_count()).then(|| self.value_at(index))
    }
}

impl Clone for Frame {
    fn clone(&self) -> Self {
        match &self.storage {
            FrameStorage::Owned(pixels) => Self {
                shape: self.shape,
                storage: FrameStorage::Owned(pixels.clone()),
                scale: self.scale,
                offset: self.offset,
            },
            FrameStorage::Mapped(file) => Self {
                shape: self.shape,
                storage: FrameStorage::Mapped(Arc::clone(file)),
                scale: self.scale,
                offset: self.offset,
            },
        }
    }
}

impl PartialEq for Frame {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && (0..self.shape.pixel_count())
                .all(|index| self.value_at(index) == other.value_at(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn maps_little_endian_raster_and_applies_adjustments() {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("dwt-frame-map-{suffix}.f32le"));
        let bytes: Vec<_> = [0.0_f32, 1.0, 2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        fs::write(&path, bytes).expect("write raster");
        let mut frame = Frame::mapped_f32(3, 1, &path).expect("map raster");
        assert_eq!(frame.pixels(), &[0.0, 1.0, 2.0]);
        frame.set_scale(2.0);
        frame.add_offset(1.0);
        assert_eq!(frame.value_at(0), 1.0);
        assert_eq!(frame.value_at(1), 3.0);
        assert_eq!(frame.value_at(2), 5.0);
        assert_eq!(frame.clone(), frame);
        drop(frame);
        fs::remove_file(path).expect("remove raster");
    }
}
