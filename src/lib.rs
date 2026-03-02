use numpy::{
    IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

mod affine;
mod blending;
mod coco_loader;
mod collision;
mod objects;
mod placement;

/// Python module for copy-paste augmentation (_core submodule)
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CopyPasteTransform>()?;
    m.add_class::<ObjectPaste>()?;
    Ok(())
}

/// Configuration for a copy-paste augmentation operation
#[pyclass]
#[derive(Clone, Debug)]
pub struct AugmentationConfig {
    #[pyo3(get, set)]
    pub image_width: u32,
    #[pyo3(get, set)]
    pub image_height: u32,
    #[pyo3(get)]
    pub object_counts: HashMap<u32, f32>, // class_id -> count (>=1.0) or probability (0.0-1.0)
    #[pyo3(get, set)]
    pub use_rotation: bool,
    #[pyo3(get, set)]
    pub use_scaling: bool,
    #[pyo3(get, set)]
    pub rotation_range: (f32, f32),
    #[pyo3(get, set)]
    pub scale_range: (f32, f32),
    #[pyo3(get, set)]
    pub use_random_background: bool,
    #[pyo3(get, set)]
    pub blend_mode: String,
    /// IoU threshold for collision detection between placed objects.
    /// Set to 0.0 to disable collision detection (objects can overlap).
    /// When objects overlap, later objects overwrite earlier ones in the mask.
    #[pyo3(get, set)]
    pub collision_threshold: f32,
}

#[pymethods]
impl AugmentationConfig {
    #[new]
    #[pyo3(signature = (image_width, image_height, use_rotation, use_scaling, rotation_range, scale_range, use_random_background, blend_mode, object_counts=None, collision_threshold=None))]
    pub fn new(
        image_width: u32,
        image_height: u32,
        use_rotation: bool,
        use_scaling: bool,
        rotation_range: (f32, f32),
        scale_range: (f32, f32),
        use_random_background: bool,
        blend_mode: String,
        object_counts: Option<HashMap<u32, f32>>,
        collision_threshold: Option<f32>,
    ) -> Self {
        AugmentationConfig {
            image_width,
            image_height,
            object_counts: object_counts.unwrap_or_default(),
            use_rotation,
            use_scaling,
            rotation_range,
            scale_range,
            use_random_background,
            blend_mode,
            collision_threshold: collision_threshold.unwrap_or(0.0),
        }
    }
}

/// A single object to be pasted
#[pyclass]
#[derive(Clone, Debug)]
pub struct ObjectPaste {
    #[pyo3(get, set)]
    pub x: f32,
    #[pyo3(get, set)]
    pub y: f32,
    #[pyo3(get, set)]
    pub scale: f32,
    #[pyo3(get, set)]
    pub rotation: f32,
    #[pyo3(get, set)]
    pub class_id: u32,
}

#[pymethods]
impl ObjectPaste {
    #[new]
    pub fn new(x: f32, y: f32, scale: f32, rotation: f32, class_id: u32) -> Self {
        ObjectPaste {
            x,
            y,
            scale,
            rotation,
            class_id,
        }
    }
}

/// Parameters for lazy COCO loading
#[derive(Clone)]
struct CocoLoadParams {
    annotation_file: String,
    images_root: Option<String>,
    class_filter: Option<Vec<String>>,
    max_objects_per_class: Option<usize>,
}

/// Main copy-paste augmentation transform
#[pyclass]
pub struct CopyPasteTransform {
    config: AugmentationConfig,
    last_placed: Arc<Mutex<Vec<placement::PlacedObject>>>,
    warm_cache_per_class: usize,
    selection_state: Arc<Mutex<HashMap<u32, objects::ClassRotationState>>>,
    /// Parameters for lazy COCO loading (if annotation_file was provided)
    coco_params: Option<CocoLoadParams>,
    /// Lazily initialized object bank from COCO annotations
    /// Uses OnceLock for thread-safe one-time initialization
    object_bank: OnceLock<Arc<HashMap<u32, Vec<objects::ExtractedObject>>>>,
}

#[pymethods]
impl CopyPasteTransform {
    #[new]
    #[pyo3(signature = (image_width, image_height, use_rotation, use_scaling, use_random_background, blend_mode, object_counts=None, rotation_range=None, scale_range=None, annotation_file=None, images_root=None, class_filter=None, max_objects_per_class=None, warm_cache_per_class=None, collision_threshold=None))]
    pub fn new(
        image_width: u32,
        image_height: u32,
        use_rotation: bool,
        use_scaling: bool,
        use_random_background: bool,
        blend_mode: String,
        object_counts: Option<HashMap<u32, f32>>,
        rotation_range: Option<(f32, f32)>,
        scale_range: Option<(f32, f32)>,
        annotation_file: Option<String>,
        images_root: Option<String>,
        class_filter: Option<Vec<String>>,
        max_objects_per_class: Option<usize>,
        warm_cache_per_class: Option<usize>,
        collision_threshold: Option<f32>,
    ) -> PyResult<Self> {
        // Store COCO parameters for lazy loading instead of loading immediately
        // This avoids holding the GIL during heavy I/O operations which can cause deadlocks
        let coco_params = annotation_file.map(|ann_file| CocoLoadParams {
            annotation_file: ann_file,
            images_root,
            class_filter,
            max_objects_per_class,
        });

        Ok(CopyPasteTransform {
            config: AugmentationConfig {
                image_width,
                image_height,
                object_counts: object_counts.unwrap_or_default(),
                use_rotation,
                use_scaling,
                rotation_range: rotation_range.unwrap_or((-30.0, 30.0)),
                scale_range: scale_range.unwrap_or((0.8, 1.2)),
                use_random_background,
                blend_mode,
                collision_threshold: collision_threshold.unwrap_or(0.0),
            },
            last_placed: Arc::new(Mutex::new(Vec::new())),
            warm_cache_per_class: warm_cache_per_class.unwrap_or(0),
            selection_state: Arc::new(Mutex::new(HashMap::new())),
            coco_params,
            object_bank: OnceLock::new(),
        })
    }

    /// Apply copy-paste augmentation to image and masks
    #[allow(clippy::useless_conversion)]
    pub fn apply(
        &self,
        py: Python<'_>,
        image: PyReadonlyArray3<u8>,
        mask: PyReadonlyArray3<u8>,
        target_mask: PyReadonlyArray3<u8>,
    ) -> PyResult<(Py<PyArray3<u8>>, Py<PyArray3<u8>>)> {
        let image_shape = image.shape();
        let mask_shape = mask.shape();
        let target_mask_shape = target_mask.shape();

        // Validate tensor rank
        if image_shape.len() != 3 {
            return Err(PyValueError::new_err("image must have shape (H, W, C)"));
        }
        if mask_shape.len() != 3 {
            return Err(PyValueError::new_err("mask must have shape (H, W, 1)"));
        }
        if target_mask_shape.len() != 3 {
            return Err(PyValueError::new_err(
                "target_mask must have shape (H, W, 1)",
            ));
        }

        // Validate dimensions are positive
        if image_shape[0] == 0 || image_shape[1] == 0 {
            return Err(PyValueError::new_err("Image dimensions must be > 0"));
        }

        // Validate image has 3 channels (BGR format expected)
        if image_shape[2] != 3 {
            return Err(PyValueError::new_err(
                "Image must have 3 channels (BGR format)",
            ));
        }

        // Validate mask has 1 channel
        if mask_shape[2] != 1 {
            return Err(PyValueError::new_err("Mask must have 1 channel"));
        }
        if target_mask_shape[2] != 1 {
            return Err(PyValueError::new_err("Target mask must have 1 channel"));
        }

        // Validate dimensions match between image and masks
        if image_shape[0] != mask_shape[0] || image_shape[1] != mask_shape[1] {
            return Err(PyValueError::new_err(format!(
                "Image dimensions ({}, {}) must match mask dimensions ({}, {})",
                image_shape[0], image_shape[1], mask_shape[0], mask_shape[1]
            )));
        }
        if image_shape[0] != target_mask_shape[0] || image_shape[1] != target_mask_shape[1] {
            return Err(PyValueError::new_err(format!(
                "Image dimensions ({}, {}) must match target_mask dimensions ({}, {})",
                image_shape[0], image_shape[1], target_mask_shape[0], target_mask_shape[1]
            )));
        }

        let mut output_image = image.as_array().to_owned();
        let mask_array = mask.as_array().to_owned();
        let mut output_mask = target_mask.as_array().to_owned();

        let height = image_shape[0] as u32;
        let width = image_shape[1] as u32;
        let config = self.config.clone();

        // Clone coco_params for use in the closure
        let coco_params = self.coco_params.clone();
        let warm_cache_per_class = self.warm_cache_per_class;
        let selection_state = &self.selection_state;
        // Get reference to OnceLock for lazy initialization
        let object_bank_lock = &self.object_bank;

        // Perform all heavy work (including lazy COCO loading) with GIL released
        let placed_objects_result: Result<Vec<placement::PlacedObject>, String> =
            py.allow_threads(|| {
                // Lazy load COCO objects on first apply() call
                // This runs with GIL released, avoiding deadlocks with rayon/indicatif
                let object_bank: Option<&Arc<HashMap<u32, Vec<objects::ExtractedObject>>>> =
                    if let Some(ref params) = coco_params {
                        // Use get_or_init for thread-safe lazy initialization
                        let bank = object_bank_lock.get_or_init(|| {
                            match coco_loader::CocoObjectBank::from_file(
                                &params.annotation_file,
                                params.images_root.as_ref(),
                                params.class_filter.as_ref().map(|v| v.as_slice()),
                                params.max_objects_per_class,
                            ) {
                                Ok(bank) => Arc::new(bank.into_objects()),
                                Err(e) => {
                                    // Log error but return empty bank to avoid panicking
                                    eprintln!("Warning: Failed to load COCO annotations: {}", e);
                                    Arc::new(HashMap::new())
                                }
                            }
                        });
                        Some(bank)
                    } else {
                        object_bank_lock.get()
                    };

                // Choose object source: COCO bank or extract from mask
                let selected_objects = if let Some(bank) = object_bank {
                    // Use pre-loaded objects from COCO annotations
                    let mut state = selection_state.lock().unwrap();
                    objects::select_objects_from_bank_rotating(
                        bank,
                        &config.object_counts,
                        &mut state,
                        warm_cache_per_class,
                    )
                } else {
                    // Extract objects from mask (original behavior)
                    // 1. Find candidates (lightweight scanning, no pixel allocation)
                    let candidates = objects::find_object_candidates(mask_array.view());

                    // 2. Select specific objects to paste based on counts/probabilities
                    let selected_candidates =
                        objects::select_candidates_by_class(&candidates, &config.object_counts);

                    // 3. Extract pixels ONLY for the selected objects (heavy allocation)
                    // This significantly reduces memory usage compared to extracting everything first
                    objects::extract_candidate_patches(
                        output_image.view(),
                        mask_array.view(),
                        &selected_candidates,
                    )
                };

                // collision_threshold controls overlap detection:
                // - 0.0 = disabled (objects can freely overlap, later overwrites earlier in mask)
                // - 0.01-1.0 = enabled (rejects placements with IoU > threshold)
                let placed_objects = placement::place_objects(
                    &selected_objects,
                    width,
                    height,
                    config.use_rotation,
                    config.use_scaling,
                    config.rotation_range,
                    config.scale_range,
                    config.collision_threshold,
                );

                let blend_mode = blending::BlendMode::from_string(&config.blend_mode);
                placement::compose_objects(&mut output_image, &placed_objects, blend_mode);
                placement::update_output_mask(&mut output_mask, &placed_objects);

                Ok(placed_objects)
            });

        // Handle potential errors from the closure
        let placed_objects = placed_objects_result.map_err(|e| PyValueError::new_err(e))?;

        // Log the number of pasted objects with crab emoji
        if let Ok(logging) = py.import_bound("logging") {
            let log_msg = format!("🦀 Pasted {} objects", placed_objects.len());
            let _ = logging.call_method1("info", (log_msg,));
        }

        // Thread-safe storage of placed objects for apply_to_bboxes
        let mut last_placed_guard = self.last_placed.lock().unwrap();
        *last_placed_guard = placed_objects;

        Ok((
            output_image.into_pyarray_bound(py).unbind(),
            output_mask.into_pyarray_bound(py).unbind(),
        ))
    }

    /// Apply augmentation with bounding boxes (Albumentations format)
    /// This method now MERGES original bboxes with newly placed object bboxes
    /// Input: 5-column format [x_min, y_min, x_max, y_max, class_id]
    /// Output: 6-column format [x_min, y_min, x_max, y_max, class_id, rotation_angle]
    #[allow(clippy::useless_conversion)]
    pub fn apply_to_bboxes(
        &self,
        py: Python<'_>,
        bboxes: PyReadonlyArray1<f32>,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let placed_objects_guard = self.last_placed.lock().unwrap();

        // Convert input bboxes from 5-column to 6-column format
        // Input: [x_min, y_min, x_max, y_max, class_id] (5 columns)
        // Output: [x_min, y_min, x_max, y_max, class_id, rotation_angle] (6 columns)
        let input_array = bboxes.as_array();
        let mut result: Vec<f32> = Vec::new();

        // Check if input is in 5-column format (standard Albumentations format)
        if input_array.len() % 5 == 0 && input_array.len() > 0 {
            // Convert each 5-element bbox to 6-element format by adding rotation_angle=0.0
            for chunk in input_array.as_slice().unwrap().chunks(5) {
                result.extend_from_slice(chunk);
                result.push(0.0); // rotation_angle for existing bboxes
            }
        } else if input_array.len() % 6 == 0 {
            // Already in 6-column format or empty, use as-is
            result = input_array.to_vec();
        } else if input_array.len() == 0 {
            // Empty input, no conversion needed
            result = Vec::new();
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Input bboxes must have size divisible by 5 (Albumentations format) or 6, got {}",
                input_array.len()
            )));
        }

        // Add new bboxes from placed objects (already in 6-column format)
        // IMPORTANT: normalize to [0,1] range to match input format
        if !placed_objects_guard.is_empty() {
            let metadata = placement::generate_output_bboxes_with_rotation(&placed_objects_guard);
            let width = self.config.image_width as f32;
            let height = self.config.image_height as f32;

            for row in metadata.iter() {
                // row = [x_min, y_min, x_max, y_max, class_id, rotation]
                // Normalize x coords by width, y coords by height
                result.push(row[0] / width); // x_min normalized
                result.push(row[1] / height); // y_min normalized
                result.push(row[2] / width); // x_max normalized
                result.push(row[3] / height); // y_max normalized
                result.push(row[4]); // class_id (unchanged)
                result.push(row[5]); // rotation (unchanged)
            }
        }

        Ok(PyArray1::from_vec_bound(py, result).unbind())
    }

    /// Get configuration
    pub fn get_config(&self) -> AugmentationConfig {
        self.config.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_object_paste_creation() {
        let obj = ObjectPaste::new(100.0, 100.0, 1.0, 0.0, 0);
        assert_eq!(obj.x, 100.0);
        assert_eq!(obj.y, 100.0);
    }

    #[test]
    fn test_config_creation() {
        let config = AugmentationConfig::new(
            512,
            512,
            true,
            true,
            (-30.0, 30.0),
            (0.8, 1.2),
            true,
            "normal".to_string(),
            None,
            None,
        );
        assert_eq!(config.image_width, 512);
    }
}
