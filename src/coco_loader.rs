/// COCO dataset loader for copy-paste augmentation
/// Loads objects directly from COCO annotation files
use imageproc::drawing::draw_polygon_mut;
use imageproc::point::Point;
use indicatif::{ProgressBar, ProgressStyle};
use ndarray::{s, Array3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use crate::objects::ExtractedObject;

/// Custom deserializers to handle empty strings in JSON numeric fields

/// Deserialize Option<i32> from either a number or string (empty string becomes None)
fn deserialize_option_i32<'de, D>(deserializer: D) -> Result<Option<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Deserialize};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrInt {
        String(String),
        Int(i32),
    }

    match Option::<StringOrInt>::deserialize(deserializer)? {
        None => Ok(None),
        Some(StringOrInt::Int(i)) => Ok(Some(i)),
        Some(StringOrInt::String(s)) => {
            if s.is_empty() {
                Ok(None)
            } else {
                s.parse::<i32>().map(Some).map_err(de::Error::custom)
            }
        }
    }
}

/// Deserialize u32 from either a number or string (empty string becomes error, skipped)
fn deserialize_u32<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Deserialize};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrNum {
        String(String),
        Num(u32),
    }

    match StringOrNum::deserialize(deserializer)? {
        StringOrNum::Num(n) => Ok(n),
        StringOrNum::String(s) => {
            if s.is_empty() {
                Err(de::Error::custom("empty string for required u32 field"))
            } else {
                s.parse::<u32>().map_err(de::Error::custom)
            }
        }
    }
}

/// Deserialize u64 from either a number or string (empty string becomes error, skipped)
fn deserialize_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Deserialize};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrNum {
        String(String),
        Num(u64),
    }

    match StringOrNum::deserialize(deserializer)? {
        StringOrNum::Num(n) => Ok(n),
        StringOrNum::String(s) => {
            if s.is_empty() {
                Err(de::Error::custom("empty string for required u64 field"))
            } else {
                s.parse::<u64>().map_err(de::Error::custom)
            }
        }
    }
}

/// COCO annotation file structure
#[derive(Debug, Deserialize, Serialize)]
pub struct CocoAnnotations {
    pub info: Option<CocoInfo>,
    pub images: Vec<CocoImage>,
    pub annotations: Vec<CocoAnnotation>,
    pub categories: Vec<CocoCategory>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct CocoInfo {
    pub description: Option<String>,
    pub version: Option<String>,
    #[serde(default, deserialize_with = "deserialize_option_i32")]
    pub year: Option<i32>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct CocoImage {
    #[serde(deserialize_with = "deserialize_u64")]
    pub id: u64,
    pub file_name: String,
    #[serde(deserialize_with = "deserialize_u32")]
    pub width: u32,
    #[serde(deserialize_with = "deserialize_u32")]
    pub height: u32,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct CocoAnnotation {
    #[serde(deserialize_with = "deserialize_u64")]
    pub id: u64,
    #[serde(deserialize_with = "deserialize_u64")]
    pub image_id: u64,
    #[serde(deserialize_with = "deserialize_u32")]
    pub category_id: u32,
    pub bbox: Vec<f64>,
    pub area: Option<f64>,
    pub iscrowd: Option<u8>,
    pub segmentation: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct CocoCategory {
    #[serde(deserialize_with = "deserialize_u32")]
    pub id: u32,
    pub name: String,
    pub supercategory: Option<String>,
}

/// Object bank that stores objects loaded from COCO annotations
pub struct CocoObjectBank {
    /// Objects grouped by class ID
    pub objects: HashMap<u32, Vec<ExtractedObject>>,
    /// Category ID to name mapping
    pub category_map: HashMap<u32, String>,
    /// Category name to ID mapping
    pub name_to_id: HashMap<String, u32>,
}

const OBJECT_BANK_CACHE_VERSION: u32 = 1;

#[derive(Debug, Deserialize, Serialize)]
struct CachedExtractedObject {
    image_h: usize,
    image_w: usize,
    image: Vec<u8>,
    mask_h: usize,
    mask_w: usize,
    mask: Vec<u8>,
    bbox: (u32, u32, u32, u32),
    class_id: u32,
}

#[derive(Debug, Deserialize, Serialize)]
struct CachedCocoObjectBank {
    version: u32,
    objects: HashMap<u32, Vec<CachedExtractedObject>>,
    category_map: HashMap<u32, String>,
    name_to_id: HashMap<String, u32>,
}

fn object_bank_cache_path(
    annotation_path: &Path,
    images_root: &Path,
    class_filter: Option<&[String]>,
    max_objects_per_class: Option<usize>,
) -> PathBuf {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    OBJECT_BANK_CACHE_VERSION.hash(&mut hasher);
    annotation_path.to_string_lossy().hash(&mut hasher);
    images_root.to_string_lossy().hash(&mut hasher);
    max_objects_per_class.hash(&mut hasher);
    if let Some(filter) = class_filter {
        for class_name in filter {
            class_name.hash(&mut hasher);
        }
    }
    let key = format!("{:016x}", hasher.finish());
    let cache_dir = annotation_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".rustcp_cache");
    cache_dir.join(format!("object_bank_{}.bin", key))
}

fn extracted_to_cached(obj: &ExtractedObject) -> CachedExtractedObject {
    let image_shape = obj.image.shape();
    let mask_shape = obj.mask.shape();
    CachedExtractedObject {
        image_h: image_shape[0],
        image_w: image_shape[1],
        image: obj.image.iter().copied().collect(),
        mask_h: mask_shape[0],
        mask_w: mask_shape[1],
        mask: obj.mask.iter().copied().collect(),
        bbox: obj.bbox,
        class_id: obj.class_id,
    }
}

fn cached_to_extracted(cached: CachedExtractedObject) -> Result<ExtractedObject, String> {
    let image = Array3::from_shape_vec((cached.image_h, cached.image_w, 3), cached.image)
        .map_err(|e| format!("Invalid cached image shape: {}", e))?;
    let mask = Array3::from_shape_vec((cached.mask_h, cached.mask_w, 3), cached.mask)
        .map_err(|e| format!("Invalid cached mask shape: {}", e))?;
    Ok(ExtractedObject {
        image,
        mask,
        bbox: cached.bbox,
        class_id: cached.class_id,
    })
}

fn load_object_bank_from_disk_cache(cache_path: &Path) -> Result<CocoObjectBank, String> {
    let file = File::open(cache_path)
        .map_err(|e| format!("Failed to open object cache {:?}: {}", cache_path, e))?;
    let reader = BufReader::new(file);
    let cached: CachedCocoObjectBank = bincode::deserialize_from(reader)
        .map_err(|e| format!("Failed to deserialize object cache {:?}: {}", cache_path, e))?;
    if cached.version != OBJECT_BANK_CACHE_VERSION {
        return Err(format!(
            "Object cache version mismatch: expected {}, got {}",
            OBJECT_BANK_CACHE_VERSION, cached.version
        ));
    }

    let mut objects: HashMap<u32, Vec<ExtractedObject>> = HashMap::new();
    for (class_id, cached_objects) in cached.objects {
        let mut class_objects = Vec::with_capacity(cached_objects.len());
        for cached_obj in cached_objects {
            class_objects.push(cached_to_extracted(cached_obj)?);
        }
        objects.insert(class_id, class_objects);
    }

    Ok(CocoObjectBank {
        objects,
        category_map: cached.category_map,
        name_to_id: cached.name_to_id,
    })
}

fn save_object_bank_to_disk_cache(cache_path: &Path, bank: &CocoObjectBank) -> Result<(), String> {
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating cache directory {:?}: {}", parent, e))?;
    }

    let mut cached_objects: HashMap<u32, Vec<CachedExtractedObject>> = HashMap::new();
    for (class_id, objects) in &bank.objects {
        cached_objects.insert(*class_id, objects.iter().map(extracted_to_cached).collect());
    }

    let cached_bank = CachedCocoObjectBank {
        version: OBJECT_BANK_CACHE_VERSION,
        objects: cached_objects,
        category_map: bank.category_map.clone(),
        name_to_id: bank.name_to_id.clone(),
    };

    let file = File::create(cache_path)
        .map_err(|e| format!("Failed to create object cache {:?}: {}", cache_path, e))?;
    let writer = BufWriter::new(file);
    bincode::serialize_into(writer, &cached_bank)
        .map_err(|e| format!("Failed to serialize object cache {:?}: {}", cache_path, e))?;
    Ok(())
}

impl CocoObjectBank {
    /// Create a new COCO object bank from annotation file
    pub fn from_file(
        annotation_path: impl AsRef<Path>,
        images_root: Option<impl AsRef<Path>>,
        class_filter: Option<&[String]>,
        max_objects_per_class: Option<usize>,
    ) -> Result<Self, String> {
        let annotation_path = annotation_path.as_ref();

        // Load COCO JSON
        let file = File::open(annotation_path)
            .map_err(|e| format!("Failed to open annotation file: {}", e))?;
        let reader = BufReader::new(file);
        let coco_data: CocoAnnotations = serde_json::from_reader(reader)
            .map_err(|e| format!("Failed to parse COCO annotations: {}", e))?;

        // Determine images root directory
        let images_root = if let Some(root) = images_root {
            PathBuf::from(root.as_ref())
        } else {
            // Default: parent/images
            annotation_path
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join("images"))
                .unwrap_or_else(|| PathBuf::from("images"))
        };

        // Reuse pre-extracted object banks when available to avoid repeatedly decoding images.
        let cache_path = object_bank_cache_path(
            annotation_path,
            &images_root,
            class_filter,
            max_objects_per_class,
        );
        if cache_path.exists() {
            match load_object_bank_from_disk_cache(&cache_path) {
                Ok(bank) => {
                    let total_objects: usize = bank.objects.values().map(|v| v.len()).sum();
                    println!(
                        "Loaded {} objects from disk cache {:?}",
                        total_objects, cache_path
                    );
                    return Ok(bank);
                }
                Err(err) => {
                    eprintln!(
                        "Warning: failed to load object cache {:?}: {}",
                        cache_path, err
                    );
                }
            }
        }

        // Build category mappings
        let mut category_map = HashMap::new();
        let mut name_to_id = HashMap::new();
        for cat in &coco_data.categories {
            category_map.insert(cat.id, cat.name.clone());
            name_to_id.insert(cat.name.clone(), cat.id);
        }

        // Filter categories if class_filter is provided
        let valid_cat_ids: Vec<u32> = if let Some(filter) = class_filter {
            filter
                .iter()
                .filter_map(|name| name_to_id.get(name).copied())
                .collect()
        } else {
            category_map.keys().copied().collect()
        };
        let valid_cat_ids_set: HashSet<u32> = valid_cat_ids.iter().copied().collect();

        // Build image_id -> image_info mapping
        let image_map: HashMap<u64, &CocoImage> =
            coco_data.images.iter().map(|img| (img.id, img)).collect();

        // Group annotations by image_id and enforce class caps before extraction
        let mut annotations_by_image: HashMap<u64, Vec<&CocoAnnotation>> = HashMap::new();
        let mut class_counts: HashMap<u32, usize> = HashMap::new();
        for ann in &coco_data.annotations {
            if !valid_cat_ids_set.contains(&ann.category_id) {
                continue;
            }

            if let Some(max_per_class) = max_objects_per_class {
                let class_count = class_counts.entry(ann.category_id).or_insert(0);
                if *class_count >= max_per_class {
                    continue;
                }
                *class_count += 1;
            }

            annotations_by_image
                .entry(ann.image_id)
                .or_insert_with(Vec::new)
                .push(ann);
        }

        // Convert to Vec for parallel processing
        let image_annotations: Vec<(u64, Vec<&CocoAnnotation>)> =
            annotations_by_image.into_iter().collect();

        // Create progress bar for object loading
        let total_objects: usize = image_annotations.iter().map(|(_, anns)| anns.len()).sum();
        let pb = ProgressBar::new(total_objects as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template(
                    "🦀 Loading COCO objects [{bar:40.cyan/blue}] {pos}/{len} objects ({eta})",
                )
                .unwrap()
                .progress_chars("█▓▒░  "),
        );

        // Parallel processing of images
        let results: Vec<HashMap<u32, Vec<ExtractedObject>>> = image_annotations
            .par_iter()
            .map(|(img_id, annotations)| {
                // Increment progress bar (thread-safe)
                pb.inc(annotations.len() as u64);
                let mut local_objects: HashMap<u32, Vec<ExtractedObject>> = HashMap::new();

                let img_info = match image_map.get(img_id) {
                    Some(info) => info,
                    None => {
                        // eprintln!("Warning: Image ID {} not found in images list", img_id);
                        return local_objects;
                    }
                };

                let img_path = images_root.join(&img_info.file_name);
                if !img_path.exists() {
                    // eprintln!("Warning: Image file not found: {:?}", img_path);
                    return local_objects;
                }

                // Load image
                let image = match load_image_as_bgr(&img_path) {
                    Ok(img) => img,
                    Err(_e) => {
                        // eprintln!("Warning: Failed to load image {:?}: {}", img_path, e);
                        return local_objects;
                    }
                };

                // Extract each object from this image
                for ann in annotations {
                    let cat_id = ann.category_id;
                    // Extract object
                    if let Some(obj) = extract_object_from_annotation(&image, ann) {
                        local_objects.entry(cat_id).or_default().push(obj);
                    }
                }
                local_objects
            })
            .collect();

        // Finish progress bar
        pb.finish_with_message("Done loading COCO objects");

        // Merge results
        let mut objects: HashMap<u32, Vec<ExtractedObject>> = HashMap::new();
        for cat_id in &valid_cat_ids {
            objects.insert(*cat_id, Vec::new());
        }

        for local_res in results {
            for (cat_id, objs) in local_res {
                objects.entry(cat_id).or_default().extend(objs);
            }
        }

        // Log summary
        let total_objects: usize = objects.values().map(|v| v.len()).sum();
        println!(
            "Loaded {} objects from {} images",
            total_objects,
            image_annotations.len()
        );
        for (cat_id, objs) in &objects {
            let cat_name = category_map
                .get(cat_id)
                .map(|s| s.as_str())
                .unwrap_or("unknown");
            println!("  {} (id={}): {} objects", cat_name, cat_id, objs.len());
        }

        let bank = CocoObjectBank {
            objects,
            category_map,
            name_to_id,
        };

        if let Err(err) = save_object_bank_to_disk_cache(&cache_path, &bank) {
            eprintln!(
                "Warning: failed to write object cache {:?}: {}",
                cache_path, err
            );
        } else {
            println!("Wrote object cache to {:?}", cache_path);
        }

        Ok(bank)
    }

    /// Get all objects (consuming the bank)
    pub fn into_objects(self) -> HashMap<u32, Vec<ExtractedObject>> {
        self.objects
    }
}

/// Load an image as BGR format (OpenCV-compatible)
fn load_image_as_bgr(path: impl AsRef<Path>) -> Result<Array3<u8>, String> {
    let img = image::open(path).map_err(|e| format!("Failed to open image: {}", e))?;

    let rgb_img = img.into_rgb8();
    let (width, height) = rgb_img.dimensions();
    let raw_pixels = rgb_img.into_raw();

    let mut arr = Array3::from_shape_vec((height as usize, width as usize, 3), raw_pixels)
        .map_err(|e| format!("Failed to create array: {}", e))?;

    // Swap R and B channels to get BGR (in-place)
    // Image crate gives RGB: [R, G, B, R, G, B, ...]
    // We want BGR: [B, G, R, B, G, R, ...]
    if let Some(slice) = arr.as_slice_mut() {
        for chunk in slice.chunks_exact_mut(3) {
            chunk.swap(0, 2);
        }
    }

    Ok(arr)
}

/// Extract a single object from an image using COCO annotation
fn extract_object_from_annotation(
    image: &Array3<u8>,
    annotation: &CocoAnnotation,
) -> Option<ExtractedObject> {
    // Parse bounding box [x, y, width, height]
    if annotation.bbox.len() != 4 {
        return None;
    }

    let x = annotation.bbox[0].max(0.0) as u32;
    let y = annotation.bbox[1].max(0.0) as u32;
    let w = annotation.bbox[2].max(0.0) as u32;
    let h = annotation.bbox[3].max(0.0) as u32;

    if w == 0 || h == 0 {
        return None;
    }

    let img_shape = image.shape();
    let img_h = img_shape[0] as u32;
    let img_w = img_shape[1] as u32;

    // Clamp bbox to image bounds
    let x = x.min(img_w.saturating_sub(1));
    let y = y.min(img_h.saturating_sub(1));
    let w = w.min(img_w - x);
    let h = h.min(img_h - y);

    if w == 0 || h == 0 {
        return None;
    }

    // Extract image patch using efficient slicing
    let patch_image = image
        .slice(s![
            y as usize..(y + h) as usize,
            x as usize..(x + w) as usize,
            ..
        ])
        .to_owned();

    // Create mask patch
    let mut patch_mask = Array3::zeros((h as usize, w as usize, 3));
    let mut has_segmentation = false;

    if let Some(seg_value) = &annotation.segmentation {
        if let Some(array) = seg_value.as_array() {
            if !array.is_empty() {
                // Create a temporary image buffer to draw polygons
                let mut mask_img = image::GrayImage::new(w, h);
                let mut polygons_to_draw = Vec::new();

                // Check structure: [[x,y...], [x,y...]] (Standard) or [x,y,x,y...] (Flat)
                if array[0].is_array() {
                    // Standard COCO: List of polygons
                    for poly in array {
                        if let Some(points) = poly.as_array() {
                            polygons_to_draw.push(points);
                        }
                    }
                } else if array[0].is_number() {
                    // Flat list: Single polygon
                    polygons_to_draw.push(array);
                }

                for points in polygons_to_draw {
                    let mut poly_points = Vec::new();
                    // Points are [x1, y1, x2, y2, ...]
                    for chunk in points.chunks(2) {
                        if chunk.len() == 2 {
                            let px = chunk[0].as_f64().unwrap_or(0.0) as i32;
                            let py = chunk[1].as_f64().unwrap_or(0.0) as i32;

                            // Adjust coordinates relative to bbox
                            let rx = px - x as i32;
                            let ry = py - y as i32;

                            poly_points.push(Point::new(rx, ry));
                        }
                    }

                    // imageproc panics if the first and last points are the same
                    // We must remove all trailing points that are identical to the first point
                    while poly_points.len() > 1 {
                        let is_equal = if let (Some(first), Some(last)) =
                            (poly_points.first(), poly_points.last())
                        {
                            first == last
                        } else {
                            false
                        };

                        if is_equal {
                            poly_points.pop();
                        } else {
                            break;
                        }
                    }

                    if poly_points.len() > 1 {
                        has_segmentation = true;
                        draw_polygon_mut(&mut mask_img, &poly_points, image::Luma([255]));
                    }
                }

                if has_segmentation {
                    // Copy mask_img to patch_mask
                    for (x_i, y_i, pixel) in mask_img.enumerate_pixels() {
                        if pixel[0] > 0 {
                            let y_idx = y_i as usize;
                            let x_idx = x_i as usize;
                            if y_idx < h as usize && x_idx < w as usize {
                                patch_mask[[y_idx, x_idx, 0]] = 255;
                                patch_mask[[y_idx, x_idx, 1]] = 255;
                                patch_mask[[y_idx, x_idx, 2]] = 255;
                            }
                        }
                    }
                }
            }
        }
    }

    if !has_segmentation {
        // Fallback to full bbox if no valid segmentation found
        patch_mask.fill(255);
    }

    Some(ExtractedObject {
        image: patch_image,
        mask: patch_mask,
        bbox: (x, y, x + w, y + h),
        class_id: annotation.category_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coco_annotations_parsing() {
        let json_str = r#"{
            "images": [{"id": 1, "file_name": "test.jpg", "width": 640, "height": 480}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200}
            ],
            "categories": [{"id": 1, "name": "cat"}]
        }"#;

        let coco: CocoAnnotations = serde_json::from_str(json_str).unwrap();
        assert_eq!(coco.images.len(), 1);
        assert_eq!(coco.annotations.len(), 1);
        assert_eq!(coco.categories.len(), 1);
        assert_eq!(coco.categories[0].name, "cat");
    }

    #[test]
    fn test_extract_object_with_segmentation() {
        use ndarray::Array3;
        // Create 100x100 black image
        let image = Array3::zeros((100, 100, 3));

        // Case 1: Standard COCO polygon [[x,y...]]
        // A triangle: (10,10), (10,40), (40,10)
        let json_poly = serde_json::json!([[10.0, 10.0, 10.0, 40.0, 40.0, 10.0]]);

        let ann = CocoAnnotation {
            id: 1,
            image_id: 1,
            category_id: 1,
            bbox: vec![10.0, 10.0, 30.0, 30.0], // x, y, w, h covering the triangle loosely
            area: Some(450.0),
            iscrowd: Some(0),
            segmentation: Some(json_poly),
        };

        let obj = extract_object_from_annotation(&image, &ann).unwrap();

        // Top-left of bbox is 10,10.
        // Point (10,10) is (0,0) in patch.
        // Point (10,40) is (0,30) in patch.
        // Point (40,10) is (30,0) in patch.
        // Check a point inside the triangle, e.g., (15, 15) -> relative (5,5)
        // Patch coords: x=5, y=5.
        // Check if patch mask at 5,5 is 255.

        // Note: BBox is 30x30 (10 to 40).
        // Patch should be 30x30.
        assert_eq!(obj.image.shape(), &[30, 30, 3]);

        // Since we are drawing on a small grid, allow for some anti-aliasing or boundary issues.
        // But (5,5) is well inside.
        assert_eq!(obj.mask[[5, 5, 0]], 255);

        // Case 2: Flat list [x,y...]
        let json_flat = serde_json::json!([10.0, 10.0, 10.0, 40.0, 40.0, 10.0]);
        let ann_flat = CocoAnnotation {
            id: 2,
            image_id: 1,
            category_id: 1,
            bbox: vec![10.0, 10.0, 30.0, 30.0],
            area: Some(450.0),
            iscrowd: Some(0),
            segmentation: Some(json_flat),
        };

        let obj_flat = extract_object_from_annotation(&image, &ann_flat).unwrap();
        assert_eq!(obj_flat.mask[[5, 5, 0]], 255);
    }

    #[test]
    fn test_extract_object_with_duplicate_last_point() {
        use ndarray::Array3;
        let image = Array3::zeros((100, 100, 3));

        // Triangle A(10,10), B(40,10), C(10,40), then A(10,10) again.
        // This closes the loop explicitly. imageproc panics on this.
        let json_poly = serde_json::json!([[10.0, 10.0, 40.0, 10.0, 10.0, 40.0, 10.0, 10.0]]);

        let ann = CocoAnnotation {
            id: 3,
            image_id: 1,
            category_id: 1,
            bbox: vec![10.0, 10.0, 30.0, 30.0],
            area: Some(450.0),
            iscrowd: Some(0),
            segmentation: Some(json_poly),
        };

        // Should not panic
        let obj = extract_object_from_annotation(&image, &ann).unwrap();

        // Check if mask is drawn (not empty)
        // Center of triangle roughly at (20, 20) in global, or (10, 10) in patch.
        // (10,10) is vertex A.
        // (15, 15) is inside (relative 5,5).
        assert_eq!(obj.mask[[5, 5, 0]], 255);
    }

    #[test]
    fn test_extract_object_with_multiple_duplicate_last_points() {
        use ndarray::Array3;
        let image = Array3::zeros((100, 100, 3));

        // Triangle A(10,10), B(40,10), C(10,40), then A(10,10), A(10,10).
        // A, B, C, A, A
        let json_poly =
            serde_json::json!([[10.0, 10.0, 40.0, 10.0, 10.0, 40.0, 10.0, 10.0, 10.0, 10.0]]);

        let ann = CocoAnnotation {
            id: 4,
            image_id: 1,
            category_id: 1,
            bbox: vec![10.0, 10.0, 30.0, 30.0],
            area: Some(450.0),
            iscrowd: Some(0),
            segmentation: Some(json_poly),
        };

        // Should not panic
        let obj = extract_object_from_annotation(&image, &ann).unwrap();

        assert_eq!(obj.mask[[5, 5, 0]], 255);
    }

    #[test]
    fn test_object_bank_disk_cache_round_trip() {
        use ndarray::Array3;
        use std::time::{SystemTime, UNIX_EPOCH};

        let mut objects = HashMap::new();
        objects.insert(
            42,
            vec![ExtractedObject {
                image: Array3::from_elem((2, 3, 3), 7u8),
                mask: Array3::from_elem((2, 3, 3), 255u8),
                bbox: (1, 2, 4, 4),
                class_id: 42,
            }],
        );

        let mut category_map = HashMap::new();
        category_map.insert(42, "test_class".to_string());
        let mut name_to_id = HashMap::new();
        name_to_id.insert("test_class".to_string(), 42);

        let bank = CocoObjectBank {
            objects,
            category_map,
            name_to_id,
        };

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!("rustcp_cache_test_{}", unique));
        let cache_path = cache_dir.join("bank.bin");

        save_object_bank_to_disk_cache(&cache_path, &bank).unwrap();
        let loaded = load_object_bank_from_disk_cache(&cache_path).unwrap();

        assert_eq!(
            loaded
                .objects
                .values()
                .map(|objs| objs.len())
                .sum::<usize>(),
            1
        );
        assert_eq!(
            loaded.objects.get(&42).map(|objs| objs.len()).unwrap_or(0),
            1
        );
        let obj = &loaded.objects.get(&42).unwrap()[0];
        assert_eq!(obj.bbox, (1, 2, 4, 4));
        assert_eq!(obj.class_id, 42);
        assert_eq!(obj.image.shape(), &[2, 3, 3]);
        assert_eq!(obj.mask.shape(), &[2, 3, 3]);

        let _ = std::fs::remove_file(&cache_path);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_max_objects_per_class_is_enforced_during_grouping() {
        use image::{Rgb, RgbImage};
        use std::time::{SystemTime, UNIX_EPOCH};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rustcp_cap_test_{}", unique));
        let images_root = root.join("images");
        std::fs::create_dir_all(&images_root).unwrap();

        for i in 1..=3u64 {
            let img_path = images_root.join(format!("img_{}.png", i));
            let img = RgbImage::from_pixel(4, 4, Rgb([0, 0, 0]));
            img.save(&img_path).unwrap();
        }

        let annotations = serde_json::json!({
            "images": [
                {"id": 1, "file_name": "img_1.png", "width": 4, "height": 4},
                {"id": 2, "file_name": "img_2.png", "width": 4, "height": 4},
                {"id": 3, "file_name": "img_3.png", "width": 4, "height": 4}
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 7, "bbox": [0, 0, 4, 4], "area": 16},
                {"id": 2, "image_id": 2, "category_id": 7, "bbox": [0, 0, 4, 4], "area": 16},
                {"id": 3, "image_id": 3, "category_id": 7, "bbox": [0, 0, 4, 4], "area": 16}
            ],
            "categories": [{"id": 7, "name": "metal"}]
        });

        let annotation_path = root.join("annotations.json");
        std::fs::write(
            &annotation_path,
            serde_json::to_string(&annotations).unwrap(),
        )
        .unwrap();

        let bank =
            CocoObjectBank::from_file(&annotation_path, Some(&images_root), None, Some(1)).unwrap();
        assert_eq!(bank.objects.get(&7).map(|objs| objs.len()).unwrap_or(0), 1);
        assert_eq!(
            bank.objects.values().map(|objs| objs.len()).sum::<usize>(),
            1
        );

        // Re-loading should hit disk cache and keep the same capped count.
        let cached_bank =
            CocoObjectBank::from_file(&annotation_path, Some(&images_root), None, Some(1)).unwrap();
        assert_eq!(
            cached_bank
                .objects
                .get(&7)
                .map(|objs| objs.len())
                .unwrap_or(0),
            1
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
