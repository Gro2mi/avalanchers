use image::{GenericImageView, ImageReader};
use std::fs::File;
use std::io::Cursor;
use std::io::{self, BufWriter, Write};
use std::io::{BufRead, BufReader};
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::vec::Vec;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use compute_core::dem::{Bounds, Dem, GeoMetadata, GeoTiff, TiffData};
use compute_core::settings::{Settings, SimSettings};
use compute_core::utils::*;

#[cfg(any(target_arch = "wasm32", test))]
pub mod blosc;
pub mod caaml_parser;
pub mod rasterizer;
pub mod shapefile_reader;
pub mod store_schema;
pub mod zarr_writer;
use rasterizer::RasterGrid;

#[cfg(not(target_arch = "wasm32"))]
use tile_manager::TileManager;
#[cfg(not(target_arch = "wasm32"))]
pub mod background_writer;
#[cfg(not(target_arch = "wasm32"))]
pub mod buffered_store;
#[cfg(not(target_arch = "wasm32"))]
pub mod orthophoto;
#[cfg(not(target_arch = "wasm32"))]
pub mod output;
#[cfg(not(target_arch = "wasm32"))]
pub mod store_reader;
#[cfg(not(target_arch = "wasm32"))]
pub mod tile_manager;

#[allow(unused_imports)]
use tracing::{debug, error, info, trace, warn};

#[derive(thiserror::Error, Debug)]
pub enum DataProcessorError {
    #[error(transparent)]
    IO(#[from] std::io::Error),
    #[error("Failed to read shapefile: {0}")]
    ShapefileError(#[from] crate::shapefile_reader::ShapeError),
    #[error("Failed to rasterize: {0}")]
    RasterError(#[from] crate::rasterizer::RasterizerError),
    #[error("Failed to read DEM: {0}")]
    DemError(String),
    #[error("Failed to load release areas: {0}")]
    ReleaseAreasError(String),
    #[error("Failed to create sim settings: {0}")]
    SimSettingsError(String),
    #[error("No outlines padding provided")]
    NoneOutlinesPadding,
    #[error("No outlines path provided")]
    NoneOutlinesPath,
    #[cfg(not(target_arch = "wasm32"))]
    #[error("Tile manager: {0}")]
    TileManagerError(#[from] crate::tile_manager::TileManagerError),
    #[cfg(not(target_arch = "wasm32"))]
    #[error(transparent)]
    Store(#[from] crate::output::OutputError),
    #[error("Unsupported DEM format: {0}")]
    UnsupportedDemFormat(String),
    #[error("No DEM provided")]
    NoneDem,
    #[error("No avalanche path provided")]
    NoneAvalanchePath,
    #[error(transparent)]
    EsriGrid(#[from] EsriGridError),
    #[error(transparent)]
    GeoTiff(#[from] GeoTiffError),
}

#[derive(Debug, thiserror::Error)]
pub enum EsriGridError {
    #[error("Error reading header line: {0}")]
    HeaderRead(std::io::Error),

    #[error("Unexpected end of file while parsing header")]
    UnexpectedEof,

    #[error("Invalid header line: '{0}'")]
    InvalidHeaderLine(String),

    #[error("Unknown header key: {0}")]
    UnknownHeaderKey(String),

    #[error("Invalid ncols value")]
    InvalidNcols,

    #[error("Invalid nrows value")]
    InvalidNrows,

    #[error("Invalid xllcorner value")]
    InvalidXllCorner,

    #[error("Invalid yllcorner value")]
    InvalidYllCorner,

    #[error("Invalid xllcenter value")]
    InvalidXllCenter,

    #[error("Invalid yllcenter value")]
    InvalidYllCenter,

    #[error("Invalid cellsize value")]
    InvalidCellsize,

    #[error("Invalid nodata_value")]
    InvalidNodataValue,

    #[error("Missing X origin coordinate (xllcorner or xllcenter)")]
    MissingXOrigin,

    #[error("Missing Y origin coordinate (yllcorner or yllcenter)")]
    MissingYOrigin,

    #[error("Error reading data line: {0}")]
    DataRead(std::io::Error),

    #[error("Failed to parse data token: '{0}'")]
    InvalidDataToken(String),

    #[error("Data size mismatch. Expected {expected} values ({ncols}x{nrows}), but found {found}")]
    DataSizeMismatch {
        expected: usize,
        ncols: usize,
        nrows: usize,
        found: usize,
    },
}

#[derive(Debug, Clone)]
pub struct EsriGridHeader {
    pub ncols: usize,
    pub nrows: usize,
    pub cellsize: f32,
    pub nodata_value: Option<f32>,
    pub xllcorner: Option<f32>,
    pub yllcorner: Option<f32>,
    pub xllcenter: Option<f32>,
    pub yllcenter: Option<f32>,
}

impl EsriGridHeader {
    /// Computes or retrieves the absolute lower-left corner (outer edge) of the grid
    pub fn get_xllcorner(&self) -> f32 {
        match self.xllcorner {
            Some(corner) => corner,
            None => {
                self.xllcenter
                    .expect("Header must have xllcorner or xllcenter")
                    - (self.cellsize / 2.0)
            }
        }
    }

    pub fn get_yllcorner(&self) -> f32 {
        match self.yllcorner {
            Some(corner) => corner,
            None => {
                self.yllcenter
                    .expect("Header must have yllcorner or yllcenter")
                    - (self.cellsize / 2.0)
            }
        }
    }

    /// Computes or retrieves the center coordinate of the bottom-left cell
    pub fn get_xllcenter(&self) -> f32 {
        match self.xllcenter {
            Some(center) => center,
            None => {
                self.xllcorner
                    .expect("Header must have xllcorner or xllcenter")
                    + (self.cellsize / 2.0)
            }
        }
    }

    pub fn get_yllcenter(&self) -> f32 {
        match self.yllcenter {
            Some(center) => center,
            None => {
                self.yllcorner
                    .expect("Header must have yllcorner or yllcenter")
                    + (self.cellsize / 2.0)
            }
        }
    }
}

#[derive(Debug)]
pub struct EsriGrid {
    pub header: EsriGridHeader,
    /// Flat vector representing the 2D grid in row-major order
    pub data: Vec<f32>,
}

impl EsriGrid {
    /// Parses an ESRI ASCII grid file from a given path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, DataProcessorError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        Ok(Self::from_reader(reader)?)
    }

    /// Parses the grid from any type implementing `BufRead`.
    pub fn from_reader<R: BufRead>(mut reader: R) -> Result<Self, EsriGridError> {
        let mut ncols = 0;
        let mut nrows = 0;
        let mut xllcorner = None;
        let mut yllcorner = None;
        let mut xllcenter = None;
        let mut yllcenter = None;
        let mut cellsize = 0.0;
        let mut nodata_value = None;

        let mut lines_iter = reader.by_ref().lines();

        // 1. Parse Header (First 6 metadata lines)
        for _ in 0..6 {
            let line = match lines_iter.next() {
                Some(Ok(l)) => l,
                Some(Err(e)) => return Err(EsriGridError::HeaderRead(e)),
                None => return Err(EsriGridError::UnexpectedEof),
            };

            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 2 {
                return Err(EsriGridError::InvalidHeaderLine(line));
            }
            let key = parts[0].to_lowercase();
            let value = parts[1];

            match key.as_str() {
                "ncols" => ncols = value.parse().map_err(|_| EsriGridError::InvalidNcols)?,
                "nrows" => nrows = value.parse().map_err(|_| EsriGridError::InvalidNrows)?,
                "xllcorner" => {
                    xllcorner = Some(value.parse().map_err(|_| EsriGridError::InvalidXllCorner)?)
                }
                "yllcorner" => {
                    yllcorner = Some(value.parse().map_err(|_| EsriGridError::InvalidYllCorner)?)
                }
                "xllcenter" => {
                    xllcenter = Some(value.parse().map_err(|_| EsriGridError::InvalidXllCenter)?)
                }
                "yllcenter" => {
                    yllcenter = Some(value.parse().map_err(|_| EsriGridError::InvalidYllCenter)?)
                }
                "cellsize" => {
                    cellsize = value.parse().map_err(|_| EsriGridError::InvalidCellsize)?
                }
                "nodata_value" => {
                    nodata_value = Some(
                        value
                            .parse()
                            .map_err(|_| EsriGridError::InvalidNodataValue)?,
                    )
                }
                _ => return Err(EsriGridError::UnknownHeaderKey(parts[0].to_owned())),
            }
        }
        if xllcorner.is_none() && xllcenter.is_none() {
            return Err(EsriGridError::MissingXOrigin);
        }

        if yllcorner.is_none() && yllcenter.is_none() {
            return Err(EsriGridError::MissingYOrigin);
        }

        let header = EsriGridHeader {
            ncols,
            nrows,
            xllcorner,
            yllcorner,
            xllcenter,
            yllcenter,
            cellsize,
            nodata_value,
        };

        // 2. Parse Data Matrix
        // Pre-allocate space to avoid re-allocations during push loops
        let mut data: Vec<f32> = Vec::with_capacity(header.ncols * header.nrows);

        for line_result in lines_iter {
            let line = line_result.map_err(EsriGridError::DataRead)?;

            // Skip purely empty lines
            if line.trim().is_empty() {
                continue;
            }

            // Split by whitespace and parse values
            for token in line.split_whitespace() {
                let val: f32 = token
                    .parse()
                    .map_err(|_| EsriGridError::InvalidDataToken(token.to_owned()))?;
                data.push(val);
            }
        }

        // 3. Validation Check
        let expected_size = header.ncols * header.nrows;
        if data.len() != expected_size {
            return Err(EsriGridError::DataSizeMismatch {
                expected: expected_size,
                ncols: header.ncols,
                nrows: header.nrows,
                found: data.len(),
            });
        }

        Ok(EsriGrid { header, data })
    }

    pub fn flip_y(&mut self) {
        // Perform the flip
        flip_rows_flat_vec(
            &mut self.data,
            self.header.ncols as u32,
            self.header.nrows as u32,
        );
    }

    /// Helper to look up a value at a given 2D index (row, col)
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        if row < self.header.nrows && col < self.header.ncols {
            let index = row * self.header.ncols + col;
            Some(self.data[index])
        } else {
            None
        }
    }

    /// Builds a grid from a layer on the DEM grid. Layers keep row 0 in the
    /// south while ESRI ASCII grids list the north row first, so this is where
    /// the rows are flipped on the way out, mirroring the flip in the loaders.
    pub fn from_dem_layer(dem: &Dem, data: &[f32]) -> Result<Self, EsriGridError> {
        let expected = dem.width * dem.height;
        if data.len() != expected {
            return Err(EsriGridError::DataSizeMismatch {
                expected,
                ncols: dem.width,
                nrows: dem.height,
                found: data.len(),
            });
        }
        let mut data = data.to_vec();
        flip_rows_flat_vec(&mut data, dem.width as u32, dem.height as u32);
        Ok(Self {
            header: EsriGridHeader {
                ncols: dem.width,
                nrows: dem.height,
                cellsize: dem.cell_size,
                nodata_value: Some(-9999.0),
                xllcorner: Some(dem.bounds.xmin),
                yllcorner: Some(dem.bounds.ymin),
                xllcenter: None,
                yllcenter: None,
            },
            data,
        })
    }

    /// Helper to export the grid directly to a file path.
    pub fn to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let file = File::create(path).map_err(|e| format!("Failed to create file: {}", e))?;
        let writer = BufWriter::new(file);
        self.to_writer(writer)
    }

    /// Exports the ESRI ASCII grid layout to any stream implementing `Write`.
    pub fn to_writer<W: Write>(&self, mut writer: W) -> Result<(), String> {
        // 1. Write metadata headers
        writeln!(writer, "ncols         {}", self.header.ncols)
            .map_err(|e| format!("Header write error: {}", e))?;
        writeln!(writer, "nrows         {}", self.header.nrows)
            .map_err(|e| format!("Header write error: {}", e))?;

        // Fallback checks to output whatever raw metadata spatial scheme was provided
        if let Some(xcenter) = self.header.xllcenter {
            writeln!(writer, "xllcenter     {}", xcenter)
                .map_err(|e| format!("Header write error: {}", e))?;
        } else {
            writeln!(writer, "xllcorner     {}", self.header.get_xllcorner())
                .map_err(|e| format!("Header write error: {}", e))?;
        }

        if let Some(ycenter) = self.header.yllcenter {
            writeln!(writer, "yllcenter     {}", ycenter)
                .map_err(|e| format!("Header write error: {}", e))?;
        } else {
            writeln!(writer, "yllcorner     {}", self.header.get_yllcorner())
                .map_err(|e| format!("Header write error: {}", e))?;
        }

        writeln!(writer, "cellsize      {}", self.header.cellsize)
            .map_err(|e| format!("Header write error: {}", e))?;

        // Optional nodata configuration mapping
        if let Some(nodata) = self.header.nodata_value {
            writeln!(writer, "NODATA_value  {}", nodata)
                .map_err(|e| format!("Header write error: {}", e))?;
        }

        // 2. Format and stream matrix data blocks row by row
        let nodata_val = self.header.nodata_value.unwrap_or(-9999.0);

        // Iterate through the vector by splitting it into fixed-size row chunks
        for row in self.data.chunks_exact(self.header.ncols) {
            let mut first = true;
            for &val in row {
                if !first {
                    write!(writer, " ").map_err(|e| format!("Data write error: {}", e))?;
                }
                first = false;

                // Handle NaN filtering
                let target_val = if val.is_nan() { nodata_val } else { val };

                // Clean formatting optimization: strips trailing decimals if the float is a whole integer
                if target_val.fract() == 0.0 {
                    write!(writer, "{}", target_val as i64)
                        .map_err(|e| format!("Data write error: {}", e))?;
                } else {
                    write!(writer, "{}", target_val)
                        .map_err(|e| format!("Data write error: {}", e))?;
                }
            }
            // End the current row with a system newline character
            writeln!(writer).map_err(|e| format!("Data newline error: {}", e))?;
        }

        // Explicitly flush the final byte streams out of buffers
        writer
            .flush()
            .map_err(|e| format!("Buffer flush error: {}", e))?;

        Ok(())
    }
}

pub fn write_png(
    path: &Path,
    data: &[u8],
    width: usize,
    height: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Avoid copying data by using a slice reference instead of to_vec()
    let img = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width as u32, height as u32, data)
        .ok_or("Failed to create image buffer")?;
    img.save(path.with_extension("png"))?;
    Ok(())
}

pub async fn read_file(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    trace!("Reading {path}");
    if path.starts_with("http") {
        fetch_from_url(path).await
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(std::fs::read(PathBuf::from(path))?)
        }
        #[cfg(target_arch = "wasm32")]
        {
            // In WASM, treat local paths as relative HTTP fetches
            let window = web_sys::window().ok_or("no global window")?;
            let location = window.location();
            let origin = location.origin().map_err(|_| "could not get origin")?;

            let url = format!("{}/{}", origin, path);
            fetch_from_url(&url).await
        }
    }
}

pub async fn read_file_to_string(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let bytes = read_file(path).await?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub async fn read_png(path: &str) -> Result<(Vec<u8>, usize, usize), Box<dyn std::error::Error>> {
    let bytes = read_file(PathBuf::from(path).with_extension("png").to_str().unwrap()).await?;
    // Decode from memory bytes
    let img = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()?
        .decode()?;

    let (width, height) = img.dimensions();
    let rgba = img.to_rgba8();

    Ok((rgba.into_raw(), width as usize, height as usize))
}

pub fn rgba_bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

pub fn f32_to_rgba_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub async fn fetch_from_url(url: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    trace!("Downloading {url}");
    let response = reqwest::get(url).await?;
    let bytes = response.bytes().await?;
    Ok(bytes.to_vec())
}

#[derive(Debug, thiserror::Error)]
pub enum GeoTiffError {
    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Tiff(#[from] tiff::TiffError),

    #[error("Missing pixel scale metadata (Tag 33550)")]
    MissingPixelScale,

    #[error("Non-uniform grid detected: X and Y scales must match for square cells")]
    NonUniformGrid,

    #[error("TIFF missing GeoTIFF tie point metadata (Tag 33922)")]
    MissingTiePoints,

    #[error("Unsupported GeoTIFF: Only a single tie point at the origin is supported")]
    UnsupportedTiePoint,

    #[error("Unsupported TIFF data type")]
    UnsupportedDataType,
}
pub fn read_geo_tiff(path: &str) -> Result<GeoTiff, GeoTiffError> {
    let file = File::open(path)?;
    read_geo_tiff_from_reader(BufReader::new(file))
}

/// Parses a GeoTIFF from raw bytes, e.g. a file uploaded in the browser.
pub fn read_geo_tiff_from_bytes(bytes: &[u8]) -> Result<GeoTiff, GeoTiffError> {
    read_geo_tiff_from_reader(Cursor::new(bytes))
}

pub fn read_geo_tiff_from_reader<R: Read + Seek>(reader: R) -> Result<GeoTiff, GeoTiffError> {
    let mut decoder = Decoder::new(reader)?;

    let (width, height) = decoder.dimensions()?;

    // --- Metadata Extraction ---
    // Tag 33550: ModelPixelScaleTag
    let pixel_scales = decoder
        .get_tag_f64_vec(Tag::Unknown(33550))
        .unwrap_or_default();

    if pixel_scales.len() <= 2 {
        return Err(GeoTiffError::MissingPixelScale);
    }
    if pixel_scales[0] != pixel_scales[1] {
        return Err(GeoTiffError::NonUniformGrid);
    }

    // Tag 33922: ModelTiepointTag
    let tie_points = decoder
        .get_tag_f64_vec(Tag::Unknown(33922))
        .map_err(|_| GeoTiffError::MissingTiePoints)?;
    let nodata = read_gdal_nodata(&mut decoder);
    if tie_points[0] != 0.0 || tie_points[1] != 0.0 || tie_points[2] != 0.0 {
        return Err(GeoTiffError::UnsupportedTiePoint);
    }

    let metadata = if tie_points.len() >= 6 {
        if tie_points[0] != 0.0 || tie_points[1] != 0.0 || tie_points[2] != 0.0 {
            return Err(GeoTiffError::UnsupportedTiePoint);
        }
        let origin_x = tie_points[3];
        let origin_y = tie_points[4];
        let bounds = Bounds {
            xmin: origin_x as f32,
            ymax: origin_y as f32,
            xmax: (origin_x + width as f64 * pixel_scales[0]) as f32,
            ymin: (origin_y - height as f64 * pixel_scales[1]) as f32,
        };

        GeoMetadata {
            width,
            height,
            pixel_scale: [
                pixel_scales[0],
                pixel_scales[1],
                pixel_scales.get(2).cloned().unwrap_or(0.0),
            ],
            tiepoints: tie_points,
            bounds,
            cell_size: pixel_scales[0] as f32,
            // Assuming EPSG 4326 or similar; extraction of GeoKeyDirectoryTag is complex
            // and usually requires a dedicated crate like 'geotiff'
            epsg_code: 0,
            nodata,
        }
    } else {
        return Err(GeoTiffError::MissingTiePoints);
    };

    // --- Image Data Extraction ---
    // Note: To keep GeoTiff simple, we often normalize data to f32 for simulations
    let data = match decoder.read_image()? {
        DecodingResult::U8(data) => TiffData::U8(data),
        DecodingResult::U16(data) => TiffData::U16(data),
        DecodingResult::F32(data) => TiffData::F32(data),
        _ => return Err(GeoTiffError::UnsupportedDataType),
    };
    debug!(
        "Read a GeoTIFF of {} x {} cells of {} m",
        width, height, metadata.pixel_scale[0]
    );

    Ok(GeoTiff { metadata, data })
}

async fn load_png_as_dem(path: &str) -> Result<Dem, DataProcessorError> {
    let (rgba, width, height) = read_png(path).await.expect("Failed to load PNG");
    let mut bounds: Bounds = load_bounds(path).await.expect("Failed to load bounds");
    debug!("Read the PNG {path} of {width} x {height} pixels");
    let cell_size = (bounds.xmax - bounds.xmin) / (width - 1) as f32;
    bounds.xmin -= 0.5 * cell_size;
    bounds.xmax += 0.5 * cell_size;
    bounds.ymin -= 0.5 * cell_size;
    bounds.ymax += 0.5 * cell_size;
    let data1d = rgba_bytes_to_f32(&rgba)
        .into_iter()
        .map(|value| if value == 0.0 { f32::NAN } else { value })
        .collect();
    let mut dem = Dem {
        width,
        height,
        // Legacy float-PNG DEMs use an all-zero pixel as their NoData sentinel.
        data1d,
        data: Vec::new(),
        // TODO bounds were exported wrong. Rework when png files get metadata embedded.
        x: cell_centers(bounds.xmin, bounds.xmax, width),
        y: cell_centers(bounds.ymin, bounds.ymax, height),
        cell_size,
        bounds,
        map_factor: 1.0,
        minimum_elevation: f32::INFINITY,
        source: path.to_string(),
        projection: "unknown".to_string(),
    };
    dem.data = to_2d(&dem.data1d, width, height);
    Ok(dem)
}

fn load_asc_as_dem(path: &str) -> Result<Dem, DataProcessorError> {
    let grid = EsriGrid::from_file(path)?;
    Ok(esri_grid_to_dem(grid, path))
}

fn esri_grid_to_dem(mut grid: EsriGrid, source: &str) -> Dem {
    flip_rows_flat_vec(
        &mut grid.data,
        grid.header.ncols as u32,
        grid.header.nrows as u32,
    );
    let bounds = Bounds {
        xmin: grid.header.get_xllcorner(),
        xmax: grid.header.get_xllcorner() + grid.header.ncols as f32 * grid.header.cellsize,
        ymin: grid.header.get_yllcorner(),
        ymax: grid.header.get_yllcorner() + grid.header.nrows as f32 * grid.header.cellsize,
    };
    if let Some(nodata) = grid.header.nodata_value {
        for value in &mut grid.data {
            if *value == nodata {
                *value = f32::NAN;
            }
        }
    }
    let mut dem = Dem {
        width: grid.header.ncols,
        height: grid.header.nrows,
        data1d: grid.data,
        data: Vec::new(),
        x: cell_centers(bounds.xmin, bounds.xmax, grid.header.ncols),
        y: cell_centers(bounds.ymin, bounds.ymax, grid.header.nrows),
        cell_size: grid.header.cellsize,
        bounds,
        map_factor: 1.0,
        minimum_elevation: f32::INFINITY,
        source: source.to_string(),
        projection: "unknown".to_string(),
    };
    dem.data = to_2d(&dem.data1d, dem.width, dem.height);
    dem
}

fn load_tiff_as_dem(path: &str) -> Result<Dem, DataProcessorError> {
    let tiff: GeoTiff = read_geo_tiff(path)?;
    Ok(geo_tiff_to_dem(tiff, path))
}

/// The no-data value of tag 42113 (GDAL_NODATA). GDAL writes it as an ASCII
/// string such as `"-9999"`; some writers store a number instead.
fn read_gdal_nodata<R: std::io::Read + std::io::Seek>(decoder: &mut Decoder<R>) -> Option<f64> {
    if let Ok(text) = decoder.get_tag_ascii_string(Tag::GdalNodata) {
        return text
            .trim_matches(|c: char| c == '\0' || c.is_whitespace())
            .parse::<f64>()
            .ok();
    }
    decoder
        .get_tag_f64_vec(Tag::GdalNodata)
        .ok()
        .and_then(|values| values.first().copied())
}

/// Elevations below this (m) are no data even without a no-data tag: the
/// lowest land is about -430 m, and -9999 or -32768 are common markers.
const LOWEST_VALID_ELEVATION: f32 = -1000.0;

fn geo_tiff_to_dem(mut tiff: GeoTiff, source: &str) -> Dem {
    tiff.flip_y();
    let nodata = tiff.metadata.nodata.map(|value| value as f32);
    let mut number_untagged_nodata = 0usize;
    let data1d = tiff
        .data
        .as_f32()
        .into_iter()
        .map(|value| {
            if nodata.is_some_and(|nodata| value == nodata || nodata.is_nan() && value.is_nan()) {
                f32::NAN
            } else if value < LOWEST_VALID_ELEVATION {
                number_untagged_nodata += 1;
                f32::NAN
            } else {
                value
            }
        })
        .collect();
    if number_untagged_nodata > 0 {
        warn!(
            "{source} has {number_untagged_nodata} cells below {LOWEST_VALID_ELEVATION} m but no \
             no-data value; they are treated as no data. Set the GDAL no-data tag to make this \
             explicit"
        );
    }
    let mut dem = Dem {
        width: tiff.metadata.width as usize,
        height: tiff.metadata.height as usize,
        data1d,
        data: Vec::new(),
        x: cell_centers(
            tiff.metadata.bounds.xmin,
            tiff.metadata.bounds.xmax,
            tiff.metadata.width as usize,
        ),
        y: cell_centers(
            tiff.metadata.bounds.ymin,
            tiff.metadata.bounds.ymax,
            tiff.metadata.height as usize,
        ),
        cell_size: tiff.metadata.cell_size,
        bounds: tiff.metadata.bounds,
        map_factor: 1.0,
        minimum_elevation: f32::INFINITY, // Will be calculated later
        source: source.to_string(),
        projection: format!("EPSG:{}", tiff.metadata.epsg_code),
    };
    dem.data = to_2d(&dem.data1d, dem.width, dem.height);
    dem
}

/// Release thickness per cell, as loaded from a file or result store.
pub struct ReleaseAreas {
    pub thickness: Vec<f32>,
    /// False for shapefiles without thickness attributes, which use the
    /// thickness passed to [`load_release_areas`].
    pub thickness_from_file: bool,
}

/// Rasterizes the polygons of a shapefile onto the DEM grid: cells whose center
/// lies inside a polygon get the thickness of its feature, all others 0.
/// Features without thickness attributes get `default_thickness`; as in
/// AvaFrame, either all features or none must have one and features must not
/// overlap. The shapefile has to use the coordinate system of the DEM.
fn load_release_areas_from_shapefile(
    path: &str,
    dem: &Dem,
    default_thickness: f32,
) -> Result<ReleaseAreas, DataProcessorError> {
    let features = shapefile_reader::read_release_features(path)?;
    let number_with_thickness = features.iter().filter(|f| f.thickness.is_some()).count();
    if number_with_thickness != 0 && number_with_thickness != features.len() {
        return Err(DataProcessorError::ReleaseAreasError(format!(
            "{path}: only {number_with_thickness} of {} features have a thickness",
            features.len()
        )));
    }

    let mut grid = RasterGrid {
        origin_x: dem.bounds.xmin as f64,
        origin_y: dem.bounds.ymin as f64,
        cell_size: dem.cell_size as f64,
        width: dem.width,
        height: dem.height,
        data: vec![false; dem.width * dem.height],
    };
    let mut thickness = vec![0.0; grid.data.len()];
    let mut covered = vec![false; grid.data.len()];
    for (index, feature) in features.iter().enumerate() {
        grid.data.fill(false);
        grid.rasterize(&feature.polygon);
        for (cell, _) in grid.data.iter().enumerate().filter(|(_, inside)| **inside) {
            if covered[cell] {
                return Err(DataProcessorError::ReleaseAreasError(format!(
                    "{path}: feature {index} overlaps another feature"
                )));
            }
            covered[cell] = true;
            thickness[cell] = feature.thickness.unwrap_or(default_thickness);
        }
    }
    if !covered.iter().any(|&inside| inside) {
        return Err(DataProcessorError::ReleaseAreasError(format!(
            "{path} covers no cell of the DEM; does it use the coordinate system of the DEM?"
        )));
    }
    Ok(ReleaseAreas {
        thickness,
        thickness_from_file: number_with_thickness > 0,
    })
}

/// Loads the per-cell release thickness from a file or result store. Rasters
/// have to match the DEM grid; shapefiles are rasterized onto `dem`, with
/// `default_thickness` if they have no thickness attributes.
pub async fn load_release_areas(
    path: &str,
    dem: &Dem,
    default_thickness: f32,
) -> Result<ReleaseAreas, Box<dyn std::error::Error>> {
    #[cfg(not(target_arch = "wasm32"))]
    if store_schema::split_store_path(path).is_some() {
        return Ok(ReleaseAreas {
            thickness: store_reader::read_release_areas(path)?,
            thickness_from_file: true,
        });
    }

    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let data: Vec<f32> = match ext.to_lowercase().as_str() {
        "shp" => {
            return Ok(load_release_areas_from_shapefile(
                path,
                dem,
                default_thickness,
            )?);
        }
        "asc" => {
            let mut grid = EsriGrid::from_file(path)?;
            grid.flip_y();
            grid.data
        }
        "png" => {
            let (rgba, _, _) = read_png(path).await?;
            rgba.iter()
                .skip(3) // Skip the first 3 items (starts at index 3, which is the 4th item)
                .step_by(4) // Take every 4th item from that point onward
                .map(|&val| (val as f32) / 100.0) // Convert &u8 back to u8
                .collect()
        }
        "tif" | "tiff" => {
            let mut tiff = read_geo_tiff(path)?;
            tiff.flip_y();
            tiff.data.as_f32()
        }
        _ => return Err(format!("Unsupported release format: {}", ext).into()),
    };
    Ok(ReleaseAreas {
        thickness: data,
        thickness_from_file: true,
    })
}

/// Canopy cover as a fraction 0..1: no-data, NaN and negative values become
/// 0, and a cover holding any value above 1 is taken to be in percent.
pub fn normalize_forest_cover(mut cover: Vec<f32>) -> Vec<f32> {
    for value in cover.iter_mut() {
        if !value.is_finite() || *value < 0.0 {
            *value = 0.0;
        }
    }
    let in_percent = cover.iter().any(|&value| value > 1.0);
    if in_percent {
        info!("The forest cover exceeds 1 and is read as percent");
    }
    let scale = if in_percent { 0.01 } else { 1.0 };
    for value in cover.iter_mut() {
        *value = (*value * scale).clamp(0.0, 1.0);
    }
    cover
}

/// Loads the canopy cover of the forest model from a raster on the DEM grid:
/// `.asc` and `.tif` with the cover as a fraction or in percent, or `.png`
/// with the cover in percent in the alpha channel (as release textures hold
/// the thickness in cm). The result is a fraction 0..1, see
/// [`normalize_forest_cover`].
pub async fn load_forest_cover(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let data: Vec<f32> = match ext.as_str() {
        "asc" => {
            let mut grid = EsriGrid::from_file(path)?;
            grid.flip_y();
            grid.data
        }
        "png" => {
            let (rgba, _, _) = read_png(path).await?;
            rgba.iter()
                .skip(3)
                .step_by(4)
                .map(|&val| val as f32 / 100.0)
                .collect()
        }
        "tif" | "tiff" => {
            let mut tiff = read_geo_tiff(path)?;
            tiff.flip_y();
            let nodata = tiff.metadata.nodata.map(|value| value as f32);
            tiff.data
                .as_f32()
                .into_iter()
                .map(|value| if Some(value) == nodata { 0.0 } else { value })
                .collect()
        }
        _ => return Err(format!("Unsupported forest cover format: {ext}").into()),
    };
    Ok(normalize_forest_cover(data))
}

/// Loads an erodible snow depth raster (bed-normal depth in m) of the
/// entrainment model: `.asc` and `.tif` hold the depth in m, `.png` holds it
/// in cm in the alpha channel. Nodata, negative and non-finite values are
/// not erodible (0).
pub async fn load_entrainment_area(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let data: Vec<f32> = match ext.as_str() {
        "asc" => {
            let mut grid = EsriGrid::from_file(path)?;
            grid.flip_y();
            grid.data
        }
        "png" => {
            let (rgba, _, _) = read_png(path).await?;
            rgba.iter()
                .skip(3)
                .step_by(4)
                .map(|&val| val as f32 / 100.0)
                .collect()
        }
        "tif" | "tiff" => {
            let mut tiff = read_geo_tiff(path)?;
            tiff.flip_y();
            let nodata = tiff.metadata.nodata.map(|value| value as f32);
            tiff.data
                .as_f32()
                .into_iter()
                .map(|value| if Some(value) == nodata { 0.0 } else { value })
                .collect()
        }
        _ => return Err(format!("Unsupported entrainment area format: {ext}").into()),
    };
    Ok(sanitize_entrainment_depth(data))
}

/// Erodible depths with nodata, negative and non-finite values set to 0.
pub fn sanitize_entrainment_depth(mut depth: Vec<f32>) -> Vec<f32> {
    for value in &mut depth {
        if !(value.is_finite() && *value > 0.0) {
            *value = 0.0;
        }
    }
    depth
}

/// Loads release areas from raw bytes. `ext` selects the parser, e.g. "asc" or "tif".
pub fn load_release_areas_from_bytes(
    bytes: &[u8],
    ext: &str,
) -> Result<Vec<f32>, DataProcessorError> {
    let data: Vec<f32> = match ext.to_lowercase().as_str() {
        "asc" => {
            let mut grid = EsriGrid::from_reader(Cursor::new(bytes))?;
            grid.flip_y();
            grid.data
        }
        "tif" | "tiff" => {
            let mut tiff = read_geo_tiff_from_bytes(bytes)?;
            tiff.flip_y();
            tiff.data.as_f32()
        }
        _ => return Err(DataProcessorError::UnsupportedDemFormat(ext.to_string())),
    };
    Ok(data)
}

pub async fn load_dem(path: &str) -> Result<Dem, DataProcessorError> {
    #[cfg(not(target_arch = "wasm32"))]
    if store_schema::split_store_path(path).is_some() {
        return finalize_dem(store_reader::read_dem(path)?);
    }

    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let dem: Dem = match ext.to_lowercase().as_str() {
        "asc" => load_asc_as_dem(path)?,
        "png" => load_png_as_dem(path).await?,
        "tif" | "tiff" => load_tiff_as_dem(path)?,
        _ => return Err(DataProcessorError::UnsupportedDemFormat(ext.to_string())),
    };

    finalize_dem(dem)
}

/// Loads a DEM from raw bytes. `ext` selects the parser, e.g. "asc" or "tif".
pub fn load_dem_from_bytes(
    bytes: &[u8],
    ext: &str,
    source: &str,
) -> Result<Dem, DataProcessorError> {
    let dem: Dem = match ext.to_lowercase().as_str() {
        "asc" => esri_grid_to_dem(EsriGrid::from_reader(Cursor::new(bytes))?, source),
        "tif" | "tiff" => geo_tiff_to_dem(read_geo_tiff_from_bytes(bytes)?, source),
        _ => return Err(DataProcessorError::UnsupportedDemFormat(ext.to_string())),
    };

    finalize_dem(dem)
}

/// Validates the DEM and synchronizes its flat and row-oriented representations.
fn finalize_dem(mut dem: Dem) -> Result<Dem, DataProcessorError> {
    let expected_len = dem
        .width
        .checked_mul(dem.height)
        .ok_or_else(|| DataProcessorError::DemError("DEM dimensions overflow".to_string()))?;
    if dem.data1d.len() != expected_len {
        return Err(DataProcessorError::DemError(format!(
            "DEM data length {} does not match dimensions {}x{}",
            dem.data1d.len(),
            dem.width,
            dem.height
        )));
    }
    dem.minimum_elevation = Dem::calculate_minimum_elevation(&dem.data1d);
    dem.data = to_2d(&dem.data1d, dem.width, dem.height);

    if dem.bounds.xmin >= dem.bounds.xmax {
        return Err(DataProcessorError::DemError(format!(
            "xmin ({}) must be less than xmax ({})",
            dem.bounds.xmin, dem.bounds.xmax
        )));
    }
    if dem.bounds.ymin >= dem.bounds.ymax {
        return Err(DataProcessorError::DemError(format!(
            "ymin ({}) must be less than ymax ({})",
            dem.bounds.ymin, dem.bounds.ymax
        )));
    }

    Ok(dem)
}

async fn load_bounds(path: &str) -> Result<Bounds, String> {
    let mut aabb_path = PathBuf::from(path);
    aabb_path.set_extension("aabb");
    let bytes = read_file(aabb_path.to_str().expect("Load bounds file failed"))
        .await
        .map_err(|e| e.to_string())?;
    let reader = BufReader::new(&bytes[..]);
    let lines = reader.lines().map_while(Result::ok);
    Dem::parse_bounds_lines(lines).ok_or_else(|| "Failed to parse bounds from file".to_string())
}

fn load_outline(path: &str, padding: f32) -> Result<RasterGrid, DataProcessorError> {
    let geo_poly = shapefile_reader::read_shapefile_nth_polygon(path, 0)?;
    let mut outline = RasterGrid::from_polygon(&geo_poly, 5.0);
    outline.add_padding(padding as f64)?;
    Ok(outline)
}

/// Energy line that bounds the reachable cells: a cell at the horizontal path
/// distance `d` from the outline may lie at most `top - slope * d` high.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct EnergyLine {
    /// Highest allowed elevation on the outline (m).
    top: f32,
    /// Drop of the line per metre of horizontal travel (`tan` of its angle).
    slope: f32,
    /// Cell size (m): an orthogonal step is this long, a diagonal one √2 times.
    cell_size: f32,
}

#[cfg(not(target_arch = "wasm32"))]
impl EnergyLine {
    fn limit(&self, distance: f32) -> f32 {
        self.top - self.slope * distance
    }
}

/// Cell box `(x0, y0, x1, y1)` (end exclusive) holding every outline cell and
/// every cell reachable from the outline through 8-connected cells that stay
/// below the energy `line`, measured along the shortest horizontal path from
/// the outline. Cells without elevation (NaN) block. `None` for an empty
/// outline.
#[cfg(not(target_arch = "wasm32"))]
fn reachable_box(
    elevation: &[f32],
    outline: &[bool],
    width: usize,
    height: usize,
    line: EnergyLine,
) -> Option<(usize, usize, usize, usize)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let passable =
        |i: usize, distance: f32| elevation[i].is_finite() && elevation[i] <= line.limit(distance);
    // Dijkstra over the horizontal path length. A cell first popped with its
    // shortest distance either lies below the line or is dropped: a longer
    // path only lowers the line. Non-negative f32 order like their bits.
    let mut distance = vec![f32::INFINITY; width * height];
    let mut heap = BinaryHeap::new();
    for i in (0..width * height).filter(|&i| outline[i]) {
        distance[i] = 0.0;
        heap.push(Reverse((0.0f32.to_bits(), i)));
    }
    if heap.is_empty() {
        return None;
    }
    let diagonal = line.cell_size * std::f32::consts::SQRT_2;
    let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0, 0);
    while let Some(Reverse((bits, i))) = heap.pop() {
        let d = f32::from_bits(bits);
        if d > distance[i] {
            continue;
        }
        let (x, y) = (i % width, i / width);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
        if !passable(i, d) {
            continue; // an outline cell above the line stays but does not spread
        }
        for ny in y.saturating_sub(1)..(y + 2).min(height) {
            for nx in x.saturating_sub(1)..(x + 2).min(width) {
                let j = ny * width + nx;
                let step = if nx != x && ny != y {
                    diagonal
                } else {
                    line.cell_size
                };
                let next = d + step;
                if next < distance[j] && passable(j, next) {
                    distance[j] = next;
                    heap.push(Reverse((next.to_bits(), j)));
                }
            }
        }
    }
    Some((x0, y0, x1, y1))
}

/// Cells the outline crop keeps around the outline's bounding box when
/// `Settings::outlines_crop_margin` is unset: two more than the two border
/// cells where particles are stopped.
#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_CROP_MARGIN_CELLS: f32 = 5.0;

/// Cell box `(x0, y0, x1, y1)` (end exclusive) of the outline cells, widened
/// by `margin` cells on every side and clamped to the grid. `None` for an
/// empty outline.
#[cfg(not(target_arch = "wasm32"))]
fn outline_margin_box(
    outline: &[bool],
    width: usize,
    height: usize,
    margin: usize,
) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0, 0);
    for i in (0..width * height).filter(|&i| outline[i]) {
        let (x, y) = (i % width, i / width);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
    }
    if x1 == 0 {
        return None;
    }
    Some((
        x0.saturating_sub(margin),
        y0.saturating_sub(margin),
        (x1 + margin).min(width),
        (y1 + margin).min(height),
    ))
}

/// Crops the padded `outline` grid (and returns its DEM) to the cells the
/// flow can reach: those connected to the outline that lie below an energy
/// line starting `crop_height` m above the outline's highest cell
/// (`Settings::outlines_crop_height`) and falling at `crop_angle` degrees
/// along the horizontal path from the outline (`Settings::outlines_crop_angle`).
/// The crop keeps at least `crop_margin` m around the outline's bounding box
/// (`Settings::outlines_crop_margin`), by default `DEFAULT_CROP_MARGIN_CELLS`
/// cells.
#[cfg(not(target_arch = "wasm32"))]
fn crop_outline_domain(
    outline: &mut RasterGrid,
    dem: Dem,
    crop_height: f32,
    crop_angle: f32,
    crop_margin: Option<f32>,
) -> Result<Dem, DataProcessorError> {
    let crop_margin = crop_margin.unwrap_or(DEFAULT_CROP_MARGIN_CELLS * outline.cell_size as f32);
    if !(crop_height.is_finite() && crop_height >= 0.0) {
        return Err(DataProcessorError::DemError(format!(
            "outlines_crop_height must be a finite height >= 0, got {crop_height}"
        )));
    }
    if !(crop_angle.is_finite() && (0.0..90.0).contains(&crop_angle)) {
        return Err(DataProcessorError::DemError(format!(
            "outlines_crop_angle must be an angle in [0, 90) degrees, got {crop_angle}"
        )));
    }
    if !(crop_margin.is_finite() && crop_margin >= 0.0) {
        return Err(DataProcessorError::DemError(format!(
            "outlines_crop_margin must be a finite distance >= 0, got {crop_margin}"
        )));
    }
    let Some((_, outline_max)) = dem.get_elevation_extrema(&outline.data) else {
        return Ok(dem); // no outline cell with an elevation; the NaN check reports it
    };
    let line = EnergyLine {
        top: outline_max + crop_height,
        slope: crop_angle.to_radians().tan(),
        cell_size: outline.cell_size as f32,
    };
    let Some(reachable) = reachable_box(
        &dem.data1d,
        &outline.data,
        outline.width,
        outline.height,
        line,
    ) else {
        return Ok(dem);
    };
    let margin_cells = (crop_margin / line.cell_size).ceil() as usize;
    let (x0, y0, x1, y1) =
        match outline_margin_box(&outline.data, outline.width, outline.height, margin_cells) {
            Some((mx0, my0, mx1, my1)) => (
                reachable.0.min(mx0),
                reachable.1.min(my0),
                reachable.2.max(mx1),
                reachable.3.max(my1),
            ),
            None => reachable,
        };
    if (x0, y0, x1, y1) == (0, 0, outline.width, outline.height) {
        return Ok(dem);
    }
    let (width, height) = (outline.width, outline.height);
    outline.crop(x0, y0, x1, y1)?;
    debug!(
        "Cropped the domain from {width} x {height} to {} x {} cells (energy line from {:.1} m at {crop_angle} deg)",
        outline.width, outline.height, line.top
    );
    // The padded DEM holds the cropped box: cut it out instead of reading the
    // tile cache again (the same cells, bounds and coordinates).
    dem.crop(x0, y0, x1, y1).ok_or_else(|| {
        DataProcessorError::DemError(format!(
            "crop {x0}..{x1} x {y0}..{y1} lies outside the DEM of {} x {} cells",
            dem.width, dem.height
        ))
    })
}

pub async fn create_sim_settings_and_dem_from_path(
    file_path: &str,
) -> Result<(SimSettings, Dem, Vec<bool>), DataProcessorError> {
    let settings = Settings {
        dem_path: Some(file_path.to_string()),
        ..Default::default()
    };
    create_sim_settings_and_dem(&settings).await
}
pub async fn create_sim_settings_and_dem(
    settings: &Settings,
) -> Result<(SimSettings, Dem, Vec<bool>), DataProcessorError> {
    let (outline, dem) = match (&settings.outlines_path, &settings.dem_path) {
        // 1. Outline only -> build outline and DEM from tile manager
        #[cfg(target_arch = "wasm32")]
        (Some(_outline_path), None) => {
            todo!("Tile manager is not supported in WASM. Please provide a DEM path.");
        }
        #[cfg(not(target_arch = "wasm32"))]
        (Some(outline_path), None) => {
            let padding = settings
                .outlines_padding
                .ok_or(DataProcessorError::NoneOutlinesPadding)?;
            let mut outline = load_outline(outline_path, padding)?;
            if !outline.data.iter().any(|&v| v) {
                return Err(DataProcessorError::DemError(format!(
                    "case {}: rasterised outline is empty",
                    outline_path
                )));
            }
            let tile_manager = TileManager::new("dtm_cache.zarr")?;
            let mut dem = tile_manager.get_dem(&outline.get_bbox()).await?;
            if settings.outlines_crop_height.is_some() || settings.outlines_crop_angle.is_some() {
                dem = crop_outline_domain(
                    &mut outline,
                    dem,
                    settings.outlines_crop_height.unwrap_or(0.0),
                    settings.outlines_crop_angle.unwrap_or(0.0),
                    settings.outlines_crop_margin,
                )?;
            }
            if dem.width != outline.width || dem.height != outline.height {
                return Err(DataProcessorError::DemError(format!(
                    "case {}: DEM of {} x {} cells does not match the outline grid of {} x {}",
                    outline_path, dem.width, dem.height, outline.width, outline.height
                )));
            }

            if dem.data1d.iter().any(|v: &f32| v.is_nan()) {
                return Err(DataProcessorError::DemError(format!(
                    "case {}: DEM contains NaN (missing swissALTI3D coverage)",
                    outline_path
                )));
            }

            (outline.data, dem)
        }

        // 2. DEM only -> load DEM and create an all-ones outline
        (None, Some(dem_path)) => {
            let dem = load_dem(dem_path).await?;
            (vec![true; dem.width * dem.height], dem)
        }

        // 3. Both provided -> load outline and DEM from file
        (Some(outline_path), Some(dem_path)) => {
            let padding = settings
                .outlines_padding
                .ok_or(DataProcessorError::NoneOutlinesPadding)?;
            let outline = load_outline(outline_path, padding)?;

            let dem = load_dem(dem_path).await?;

            (outline.data, dem)
        }

        // Neither provided
        (None, None) => (Vec::new(), Dem::default()),
    };

    let sim_settings = SimSettings::from_settings(settings, &dem);

    Ok((sim_settings, dem, outline))
}

pub fn settings_to_json_file(settings: &Settings, path: &str) -> io::Result<()> {
    let json = settings.dumps()?;
    let mut file = File::create(path)?;
    file.write_all(json.as_bytes())?;
    Ok(())
}

pub fn settings_from_json_file(path: &str) -> io::Result<Settings> {
    let data = std::fs::read_to_string(path)?;
    let settings = Settings::loads(&data)?;
    Ok(settings)
}

pub async fn sim_settings_and_dem_from_json_file(file_path: &str) -> (SimSettings, Dem, Vec<bool>) {
    let data = std::fs::read_to_string(file_path).expect("Failed to read json file");
    let settings = Settings::loads(&data).expect("Failed to load settings from JSON file");
    create_sim_settings_and_dem(&settings)
        .await
        .expect("Failed to create sim settings and dem")
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use pollster::block_on;
    use std::f32::consts::PI;
    use std::fs;
    use std::fs::File;
    use std::io::Cursor;
    use std::io::Write;
    use tempfile::NamedTempFile;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn forest_cover_is_normalized_to_a_fraction() {
        assert_eq!(
            normalize_forest_cover(vec![0.0, 0.5, 1.0, f32::NAN, -9999.0]),
            vec![0.0, 0.5, 1.0, 0.0, 0.0]
        );
        // any value above 1 marks the cover as percent
        assert_eq!(
            normalize_forest_cover(vec![0.0, 50.0, 100.0, 120.0]),
            vec![0.0, 0.5, 1.0, 1.0]
        );
    }

    #[test]
    fn forest_cover_loads_from_ascii_grid_south_row_first() {
        let mut file = NamedTempFile::with_suffix(".asc").unwrap();
        write!(
            file,
            "ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 5\nNODATA_value -9999\n\
             80 -9999\n20 40\n"
        )
        .unwrap();
        let cover = block_on(load_forest_cover(file.path().to_str().unwrap())).unwrap();
        // the last file row is the southern row 0; percent becomes a fraction
        let expected = [0.2, 0.4, 0.8, 0.0];
        assert_eq!(cover.len(), expected.len());
        for (got, want) in cover.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{cover:?}");
        }
    }

    use compute_core::settings::{FrictionModel, ParticlePlacement, SimModel};

    const PARABOLA_PATH: &str = "../../data/avaframe/avaParabola.png";

    #[test_log::test]
    fn test_dem_new_defaults() {
        let dem = Dem::default();
        assert_eq!(dem.width, 0);
        assert_eq!(dem.height, 0);
        assert_eq!(dem.bounds.xmin, 0.0);
        assert_eq!(dem.bounds.xmax, 1.0);
        assert_eq!(dem.bounds.ymin, 0.0);
        assert_eq!(dem.bounds.ymax, 1.0);
        assert_eq!(dem.cell_size, 1.0);
        assert_eq!(dem.map_factor, 1.0);
        assert!(dem.data1d.is_empty());
        assert!(dem.data.is_empty());
        assert!(dem.x.is_empty());
        assert!(dem.y.is_empty());
    }

    #[test_log::test]
    fn test_get_index() {
        let mut dem: Dem = block_on(load_dem(PARABOLA_PATH)).unwrap();
        dem.bounds.xmin = 100.0;
        dem.bounds.xmax = 1000.0;
        dem.bounds.ymin = 300.0;
        dem.bounds.ymax = 2000.0;
        dem.cell_size = 5.0;
        dem.map_factor = (47.0 * PI / 180.0).cos();
        let pt = Point {
            x: 350.0,
            y: 800.0,
            z: Some(0.0),
        };
        let (dx, dy) = dem.get_index(&pt).expect("DEM scale should be valid");
        assert_eq!(dx, 73.313_965);
        assert_eq!(dy, 146.627_93);
    }

    #[test_log::test]
    fn test_load_png_as_float32() {
        let path = "../../data/avaframe/avaParabola.png";
        let dem: Dem = block_on(load_dem(path)).expect("Failed to load PNG as float32");
        assert_eq!(dem.width, 1001);
        assert_eq!(dem.height, 401);
        assert_eq!(dem.bounds.xmin, 997.5);
        assert_eq!(dem.bounds.xmax, 6002.5);
        assert_eq!(dem.bounds.ymin, -5002.5);
        assert_eq!(dem.bounds.ymax, -2997.5);
        let mut expected: Vec<f32> = vec![
            2200.0,
            2_193.26,
            2_186.530_5,
            2_179.811_3,
            2_173.102_3,
            2_166.403_8,
            2_159.715_6,
            2_153.037_8,
            2_146.37,
            2_139.713,
            2_133.066_2,
            2_126.429_7,
        ];
        add(&mut expected, 1.0);
        if dem.data1d[..expected.len()] != expected[..] {
            println!("Expected: {:?}", expected);
            println!("Actual:   {:?}", &dem.data1d[..expected.len()]);
        }
        assert_eq!(dem.data1d[..expected.len()], expected[..]);
    }
    #[test_log::test]
    fn test_load_bounds() {
        let path = "../../data/avaframe/avaInclinedPlane.png";
        let bounds = block_on(load_bounds(path)).expect("Failed to load bounds");
        assert_eq!(bounds.xmin, 1000.0);
        assert_eq!(bounds.xmax, 6000.0);
        assert_eq!(bounds.ymin, -5000.0);
        assert_eq!(bounds.ymax, -3000.0);
    }

    #[test_log::test]
    fn test_fetch_bounds_returns_default() {
        let path = "dummy/path";
        let result = std::panic::catch_unwind(|| block_on(load_bounds(path)).unwrap());
        assert!(
            result.is_err(),
            "Expected panic when loading bounds from a non-existent file"
        );
    }

    #[test_log::test]
    fn test_tiff() {
        let tiff = read_geo_tiff("../../data/vals/PAR6_Vals_Gries_dtm_10_utm32n_bil_.tif").unwrap();
        assert_eq!(
            tiff.data.byte_len(),
            (tiff.metadata.width * tiff.metadata.height * 4) as usize
        );
        assert_eq!(tiff.get_f32(500, 500).unwrap(), 1370.8146);
        assert_eq!(tiff.metadata.cell_size, 10.0);
        assert_eq!(tiff.metadata.bounds.xmin, 684_366.3);
        assert_eq!(tiff.metadata.bounds.ymin, 5205162.1636);
        assert_eq!(
            tiff.metadata.bounds.xmax,
            684_366.3 + 10.0 * tiff.metadata.width as f32
        );
        assert_eq!(
            tiff.metadata.bounds.ymax,
            5205162.1636 + 10.0 * tiff.metadata.height as f32
        );
    }

    #[tokio::test]
    async fn test_fetch_from_url_valid() {
        let url =
            "https://www.google.com/images/branding/googlelogo/1x/googlelogo_color_272x92dp.png";
        let result = fetch_from_url(url).await;

        assert!(result.is_ok(), "Should successfully fetch the PNG");
        let bytes = result.unwrap();
        assert!(!bytes.is_empty(), "Fetched bytes should not be empty");
        // Verify PNG magic numbers: [0x89, 0x50, 0x4E, 0x47]
        assert_eq!(&bytes[0..4], &[0x89, 0x50, 0x4E, 0x47]);
    }

    #[tokio::test]
    async fn test_fetch_from_url_invalid() {
        let url = "https://this.url.does.not.exist.internal";
        let result = fetch_from_url(url).await;
        assert!(result.is_err(), "Should return error for non-existent URL");
    }

    /// 5 x 4 cells, row 0 at the south; the outline is the single cell (1, 1)
    /// at 100 m. A 130 m ridge (x = 3) separates a 105 m valley in the east,
    /// and a 140 m crest closes the north row.
    fn crop_terrain() -> (Vec<f32>, Vec<bool>) {
        #[rustfmt::skip]
        let elevation = vec![
             90.0,  95.0, 110.0, 130.0, 105.0,
             95.0, 100.0, 110.0, 130.0, 105.0,
            115.0, 118.0, 125.0, 130.0, 105.0,
            140.0, 140.0, 140.0, 140.0, 140.0,
        ];
        let mut outline = vec![false; 20];
        outline[6] = true;
        (elevation, outline)
    }

    /// A horizontal energy line at `top` (no drop with distance) on 5 m cells.
    fn flat_line(top: f32) -> EnergyLine {
        EnergyLine {
            top,
            slope: 0.0,
            cell_size: 5.0,
        }
    }

    #[test]
    fn test_reachable_box_stops_at_the_height_and_at_ridges() {
        let (elevation, outline) = crop_terrain();
        // 120 m: the north rows (125 m and above) and the ridge block, so the
        // lower valley behind the ridge is cut although it is below 120 m.
        assert_eq!(
            reachable_box(&elevation, &outline, 5, 4, flat_line(120.0)),
            Some((0, 0, 3, 3))
        );
        // 130 m: across the ridge into the valley; the 140 m row stays out.
        assert_eq!(
            reachable_box(&elevation, &outline, 5, 4, flat_line(130.0)),
            Some((0, 0, 5, 3))
        );
        assert_eq!(
            reachable_box(&elevation, &outline, 5, 4, flat_line(200.0)),
            Some((0, 0, 5, 4))
        );
    }

    #[test]
    fn test_reachable_box_keeps_outline_cells_and_blocks_nan() {
        let (mut elevation, mut outline) = crop_terrain();
        // An outline cell above the height (or without elevation) stays in the
        // box but does not spread; NaN cells block like high ones.
        outline[17] = true; // (2, 3) at 140 m
        elevation[2] = f32::NAN; // (2, 0)
        assert_eq!(
            reachable_box(&elevation, &outline, 5, 4, flat_line(120.0)),
            Some((0, 0, 3, 4))
        );
        assert_eq!(
            reachable_box(&elevation, &[false; 20], 5, 4, flat_line(120.0)),
            None
        );
    }

    #[test]
    fn test_reachable_box_energy_line_on_a_plane() {
        // Flat plane at 0 m, outline at x = 0, line from 20 m falling 0.2 m per
        // metre: it meets the plane after 100 m, i.e. 20 cells of 5 m.
        let mut outline = vec![false; 30];
        outline[0] = true;
        let line = EnergyLine {
            top: 20.0,
            slope: 0.2,
            cell_size: 5.0,
        };
        assert_eq!(
            reachable_box(&[0.0; 30], &outline, 30, 1, line),
            Some((0, 0, 21, 1))
        );
    }

    #[test]
    fn test_reachable_box_energy_line_counts_diagonal_steps() {
        // Only the diagonal (k, k) is low: each step is 5 * sqrt(2) m, so the
        // line from 20 m at 0.2 m/m reaches k = 14 (99 m), not k = 15 (106 m).
        let n = 20;
        let mut elevation = vec![1000.0; n * n];
        for k in 0..n {
            elevation[k * n + k] = 0.0;
        }
        let mut outline = vec![false; n * n];
        outline[0] = true;
        let line = EnergyLine {
            top: 20.0,
            slope: 0.2,
            cell_size: 5.0,
        };
        assert_eq!(
            reachable_box(&elevation, &outline, n, n, line),
            Some((0, 0, 15, 15))
        );
    }

    #[test]
    fn test_reachable_box_energy_line_cuts_the_opposite_slope() {
        // Outline at 100 m, a valley and the opposite slope. The flat line at
        // 120 m keeps the whole slope; falling 2.5 m per cell it meets the
        // slope between x = 7 (95 m below 102.5 m) and x = 8 (105 m above 100 m).
        let elevation = [
            100.0, 80.0, 60.0, 40.0, 40.0, 60.0, 80.0, 95.0, 105.0, 110.0,
        ];
        let mut outline = [false; 10];
        outline[0] = true;
        let falling = EnergyLine {
            top: 120.0,
            slope: 0.5,
            cell_size: 5.0,
        };
        assert_eq!(
            reachable_box(&elevation, &outline, 10, 1, flat_line(120.0)),
            Some((0, 0, 10, 1))
        );
        assert_eq!(
            reachable_box(&elevation, &outline, 10, 1, falling),
            Some((0, 0, 8, 1))
        );
    }

    #[test]
    fn test_outline_margin_box_widens_and_clamps() {
        // Outline cells (3, 1) and (4, 2) on a 10 x 4 grid.
        let mut outline = vec![false; 40];
        outline[13] = true;
        outline[24] = true;
        assert_eq!(outline_margin_box(&outline, 10, 4, 0), Some((3, 1, 5, 3)));
        assert_eq!(outline_margin_box(&outline, 10, 4, 2), Some((1, 0, 7, 4)));
        assert_eq!(outline_margin_box(&outline, 10, 4, 50), Some((0, 0, 10, 4)));
        assert_eq!(outline_margin_box(&[false; 40], 10, 4, 2), None);
    }

    #[test_log::test]
    fn test_settings_to_json_and_from_json() {
        let settings = Settings {
            output_path: Some(String::from("avalanchers.zarr")),
            outlines_path: Some(String::from("outline.shp")),
            outlines_padding: Some(5.0),
            outlines_crop_height: Some(20.0),
            outlines_crop_angle: Some(15.0),
            outlines_crop_margin: Some(25.0),
            dem_path: Some(String::from("dem.png")),
            release_areas_path: Some(String::from("release_areas.png")),
            max_steps: Some(100),
            sim_model: Some(SimModel::Curvilinear),
            friction_model: Some(FrictionModel::Voellmy),
            released_particles_per_cell: Some(3),
            density: Some(4.0),
            release_thickness: Some(5.0),
            release_swe: Some(150.0),
            friction_coefficient: Some(6.0),
            drag_coefficient: Some(7.0),
            n0: Some(1.0),
            i0: Some(2.0),
            mu0: Some(0.1),
            mu2: Some(0.3),
            grain_diameter: Some(0.5),
            k_epsilon_c_mu: Some(0.07),
            k_epsilon_contact_production: Some(0.25),
            internal_friction_angle: Some(30.0),
            basal_friction_angle: Some(45.0),
            batch_compute_steps: Some(100),
            particle_sort_interval: Some(17),
            momentum_stop_fraction: Some(0.01),
            max_time: Some(120.0),
            no_new_cells_travel: Some(65.0),
            reference_surface_length: Some(50.0),
            flight_terminal_velocity: Some(40.0),
            forest_cover_path: Some(String::from("forest.tif")),
            enable_forest: Some(false),
            forest_drag_coefficient: Some(1.5),
            forest_trunk_diameter: Some(0.35),
            forest_crown_diameter: Some(6.5),
            forest_tree_height: Some(22.0),
            forest_modulus_of_rupture: Some(4.5e7),
            forest_decay_coefficient: Some(0.2),
            forest_release_max_cover: Some(0.6),
            cfl: Some(8.0),
            min_slope_angle: Some(9.0),
            max_slope_angle: Some(10.0),
            release_min_elevation: Some(11.0),
            release_max_elevation: Some(13.0),
            velocity_threshold: Some(12.0),
            roughness_threshold: Some(13.0),
            peak_flow_thickness_threshold: Some(14.0),
            enable_curvature: Some(true),
            enable_entrainment: Some(true),
            entrainment_area_path: Some(String::from("entrainment.asc")),
            erosion_energy: Some(4000.0),
            entrainment_density: Some(120.0),
            entrainment_thickness: Some(0.4),
            entrainment_model: Some(compute_core::settings::EntrainmentModel::ExcessShearStress),
            critical_shear_stress: Some(250.0),
            shear_erosion_coefficient: Some(0.02),
            entrainment_velocity_coefficient: Some(0.6),
            enable_weak_pressure: Some(true),
            detachment: Some(compute_core::settings::Detachment::FreeFall),
            enable_grid_occupied: Some(true),
            enable_timestep_data: Some(true),
            enable_particle_interaction: Some(true),
            particle_placement: Some(ParticlePlacement::UniformRelaxed),
            particle_seed: None,
            integer_atomics: Some(true),
            enable_earth_pressure_coefficient: Some(true),
            enable_center_of_mass: Some(true),
            enable_active_tiles: Some(false),
            profile_gpu_passes: Some(true),
            center_of_mass_biggest_blob: Some(true),
            release_area_fraction: Some(0.25),
            crown_line_method: Some(compute_core::settings::CrownLineMethod::GradientStep),
            crown_line_exit_distance: Some(0.6),
            crown_elevation_band: Some(0.3),
            min_particles_per_crown_cell: Some(4),
            release_fill_method: Some(compute_core::settings::ReleaseFillMethod::SlopeWeighted),
            release_slope_weight: Some(2.5),
            release_slope_peak: Some(40.0),
            release_slope_width: Some(12.0),
            release_slope_smoothing_length: Some(8.0),
            shear_modulus: Some(1e6),
            hardening_modulus: Some(2e5),
            bulk_modulus: Some(2e8),
            compaction_pressure: Some(1e3),
            constitutive_model: Some(compute_core::settings::ConstitutiveModel::DruckerPrager),
        };
        let file = NamedTempFile::new().unwrap();
        let path = file.path().to_str().unwrap();
        settings_to_json_file(&settings, path).unwrap();

        let loaded = settings_from_json_file(path).unwrap();
        // Every field is set, so this checks that each one round-trips.
        assert_eq!(loaded, settings);
    }

    // Helper to create a valid minimal PNG for testing
    fn create_test_png() -> Vec<u8> {
        let mut img = image::RgbaImage::new(2, 2);
        img.put_pixel(0, 0, image::Rgba([255, 0, 0, 255])); // Red pixel

        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    #[tokio::test]
    async fn test_read_png_from_file() {
        // Arrange: Create a temporary .png file
        let tmp_dir = tempfile::tempdir().unwrap();
        let file_path = tmp_dir.path().join("test_image.png");
        let png_data = create_test_png();

        let mut file = File::create(&file_path).unwrap();
        file.write_all(&png_data).unwrap();

        // Act: Call read_png (passing path without extension as per your logic)
        let path_str = file_path.with_extension("").to_str().unwrap().to_string();
        let result = block_on(read_png(&path_str));

        // Assert
        assert!(result.is_ok());
        let (data, width, height) = result.unwrap();
        assert_eq!(width, 2);
        assert_eq!(height, 2);
        assert_eq!(data.len(), 2 * 2 * 4); // 4 bytes per pixel (RGBA)
    }

    #[tokio::test]
    async fn test_read_png_from_http() {
        // Arrange: Start a mock server
        let mock_server = MockServer::start().await;
        let png_data = create_test_png();

        Mock::given(method("GET"))
            .and(path("/assets/map.png"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(png_data, "image/png"))
            .mount(&mock_server)
            .await;

        // Act
        let url = format!("{}/assets/map.png", mock_server.uri());
        let result = read_png(&url).await;

        // Assert
        assert!(result.is_ok());
        let (_, width, height) = result.unwrap();
        assert_eq!(width, 2);
        assert_eq!(height, 2);
    }

    #[test_log::test]
    fn data_type_ranges() {
        println!("Data type ranges:");
        println!("Signed integer:");
        println!("i8 min: {}, max: {}", i8::MIN, i8::MAX);
        println!("i16 min: {}, max: {}", i16::MIN, i16::MAX);
        println!("i32 min: {}, max: {}", i32::MIN, i32::MAX);
        println!("i64 min: {}, max: {}", i64::MIN, i64::MAX);
        println!("i128 min: {}, max: {}", i128::MIN, i128::MAX);
        println!("isize min: {}, max: {}", isize::MIN, isize::MAX);
        println!("Unsigned integer:");
        println!("u8 min: {}, max: {}", u8::MIN, u8::MAX);
        println!("u16 min: {}, max: {}", u16::MIN, u16::MAX);
        println!("u32 min: {}, max: {}", u32::MIN, u32::MAX);
        println!("u64 min: {}, max: {}", u64::MIN, u64::MAX);
        println!("u128 min: {}, max: {}", u128::MIN, u128::MAX);
        println!("usize min: {}, max: {}", usize::MIN, usize::MAX);
        println!("Float integer:");
        println!("f16 min: {:.4e}, max: {:.4e}", f16::MIN_POSITIVE, f16::MAX);
        println!("f32 min: {:.4e}, max: {:.4e}", f32::MIN_POSITIVE, f32::MAX);
        println!("f64 min: {:.4e}, max: {:.4e}", f64::MIN_POSITIVE, f64::MAX);
    }

    #[test_log::test]
    fn test_rgba_bytes_to_f32() {
        let floats = [1.0f32, 2.0, 3.0];
        let mut bytes = Vec::new();
        for f in floats.iter() {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        let result = rgba_bytes_to_f32(&bytes);
        assert_eq!(result, floats);
        let f32_bytes = f32_to_rgba_bytes(&result);
        assert_eq!(f32_bytes, bytes)
    }

    #[tokio::test]
    async fn test_read_file_helpers_support_local_and_http_sources() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let local_file_path = tmp_dir.path().join("settings.json");
        fs::write(&local_file_path, "local settings").unwrap();

        let local_bytes = read_file(local_file_path.to_str().unwrap()).await.unwrap();
        assert_eq!(local_bytes, b"local settings");

        let local_string = read_file_to_string(local_file_path.to_str().unwrap())
            .await
            .unwrap();
        assert_eq!(local_string, "local settings");

        let mock_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/settings.txt"))
            .respond_with(ResponseTemplate::new(200).set_body_string("remote settings"))
            .mount(&mock_server)
            .await;

        let remote_string = read_file_to_string(&format!("{}/settings.txt", mock_server.uri()))
            .await
            .unwrap();
        assert_eq!(remote_string, "remote settings");
    }

    #[tokio::test]
    async fn test_write_png_and_load_release_areas_extract_alpha_channel() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let base_path = tmp_dir.path().join("release_map");
        let rgba = vec![
            0, 0, 0, 0, //
            0, 0, 0, 100, //
            0, 0, 0, 200, //
            0, 0, 0, 255,
        ];

        write_png(&base_path, &rgba, 2, 2).unwrap();

        let release_areas = load_release_areas(
            base_path.with_extension("png").to_str().unwrap(),
            &Dem::default(),
            1.0,
        )
        .await
        .unwrap();
        assert_eq!(release_areas.thickness, vec![0.0, 1.0, 2.0, 2.55]);
        assert!(release_areas.thickness_from_file);
    }

    /// A DEM whose origin is not a multiple of its cell size.
    fn release_test_dem(width: usize, height: usize) -> Dem {
        Dem {
            width,
            height,
            cell_size: 10.0,
            bounds: Bounds {
                xmin: 1003.0,
                xmax: 1003.0 + 10.0 * width as f32,
                ymin: 2007.0,
                ymax: 2007.0 + 10.0 * height as f32,
            },
            ..Default::default()
        }
    }

    fn rectangle(xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> Vec<shapefile::Point> {
        vec![
            shapefile::Point::new(xmin, ymin),
            shapefile::Point::new(xmin, ymax),
            shapefile::Point::new(xmax, ymax),
            shapefile::Point::new(xmax, ymin),
            shapefile::Point::new(xmin, ymin),
        ]
    }

    /// Writes one feature per entry of `features`, each with a value of the
    /// numeric attribute `field`, and returns the path.
    fn write_shapefile_with_field(
        dir: &tempfile::TempDir,
        field: &str,
        features: Vec<(Vec<shapefile::Point>, Option<f64>)>,
    ) -> String {
        let path = dir.path().join("release.shp");
        let table = shapefile::dbase::TableWriterBuilder::new().add_numeric_field(
            field.try_into().unwrap(),
            10,
            3,
        );
        let mut writer = shapefile::Writer::from_path(&path, table).unwrap();
        for (ring, value) in features {
            let mut record = shapefile::dbase::Record::default();
            record.insert(
                field.to_string(),
                shapefile::dbase::FieldValue::Numeric(value),
            );
            writer
                .write_shape_and_record(
                    &shapefile::Polygon::with_rings(vec![shapefile::PolygonRing::Outer(ring)]),
                    &record,
                )
                .unwrap();
        }
        path.to_str().unwrap().to_string()
    }

    /// Writes one feature per entry of `features` and returns the path.
    fn write_shapefile(
        dir: &tempfile::TempDir,
        name: &str,
        features: Vec<Vec<shapefile::PolygonRing<shapefile::Point>>>,
    ) -> String {
        let path = dir.path().join(name);
        let mut writer =
            shapefile::Writer::from_path(&path, shapefile::dbase::TableWriterBuilder::new())
                .unwrap();
        for rings in features {
            writer
                .write_shape_and_record(
                    &shapefile::Polygon::with_rings(rings),
                    &shapefile::dbase::Record::default(),
                )
                .unwrap();
        }
        path.to_str().unwrap().to_string()
    }

    #[tokio::test]
    async fn test_load_release_areas_rasterizes_all_shapefile_features_on_the_dem_grid() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile(
            &tmp_dir,
            "release.shp",
            vec![
                // south-west corner: columns 0-1 of row 0
                vec![shapefile::PolygonRing::Outer(rectangle(
                    1003.0, 2007.0, 1023.0, 2017.0,
                ))],
                // north-east corner, reaching past the DEM: column 3 of rows 1-2
                vec![shapefile::PolygonRing::Outer(rectangle(
                    1033.0, 2017.0, 1100.0, 2100.0,
                ))],
            ],
        );

        let release_areas = load_release_areas(&path, &release_test_dem(4, 3), 1.5)
            .await
            .unwrap();

        #[rustfmt::skip]
        assert_eq!(release_areas.thickness, vec![
            1.5, 1.5, 0.0, 0.0, // south
            0.0, 0.0, 0.0, 1.5,
            0.0, 0.0, 0.0, 1.5, // north
        ]);
        assert!(!release_areas.thickness_from_file);
    }

    #[tokio::test]
    async fn test_load_release_areas_reads_the_thickness_of_each_shapefile_feature() {
        for field in ["thickness", "THICKNESS", "d0", "D0"] {
            let tmp_dir = tempfile::tempdir().unwrap();
            let path = write_shapefile_with_field(
                &tmp_dir,
                field,
                vec![
                    (rectangle(1003.0, 2007.0, 1013.0, 2017.0), Some(0.5)),
                    (rectangle(1013.0, 2007.0, 1023.0, 2017.0), Some(2.25)),
                ],
            );

            let release_areas = load_release_areas(&path, &release_test_dem(3, 1), 9.0)
                .await
                .unwrap();

            assert_eq!(release_areas.thickness, vec![0.5, 2.25, 0.0], "{field}");
            assert!(release_areas.thickness_from_file);
        }
    }

    #[tokio::test]
    async fn test_load_release_areas_uses_the_default_for_empty_thickness_attributes() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![(rectangle(1003.0, 2007.0, 1013.0, 2017.0), None)],
        );

        let release_areas = load_release_areas(&path, &release_test_dem(1, 1), 9.0)
            .await
            .unwrap();

        assert_eq!(release_areas.thickness, vec![9.0]);
        assert!(!release_areas.thickness_from_file);
    }

    #[tokio::test]
    async fn test_load_release_areas_works_without_a_dbf_file() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![(rectangle(1003.0, 2007.0, 1013.0, 2017.0), Some(0.5))],
        );
        fs::remove_file(tmp_dir.path().join("release.dbf")).unwrap();

        let release_areas = load_release_areas(&path, &release_test_dem(1, 1), 9.0)
            .await
            .unwrap();

        assert_eq!(release_areas.thickness, vec![9.0]);
    }

    #[tokio::test]
    async fn test_load_release_areas_rejects_partial_shapefile_thickness() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![
                (rectangle(1003.0, 2007.0, 1013.0, 2017.0), Some(0.5)),
                (rectangle(1013.0, 2007.0, 1023.0, 2017.0), None),
            ],
        );

        let error = load_release_areas(&path, &release_test_dem(3, 1), 1.0)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("only 1 of 2 features"));
    }

    #[tokio::test]
    async fn test_load_release_areas_rejects_negative_shapefile_thickness() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![(rectangle(1003.0, 2007.0, 1013.0, 2017.0), Some(-1.0))],
        );

        let error = load_release_areas(&path, &release_test_dem(1, 1), 1.0)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("invalid thickness"));
    }

    #[tokio::test]
    async fn test_load_release_areas_rejects_overlapping_shapefile_features() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![
                (rectangle(1003.0, 2007.0, 1023.0, 2017.0), Some(0.5)),
                (rectangle(1013.0, 2007.0, 1033.0, 2017.0), Some(1.0)),
            ],
        );

        let error = load_release_areas(&path, &release_test_dem(3, 1), 1.0)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("feature 1 overlaps"));
    }

    #[tokio::test]
    async fn test_load_release_areas_allows_shapefile_features_sharing_an_edge() {
        let tmp_dir = tempfile::tempdir().unwrap();
        // the shared edge runs through the cell centers of column 1
        let path = write_shapefile_with_field(
            &tmp_dir,
            "thickness",
            vec![
                (rectangle(1003.0, 2007.0, 1018.0, 2017.0), Some(0.5)),
                (rectangle(1018.0, 2007.0, 1033.0, 2017.0), Some(1.0)),
            ],
        );

        let release_areas = load_release_areas(&path, &release_test_dem(3, 1), 9.0)
            .await
            .unwrap();

        assert_eq!(release_areas.thickness, vec![0.5, 1.0, 1.0]);
    }

    #[tokio::test]
    async fn test_load_release_areas_keeps_shapefile_holes_free() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile(
            &tmp_dir,
            "release.shp",
            vec![vec![
                shapefile::PolygonRing::Outer(rectangle(1003.0, 2007.0, 1033.0, 2037.0)),
                shapefile::PolygonRing::Inner(rectangle(1013.0, 2017.0, 1023.0, 2027.0)),
            ]],
        );

        let release_areas = load_release_areas(&path, &release_test_dem(3, 3), 1.0)
            .await
            .unwrap();

        #[rustfmt::skip]
        assert_eq!(release_areas.thickness, vec![
            1.0, 1.0, 1.0,
            1.0, 0.0, 1.0,
            1.0, 1.0, 1.0,
        ]);
    }

    #[tokio::test]
    async fn test_load_release_areas_accepts_uppercase_shapefile_extension() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile(
            &tmp_dir,
            "release.SHP",
            vec![vec![shapefile::PolygonRing::Outer(rectangle(
                1003.0, 2007.0, 1013.0, 2017.0,
            ))]],
        );

        let release_areas = load_release_areas(&path, &release_test_dem(1, 1), 1.0)
            .await
            .unwrap();
        assert_eq!(release_areas.thickness, vec![1.0]);
    }

    #[tokio::test]
    async fn test_load_release_areas_rejects_shapefile_outside_the_dem() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = write_shapefile(
            &tmp_dir,
            "release.shp",
            vec![vec![shapefile::PolygonRing::Outer(rectangle(
                0.0, 0.0, 10.0, 10.0,
            ))]],
        );

        let error = load_release_areas(&path, &release_test_dem(3, 3), 1.0)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("covers no cell of the DEM"));
    }

    #[tokio::test]
    async fn test_create_sim_settings_helpers_load_dem_and_apply_overrides() {
        let (sim_settings, dem, outline) = create_sim_settings_and_dem_from_path(PARABOLA_PATH)
            .await
            .expect("Failed to create sim settings and dem");
        assert_eq!(dem.width, 1001);
        assert_eq!(dem.height, 401);
        assert_eq!(sim_settings.grid_shape_x, dem.width as u32);
        assert_eq!(sim_settings.grid_shape_y, dem.height as u32);
        assert_eq!(sim_settings.cell_size, dem.cell_size);
        assert_eq!(outline.len(), dem.data1d.len());

        let settings = Settings {
            dem_path: Some(PARABOLA_PATH.to_string()),
            max_steps: Some(42),
            density: Some(321.0),
            ..Settings::default()
        };
        let settings_file = NamedTempFile::new().unwrap();
        fs::write(settings_file.path(), settings.dumps().unwrap()).unwrap();

        let (json_sim_settings, json_dem, json_outline) =
            sim_settings_and_dem_from_json_file(settings_file.path().to_str().unwrap()).await;

        assert_eq!(json_dem.width, dem.width);
        assert_eq!(json_dem.height, dem.height);
        assert_eq!(json_sim_settings.max_steps, 42);
        assert_eq!(json_sim_settings.density, 321.0);
        assert_eq!(json_sim_settings.grid_shape_x, dem.width as u32);
        assert_eq!(json_sim_settings.grid_shape_y, dem.height as u32);
        assert_eq!(json_outline.len(), dem.data1d.len());
    }

    #[test]
    fn test_valid_esri_grid_parsing() {
        let valid_data = "\
ncols         3
nrows         2
xllcorner     100.0
yllcorner     200.0
cellsize      5.0
NODATA_value  -9999.0
1.0 2.0 3.0
4.0 -9999.0 6.0
";

        let cursor = Cursor::new(valid_data);
        let result = EsriGrid::from_reader(cursor);

        // Verify parsing succeeded
        assert!(result.is_ok(), "Expected valid grid to parse successfully");
        let grid = result.unwrap();

        // Verify header values
        assert_eq!(grid.header.ncols, 3);
        assert_eq!(grid.header.nrows, 2);
        assert_eq!(grid.header.xllcorner, Some(100.0));
        assert_eq!(grid.header.yllcorner, Some(200.0));
        assert_eq!(grid.header.cellsize, 5.0);
        assert_eq!(grid.header.nodata_value, Some(-9999.0));

        // Verify 2D data index extraction
        assert_eq!(grid.get(0, 0), Some(1.0));
        assert_eq!(grid.get(0, 2), Some(3.0));
        assert_eq!(grid.get(1, 1), Some(-9999.0));
        assert_eq!(grid.get(1, 2), Some(6.0));

        // Verify bounds checking
        assert_eq!(grid.get(2, 0), None); // Out of bounds row
        assert_eq!(grid.get(0, 3), None); // Out of bounds col
    }

    #[test]
    fn test_variant_header_center() {
        // Some ESRI grids use xllcenter/yllcenter instead of corner
        let center_data = "\
ncols         2
nrows         2
xllcenter     50.0
yllcenter     50.0
cellsize      2.5
NODATA_value  -1
0.0 1.0
2.0 3.0";

        let cursor = Cursor::new(center_data);
        let grid = EsriGrid::from_reader(cursor).unwrap();

        assert_eq!(grid.header.get_xllcorner(), 48.75);
        assert_eq!(grid.header.get_yllcorner(), 48.75);
    }

    const ASC_SAMPLE: &str = "\
ncols         3
nrows         2
xllcorner     100.0
yllcorner     200.0
cellsize      10.0
NODATA_value  -9999
1.0 2.0 3.0
4.0 5.0 6.0";

    #[test]
    fn test_load_dem_from_bytes_asc_georeference_and_row_order() {
        let dem = load_dem_from_bytes(ASC_SAMPLE.as_bytes(), "asc", "upload.asc").unwrap();

        assert_eq!(dem.width, 3);
        assert_eq!(dem.height, 2);
        assert_eq!(dem.cell_size, 10.0);
        assert_eq!(dem.bounds.xmin, 100.0);
        assert_eq!(dem.bounds.xmax, 130.0);
        assert_eq!(dem.bounds.ymin, 200.0);
        assert_eq!(dem.bounds.ymax, 220.0);
        assert_eq!(dem.source, "upload.asc");

        // ESRI rows run north to south, so loading flips them to south-up.
        assert_eq!(dem.data1d, vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_load_dem_preserves_low_elevations_and_masks_explicit_nodata() {
        let source = "\
ncols 2
nrows 2
xllcorner 0
yllcorner 0
cellsize 1
NODATA_value -9999
-3.0 0.0
-9999 2.0";
        let dem = load_dem_from_bytes(source.as_bytes(), "asc", "low.asc").unwrap();

        assert_eq!(dem.minimum_elevation, -3.0);
        assert!(dem.data1d[0].is_nan());
        assert_eq!(&dem.data1d[1..], &[2.0, -3.0, 0.0]);
        assert!(dem.data[0][0].is_nan());
        assert_eq!(dem.data[1], vec![-3.0, 0.0]);
    }

    /// A 2 x 2 float GeoTIFF of `values` with 10 m cells; `nodata` is written
    /// as GDAL writes it, an ASCII string.
    fn geotiff_bytes(values: &[f32; 4], nodata: Option<&str>) -> Vec<u8> {
        use tiff::encoder::{TiffEncoder, colortype::Gray32Float};
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
        let mut image = encoder.new_image::<Gray32Float>(2, 2).unwrap();
        let tags = image.encoder();
        tags.write_tag(Tag::Unknown(33550), &[10.0f64, 10.0, 0.0][..])
            .unwrap();
        tags.write_tag(
            Tag::Unknown(33922),
            &[0.0f64, 0.0, 0.0, 1000.0, 2000.0, 0.0][..],
        )
        .unwrap();
        if let Some(nodata) = nodata {
            tags.write_tag(Tag::GdalNodata, nodata).unwrap();
        }
        image.write_data(values).unwrap();
        bytes.into_inner()
    }

    #[test]
    fn test_geotiff_nodata_written_as_ascii_by_gdal_is_masked() {
        let bytes = geotiff_bytes(&[1500.0, -9999.0, 1510.0, 1520.0], Some("-9999"));
        let dem = load_dem_from_bytes(&bytes, "tif", "gdal.tif").unwrap();
        assert_eq!(dem.data1d.iter().filter(|v| v.is_nan()).count(), 1);
        assert_eq!(dem.minimum_elevation, 1500.0);
    }

    #[test]
    fn test_geotiff_without_nodata_tag_masks_impossible_elevations() {
        let bytes = geotiff_bytes(&[-430.0, -9999.0, 1510.0, -32768.0], None);
        let dem = load_dem_from_bytes(&bytes, "tif", "untagged.tif").unwrap();
        assert_eq!(dem.data1d.iter().filter(|v| v.is_nan()).count(), 2);
        assert_eq!(dem.minimum_elevation, -430.0);
    }

    #[test]
    fn test_load_dem_from_bytes_matches_path_loader() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.asc");
        std::fs::write(&path, ASC_SAMPLE).unwrap();

        let from_path = pollster::block_on(load_dem(path.to_str().unwrap())).unwrap();
        let from_bytes = load_dem_from_bytes(ASC_SAMPLE.as_bytes(), "asc", "sample.asc").unwrap();

        assert_eq!(from_path.width, from_bytes.width);
        assert_eq!(from_path.height, from_bytes.height);
        assert_eq!(from_path.cell_size, from_bytes.cell_size);
        assert_eq!(from_path.bounds.xmin, from_bytes.bounds.xmin);
        assert_eq!(from_path.bounds.ymax, from_bytes.bounds.ymax);
        assert_eq!(from_path.data1d, from_bytes.data1d);
    }

    #[test]
    fn test_load_dem_from_bytes_rejects_unsupported_extension() {
        let result = load_dem_from_bytes(b"irrelevant", "zarr", "store.zarr");
        assert!(matches!(
            result,
            Err(DataProcessorError::UnsupportedDemFormat(ref ext)) if ext == "zarr"
        ));
    }

    #[test]
    fn test_load_release_areas_from_bytes_asc_is_flipped() {
        let data = load_release_areas_from_bytes(ASC_SAMPLE.as_bytes(), "asc").unwrap();
        assert_eq!(data, vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_load_release_areas_from_bytes_rejects_unsupported_extension() {
        let result = load_release_areas_from_bytes(b"irrelevant", "png");
        assert!(matches!(
            result,
            Err(DataProcessorError::UnsupportedDemFormat(ref ext)) if ext == "png"
        ));
    }

    #[test]
    fn test_data_mismatch_fewer_elements() {
        // Header claims 3x2 (6 elements), but only 5 are provided
        let broken_data = "\
ncols         3
nrows         2
xllcorner     0.0
yllcorner     0.0
cellsize      1.0
NODATA_value  -999
1.0 2.0 3.0
4.0 5.0";

        let cursor = Cursor::new(broken_data);
        let result = EsriGrid::from_reader(cursor);

        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            EsriGridError::DataSizeMismatch {
                expected: 6,
                ncols: 3,
                nrows: 2,
                found: 5
            }
        ));
    }

    #[test]
    fn test_invalid_header_key() {
        let bad_header = "\
ncols         3
invalid_key   2
xllcorner     0.0
yllcorner     0.0
cellsize      1.0
NODATA_value  -999
1.0 2.0 3.0";

        let cursor = Cursor::new(bad_header);
        let result = EsriGrid::from_reader(cursor);

        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            EsriGridError::UnknownHeaderKey(_)
        ));
    }

    #[test]
    fn test_unparsed_token() {
        let bad_token = "\
ncols         2
nrows         1
xllcorner     0.0
yllcorner     0.0
cellsize      1.0
NODATA_value  -999
1.0 corrupt_data";

        let cursor = Cursor::new(bad_token);
        let result = EsriGrid::from_reader(cursor);

        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            EsriGridError::InvalidDataToken(e) if e.contains("corrupt_data")
        ));
    }
    #[test_log::test]
    fn test_dem_png_asc_equality() {
        let png_path = "../../data/avaframe/avaGar.png";
        let asc_path = "../../data/avaframe/avaGar_remeshedDEM5.00.asc";

        let png_dem = block_on(load_dem(png_path)).expect("Failed to load PNG DEM");
        let asc_dem = block_on(load_dem(asc_path)).expect("Failed to load ASC DEM");

        assert_eq!(png_dem.width, asc_dem.width);
        assert_eq!(png_dem.height, asc_dem.height);
        assert_eq!(png_dem.cell_size, asc_dem.cell_size);
        assert_eq!(png_dem.bounds, asc_dem.bounds);
        let mismatch = png_dem
            .data1d
            .iter()
            .zip(&asc_dem.data1d)
            .enumerate()
            .find(|(_, (png, asc))| png != asc && !(png.is_nan() && asc.is_nan()));
        assert!(mismatch.is_none(), "first DEM mismatch: {mismatch:?}");
    }

    #[test]
    fn test_variant_header_center_preserved() {
        let center_data = "\
ncols         2
nrows         2
xllcenter     50.0
yllcenter     50.0
cellsize      10.0
NODATA_value  -1
0.0 1.0
2.0 3.0";

        let cursor = Cursor::new(center_data);
        let grid = EsriGrid::from_reader(cursor).unwrap();

        // Assert the raw values are captured exactly as written
        assert_eq!(grid.header.xllcenter, Some(50.0));
        assert_eq!(grid.header.yllcenter, Some(50.0));
        assert_eq!(grid.header.xllcorner, None);
        assert_eq!(grid.header.yllcorner, None);
        assert_eq!(grid.header.get_xllcenter(), 50.0);
        assert_eq!(grid.header.get_yllcenter(), 50.0);

        // Assert the computed helpers handle the half-cell offset calculation dynamically
        assert_eq!(grid.header.get_xllcorner(), 45.0);
        assert_eq!(grid.header.get_yllcorner(), 45.0);
    }
    #[test]
    fn test_variant_header_corner_preserved() {
        let center_data = "\
ncols         2
nrows         2
xllcorner     50.0
yllcorner     50.0
cellsize      10.0
NODATA_value  -1
0.0 1.0
2.0 3.0";

        let cursor = Cursor::new(center_data);
        let grid = EsriGrid::from_reader(cursor).unwrap();

        // Assert the raw values are captured exactly as written
        assert_eq!(grid.header.xllcorner, Some(50.0));
        assert_eq!(grid.header.yllcorner, Some(50.0));
        assert_eq!(grid.header.xllcenter, None);
        assert_eq!(grid.header.yllcenter, None);
        assert_eq!(grid.header.get_xllcorner(), 50.0);
        assert_eq!(grid.header.get_yllcorner(), 50.0);

        // Assert the computed helpers handle the half-cell offset calculation dynamically
        assert_eq!(grid.header.get_xllcenter(), 55.0);
        assert_eq!(grid.header.get_yllcenter(), 55.0);
    }
    #[test]
    fn test_round_trip_export() {
        use std::io::Cursor;

        // Create a model layout containing standard values, a raw center coordinate, and a NaN element
        let original_header = EsriGridHeader {
            ncols: 3,
            nrows: 2,
            cellsize: 10.0,
            nodata_value: Some(-999.0),
            xllcorner: None,
            yllcorner: None,
            xllcenter: Some(100.0),
            yllcenter: Some(200.0),
        };

        let original_grid = EsriGrid {
            header: original_header,
            data: vec![1.5, f32::NAN, 3.0, 4.25, 5.0, 6.1],
        };

        // 1. Export the struct to a memory vector (Simulating writing a file)
        let mut buffer = Vec::new();
        assert!(original_grid.to_writer(&mut buffer).is_ok());

        // Convert output buffer to a string so you can inspect the format if needed
        let output_string = String::from_utf8(buffer.clone()).unwrap();
        println!("Generated File Output:\n{}", output_string);

        // 2. Parse that generated string right back into a new EsriGrid struct
        let cursor = Cursor::new(buffer);
        let parsed_grid = EsriGrid::from_reader(cursor).unwrap();

        // 3. Verify parity transformations across bounds and NaN replacement rules
        assert_eq!(parsed_grid.header.ncols, original_grid.header.ncols);
        assert_eq!(parsed_grid.header.xllcenter, Some(100.0));

        // Check cell indexing structure
        assert_eq!(parsed_grid.get(0, 0), Some(1.5));
        assert_eq!(parsed_grid.get(0, 1), Some(-999.0)); // The NaN became the specified nodata value
        assert_eq!(parsed_grid.get(0, 2), Some(3.0));
        assert_eq!(parsed_grid.get(1, 1), Some(5.0));
    }

    #[test_log::test]
    fn test_esri_dem_layer_round_trips_through_the_loaders() {
        // The north row comes first on disk.
        let file = b"ncols 2\nnrows 3\nxllcorner 100\nyllcorner 200\ncellsize 5\nNODATA_value -9999\n30 31\n20 21\n10 11\n";
        let dem = load_dem_from_bytes(file, "asc", "test.asc").unwrap();
        assert_eq!(dem.data1d[..2], [10.0, 11.0]);

        let mut written = Vec::new();
        EsriGrid::from_dem_layer(&dem, &dem.data1d)
            .unwrap()
            .to_writer(&mut written)
            .unwrap();

        let text = String::from_utf8(written.clone()).unwrap();
        let rows: Vec<&str> = text.lines().skip(6).collect();
        assert_eq!(rows, ["30 31", "20 21", "10 11"]);

        let reloaded = load_dem_from_bytes(&written, "asc", "test.asc").unwrap();
        assert_eq!(reloaded.data1d, dem.data1d);
        assert_eq!(reloaded.bounds.xmin, 100.0);
        assert_eq!(reloaded.bounds.ymin, 200.0);
        assert_eq!(reloaded.cell_size, 5.0);
        assert_eq!(
            load_release_areas_from_bytes(&written, "asc").unwrap(),
            dem.data1d
        );
    }

    #[test_log::test]
    fn test_esri_dem_layer_rejects_a_wrong_size() {
        let file =
            b"ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 5\nNODATA_value -9999\n1 2\n";
        let dem = load_dem_from_bytes(file, "asc", "test.asc").unwrap();
        assert!(matches!(
            EsriGrid::from_dem_layer(&dem, &[1.0]),
            Err(EsriGridError::DataSizeMismatch { found: 1, .. })
        ));
    }

    #[test_log::test]
    fn test_esri_header_missing_origin_errors() {
        // Header missing both xllcorner and xllcenter should error during parsing
        let bad_header = "\
ncols         2
nrows         2
cellsize      1.0
NODATA_value  -999
1.0 2.0
3.0 4.0
";

        let cursor = Cursor::new(bad_header);
        let res = EsriGrid::from_reader(cursor);
        assert!(res.is_err());
    }

    #[test]
    fn test_esri_header_helpers_expect_panic_when_no_coords() {
        // Construct header without corner or center and expect helper methods to panic
        let header = EsriGridHeader {
            ncols: 1,
            nrows: 1,
            cellsize: 1.0,
            nodata_value: None,
            xllcorner: None,
            yllcorner: None,
            xllcenter: None,
            yllcenter: None,
        };

        let res = std::panic::catch_unwind(|| header.get_xllcorner());
        assert!(res.is_err());

        let res = std::panic::catch_unwind(|| header.get_xllcenter());
        assert!(res.is_err());
    }

    #[test_log::test]
    fn test_load_tiff_as_dem() {
        let tiff_path = "../../data/vals/PAR6_Vals_Gries_dtm_10_utm32n_bil_.tif";
        let dem = load_tiff_as_dem(tiff_path).expect("Failed to load TIFF as DEM");

        // Verify DEM structure
        assert_eq!(dem.width, 1701, "Width should be 1701");
        assert_eq!(dem.height, 1145, "Height should be 1145");
        assert_eq!(
            dem.data1d.len(),
            dem.width * dem.height,
            "Data1D length should equal width * height"
        );
        assert_eq!(
            dem.data.len(),
            dem.height,
            "2D data should have height rows"
        );
        assert_eq!(
            dem.data[0].len(),
            dem.width,
            "Each row should have width columns"
        );

        // Verify coordinates
        assert_eq!(
            dem.x.len(),
            dem.width,
            "X coordinates should have width elements"
        );
        assert_eq!(
            dem.y.len(),
            dem.height,
            "Y coordinates should have height elements"
        );
        assert!(
            dem.x[0] < dem.x[dem.x.len() - 1],
            "X coordinates should be increasing"
        );
        assert!(
            dem.y[0] < dem.y[dem.y.len() - 1],
            "Y coordinates should be increasing"
        );

        // Verify bounds
        assert_eq!(dem.bounds.xmin + dem.cell_size / 2.0, dem.x[0]);
        assert_eq!(
            dem.bounds.xmax - dem.cell_size / 2.0,
            dem.x[dem.x.len() - 1]
        );
        assert_eq!(dem.bounds.ymin + dem.cell_size / 2.0, dem.y[0]);
        assert_eq!(
            dem.bounds.ymax - dem.cell_size / 2.0,
            dem.y[dem.y.len() - 1]
        );

        // Verify cell size and map factor
        assert_eq!(dem.cell_size, 10.0, "Cell size should be 10.0");
        assert_eq!(dem.map_factor, 1.0, "Map factor should be 1.0");

        // Verify minimum elevation is initialized
        assert_eq!(
            dem.minimum_elevation,
            f32::INFINITY,
            "Minimum elevation should be INFINITY initially"
        );

        // Verify that the 1D and 2D data are consistent
        for (row_idx, row) in dem.data.iter().enumerate() {
            for (col_idx, &val) in row.iter().enumerate() {
                let idx_1d = row_idx * dem.width + col_idx;
                assert_eq!(
                    val.to_bits(),
                    dem.data1d[idx_1d].to_bits(),
                    "2D data at ({}, {}) should match 1D data at index {}",
                    row_idx,
                    col_idx,
                    idx_1d
                );
            }
        }
        // the file marks no data with the GDAL tag "-9999"
        assert!(
            dem.data1d[0].is_nan(),
            "The first cell holds no data and should be NaN"
        );
        assert_eq!(
            dem.data1d[1701 * 500 + 500],
            1686.6079,
            "Elevation value in the middle of the texture should be 1686.6m"
        );
    }

    #[test_log::test]
    fn test_load_tiff_as_dem_invalid_path() {
        let invalid_path = "nonexistent/path/to/file.tif";
        let result = load_tiff_as_dem(invalid_path);

        assert!(
            result.is_err(),
            "Loading DEM from non-existent path should return error"
        );
    }
}
