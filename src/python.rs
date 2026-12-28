//! Copy owned buffers before releasing the GIL. Blender never runs on a worker thread.
use crate::*;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};

fn array<'py, T: numpy::Element>(
    d: &Bound<'py, PyDict>,
    name: &str,
    tail: &[usize],
    count: Option<usize>,
) -> PyResult<PyReadonlyArrayDyn<'py, T>> {
    let a = d
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("Missing {name}")))?
        .extract::<PyReadonlyArrayDyn<T>>()?;
    let shape = a.shape();
    if shape.is_empty()
        || &shape[1..] != tail
        || count.is_some_and(|n| shape[0] != n)
        || !a.is_c_contiguous()
    {
        return Err(PyValueError::new_err(format!(
            "Expected contiguous {name} of shape (N, {tail:?})"
        )));
    }
    Ok(a)
}
fn vectors(a: &[f32], i: usize) -> [V; 3] {
    std::array::from_fn(|k| {
        let j = 9 * i + 3 * k;
        V(a[j], a[j + 1], a[j + 2])
    })
}

fn mesh(
    d: &Bound<'_, PyDict>,
    target: bool,
    mut append: impl FnMut(Geometry, usize, [V; 3]),
) -> PyResult<()> {
    let p = array::<f32>(d, "positions", &[3, 3], None)?;
    let n = p.shape()[0];
    let normals = array::<f32>(d, "normals", &[3, 3], Some(n))?;
    let uvs = array::<f32>(d, "uvs", &[3, 2], Some(n))?;
    let has_tangents = target || d.contains("tangents")?;
    let tangents = has_tangents
        .then(|| array::<f32>(d, "tangents", &[3, 3], Some(n)))
        .transpose()?;
    let signs = has_tangents
        .then(|| array::<f32>(d, "tangent_signs", &[3], Some(n)))
        .transpose()?;
    let colors = d
        .contains("colors")?
        .then(|| array::<f32>(d, "colors", &[3, 3], Some(n)))
        .transpose()?;
    let ids = (!target)
        .then(|| array::<i32>(d, "materials", &[], Some(n)))
        .transpose()?;
    let (p, normals, uvs) = (p.as_slice()?, normals.as_slice()?, uvs.as_slice()?);
    let tangents = tangents.as_ref().map(|a| a.as_slice()).transpose()?;
    let signs = signs.as_ref().map(|a| a.as_slice()).transpose()?;
    let colors = colors.as_ref().map(|a| a.as_slice()).transpose()?;
    let ids = ids.as_ref().map(|a| a.as_slice()).transpose()?;
    for i in 0..n {
        let geometry = Geometry {
            positions: vectors(p, i),
            normals: vectors(normals, i),
            uvs: std::array::from_fn(|k| [uvs[6 * i + 2 * k], uvs[6 * i + 2 * k + 1]]),
            tangents: tangents.map_or([V::default(); 3], |a| vectors(a, i)),
            signs: signs.map_or([1.; 3], |a| std::array::from_fn(|k| a[3 * i + k])),
        };
        append(
            geometry,
            ids.map_or(0, |a| a[i] as usize),
            colors.map_or([V::default(); 3], |a| vectors(a, i)),
        );
    }
    Ok(())
}

fn texture(a: &Bound<'_, PyAny>) -> PyResult<Texture> {
    let (image, repeat, nearest, channel) = a.extract::<(usize, bool, bool, Option<usize>)>()?;
    Ok(Texture {
        image,
        repeat,
        nearest,
        channel,
    })
}
fn material(d: &Bound<'_, PyDict>) -> PyResult<Material> {
    let mut m = Material::default();
    for (name, slot) in [
        ("diffuse", &mut m.diffuse),
        ("roughness", &mut m.roughness),
        ("metallic", &mut m.metallic),
    ] {
        if let Some(value) = d.get_item(name)? {
            *slot = if let Ok(v) = value.extract::<f32>() {
                Input::Constant(V::splat(v))
            } else if let Ok((r, g, b)) = value.extract::<(f32, f32, f32)>() {
                Input::Constant(V(r, g, b))
            } else if value.eq("vertex")? {
                Input::VertexColor
            } else {
                Input::Texture(texture(&value)?)
            };
        }
    }
    if let Some(value) = d.get_item("normal")? {
        m.normal = Some(texture(&value)?);
    }
    if let Some(value) = d.get_item("normal_strength")? {
        m.normal_strength = value.extract()?;
    }
    Ok(m)
}
fn image(a: &Bound<'_, PyAny>) -> PyResult<Image> {
    let (pixels, srgb) = a.extract::<(PyReadonlyArrayDyn<f32>, bool)>()?;
    let [height, width, 4] = *pixels.shape() else {
        return Err(PyValueError::new_err("Expected H x W x 4 image"));
    };
    let decode = |x: f32| {
        if !srgb {
            x
        } else if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let pixels = pixels
        .as_slice()?
        .chunks_exact(4)
        .map(|p| V(decode(p[0]), decode(p[1]), decode(p[2])))
        .collect();
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[pyfunction(name="bake",signature=(sources,target,materials,images,*,texture_size=2048,auto_cage=false,extrusion=0.1,distance=0.,padding=16,ao_samples=16,passes=None,progress=None))]
#[allow(clippy::too_many_arguments)]
fn py_bake<'py>(
    py: Python<'py>,
    sources: &Bound<'py, PyList>,
    target: &Bound<'py, PyDict>,
    materials: &Bound<'py, PyList>,
    images: &Bound<'py, PyList>,
    texture_size: usize,
    auto_cage: bool,
    extrusion: f32,
    distance: f32,
    padding: usize,
    ao_samples: usize,
    passes: Option<Vec<String>>,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let passes = passes.unwrap_or_else(|| {
        ["diffuse", "normal", "roughness", "ao"]
            .map(String::from)
            .to_vec()
    });
    let has = |name: &str| passes.iter().any(|k| k == name);
    if passes.is_empty()
        || passes.iter().any(|k| {
            !matches!(
                k.as_str(),
                "diffuse" | "normal" | "roughness" | "ao" | "metallic"
            )
        })
        || (has("ao") && ao_samples == 0)
    {
        return Err(PyValueError::new_err("Invalid passes or AO samples"));
    }
    let settings = Settings {
        size: texture_size,
        auto_cage,
        extrusion,
        distance,
        padding,
        ao_samples: if has("ao") { ao_samples } else { 0 },
        diffuse: has("diffuse"),
        normal: has("normal"),
        roughness: has("roughness"),
        metallic: has("metallic"),
    };
    let materials = materials
        .iter()
        .map(|v| material(v.cast::<PyDict>()?))
        .collect::<PyResult<Vec<_>>>()?;
    let images = images
        .iter()
        .map(|v| image(&v))
        .collect::<PyResult<Vec<_>>>()?;
    let mut src = Vec::new();
    for item in sources.iter() {
        let d = item.cast::<PyDict>()?;
        let start = src.len();
        mesh(d, false, |geometry, material, colors| {
            src.push(Source {
                geometry,
                material,
                colors,
            })
        })?;
        let tangents = d.contains("tangents")?;
        let colors = d.contains("colors")?;
        for tri in &src[start..] {
            let Some(m) = materials.get(tri.material) else {
                return Err(PyValueError::new_err("Invalid material index"));
            };
            if !tangents && m.normal.is_some() {
                return Err(PyValueError::new_err("Normal map needs source tangents"));
            }
            if !colors
                && [m.diffuse, m.roughness, m.metallic]
                    .iter()
                    .any(|v| matches!(v, Input::VertexColor))
            {
                return Err(PyValueError::new_err("Missing vertex colors"));
            }
        }
    }
    let mut dst = Vec::new();
    mesh(target, true, |geometry, _, _| dst.push(geometry))?;
    let mut interrupted = None;
    let maps = py.detach(|| {
        bake(&src, &dst, &materials, &images, settings, |phase, value| {
            if let Some(callback) = &progress {
                if let Err(e) = Python::attach(|py| callback.call1(py, (phase, value))) {
                    interrupted = Some(e);
                    return Err("Bake cancelled".into());
                }
            }
            Ok(())
        })
    });
    if let Some(e) = interrupted {
        return Err(e);
    }
    let maps = maps.map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    for name in passes {
        let channels = if matches!(name.as_str(), "diffuse" | "normal") {
            3
        } else {
            1
        };
        let raw = PyBytes::new_with(py, maps.pixels.len() * channels, |buffer| {
            for (p, chunk) in maps.pixels.iter().zip(buffer.chunks_exact_mut(channels)) {
                match name.as_str() {
                    "diffuse" => chunk.copy_from_slice(&p.diffuse),
                    "normal" => chunk.copy_from_slice(&p.normal),
                    "roughness" => chunk[0] = p.roughness,
                    "metallic" => chunk[0] = p.metallic,
                    _ => chunk[0] = p.ao,
                }
            }
            Ok(())
        })?;
        out.set_item(name, raw)?;
    }
    let report = PyDict::new(py);
    report.set_item("backend", "remi-bake")?;
    report.set_item("version", env!("CARGO_PKG_VERSION"))?;
    report.set_item("source_triangles", src.len())?;
    report.set_item("target_triangles", dst.len())?;
    report.set_item("texture_size", texture_size)?;
    report.set_item("covered_texels", maps.covered)?;
    report.set_item("hits", maps.hits)?;
    report.set_item("misses", maps.covered - maps.hits)?;
    report.set_item("ao_samples", settings.ao_samples)?;
    report.set_item("nearest_hits", maps.nearest_hits)?;
    report.set_item("direct", maps.direct)?;
    report.set_item("auto_cage", auto_cage)?;
    report.set_item("extrusion", maps.extrusion)?;
    report.set_item("distance", maps.distance)?;
    out.set_item("report", report)?;
    Ok(out)
}

#[pymodule]
fn remi_bake(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(py_bake, m)?)
}
