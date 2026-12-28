# remi-bake

A parallel Rust baker for transferring mesh appearance to a UV atlas. It works without Blender and has an optional NumPy binding.

## Build and test

Use Rust 1.88+ and Python 3.10–3.14 in a virtual environment. Remi uses CPython 3.13.

```sh
cargo test --locked
python -m pip install .
python tests/binding.py
```

The [Rust tests](tests/bake.rs) include direct baking, material slots, occlusion and projection onto different geometry. The [binding test](tests/binding.py) is a runnable Python example.

## Python API

```python
import remi_bake
import numpy as np

maps = remi_bake.bake(
    [source], target, materials, images,
    passes=["diffuse", "roughness", "metallic", "normal", "ao"],
    texture_size=2048, auto_cage=True, padding=16, ao_samples=16,
)
rgb = np.frombuffer(maps["diffuse"], np.uint8).reshape(2048, 2048, 3)
print(maps["report"])
```

Supply one or more source dictionaries and one target. Arrays must be C-contiguous float32 except for int32 material indices. Each mesh has T triangles with three corners each. Use world coordinates throughout.

| Field | Shape | Meaning |
| --- | --- | --- |
| positions, normals | T × 3 × 3 | World positions and split shading normals |
| uvs | T × 3 × 2 | UVs, V up. Use zeros on untextured sources |
| tangents, tangent_signs | T × 3 × 3 and T × 3 | World-space tangent and bitangent handedness. Required for targets and normal-mapped sources |
| materials | T | Source triangle indices into the common material list |
| colors | T × 3 × 3 | Optional linear RGB source corner colors |

Each material dictionary accepts linear RGB `diffuse`, scalar `roughness` and `metallic`, a tangent-space `normal` texture and `normal_strength`. Defaults are gray (0.8), 0.5 roughness, zero metallic and geometric shading. Use `"vertex"` to interpolate corner colors or a tuple `(image_index, repeat, nearest, channel)` to sample an image. Set channel to 0–2 for a packed component or None for RGB and scalar luminance. False selects clamp and bilinear sampling for the two flags. Each entry in images is a pair `(H × W × 4 array, is_srgb)` with row zero at V=0. Alpha is ignored.

All selected outputs are bottom-up, row-major bytes. Diffuse is sRGB RGB8. Normals are tangent-space RGB8 with positive Y up. Scalar maps are linear 8-bit. The report counts covered texels, matches, nearest-point recoveries and misses before padding. A Python progress callback receives (phase, fraction) on the caller thread and may raise to cancel.

## Projection

- With `auto_cage=True`, identical ordered triangle positions use the target barycentrics directly. Otherwise a single BVH serves bidirectional surface queries and AO. The search radius uses sampled nearest-surface distances, capped at a quarter of the target diagonal. An aligned closest point within twice the radius can fill a missed ray near open boundaries.
- With `auto_cage=False`, rays start at `extrusion` along the target normal and travel inward for `distance` world units. Zero distance means unbounded. Misses remain neutral. Check the report before accepting a bake.
- AO uses only supplied source geometry. At 1–32 samples a 3×3 filter reduces noise. Higher counts skip filtering.
- Use one non-overlapping target UV tile and sizes up to 8192. Overlapping texels take the last triangle. Padding up to 128 texels only expands into empty UV space. Object alignment, UV creation and material graph evaluation belong to the caller.

GPL-3.0-or-later. Includes vector and binding patterns adapted from remi-splat-texture under the same license.
