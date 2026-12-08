# Standalone ray tracer

A CPU ray tracer in one Python file, based on the fragment-shader ray tracer from
the guided activity "Ray tracing, step by step" (UC Computer Graphics). It runs as
an ordinary program instead of a WebGL shader and writes a PNG.

![Render](render.png)

## Run it

```
pip install -r requirements.txt
python raytracer.py --show
```

This writes `render.png` (640 x 480) and opens it.

| Option | Meaning | Default |
| --- | --- | --- |
| `--width`, `--height` | image size in pixels | 640, 480 |
| `--samples` | anti-aliasing: samples x samples rays per pixel | 2 |
| `--depth` | how many times a ray may bounce | 5 |
| `--activity-scene` | only the activity's sphere, ground and triangle | off |
| `--out` | output file | `render.png` |
| `--show` | open the image in the default viewer | off |

`python raytracer.py --activity-scene --depth 1 --out render-activity-scene.png`
reproduces the activity's own scene:

![The activity's scene](render-activity-scene.png)

## How it works

The shader runs `main()` once per pixel on the GPU. Here every function works on
all rays at once as NumPy arrays, so "for each pixel" is an array operation.

| Function | Topic in the activity |
| --- | --- |
| `camera_rays` | 2. Camera and projection plane: the frame u, v, w and one ray per pixel |
| `hit_sphere` | 3. Ray-sphere: the quadratic, first root in range |
| `hit_plane` | 4. Ray-plane: t = n.(q - p) / n.d |
| `hit_triangle` | 5. Ray-triangle: plane hit, then three edge tests |
| `trace_scene` | 6. Closest hit: each test uses tMax = best t so far |
| `shade` | 7-8. Ambient + diffuse + specular, with a shadow ray to a point light |
| `render` | 9. Reflection as a loop with a running weight |


## Added beyond the activity

- Anti-aliasing: several rays per pixel, averaged.
- The scene is lists of objects, so it can hold any number of spheres and triangles.
- Two more spheres, one of them a mirror, so reflections show other reflections.
