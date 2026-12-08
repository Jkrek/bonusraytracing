#!/usr/bin/env python3
"""
Standalone ray tracer
=====================

A CPU port of the fragment-shader ray tracer built in the guided activity
"Ray tracing, step by step" (topics 1-9), written as an ordinary program
instead of a WebGL shader, and then extended.

The shader runs main() once per pixel on the GPU. Here every function works
on N rays at once (NumPy arrays of shape (N, 3)), so "for each pixel" is one
array operation instead of a loop. The math is the same, function for function:

    camera_rays   <- cameraRay     one ray per pixel, from the camera frame u, v, w
    hit_sphere    <- hitSphere     quadratic A t^2 + B t + C = 0, first root in range
    hit_plane     <- hitPlane      t = n.(q - p) / n.d
    hit_triangle  <- hitTriangle   plane hit, then three edge tests
    trace_scene   <- traceScene    closest hit: each test uses tMax = best t so far
    shade         <- shade         ambient + diffuse + Blinn-Phong specular, shadow rays
    render        <- main          reflection as a loop with a running weight

Added beyond the activity:
  - a scene made of lists of objects (any number of spheres and triangles)
  - several colored lights, each with a size, which gives soft shadows
  - a mirror-polished floor, so the ground reflects the scene
  - crystals built from triangles (octahedra)
  - a dusk sky with a low sun, and distance fog toward the horizon
  - anti-aliasing (several rays per pixel) and filmic tone mapping

Usage
-----
    pip install numpy pillow
    python raytracer.py                  # the showcase scene -> render.png (1280 x 720)
    python raytracer.py --show           # also open the image in a viewer
    python raytracer.py --width 1920 --height 1080 --samples 4
    python raytracer.py --activity-scene --width 640 --height 480 --samples 2 --depth 1
                                         # exactly the activity's scene
"""

import argparse
import colorsys
import math
import time

import numpy as np
from PIL import Image

T_FAR = 1.0e30      # tMax with no real limit
EPSILON = 1.0e-3    # a tiny step off a surface (avoids shadow acne)
SPECULAR = 0.5      # how bright the highlight is
UP = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------------
# Small vector helpers. Arrays hold one vector per row: shape (N, 3).
# ---------------------------------------------------------------------
def dot(a, b):
    """Row-wise dot product, shape (N,)."""
    return np.sum(a * b, axis=-1)


def normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def mix(a, b, k):
    """GLSL's mix: a where k = 0, b where k = 1. k has shape (N,)."""
    return a + (b - a) * k[:, None]


def smoothstep(lo, hi, x):
    k = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return k * k * (3.0 - 2.0 * k)


def ray_at(origin, direction, t):
    """The point x(t) = origin + t * direction, for every ray."""
    return origin + t[:, None] * direction


# ---------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------
class Sphere:
    def __init__(self, center, radius, color, mirror=0.0):
        self.center = np.array(center, dtype=float)
        self.radius = float(radius)
        self.color = np.array(color, dtype=float)
        self.mirror = float(mirror)   # 0 = not a mirror, 1 = a perfect mirror


class Triangle:
    def __init__(self, a, b, c, color, mirror=0.0):
        self.a = np.array(a, dtype=float)
        self.b = np.array(b, dtype=float)
        self.c = np.array(c, dtype=float)
        self.color = np.array(color, dtype=float)
        self.mirror = float(mirror)


class Light:
    """A point light. With size > 0 it is a small ball, which makes soft shadows."""
    def __init__(self, pos, color=(1.0, 1.0, 1.0), size=0.0):
        self.pos = np.array(pos, dtype=float)
        self.color = np.array(color, dtype=float)
        self.size = float(size)


def octahedron(center, radius, height, color, mirror, turn=0.0):
    """A crystal: eight triangles around a square middle, with a top and a bottom tip."""
    c = np.array(center, dtype=float)
    ring = [c + radius * np.array([math.cos(turn + k * math.pi / 2), 0.0, math.sin(turn + k * math.pi / 2)])
            for k in range(4)]
    top, bottom = c + np.array([0.0, height, 0.0]), c - np.array([0.0, height, 0.0])
    tris = []
    for k in range(4):
        p, q = ring[k], ring[(k + 1) % 4]
        tris.append(Triangle(p, q, top, color, mirror))
        tris.append(Triangle(q, p, bottom, color, mirror))
    return tris


class Scene:
    """The activity's scene: one mirror sphere, the ground, one triangle, one light."""
    def __init__(self):
        # The camera.
        self.eye = np.array([0.0, 0.3, 0.0])
        self.target = np.array([0.0, 0.0, -4.0])
        self.fov_y = math.radians(50.0)
        # The ground: the plane through q with normal n, with a checkerboard.
        self.plane_point = np.array([0.0, -1.0, 0.0])
        self.plane_normal = UP
        self.plane_mirror = 0.0
        self.checker_colors = (np.full(3, 0.85), np.full(3, 0.35))
        # Light.
        self.ambient = 0.2                      # how much light reaches everything
        self.lights = [Light([0.0, 4.4, -3.6])]
        self.shininess = 32.0
        # Objects.
        self.spheres = [Sphere([0, 0, -4], 1.0, [0.90, 0.35, 0.25], mirror=0.6)]
        self.triangles = [Triangle([-2.5, -1, -7], [2.5, -1, -7], [0, 2.2, -7], [0.35, 0.75, 0.45])]
        # Sky, fog and the final color step.
        self.sky = "day"
        self.fog = 0.0                          # 0 = no fog
        self.fog_color = np.zeros(3)
        self.tone_map = False


class ShowcaseScene(Scene):
    """Dusk: a chrome sphere in a ring of colored spheres, on a polished floor."""
    def __init__(self):
        super().__init__()
        self.eye = np.array([0.0, 1.15, 3.4])
        self.target = np.array([0.0, 0.05, -4.5])
        self.fov_y = math.radians(42.0)

        self.plane_mirror = 0.35
        self.checker_colors = (np.array([0.42, 0.40, 0.45]), np.array([0.012, 0.012, 0.02]))

        self.ambient = 0.03
        self.shininess = 90.0
        self.lights = [
            Light([3.5, 6.0, 1.0], [0.95, 0.70, 0.45], size=0.3),     # warm key light
            Light([-5.0, 3.5, -1.5], [0.28, 0.10, 0.60], size=0.3),   # violet fill
            Light([0.5, 3.0, -10.5], [0.05, 0.35, 0.50], size=0.3),   # teal light from behind
        ]

        # The big chrome sphere, and a ring of colored spheres around it.
        center = np.array([0.0, 0.25, -4.5])
        self.spheres = [Sphere(center, 1.25, [0.92, 0.93, 0.96], mirror=0.88)]
        count, ring_radius, r = 10, 2.75, 0.42
        for k in range(count):
            angle = 2.0 * math.pi * (k + 0.5) / count
            pos = [center[0] + ring_radius * math.cos(angle), -1.0 + r, center[2] + ring_radius * math.sin(angle)]
            color = np.array(colorsys.hsv_to_rgb(k / count, 0.85, 1.0)) ** 2.2   # screen color -> light
            self.spheres.append(Sphere(pos, r, color, mirror=0.30))

        # Crystals made of triangles, standing behind the ring.
        self.triangles = []
        self.triangles += octahedron([-4.3, 0.55, -7.6], 0.95, 1.55, [0.02, 0.70, 0.32], mirror=0.45, turn=0.5)
        self.triangles += octahedron([4.3, 0.55, -7.6], 0.95, 1.55, [0.50, 0.06, 0.90], mirror=0.45, turn=0.3)
        self.triangles += octahedron([0.0, 1.6, -10.5], 1.3, 2.6, [0.90, 0.25, 0.03], mirror=0.40, turn=0.8)

        self.sky = "dusk"
        self.fog = 0.007
        self.fog_color = np.array([0.30, 0.07, 0.08])
        self.tone_map = True


SUN_DIR = np.array([0.12, 0.10, -1.0]) / np.linalg.norm([0.12, 0.10, -1.0])


def background(scene, direction):
    """What a ray that hits nothing sees."""
    y = direction[:, 1]
    if scene.sky == "day":
        # A sky, lighter near the horizon.
        k = 0.5 * (y + 1.0)                     # 0 straight down, 1 straight up
        return mix(np.array([0.85, 0.90, 1.00]), np.array([0.35, 0.55, 0.90]), k)

    # Dusk: orange at the horizon, through magenta, to deep blue overhead.
    horizon, middle, top = np.array([1.00, 0.26, 0.05]), np.array([0.22, 0.04, 0.20]), np.array([0.004, 0.008, 0.05])
    color = mix(np.broadcast_to(horizon, direction.shape), middle, smoothstep(0.0, 0.16, y))
    color = mix(color, top, smoothstep(0.08, 0.45, y))
    # A low sun: a wide glow and a small bright disk.
    toward_sun = np.maximum(dot(direction, SUN_DIR), 0.0)
    glow = 0.35 * toward_sun ** 40 + 12.0 * toward_sun ** 2500
    return color + glow[:, None] * np.array([1.0, 0.62, 0.30])


def checker(scene, x):
    """A checkerboard on the ground, from the hit point's x and z."""
    k = np.mod(np.floor(x[:, 0]) + np.floor(x[:, 2]), 2.0)   # 0 or 1, alternating
    light, dark = scene.checker_colors
    return mix(np.broadcast_to(light, x.shape), dark, k)


# ---------------------------------------------------------------------
# Topic 2: the camera. One ray through the center of each sample.
# ---------------------------------------------------------------------
def camera_rays(scene, width, height, samples, row0, row1):
    """Rays for image rows row0 <= j < row1 (row 0 at the bottom)."""
    # The camera's frame: three unit vectors at right angles.
    w = normalize(scene.eye - scene.target)   # backward: the camera looks along -w
    u = normalize(np.cross(UP, w))            # right
    v = np.cross(w, u)                        # up (already unit length)

    # The projection plane, at distance 1 in front of the eye.
    plane_h = 2.0 * math.tan(scene.fov_y / 2.0)
    plane_w = plane_h * width / height

    # samples x samples sub-pixel positions per pixel (anti-aliasing).
    # With samples = 1 this is the pixel center (i + 0.5, j + 0.5).
    sub = (np.arange(samples) + 0.5) / samples
    px = (np.arange(width)[:, None] + sub[None, :]).ravel()
    py = (np.arange(row0, row1)[:, None] + sub[None, :]).ravel()
    px, py = np.meshgrid(px, py)

    # How far right (a) and up (b) of the plane's center each sample is.
    a = (px.ravel() / width - 0.5) * plane_w
    b = (py.ravel() / height - 0.5) * plane_h

    # The sample's point s on the plane, and the ray through it.
    s = scene.eye + a[:, None] * u + b[:, None] * v - w
    direction = normalize(s - scene.eye)
    origin = np.broadcast_to(scene.eye, direction.shape)
    return origin, direction


# ---------------------------------------------------------------------
# Topics 3-5: intersections. Each returns t per ray, or inf for no hit
# with t_min < t < t_max.
# ---------------------------------------------------------------------
def hit_sphere(origin, direction, center, radius, t_min, t_max):
    # Put x(t) into dot(x - c, x - c) = r^2 to get A t^2 + B t + C = 0.
    o = origin - center
    A = dot(direction, direction)
    B = 2.0 * dot(direction, o)
    C = dot(o, o) - radius * radius

    # The discriminant: < 0 no hit, = 0 one hit, > 0 two hits.
    disc = B * B - 4.0 * A * C
    sq = np.sqrt(np.maximum(disc, 0.0))
    t1 = (-B - sq) / (2.0 * A)     # where the ray enters
    t2 = (-B + sq) / (2.0 * A)     # where it leaves

    # The first root in range is the hit the ray sees.
    ok1 = (disc >= 0.0) & (t1 > t_min) & (t1 < t_max)
    ok2 = (disc >= 0.0) & (t2 > t_min) & (t2 < t_max)
    return np.where(ok1, t1, np.where(ok2, t2, np.inf))


def hit_plane(origin, direction, q, n, t_min, t_max):
    denom = dot(direction, n)                       # dot(n, d)
    parallel = np.abs(denom) < 1.0e-6               # parallel: no hit
    safe = np.where(parallel, 1.0, denom)
    t = dot(q - origin, n) / safe                   # t = dot(n, q - p) / dot(n, d)
    ok = ~parallel & (t > t_min) & (t < t_max)
    return np.where(ok, t, np.inf)


def hit_triangle(origin, direction, a, b, c, t_min, t_max):
    n = np.cross(b - a, c - a)                      # the triangle's normal (not unit)

    # Step 1: hit the triangle's plane (through A, with normal n).
    t = hit_plane(origin, direction, a, n, t_min, t_max)
    x = ray_at(origin, direction, np.where(np.isfinite(t), t, 0.0))

    # Step 2: the edge tests. x is inside if it is on the inner side of
    # every edge: the cross product points the same way as n.
    inside = np.isfinite(t)
    inside &= dot(np.cross(b - a, x - a), n) >= 0.0   # edge AB
    inside &= dot(np.cross(c - b, x - b), n) >= 0.0   # edge BC
    inside &= dot(np.cross(a - c, x - c), n) >= 0.0   # edge CA
    return np.where(inside, t, np.inf)


# ---------------------------------------------------------------------
# Topic 6: the closest hit.
# ---------------------------------------------------------------------
def trace_scene(scene, origin, direction):
    """Test every object and keep the closest hit.

    Returns (t, color, normal, mirror); t is inf where the ray hits nothing.
    Each test only accepts hits closer than the closest so far: tMax = best t.
    """
    n_rays = origin.shape[0]
    best_t = np.full(n_rays, T_FAR)
    color = np.zeros((n_rays, 3))
    normal = np.zeros((n_rays, 3))
    mirror = np.zeros(n_rays)

    for s in scene.spheres:
        t = hit_sphere(origin, direction, s.center, s.radius, 0.0, best_t)
        m = np.isfinite(t)
        if m.any():
            best_t[m] = t[m]
            color[m] = s.color
            # |x - c| = r, so dividing by r gives a unit normal.
            normal[m] = (ray_at(origin[m], direction[m], t[m]) - s.center) / s.radius
            mirror[m] = s.mirror

    t = hit_plane(origin, direction, scene.plane_point, scene.plane_normal, 0.0, best_t)
    m = np.isfinite(t)
    if m.any():
        best_t[m] = t[m]
        color[m] = checker(scene, ray_at(origin[m], direction[m], t[m]))
        normal[m] = scene.plane_normal
        mirror[m] = scene.plane_mirror

    for tri in scene.triangles:
        t = hit_triangle(origin, direction, tri.a, tri.b, tri.c, 0.0, best_t)
        m = np.isfinite(t)
        if m.any():
            best_t[m] = t[m]
            color[m] = tri.color
            normal[m] = normalize(np.cross(tri.b - tri.a, tri.c - tri.a))
            mirror[m] = tri.mirror

    # Turn the normal to face the ray: toward the side the ray came from.
    flip = dot(normal, direction) > 0.0
    normal[flip] = -normal[flip]

    best_t[best_t >= T_FAR] = np.inf
    return best_t, color, normal, mirror


# ---------------------------------------------------------------------
# Topics 7-8: shading, with one shadow ray per light.
# ---------------------------------------------------------------------
def shade(scene, direction, x, color, n, rng):
    """The color at hit points x (normals n, unit, facing the ray)."""
    result = scene.ambient * color
    v = -direction                                       # unit, toward the eye

    for light in scene.lights:
        # A light with a size: each ray aims at a random point of the ball.
        # Near a shadow's edge only some rays of a pixel reach the light, so
        # the edge comes out soft once the pixel's rays are averaged.
        target = light.pos
        if light.size > 0.0:
            target = light.pos + light.size * normalize(rng.normal(size=x.shape)) * rng.random((x.shape[0], 1)) ** (1 / 3)

        to_light = target - x
        light_dist = np.linalg.norm(to_light, axis=-1)   # how far away the light is
        l = to_light / light_dist[:, None]               # unit, toward the light
        diffuse = np.maximum(dot(n, l), 0.0)

        # The shadow ray: from x toward the light, started a tiny step off
        # the surface. Only a hit CLOSER than the light blocks it.
        blocker_t, _, _, _ = trace_scene(scene, x + EPSILON * n, l)
        lit = (diffuse > 0.0) & ~(blocker_t < light_dist)

        h = normalize(l + v)                             # the half vector
        specular = np.power(np.maximum(dot(n, h), 0.0), scene.shininess)
        direct = (diffuse[:, None] * color + SPECULAR * specular[:, None]) * light.color
        result = result + np.where(lit[:, None], direct, 0.0)
    return result


# ---------------------------------------------------------------------
# Topic 9: reflection, as a loop with a running weight.
# ---------------------------------------------------------------------
def reflect_dir(d, n):
    """The mirror direction: d with its part along n turned around."""
    return d - 2.0 * dot(d, n)[:, None] * n


def trace_rays(scene, origin, direction, max_depth, rng):
    """The color each ray sees."""
    n_rays = origin.shape[0]
    color = np.zeros((n_rays, 3))
    weight = np.ones(n_rays)             # how much the current ray still counts
    alive = np.arange(n_rays)            # which samples are still being followed

    for bounce in range(max_depth + 1):
        t, hit_color, n, mirror = trace_scene(scene, origin, direction)
        hit = np.isfinite(t)

        # The sky: done.
        miss = ~hit
        color[alive[miss]] += weight[miss, None] * background(scene, direction[miss])

        # Keep only the rays that hit something.
        alive, weight = alive[hit], weight[hit]
        origin, direction = origin[hit], direction[hit]
        t, hit_color, n, mirror = t[hit], hit_color[hit], n[hit], mirror[hit]
        if alive.size == 0:
            break

        # Fog: the farther the hit, the more of the fog's color replaces it.
        if scene.fog > 0.0:
            fog = 1.0 - np.exp(-scene.fog * t)
            color[alive] += (weight * fog)[:, None] * scene.fog_color
            weight = weight * (1.0 - fog)

        # The surface's own light, for the part that is not mirror.
        x = ray_at(origin, direction, t)
        color[alive] += (weight * (1.0 - mirror))[:, None] * shade(scene, direction, x, hit_color, n, rng)

        # Stop at a surface that is not a mirror, or at the depth limit.
        if bounce == max_depth:
            break
        go_on = mirror > 0.0
        if not go_on.any():
            break

        # Follow the reflected ray. What it sees counts mirror times as much.
        alive = alive[go_on]
        weight = weight[go_on] * mirror[go_on]
        n = n[go_on]
        direction = reflect_dir(direction[go_on], n)
        origin = x[go_on] + EPSILON * n
    return color


def tone_map(color):
    """Filmic curve (ACES fit by K. Narkowicz), then gamma for the screen."""
    c = color * 0.9
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    return np.clip(c, 0.0, 1.0) ** (1.0 / 2.2)


def render(scene, width, height, samples, max_depth, progress=None):
    rng = np.random.default_rng(7)
    image = np.zeros((height, width, 3))
    n_rays = 0
    # A band of rows at a time, to keep the arrays a reasonable size.
    band = max(1, 400_000 // (width * samples * samples))
    for row0 in range(0, height, band):
        row1 = min(height, row0 + band)
        origin, direction = camera_rays(scene, width, height, samples, row0, row1)
        n_rays += origin.shape[0]
        color = trace_rays(scene, origin, direction, max_depth, rng)
        # Average the samples of each pixel.
        image[row0:row1] = color.reshape(row1 - row0, samples, width, samples, 3).mean(axis=(1, 3))
        if progress:
            progress(row1 / height)

    image = tone_map(image) if scene.tone_map else np.clip(image, 0.0, 1.0)
    image = np.flipud(image)             # row 0 is the bottom of the picture
    return (image * 255.0 + 0.5).astype(np.uint8), n_rays


def main():
    ap = argparse.ArgumentParser(description="Standalone ray tracer: spheres, plane, triangles, soft shadows, reflection.")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=3, help="anti-aliasing: samples x samples rays per pixel")
    ap.add_argument("--depth", type=int, default=6, help="how many times a ray may bounce")
    ap.add_argument("--activity-scene", action="store_true", help="the activity's sphere, ground and triangle")
    ap.add_argument("--out", default="render.png")
    ap.add_argument("--show", action="store_true", help="open the image in the default viewer")
    args = ap.parse_args()

    scene = Scene() if args.activity_scene else ShowcaseScene()
    start = time.time()
    pixels, n_rays = render(scene, args.width, args.height, args.samples, args.depth,
                            progress=lambda f: print(f"\rrendering {100 * f:5.1f}%", end="", flush=True))
    elapsed = time.time() - start

    image = Image.fromarray(pixels, "RGB")
    image.save(args.out)
    print(f"\r{args.width} x {args.height}, {n_rays:,} camera rays, max depth {args.depth}: "
          f"{elapsed:.1f} s -> {args.out}")
    if args.show:
        image.show()


if __name__ == "__main__":
    main()
