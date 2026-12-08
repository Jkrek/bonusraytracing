#!/usr/bin/env python3
"""
Standalone ray tracer
=====================

A CPU port of the fragment-shader ray tracer built in the guided activity
"Ray tracing, step by step" (topics 1-9), written as an ordinary program
instead of a WebGL shader.

The shader runs main() once per pixel on the GPU. Here every function works
on N rays at once (NumPy arrays of shape (N, 3)), so "for each pixel" is one
array operation instead of a loop. The math is the same, function for function:

    camera_rays   <- cameraRay     one ray per pixel, from the camera frame u, v, w
    hit_sphere    <- hitSphere     quadratic A t^2 + B t + C = 0, first root in range
    hit_plane     <- hitPlane      t = n.(q - p) / n.d
    hit_triangle  <- hitTriangle   plane hit, then three edge tests
    trace_scene   <- traceScene    closest hit: each test uses tMax = best t so far
    shade         <- shade         ambient + diffuse + Blinn-Phong specular, shadow ray
    render        <- main          reflection as a loop with a running weight

Added beyond the activity: anti-aliasing (several rays per pixel), a scene
described as lists of objects (any number of spheres and triangles), and a
second, smaller mirror sphere so that mirrors can see each other.

Usage
-----
    pip install numpy pillow
    python raytracer.py                       # writes render.png (640 x 480)
    python raytracer.py --width 1280 --height 960 --samples 3 --depth 5
    python raytracer.py --activity-scene      # exactly the activity's scene
    python raytracer.py --show                # also open the image in a viewer
"""

import argparse
import math
import time

import numpy as np
from PIL import Image

T_FAR = 1.0e30      # tMax with no real limit
EPSILON = 1.0e-3    # a tiny step off a surface (avoids shadow acne)
AMBIENT = 0.2       # how much light reaches everything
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


class Scene:
    def __init__(self, activity_scene=False):
        # The camera.
        self.eye = np.array([0.0, 0.3, 0.0])
        self.target = np.array([0.0, 0.0, -4.0])
        self.fov_y = math.radians(50.0)
        # The ground: the plane through q with normal n, with a checkerboard.
        self.plane_point = np.array([0.0, -1.0, 0.0])
        self.plane_normal = UP
        # A point light, like a lamp.
        self.light_pos = np.array([0.0, 4.4, -3.6])
        self.shininess = 32.0
        # The activity's objects: a mirror sphere and an upright triangle.
        self.spheres = [Sphere([0, 0, -4], 1.0, [0.90, 0.35, 0.25], mirror=0.6)]
        self.triangles = [Triangle([-2.5, -1, -7], [2.5, -1, -7], [0, 2.2, -7],
                                   [0.35, 0.75, 0.45])]
        if not activity_scene:
            # My additions: two more spheres, so mirrors reflect each other.
            self.spheres.append(Sphere([-1.9, -0.45, -3.1], 0.55, [0.25, 0.45, 0.90], mirror=0.5))
            self.spheres.append(Sphere([1.7, -0.6, -2.7], 0.40, [0.95, 0.80, 0.25]))
            self.light_pos = np.array([1.5, 4.4, -2.0])


def background(direction):
    """What a ray that hits nothing sees: a sky, lighter near the horizon."""
    k = 0.5 * (direction[:, 1] + 1.0)             # 0 straight down, 1 straight up
    low, high = np.array([0.85, 0.90, 1.00]), np.array([0.35, 0.55, 0.90])
    return low + (high - low) * k[:, None]


def checker(x):
    """A checkerboard on the ground, from the hit point's x and z."""
    k = np.mod(np.floor(x[:, 0]) + np.floor(x[:, 2]), 2.0)   # 0 or 1, alternating
    return (0.85 + (0.35 - 0.85) * k)[:, None] * np.ones(3)


# ---------------------------------------------------------------------
# Topic 2: the camera. One ray through the center of each sample.
# ---------------------------------------------------------------------
def camera_rays(scene, width, height, samples):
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
    px = (np.arange(width)[:, None] + sub[None, :]).ravel()      # W * samples
    py = (np.arange(height)[:, None] + sub[None, :]).ravel()     # H * samples
    px, py = np.meshgrid(px, py)                                 # row 0 at the bottom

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
        color[m] = checker(ray_at(origin[m], direction[m], t[m]))
        normal[m] = scene.plane_normal
        mirror[m] = 0.0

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
# Topics 7-8: shading with a point light and a shadow ray.
# ---------------------------------------------------------------------
def shade(scene, direction, x, color, n):
    """The color at hit points x (normals n, unit, facing the ray)."""
    to_light = scene.light_pos - x
    light_dist = np.linalg.norm(to_light, axis=-1)   # how far away the light is
    l = to_light / light_dist[:, None]               # unit, toward the light

    ambient = AMBIENT * color
    diffuse = np.maximum(dot(n, l), 0.0)

    # The shadow ray: from x toward the light, started a tiny step off the
    # surface. Only a hit CLOSER than the light blocks it.
    blocker_t, _, _, _ = trace_scene(scene, x + EPSILON * n, l)
    lit = (diffuse > 0.0) & ~(blocker_t < light_dist)

    v = -direction                                   # unit, toward the eye
    h = normalize(l + v)                             # the half vector
    specular = np.power(np.maximum(dot(n, h), 0.0), scene.shininess)

    direct = diffuse[:, None] * color + SPECULAR * specular[:, None]   # white highlight
    return ambient + np.where(lit[:, None], direct, 0.0)


# ---------------------------------------------------------------------
# Topic 9: reflection, as a loop with a running weight.
# ---------------------------------------------------------------------
def reflect_dir(d, n):
    """The mirror direction: d with its part along n turned around."""
    return d - 2.0 * dot(d, n)[:, None] * n


def render(scene, width=640, height=480, samples=2, max_depth=5):
    origin, direction = camera_rays(scene, width, height, samples)
    n_rays = origin.shape[0]

    color = np.zeros((n_rays, 3))
    weight = np.ones(n_rays)             # how much the current ray still counts
    alive = np.arange(n_rays)            # which samples are still being followed

    for bounce in range(max_depth + 1):
        t, hit_color, n, mirror = trace_scene(scene, origin, direction)
        hit = np.isfinite(t)

        # The sky: done.
        miss = ~hit
        color[alive[miss]] += weight[miss, None] * background(direction[miss])

        # Keep only the rays that hit something.
        alive, weight = alive[hit], weight[hit]
        origin, direction = origin[hit], direction[hit]
        t, hit_color, n, mirror = t[hit], hit_color[hit], n[hit], mirror[hit]
        if alive.size == 0:
            break

        # The surface's own light, for the part that is not mirror.
        x = ray_at(origin, direction, t)
        color[alive] += (weight * (1.0 - mirror))[:, None] * shade(scene, direction, x, hit_color, n)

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

    # Average the samples of each pixel, and put row 0 at the bottom.
    s = samples
    img = color.reshape(height, s, width, s, 3).mean(axis=(1, 3))
    img = np.flipud(img)
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), n_rays


def main():
    ap = argparse.ArgumentParser(description="Standalone ray tracer (sphere, plane, triangle, shadows, reflection).")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--samples", type=int, default=2, help="anti-aliasing: samples x samples rays per pixel")
    ap.add_argument("--depth", type=int, default=5, help="how many times a ray may bounce")
    ap.add_argument("--activity-scene", action="store_true", help="only the activity's sphere, ground and triangle")
    ap.add_argument("--out", default="render.png")
    ap.add_argument("--show", action="store_true", help="open the image in the default viewer")
    args = ap.parse_args()

    scene = Scene(activity_scene=args.activity_scene)
    start = time.time()
    pixels, n_rays = render(scene, args.width, args.height, args.samples, args.depth)
    elapsed = time.time() - start

    image = Image.fromarray(pixels, "RGB")
    image.save(args.out)
    print(f"{args.width} x {args.height}, {n_rays:,} camera rays, max depth {args.depth}: "
          f"{elapsed:.2f} s -> {args.out}")
    if args.show:
        image.show()


if __name__ == "__main__":
    main()
