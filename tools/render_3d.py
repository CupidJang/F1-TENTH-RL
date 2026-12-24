"""Render an evaluation run as a 3D race video (needs: pip install mujoco).

    MUJOCO_GL=egl python tools/render_3d.py runs/rainbow --out docs/rainbow.webp

The trajectory comes from the simulator; MuJoCo is only used to draw it.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import matplotlib  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

DT = 0.01
WHEELBASE = 0.33
WHEEL_RADIUS = 0.052
# (camera, start time [s], duration [s])
SHOTS = [('grid', 0.0, 2.6), ('chase', 8.0, 4.0), ('drone', 16.5, 3.2), ('trackside', 24.6, 2.4), ('chase', 33.6, 4.0)]


class Scene:
    """Track geometry on a cropped map grid; distances are in metres, positive inside the track."""

    def __init__(self, config, frames, margin=70):
        from record_gif import load_map
        walls, self.res, (ox, oy) = load_map(config)
        rows, cols = np.nonzero(walls)
        top, bottom = rows.min() - margin, rows.max() + margin
        left, right = cols.min() - margin, cols.max() + margin
        labels, _ = ndimage.label(~walls)
        r0 = int(walls.shape[0] - 1 - (frames[0, 1] - oy) / self.res)
        c0 = int((frames[0, 0] - ox) / self.res)
        inside = (labels == labels[r0, c0])[top:bottom, left:right]
        dist = ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)
        self.dist = ndimage.gaussian_filter(dist, 1.5) * self.res
        self.x0 = ox + left * self.res
        self.y1 = oy + (walls.shape[0] - 1 - top) * self.res
        self.h, self.w = self.dist.shape
        self.size = (self.w * self.res, self.h * self.res)
        self.center = (self.x0 + self.size[0] / 2, self.y1 - self.size[1] / 2)

    def distance(self, x, y):
        coords = [[(self.y1 - y) / self.res], [(x - self.x0) / self.res]]
        return ndimage.map_coordinates(self.dist, coords, order=1, mode='nearest')[0]


def ground_texture(scene, frames, scale=4, seed=0):
    rng = np.random.default_rng(seed)
    d = ndimage.zoom(scene.dist.astype(np.float32), scale, order=1)
    h, w = d.shape
    res = scene.size[0] / w

    def noise(sigma, amplitude):
        small = rng.standard_normal((h // sigma + 2, w // sigma + 2)).astype(np.float32)
        big = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))
        return big * amplitude

    image = np.empty((h, w, 3), np.uint8)
    grass = 1 + noise(3, 0.05) + noise(40, 0.05) + noise(150, 0.05)
    # mowing stripes
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grass += 0.07 * np.sign(np.sin((xx + yy) * res * np.pi / 1.6))
    del yy, xx
    lap = frames[frames[:, 5] < 1]
    line = np.zeros((h, w), np.float32)
    px = ((lap[:, 0] - scene.x0) / res).astype(int)
    py = ((scene.y1 - lap[:, 1]) / res).astype(int)
    line[py, px] = 1
    line = ndimage.gaussian_filter(line, 0.09 / res)
    line = np.clip(line / np.percentile(line[py, px], 60), 0, 1)
    asphalt = 1 + noise(2, 0.045) + noise(60, 0.05) - 0.33 * line
    for k, (g, a) in enumerate(zip((74, 122, 52), (92, 94, 100))):
        image[..., k] = np.clip(np.where(d > 0, a * asphalt, g * grass), 0, 255)
    del grass, asphalt, line
    # white edge line and red/white kerbs
    image[(d > 0.15) & (d < 0.185)] = (236, 236, 236)
    r, c = np.nonzero((d > 0) & (d <= 0.15))
    path = lap[::3, :2]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    _, nearest = cKDTree(path).query(np.stack([scene.x0 + c * res, scene.y1 - r * res], 1))
    red = (s[nearest] / 0.28).astype(int) % 2 == 0
    image[r[red], c[red]] = (206, 38, 38)
    image[r[~red], c[~red]] = (240, 240, 240)
    # chequered start line across the track, just ahead of the start pose
    x, y, theta = frames[0, :3]
    r, c = np.nonzero(d > 0.185)
    dx, dy = scene.x0 + c * res - x, scene.y1 - r * res - y
    along, across = dx * np.cos(theta) + dy * np.sin(theta), -dx * np.sin(theta) + dy * np.cos(theta)
    on = (np.abs(along - 0.55) < 0.12) & (np.abs(across) < 2)
    check = (np.floor((along[on] - 0.43) / 0.08) + np.floor(across[on] / 0.08)).astype(int) % 2
    image[r[on], c[on]] = np.where(check[:, None] == 0, 245, 20)
    return image


def loft(sections, n=20, power=2.6):
    """Closed body through superellipse sections (x, half width, bottom, top)."""
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cy = np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** (2 / power)
    cz = np.sign(np.sin(angle)) * np.abs(np.sin(angle)) ** (2 / power)
    vertices = [(x, hw * a, (lo + hi) / 2 + (hi - lo) / 2 * b) for x, hw, lo, hi in sections for a, b in zip(cy, cz)]
    faces = []
    for i in range(len(sections) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces += [(a, a + n, b), (b, a + n, b + n)]
    for i, flip in ((0, False), (len(sections) - 1, True)):
        x, _, lo, hi = sections[i]
        vertices.append((x, 0, (lo + hi) / 2))
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.append((len(vertices) - 1, b, a) if flip else (len(vertices) - 1, a, b))
    text = ' '.join(f'{v:.5f}' for p in vertices for v in p)
    return f'vertex="{text}" face="{" ".join(str(i) for f in faces for i in f)}"'


def car_xml():
    meshes = {
        'tub': [(-0.215, 0.018, 0.045, 0.085), (-0.15, 0.040, 0.030, 0.125), (-0.06, 0.055, 0.026, 0.150),
                (-0.01, 0.056, 0.026, 0.118), (0.06, 0.052, 0.026, 0.108), (0.14, 0.040, 0.030, 0.094),
                (0.22, 0.027, 0.036, 0.072), (0.275, 0.018, 0.038, 0.054)],
        'pod': [(-0.17, 0.016, 0.030, 0.062), (-0.10, 0.034, 0.026, 0.082), (-0.02, 0.040, 0.026, 0.090),
                (0.045, 0.037, 0.030, 0.088)],
        'airbox': [(-0.18, 0.004, 0.09, 0.115), (-0.10, 0.013, 0.10, 0.165), (-0.045, 0.019, 0.10, 0.180)],
    }
    asset = ''.join(f'<mesh name="{k}" {loft(v)}/>' for k, v in meshes.items())
    geoms = [
        '<geom type="mesh" mesh="tub" material="paint"/>',
        '<geom type="mesh" mesh="pod" material="paint" pos="0 0.082 0"/>',
        '<geom type="mesh" mesh="pod" material="paint" pos="0 -0.082 0"/>',
        '<geom type="mesh" mesh="airbox" material="accent"/>',
        '<geom type="box" size="0.185 0.112 0.004" pos="-0.02 0 0.022" material="carbon"/>',
        # front wing
        '<geom type="box" size="0.026 0.142 0.003" pos="0.275 0 0.030" material="carbon"/>',
        '<geom type="box" size="0.013 0.138 0.0025" pos="0.257 0 0.043" euler="0 18 0" material="accent"/>',
        '<geom type="box" size="0.036 0.003 0.016" pos="0.268 0.142 0.040" material="paint"/>',
        '<geom type="box" size="0.036 0.003 0.016" pos="0.268 -0.142 0.040" material="paint"/>',
        # rear wing
        '<geom type="box" size="0.027 0.108 0.0035" pos="-0.248 0 0.158" euler="0 12 0" material="accent"/>',
        '<geom type="box" size="0.013 0.108 0.003" pos="-0.275 0 0.174" euler="0 32 0" material="white"/>',
        '<geom type="box" size="0.043 0.003 0.044" pos="-0.254 0.109 0.142" material="paint"/>',
        '<geom type="box" size="0.043 0.003 0.044" pos="-0.254 -0.109 0.142" material="paint"/>',
        '<geom type="box" size="0.012 0.004 0.045" pos="-0.232 0 0.112" material="carbon"/>',
        '<geom type="box" size="0.004 0.014 0.008" pos="-0.222 0 0.062" rgba="1 0.05 0.05 1"/>',
        # cockpit, driver, halo
        '<geom type="ellipsoid" size="0.050 0.034 0.012" pos="0.025 0 0.108" material="carbon"/>',
        '<geom type="ellipsoid" size="0.024 0.021 0.023" pos="0.004 0 0.130" material="helmet"/>',
        '<geom type="ellipsoid" size="0.010 0.018 0.008" pos="0.0205 0 0.132" material="carbon"/>',
        '<geom type="capsule" size="0.0045" fromto="0.085 0 0.103 0.066 0 0.150" material="carbon"/>',
    ]
    arc = [(0.066 * np.cos(a) if abs(a) < 1.571 else 0.066 * np.cos(a) * 0.8, 0.042 * np.sin(a))
           for a in np.linspace(-2.1, 2.1, 11)]
    for (ax, ay), (bx, by) in zip(arc[:-1], arc[1:]):
        geoms.append(f'<geom type="capsule" size="0.005" fromto="{ax:.4f} {ay:.4f} 0.150 {bx:.4f} {by:.4f} 0.150" '
                     'material="carbon"/>')
    wheels = ''
    for name, x, y, half in (('fl', 0.165, 0.128, 0.022), ('fr', 0.165, -0.128, 0.022),
                             ('rl', -0.165, 0.124, 0.028), ('rr', -0.165, -0.124, 0.028)):
        geoms.append(f'<geom type="capsule" size="0.004" fromto="{x} 0 0.06 {x} {y} {WHEEL_RADIUS}" material="carbon"/>')
        out = np.sign(y)
        spokes = ''.join(f'<geom type="box" size="0.030 0.002 0.004" pos="0 {out * (half + 0.0012):.4f} 0" '
                         f'euler="0 {a} 0" material="white"/>' for a in (0, 60, 120))
        steer = f'<joint name="steer_{name}" type="hinge" axis="0 0 1"/>' if name[0] == 'f' else ''
        wheels += (f'<body pos="{x} {y} {WHEEL_RADIUS}">{steer}<joint name="spin_{name}" type="hinge" axis="0 1 0"/>'
                   f'<geom type="cylinder" size="{WHEEL_RADIUS} {half}" euler="90 0 0" material="tyre"/>'
                   f'<geom type="cylinder" size="0.040 {half + 0.0006}" euler="90 0 0" rgba="0.95 0.75 0.1 1"/>'
                   f'<geom type="cylinder" size="0.036 {half + 0.001}" euler="90 0 0" material="carbon"/>{spokes}</body>')
    return asset, f'<body name="car"><freejoint name="car"/>{"".join(geoms)}{wheels}</body>'


def barriers(scene, spacing=0.4, offset=-0.05):
    contours = plt.contour(scene.dist, levels=[offset]).allsegs[0]
    plt.close('all')
    xml, height = [], 0.075
    for contour in contours:
        points = np.stack([scene.x0 + contour[:, 0] * scene.res, scene.y1 - contour[:, 1] * scene.res], 1)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        if s[-1] < 5:
            continue
        n = int(s[-1] / spacing) // 2 * 2
        grid = np.linspace(0, s[-1], n + 1)
        p = np.stack([np.interp(grid, s, points[:, k]) for k in (0, 1)], 1)
        for i in range(n):
            (ax, ay), (bx, by) = p[i], p[i + 1]
            yaw, half = np.degrees(np.arctan2(by - ay, bx - ax)), np.hypot(bx - ax, by - ay) / 2 + 0.01
            xml.append(f'<geom type="box" size="{half:.3f} 0.035 {height}" euler="0 0 {yaw:.2f}" '
                       f'pos="{(ax + bx) / 2:.3f} {(ay + by) / 2:.3f} {height}" material="{("red", "white")[i % 2]}"/>')
    return ''.join(xml)


def scenery(scene, frames, seed=3):
    rng = np.random.default_rng(seed)
    xml, placed = [], []
    while len(placed) < 170:
        x = scene.x0 + rng.uniform(0.02, 0.98) * scene.size[0]
        y = scene.y1 - rng.uniform(0.02, 0.98) * scene.size[1]
        if scene.distance(x, y) > -1.1 or any(np.hypot(x - a, y - b) < 0.9 for a, b in placed):
            continue
        placed.append((x, y))
        k, tint = rng.uniform(0.7, 1.35), rng.uniform(-0.04, 0.05)
        xml.append(f'<geom type="cylinder" size="{0.05 * k:.3f} {0.2 * k:.3f}" pos="{x:.2f} {y:.2f} {0.2 * k:.3f}" '
                   'rgba="0.36 0.25 0.16 1"/>')
        for size, z in ((0.40, 0.62), (0.30, 0.92), (0.18, 1.18)):
            xml.append(f'<geom type="ellipsoid" size="{size * k:.3f} {size * k:.3f} {0.27 * k:.3f}" '
                       f'pos="{x:.2f} {y:.2f} {z * k:.3f}" rgba="{0.16 + tint:.2f} {0.40 + tint:.2f} {0.17 + tint:.2f} 1"/>')
    # start gantry
    x, y, theta = frames[0, :3]
    x, y = x + 0.55 * np.cos(theta), y + 0.55 * np.sin(theta)
    side = np.array([-np.sin(theta), np.cos(theta)])
    reach = [next(t for t in np.arange(0.2, 4, 0.02) if scene.distance(x + s * t * side[0], y + s * t * side[1]) < -0.2)
             for s in (1, -1)]
    mid = (reach[0] - reach[1]) / 2
    half = (reach[0] + reach[1]) / 2
    xml.append(f'<body pos="{x + mid * side[0]:.3f} {y + mid * side[1]:.3f} 0" euler="0 0 {np.degrees(theta):.2f}">'
               f'<geom type="box" size="0.04 0.04 0.55" pos="0 {half} 0.55" material="carbon"/>'
               f'<geom type="box" size="0.04 0.04 0.55" pos="0 {-half} 0.55" material="carbon"/>'
               f'<geom type="box" size="0.05 {half + 0.04} 0.13" pos="0 0 1.1" material="paint"/>'
               + ''.join(f'<geom type="sphere" size="0.035" pos="-0.055 {k * 0.14} 1.1" rgba="0.2 1 0.35 1"/>'
                         for k in range(-2, 3)) + '</body>')
    return ''.join(xml)


def build_model(scene, frames, width, height):
    ground = ground_texture(scene, frames)
    assets = {'ground.png': png_bytes(ground)}
    mesh, car = car_xml()
    xml = f'''<mujoco><compiler angle="degree"/><statistic extent="9" center="0 0 0"/>
<visual><global offwidth="{width}" offheight="{height}" fovy="48"/><quality shadowsize="4096" offsamples="4"/>
<headlight ambient="0.42 0.42 0.44" diffuse="0.24 0.24 0.24" specular="0 0 0"/>
<map znear="0.008" zfar="14" shadowclip="0.7" fogstart="4" fogend="14"/><rgba fog="0.78 0.87 0.95 1"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="0.84 0.91 0.97" rgb2="0.25 0.50 0.83" width="256" height="1536"/>
<texture name="ground" type="2d" file="ground.png"/><material name="ground" texture="ground" specular="0.05" shininess="0.1"/>
<material name="paint" rgba="0.10 0.36 1 1" emission="0.18" specular="0.9" shininess="0.8"/>
<material name="accent" rgba="1 0.45 0.06 1" emission="0.2" specular="0.8" shininess="0.8"/>
<material name="helmet" rgba="0.95 0.9 0.15 1" specular="1" shininess="0.9"/>
<material name="carbon" rgba="0.07 0.07 0.08 1" specular="0.5" shininess="0.5"/>
<material name="tyre" rgba="0.045 0.045 0.05 1" specular="0.15" shininess="0.2"/>
<material name="red" rgba="0.80 0.12 0.12 1" specular="0.2"/><material name="white" rgba="0.93 0.93 0.93 1" specular="0.2"/>
{mesh}</asset><worldbody>
<geom type="plane" size="{scene.size[0] / 2} {scene.size[1] / 2} 1" pos="{scene.center[0]} {scene.center[1]} 0" material="ground"/>
<geom type="plane" size="200 200 1" pos="{scene.center[0]} {scene.center[1]} -0.03" rgba="0.29 0.48 0.21 1"/>
{barriers(scene)}{scenery(scene, frames)}
<body name="sun" mocap="true"><light directional="true" pos="-3 2.5 6" dir="0.45 -0.4 -0.9" diffuse="0.78 0.76 0.70" specular="0.5 0.5 0.5" castshadow="true"/></body>
{car}</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml, assets)


def png_bytes(array):
    import io
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, 'PNG', compress_level=1)
    return buffer.getvalue()


def smooth(values, seconds):
    return ndimage.gaussian_filter1d(values, seconds / DT, axis=0, mode='nearest')


class Hud:
    def __init__(self, scene, frames, title, width, height):
        self.title, self.width, self.height, self.frames = title, width, height, frames
        fonts = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
        self.font = lambda size, bold=True: ImageFont.truetype(
            str(fonts / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')), size)
        w = int(width * 0.27)
        h = int(w * scene.h / scene.w)
        inside = Image.fromarray((scene.dist > 0).astype(np.uint8) * 255).resize((w, h), Image.LANCZOS)
        self.map = Image.new('RGBA', (w, h), (255, 255, 255, 0))
        self.map.paste((255, 255, 255, 235), mask=inside)
        self.map_at = (width - w - 12, 12)
        self.to_map = lambda x, y: (self.map_at[0] + (x - scene.x0) / scene.size[0] * w,
                                    self.map_at[1] + (scene.y1 - y) / scene.size[1] * h)

    def draw(self, image, i):
        x, y, _, speed, elapsed, laps = self.frames[i]
        w, h = self.width, self.height
        layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        mx, my = self.map_at
        draw.rounded_rectangle((mx - 6, my - 6, w - 6, my + self.map.height + 6), 8, fill=(12, 16, 26, 165))
        layer.alpha_composite(self.map, self.map_at)
        for size, color in ((7, (12, 16, 26, 255)), (5, (255, 107, 13, 255))):
            px, py = self.to_map(x, y)
            draw.ellipse((px - size, py - size, px + size, py + size), fill=color)
        draw.rounded_rectangle((12, h - 74, 226, h - 12), 8, fill=(12, 16, 26, 175))
        draw.text((92, h - 24), f'{speed:.1f}', font=self.font(34), fill='white', anchor='rs')
        draw.text((98, h - 24), 'm/s', font=self.font(13, False), fill=(190, 200, 215), anchor='ls')
        draw.text((214, h - 48), f'LAP {int(laps) + 1}', font=self.font(13), fill=(255, 140, 50), anchor='rs')
        draw.text((214, h - 24), f'{elapsed:.1f} s', font=self.font(15), fill='white', anchor='rs')
        draw.rectangle((24, h - 19, 24 + 190 * min(speed / 8, 1), h - 16), fill=(255, 107, 13, 255))
        box = draw.textbbox((24, 30), self.title, font=self.font(15), anchor='lm')
        draw.rounded_rectangle((12, 16, box[2] + 12, 44), 6, fill=(12, 16, 26, 175))
        draw.text((24, 30), self.title, font=self.font(15), fill='white', anchor='lm')
        return Image.alpha_composite(image.convert('RGBA'), layer).convert('RGB')


class Renderer:
    def __init__(self, config, frames, title, width, height, supersample=2):
        self.frames, self.out = frames, (width, height)
        self.scene = Scene(config, frames)
        self.model = build_model(self.scene, frames, width * supersample, height * supersample)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height * supersample, width * supersample, max_geom=6000)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        self.hud = Hud(self.scene, frames, title, width, height)
        self.yaw = np.unwrap(frames[:, 2])
        rate = np.gradient(smooth(self.yaw, 0.06), DT)
        speed = np.maximum(frames[:, 3], 0.5)
        self.steer = np.clip(np.arctan(WHEELBASE * rate / speed), -0.4, 0.4)
        self.roll = np.clip(smooth(-rate * speed, 0.1) * 0.0012, -0.04, 0.04)
        self.spin = np.cumsum(frames[:, 3]) * DT / WHEEL_RADIUS
        self.camera_yaw = smooth(self.yaw, 0.22)

    def camera(self, shot, i, first):
        x, y, _ = self.frames[i, :3]
        target = np.array([x, y, 0.10])
        yaw = self.camera_yaw[i]
        forward, left = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([-np.sin(yaw), np.cos(yaw), 0])
        u = (i - first) * DT
        if shot == 'grid':
            swing = np.radians(150 - 28 * min(u / 2.2, 1))
            eye = target + 1.15 * (np.cos(swing) * forward + np.sin(swing) * left) + [0, 0, 0.32]
            look = target + 0.1 * forward
        elif shot == 'chase':
            eye, look = target - 1.05 * forward + [0, 0, 0.42], target + 0.9 * forward
        elif shot == 'drone':
            eye, look = target - 2.6 * forward + 1.2 * left + [0, 0, 2.7], target + 0.8 * forward
        else:  # trackside: fixed point just inside the barrier, panning with the car
            j = min(first + 125, len(self.frames) - 1)
            px, py, pyaw = self.frames[j, 0], self.frames[j, 1], self.camera_yaw[j]
            normal = np.array([-np.sin(pyaw), np.cos(pyaw)])
            reach = max((next(t for t in np.arange(0, 3, 0.02) if self.scene.distance(px + s * t * normal[0],
                        py + s * t * normal[1]) < 0.1) * s for s in (1, -1)), key=abs)
            eye, look = np.array([px + reach * normal[0], py + reach * normal[1], 0.42]), target
        return eye, look

    def frame(self, shot, i, first):
        qpos = self.data.qpos
        x, y = self.frames[i, :2]
        qpos[:3] = x, y, 0
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([self.roll[i], 0, self.yaw[i]]), 'XYZ')
        qpos[3:7] = quat
        for name in ('fl', 'fr', 'rl', 'rr'):
            self.data.joint(f'spin_{name}').qpos = self.spin[i]
            if name[0] == 'f':
                self.data.joint(f'steer_{name}').qpos = self.steer[i]
        self.data.mocap_pos[0] = x, y, 0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        eye, look = self.camera(shot, i, first)
        self.model.vis.global_.fovy = 30 if shot == 'trackside' else 48
        offset = look - eye
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance = look, np.linalg.norm(offset)
        cam.azimuth = np.degrees(np.arctan2(offset[1], offset[0]))
        cam.elevation = np.degrees(np.arcsin(offset[2] / cam.distance))
        self.renderer.update_scene(self.data, cam)
        image = Image.fromarray(self.renderer.render()).resize(self.out, Image.LANCZOS)
        return self.hud.draw(image, i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--title', default=None)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--width', type=int, default=800)
    parser.add_argument('--quality', type=int, default=62)
    args = parser.parse_args()

    import torch
    from record_gif import drive
    torch.set_num_threads(2)
    config, frames = drive(args.run_dir, args.checkpoint)
    title = args.title or f"{args.run_dir.name} | {config['env']['map']}"
    renderer = Renderer(config, frames, title, args.width, args.width * 9 // 16)
    images = []
    for shot, start, duration in SHOTS:
        first = int(start / DT)
        last = min(first + int(duration / DT), len(frames))
        images += [renderer.frame(shot, i, first) for i in range(first, last, round(1 / DT / args.fps))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=round(1000 / args.fps), loop=0,
                   quality=args.quality, method=4)
    print(f'{args.out}: {len(images)} frames, {args.out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
