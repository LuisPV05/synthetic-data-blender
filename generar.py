"""Fotos sinteticas de dados + etiquetas YOLO. Clase 0..5 = cara arriba 1..6."""
import math
import random
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

N_FOTOS = 1000
LADO = 0.6
OUT = Path(__file__).resolve().parent / "output"

# cara: (normal, giro que la pone arriba)
CARAS = {
    1: ((0, 0, 1), (0, 0, 0)),
    6: ((0, 0, -1), (math.pi, 0, 0)),
    2: ((1, 0, 0), (0, -math.pi / 2, 0)),
    5: ((-1, 0, 0), (0, math.pi / 2, 0)),
    3: ((0, 1, 0), (math.pi / 2, 0, 0)),
    4: ((0, -1, 0), (-math.pi / 2, 0, 0)),
}
D = 0.27
PUNTOS = {
    1: [(0, 0)],
    2: [(-D, -D), (D, D)],
    3: [(-D, -D), (0, 0), (D, D)],
    4: [(-D, -D), (-D, D), (D, -D), (D, D)],
    5: [(-D, -D), (-D, D), (0, 0), (D, -D), (D, D)],
    6: [(-D, -D), (-D, 0), (-D, D), (D, -D), (D, 0), (D, D)],
}


def material(color):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
    return m


def objeto(malla, mat=None):
    o = bpy.data.objects.new(malla.name, malla)
    bpy.context.collection.objects.link(o)
    if mat:
        o.data.materials.clear()
        o.data.materials.append(mat)
    return o


def malla_primitiva(op, **kw):
    op(**kw)
    o = bpy.context.object
    malla = o.data
    bpy.data.objects.remove(o)
    return malla


def dado(x, y, valor):
    cubo = objeto(malla_primitiva(bpy.ops.mesh.primitive_cube_add, size=LADO),
                  material([random.uniform(0.4, 1) for _ in range(3)]))
    borde = cubo.modifiers.new("borde", "BEVEL")
    borde.width, borde.segments = 0.06, 4
    punto = malla_primitiva(bpy.ops.mesh.primitive_uv_sphere_add, radius=LADO * 0.09)
    negro = material((0.01, 0.01, 0.01))
    for cara, (normal, _) in CARAS.items():
        n = Vector(normal)
        u = Vector((n.z, n.x, n.y))
        v = n.cross(u)
        for a, b in PUNTOS[cara]:
            p = objeto(punto.copy(), negro)
            p.parent = cubo
            p.location = (n * 0.5 + u * a + v * b) * LADO
            p.scale = [0.3 if c else 1 for c in normal]
    rx, ry, _ = CARAS[valor][1]
    cubo.rotation_euler = (rx, ry, random.uniform(0, 2 * math.pi))
    cubo.location = (x, y, LADO / 2)
    return cubo


def caja_yolo(escena, cam, cubo):
    pts = [world_to_camera_view(escena, cam, cubo.matrix_world @ v.co) for v in cubo.data.vertices]
    xs, ys = [p.x for p in pts], [1 - p.y for p in pts]
    caja = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))
    assert all(0 <= c <= 1 for c in caja), f"dado fuera de foto: {caja}"
    return caja


(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)

for i in range(N_FOTOS):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    escena = bpy.context.scene

    objeto(malla_primitiva(bpy.ops.mesh.primitive_plane_add, size=20),
           material([random.uniform(0.02, 0.5) for _ in range(3)]))

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    ax, ay = random.uniform(-0.4, 0.4), random.uniform(-0.4, 0.4)
    cam.location = Vector((math.tan(ax), math.tan(ay), 1)).normalized() * random.uniform(10.5, 12)
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    sol = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    sol.data.energy = random.uniform(1.5, 4)
    sol.rotation_euler = (random.uniform(-0.8, 0.8), random.uniform(-0.8, 0.8), 0)
    for o in (cam, sol):
        escena.collection.objects.link(o)
    escena.camera = cam

    # celdas separadas: los dados no se pisan
    celdas = [(x, y) for x in (-2.4, -1.2, 0, 1.2, 2.4) for y in (-2.4, -1.2, 0, 1.2, 2.4)]
    dados = []
    for x, y in random.sample(celdas, random.randint(1, 6)):
        valor = random.randint(1, 6)
        dados.append((valor, dado(x, y, valor)))
    bpy.context.view_layer.update()

    escena.render.engine = "CYCLES"
    escena.cycles.samples = 32
    gpu = bpy.context.preferences.addons["cycles"].preferences
    gpu.compute_device_type = "OPTIX"
    gpu.get_devices()
    for d in gpu.devices:
        d.use = d.type == "OPTIX"
    assert any(d.use for d in gpu.devices), "no hay grafica OPTIX"
    escena.cycles.device = "GPU"
    escena.render.resolution_x = escena.render.resolution_y = 640
    escena.render.filepath = str(OUT / "images" / f"{i:05d}.png")

    lineas = [f"{v - 1} " + " ".join(f"{c:.6f}" for c in caja_yolo(escena, cam, d)) for v, d in dados]
    (OUT / "labels" / f"{i:05d}.txt").write_text("\n".join(lineas) + "\n")
    bpy.ops.render.render(write_still=True)
