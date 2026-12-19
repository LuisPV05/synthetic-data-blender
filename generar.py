"""Fotos sinteticas de dados + etiquetas YOLO. Clase 0..5 = cara arriba 1..6.
Uso: blender --background --python generar.py -- 1000   (menos de 100 va a output_prueba)"""
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

N_FOTOS = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 10
LADO = 0.6
OUT = Path(__file__).resolve().parent / ("output_prueba" if N_FOTOS < 100 else "output")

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


def material(color, rugosidad=0.5):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rugosidad
    return m


def mesa():
    if random.random() > 0.65:  # lisa
        return material([random.uniform(0.02, 0.9) for _ in range(3)], random.uniform(0.3, 0.9))
    m = material((0.3, 0.2, 0.1), random.uniform(0.3, 0.8))  # madera falsa: vetas con ruido
    n, e = m.node_tree.nodes, m.node_tree.links
    coord, mapa, ruido, rampa = (n.new(t) for t in (
        "ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexNoise", "ShaderNodeValToRGB"))
    mapa.inputs["Scale"].default_value = (random.uniform(0.5, 1.5), random.uniform(12, 30), 1)
    mapa.inputs["Rotation"].default_value = (0, 0, random.uniform(0, math.pi))
    ruido.inputs["Scale"].default_value = random.uniform(2, 5)
    ruido.inputs["Detail"].default_value = 8
    base = random.uniform(0.1, 0.6)
    rampa.color_ramp.elements[0].position = 0.35
    rampa.color_ramp.elements[1].position = 0.65
    rampa.color_ramp.elements[0].color = (base * 0.5, base * 0.3, base * 0.15, 1)
    rampa.color_ramp.elements[1].color = (base, base * 0.6, base * 0.3, 1)
    e.new(coord.outputs["Object"], mapa.inputs["Vector"])
    e.new(mapa.outputs["Vector"], ruido.inputs["Vector"])
    e.new(ruido.outputs["Fac"], rampa.inputs["Fac"])
    e.new(rampa.outputs["Color"], n["Principled BSDF"].inputs["Base Color"])
    return m


def color_dado():
    if random.random() < 0.6:  # blanco o marfil
        g = random.uniform(0.75, 1)
        return (g, g * random.uniform(0.9, 1), g * random.uniform(0.75, 1))
    return tuple(random.uniform(0.05, 1) for _ in range(3))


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
    color = color_dado()
    cubo = objeto(malla_primitiva(bpy.ops.mesh.primitive_cube_add, size=LADO), material(color, random.uniform(0.2, 0.6)))
    borde = cubo.modifiers.new("borde", "BEVEL")
    borde.width, borde.segments = random.uniform(0.03, 0.1), 4
    punto = malla_primitiva(bpy.ops.mesh.primitive_uv_sphere_add, radius=LADO * 0.09)
    tinta = 0.01 if sum(color) / 3 > 0.3 else 0.95
    negro = material((tinta,) * 3)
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
    if min(xs) < 0 or max(xs) > 1 or min(ys) < 0 or max(ys) > 1:
        return None  # dado cortado por el borde de la foto
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))


(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)
saltadas = 0

for i in range(N_FOTOS):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    escena = bpy.context.scene
    escena.render.resolution_x = escena.render.resolution_y = 640

    objeto(malla_primitiva(bpy.ops.mesh.primitive_plane_add, size=20), mesa())

    mundo = bpy.data.worlds.new("mundo")
    mundo.use_nodes = True
    fondo = mundo.node_tree.nodes["Background"]
    g = random.uniform(0.3, 1)
    fondo.inputs["Color"].default_value = (g, g, g, 1)
    fondo.inputs["Strength"].default_value = random.uniform(0.6, 1.5)
    escena.world = mundo

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = random.uniform(35, 55)
    elev = math.radians(random.uniform(35, 88))  # 90 = justo desde arriba
    azim = random.uniform(0, 2 * math.pi)
    centro = Vector((0, 0, 0.3))
    cam.location = centro + Vector((math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim),
                                    math.sin(elev))) * random.uniform(9.5, 12)
    cam.rotation_euler = (centro - cam.location).to_track_quat("-Z", "Y").to_euler()
    sol = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    sol.data.energy = random.uniform(1.5, 4)
    sol.rotation_euler = (random.uniform(-0.8, 0.8), random.uniform(-0.8, 0.8), 0)
    for o in (cam, sol):
        escena.collection.objects.link(o)
    escena.camera = cam

    # celdas separadas: los dados no se pisan
    celdas = [(x, y) for x in (-1.2, 0, 1.2) for y in (-1.2, 0, 1.2)]
    dados = []
    for x, y in random.sample(celdas, random.randint(1, 6)):
        valor = random.randint(1, 6)
        dados.append((valor, dado(x + random.uniform(-0.15, 0.15), y + random.uniform(-0.15, 0.15), valor)))
    bpy.context.view_layer.update()

    cajas = [caja_yolo(escena, cam, d) for _, d in dados]
    if None in cajas:
        saltadas += 1
        continue

    escena.render.engine = "CYCLES"
    escena.cycles.samples = 32
    gpu = bpy.context.preferences.addons["cycles"].preferences
    gpu.compute_device_type = "OPTIX"
    gpu.get_devices()
    for d in gpu.devices:
        d.use = d.type == "OPTIX"
    escena.cycles.device = "GPU" if any(d.use for d in gpu.devices) else "CPU"
    escena.render.filepath = str(OUT / "images" / f"{i:05d}.png")

    lineas = [f"{v - 1} " + " ".join(f"{c:.6f}" for c in caja) for (v, _), caja in zip(dados, cajas)]
    (OUT / "labels" / f"{i:05d}.txt").write_text("\n".join(lineas) + "\n")
    bpy.ops.render.render(write_still=True)

print(f"FOTOS_SALTADAS {saltadas} de {N_FOTOS}")
