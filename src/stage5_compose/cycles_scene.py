"""Blender 4.5 entry point. Run with --background --python ... -- job.json.

World units are metres. The desk is at Z=0, the head of the page is at +Y.
All image nodes use the mesh's active UV layer, including the pen relief.
"""

import json
from math import cos, exp, pi, radians, sin
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector


def configure(scene, job):
    scene.render.engine = "CYCLES"
    scene.render.resolution_percentage = 100
    scene.render.resolution_y = job["height"]
    scene.render.resolution_x = round(job["height"] * 210/297)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.render.filter_size = 1.12
    scene.view_settings.view_transform = "Standard"
    scene.cycles.samples = job["samples"]
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False

    requested = job["device"].upper()
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in (("OPTIX", "CUDA", "CPU") if requested == "AUTO" else (requested,)):
        if backend == "CPU":
            scene.cycles.device = "CPU"
            return "CPU"
        devices = prefs.get_devices_for_type(backend)
        cards = [d for d in devices if d.type == backend]
        if cards:
            prefs.compute_device_type = backend
            for device in devices:
                device.use = device.type == backend
            scene.cycles.device = "GPU"
            return backend + " / " + ", ".join(d.name for d in cards)
    raise ValueError(f"Cycles device {requested} unavailable. Try --device cpu.")


def material(name, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = .23
    return mat, shader


def node(tree, kind, label, x, y):
    item = tree.nodes.new("ShaderNode" + kind)
    item.name = item.label = label
    item.location = (x, y)
    return item


def texture(tree, path, label, x, y, *, data=False):
    tex = node(tree, "TexImage", label, x, y)
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
    tex.extension = "EXTEND"
    return tex


def manuscript_material(job, page):
    mat, shader = material("SCU | Printed paper and ink", .79)
    shader.inputs["Specular IOR Level"].default_value = .14
    tree = mat.node_tree
    link = tree.links.new
    paper = texture(tree, job["stationery"], "Stationery reflectance", -1200, 760)
    ink = texture(tree, page["ink_rgba"], "Ink | straight RGBA", -1200, 420)
    ink.image.alpha_mode = "STRAIGHT"
    groove = texture(tree, page["bump"], "Nib indentations", -1200, -300, data=True)
    rough = texture(tree, page["roughness"], "Dry ink roughness", -1200, 60, data=True)

    # Stage 4 coverage was tuned for sRGB compositing. Increase optical
    # density on partial coverage when multiplying in scene-linear light.
    # Effective coverage = 1 - (1 - alpha)^1.75.
    clear = node(tree, "Math", "Uncovered paper", -890, 420)
    clear.operation = "SUBTRACT"
    clear.inputs[0].default_value = 1
    link(ink.outputs["Alpha"], clear.inputs[1])
    transmission = node(tree, "Math", "Pen transmission", -700, 420)
    transmission.operation = "POWER"
    transmission.inputs[1].default_value = 1.75
    link(clear.outputs[0], transmission.inputs[0])
    opacity = node(tree, "Math", "Absorption", -510, 420)
    opacity.operation = "SUBTRACT"
    opacity.inputs[0].default_value = 1
    link(transmission.outputs[0], opacity.inputs[1])
    dye = node(tree, "MixRGB", "Pigment transmission", -310, 560)
    dye.blend_type = "MULTIPLY"
    link(opacity.outputs[0], dye.inputs[0])
    link(paper.outputs["Color"], dye.inputs[1])
    link(ink.outputs["Color"], dye.inputs[2])
    link(dye.outputs[0], shader.inputs["Base Color"])
    link(rough.outputs["Color"], shader.inputs["Roughness"])

    coords = node(tree, "TexCoord", "Paper space (m)", -1190, -670)
    fibres = node(tree, "TexNoise", "Paper tooth", -920, -680)
    fibres.inputs["Scale"].default_value = 4800
    fibres.inputs["Detail"].default_value = 2
    link(coords.outputs["Object"], fibres.inputs["Vector"])
    tooth = node(tree, "Bump", "Fibre normal", -640, -650)
    tooth.inputs["Distance"].default_value = .000015
    link(fibres.outputs["Fac"], tooth.inputs["Height"])
    press = node(tree, "Bump", "Ballpoint grooves", -380, -350)
    # Stage 4 encodes flat paper as 128 and the deepest grooves as ~104.
    press.inputs["Distance"].default_value = .00011
    link(tooth.outputs["Normal"], press.inputs["Normal"])
    link(groove.outputs["Color"], press.inputs["Height"])
    link(press.outputs["Normal"], shader.inputs["Normal"])
    return mat


def desk(path):
    bpy.ops.mesh.primitive_plane_add(size=1)
    board = bpy.context.object
    board.name = "Maple desktop"
    board.scale = (.32, .4, 1)
    mat, shader = material("Maple | satin finish", .45)
    mat.diffuse_color = (.725, .515, .249, 1)
    board.data.materials.append(mat)
    tree = mat.node_tree
    grain = texture(tree, path, "Growth rings and pores", -950, 320, data=True)
    ramp = node(tree, "ValToRGB", "Pale heartwood", -540, 360)
    dark, light = ramp.color_ramp.elements
    dark.position, dark.color = .13, (.26, .124, .042, 1)
    light.position, light.color = .83, (.94, .76, .45, 1)
    ramp.color_ramp.elements.new(.51).color = (.725, .515, .249, 1)
    tree.links.new(grain.outputs["Color"], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], shader.inputs["Base Color"])
    relief = node(tree, "Bump", "Open pores", -480, -100)
    relief.inputs["Distance"].default_value = .000028
    tree.links.new(grain.outputs["Color"], relief.inputs["Height"])
    tree.links.new(relief.outputs["Normal"], shader.inputs["Normal"])


def sheet(scene, name, mat, height, rng=None):
    """One continuous surface. Keep UVs fixed in the undeformed sheet."""
    cols, rows = (112, 156) if rng else (1, 1)
    vertices, faces, uv = [], [], []
    if rng:
        phase = rng.uniform(0, 2*pi)
        lift = rng.uniform(3.8, 5.1)
    for j in range(rows+1):
        v = j / rows
        for i in range(cols+1):
            u = i / cols
            z = height
            if rng:
                # Low, broad undulations, a relaxed fore-edge and two lifted
                # corners. Sum of non-negative terms keeps the stack clear.
                z += .16*(1 + sin(11*u + 3*v + phase))*(1 + .65*cos(14*v))
                z += (.67 + .47*sin(12*v + phase))*u**12 + .45*(1-u)**15
                z += (.45 + .35*sin(16*u + phase)) * (1-v)**18
                z += lift * exp(-((1-u)*5.5 + v*8)**2)
                z += 1.65 * exp(-(u*9 + (1-v)*14)**2)
            vertices.append(((u-.5)*.210, (v-.5)*.297, z*.001))
            uv.append((u, v))
            if i < cols and j < rows:
                k = j*(cols+1) + i
                faces.append((k, k+1, k+cols+2, k+cols+1))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    layer = mesh.uv_layers.new(name="Page")
    layer.data.foreach_set("uv", [c for loop in mesh.loops for c in uv[loop.vertex_index]])
    if rng:
        mesh.polygons.foreach_set("use_smooth", [True]*len(faces))
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    thickness = obj.modifiers.new("100 micron stock", "SOLIDIFY")
    thickness.thickness = .0001
    thickness.offset = -1
    # Never average the vertical cut edge normal into the top face.
    if rng:
        obj.modifiers.new("Sharp cut edges", "EDGE_SPLIT")
    return obj, [vertices[-cols-1], vertices[-1], vertices[cols], vertices[0]]


def light(scene, rng):
    scene.world = bpy.data.worlds.new("Cool ambient fill")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs["Color"].default_value = (.8, .895, 1, 1)
    sky.inputs["Strength"].default_value = .34
    data = bpy.data.lights.new("Diffuse window", type="AREA")
    data.shape = "RECTANGLE"
    data.size, data.size_y = .29, .39
    data.energy = 7.1
    data.color = (1, .904, .784)
    key = bpy.data.objects.new("Warm left softbox", data)
    scene.collection.objects.link(key)
    key.location = (-.45, rng.uniform(.30, .33), .66)
    key.rotation_euler = (-key.location).to_track_quat("-Z", "Y").to_euler()


def camera(scene, corners, rng):
    lens = bpy.data.cameras.new("Manuscript camera")
    lens.sensor_fit = "VERTICAL"
    lens.sensor_height = 36
    lens.lens = 38
    lens.clip_start = .01
    cam = bpy.data.objects.new("Handheld overhead", lens)
    scene.collection.objects.link(cam)
    scene.camera = cam
    roll = rng.choice((-1, 1)) * rng.uniform(.55, 1.55)
    cam.rotation_euler = Euler(tuple(map(radians, (rng.uniform(1.8, 3.1),
                                                   rng.uniform(-1.25, .8), roll))))
    distance = .34
    cam.location = cam.rotation_euler.to_matrix() @ Vector((0, 0, distance))
    lens.dof.use_dof = True
    lens.dof.focus_distance = distance - .0006
    lens.dof.aperture_fstop = 13
    bpy.context.view_layer.update()

    def project():
        return [world_to_camera_view(scene, cam, Vector(p)) for p in corners]

    # Fit to actual bent corners. Blender's shift is in sensor-height units.
    x, y, _ = zip(*project())
    lens.lens *= .95 / max(max(x)-min(x), max(y)-min(y))
    w, h = scene.render.resolution_x, scene.render.resolution_y
    x, y, _ = zip(*project())
    lens.shift_x = ((min(x)+max(x)-1)/2 + rng.uniform(-.005, .005)) * w/h
    lens.shift_y = (min(y)+max(y)-1)/2 + rng.uniform(-.004, .004)
    return dict(corners=[[round(p.x*w, 2), round((1-p.y)*h, 2)] for p in project()],
                size_px=[w, h], lens_mm=round(lens.lens, 3))


def render_page(job, page, folder, pack):
    start = perf_counter()
    number = page["number"]
    rng = Random(f"cycles:{job['seed']}:{number}")
    # Reset data blocks between pages so GPU and host memory stay bounded.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device = configure(scene, job)
    print(f"Rendering page {number} on {device}", flush=True)
    scene.cycles.seed = rng.randrange(2**30)
    desk(job["wood"])
    blank, shader = material("Stock | backing sheets", .8)
    shader.inputs["Base Color"].default_value = (.807, .799, .757, 1)
    for i, (x, y, angle) in enumerate(((.0014, -.0019, .56), (-.0005, -.0008, -.32))):
        obj, _ = sheet(scene, f"Backing {i+1}", blank, .102 + .11*i)
        obj.location = (x, y, 0)
        obj.rotation_euler.z = radians(angle)
    mat = manuscript_material(job, page)
    _, corners = sheet(scene, f"Manuscript {number}", mat, .34, rng)
    light(scene, rng)
    details = camera(scene, corners, rng)
    scene.render.filepath = str(folder / f"{number}.png")
    bpy.ops.render.render(write_still=True)
    if pack:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.region_3d.view_perspective = "CAMERA"
                space.overlay.show_overlays = False
                space.shading.color_type = "MATERIAL"
        scene.render.filepath = f"//cycles_page_{number:02d}.png"
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "scene.blend"), compress=True)
    details["render_seconds"] = round(perf_counter()-start, 3)
    return device, details


def main(path):
    job = json.loads(path.read_text(encoding="utf-8"))
    result = dict(version=bpy.app.version_string, pages={})
    for index, page in enumerate(job["pages"]):
        device, info = render_page(job, page, path.parent, job["save_blend"] and index == 0)
        result["device"] = device
        result["pages"][page["number"]] = info
    (path.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--")+1]))
