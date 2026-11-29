"""Bake a tangent-space normal map from a high-poly mesh onto a UV-mapped low-poly mesh."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import trimesh as trimesh_lib
from PIL import Image

import folder_paths
from comfy_api.latest import Types
from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"


_BLENDER_SCRIPT = r'''import bpy
import sys
import traceback

args = sys.argv[sys.argv.index("--") + 1:]
high_path, low_path, output_path, resolution, margin, cage, ray = args
resolution, margin = int(resolution), int(margin)
cage, ray = float(cage), float(ray)

try:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=high_path)
    high = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not high:
        raise RuntimeError("O highpoly não contém objetos de malha.")
    high_set = set(high)

    bpy.ops.import_scene.gltf(filepath=low_path)
    low = [o for o in bpy.context.scene.objects if o.type == "MESH" and o not in high_set]
    if not low:
        raise RuntimeError("O lowpoly não contém objetos de malha.")
    if any(not o.data.uv_layers for o in low):
        raise RuntimeError("O lowpoly precisa ter UVs. Gere e conecte o UV antes do bake.")

    # Join all target objects so one atlas image receives the complete bake.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in low:
        obj.select_set(True)
    target = low[0]
    bpy.context.view_layer.objects.active = target
    if len(low) > 1:
        bpy.ops.object.join()
        target = bpy.context.view_layer.objects.active

    image = bpy.data.images.new("HighpolyNormal", width=resolution, height=resolution, alpha=False, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"
    material = bpy.data.materials.new("HighpolyNormalBake")
    material.use_nodes = True
    target.data.materials.clear()
    target.data.materials.append(material)
    for polygon in target.data.polygons:
        polygon.material_index = 0
    nodes = material.node_tree.nodes
    nodes.clear()
    image_node = nodes.new("ShaderNodeTexImage")
    image_node.image = image
    nodes.active = image_node

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    try:
        cycles_preferences = bpy.context.preferences.addons["cycles"].preferences
        cycles_preferences.compute_device_type = "ONEAPI"
        cycles_preferences.get_devices()
        gpu_devices = [device for device in cycles_preferences.devices if device.type == "ONEAPI"]
        if not gpu_devices:
            raise RuntimeError("Blender não detectou uma GPU Intel oneAPI.")
        for device in cycles_preferences.devices:
            device.use = device.type == "ONEAPI"
    except Exception as exc:
        raise RuntimeError("Não foi possível ativar a Intel Arc no Cycles/oneAPI: " + str(exc)) from exc
    scene.cycles.device = "GPU"
    scene.cycles.samples = 1
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.use_clear = True
    scene.render.bake.margin = margin
    scene.render.bake.use_cage = False
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = ray
    scene.cycles.bake_type = "NORMAL"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    bpy.ops.object.select_all(action="DESELECT")
    for obj in high:
        obj.select_set(True)
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.bake(type="NORMAL", pass_filter={"COLOR"})
    image.filepath_raw = output_path
    image.file_format = "PNG"
    image.save()
except Exception:
    traceback.print_exc(file=sys.stderr)
    raise
'''


class BakeHighpolyNormal:
    CATEGORY = "3d/baking"
    FUNCTION = "bake"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    DESCRIPTION = (
        "Bakes a tangent-space normal map by projecting high-poly geometry onto a low-poly mesh. "
        "The low-poly mesh must have UVs and overlap the high-poly in the same coordinate space."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "highpoly": ("MESH,TRIMESH", {"tooltip": "Geometria detalhada usada como fonte das normais."}),
                "lowpoly": ("MESH,TRIMESH", {"tooltip": "Malha final com UVs, alinhada e sobreposta ao highpoly."}),
                "resolution": ("INT", {"default": 2048, "min": 128, "max": 8192, "step": 128}),
            },
            "optional": {
                "blender_path": ("STRING", {"default": DEFAULT_BLENDER, "multiline": False}),
                "margin": ("INT", {"default": 16, "min": 0, "max": 256}),
                "cage_extrusion": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.001}),
                "max_ray_distance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.001}),
                "timeout_seconds": ("INT", {"default": 1800, "min": 30, "max": 86400, "step": 30}),
            },
        }

    @staticmethod
    def _to_glb(mesh, path: Path, name: str) -> None:
        if isinstance(mesh, Types.MESH):
            data = mesh_item_to_glb_bytes(mesh, 0)
            if not data:
                raise ValueError(f"A malha {name} está vazia.")
            path.write_bytes(data)
        elif isinstance(mesh, trimesh_lib.Trimesh):
            if not len(mesh.faces):
                raise ValueError(f"A malha {name} está vazia.")
            path.write_bytes(mesh.export(file_type="glb"))
        else:
            raise TypeError(f"{name} deve ser MESH ou TRIMESH.")

    def bake(
        self,
        highpoly,
        lowpoly,
        resolution=2048,
        blender_path=DEFAULT_BLENDER,
        margin=16,
        cage_extrusion=0.0,
        max_ray_distance=0.0,
        timeout_seconds=1800,
    ):
        blender = Path(os.path.expandvars(os.path.expanduser(str(blender_path)))).resolve()
        if not blender.is_file():
            raise FileNotFoundError(f"Blender não encontrado: {blender}. Ajuste blender_path.")
        if isinstance(lowpoly, Types.MESH) and lowpoly.uvs is None:
            raise ValueError("O lowpoly não contém UVs. Gere e conecte o UV antes do bake.")
        if isinstance(lowpoly, trimesh_lib.Trimesh) and getattr(lowpoly.visual, "uv", None) is None:
            raise ValueError("O lowpoly não contém UVs. Gere e conecte o UV antes do bake.")

        with tempfile.TemporaryDirectory(prefix="comfy_highpoly_normal_") as temp:
            folder = Path(temp)
            high_path, low_path = folder / "high.glb", folder / "low.glb"
            output_path, script_path = folder / "normal.png", folder / "bake_normal.py"
            self._to_glb(highpoly, high_path, "highpoly")
            self._to_glb(lowpoly, low_path, "lowpoly")
            script_path.write_text(_BLENDER_SCRIPT, encoding="utf-8")
            try:
                result = subprocess.run(
                    [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                     "--python", str(script_path), "--", str(high_path), str(low_path), str(output_path),
                     str(int(resolution)), str(int(margin)), str(float(cage_extrusion)), str(float(max_ray_distance))],
                    cwd=str(blender.parent), capture_output=True, text=True,
                    timeout=max(1, int(timeout_seconds)), check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"O bake excedeu {timeout_seconds}s. Aumente timeout_seconds ou reduza resolution.") from exc
            except OSError as exc:
                raise RuntimeError(f"Não foi possível iniciar o Blender: {exc}") from exc
            if result.returncode != 0 or not output_path.is_file():
                detail = (result.stderr or result.stdout or "").strip()
                raise RuntimeError("O Blender não conseguiu assar o normal map. " + (detail[-4000:] if detail else "Verifique a sobreposição e a projeção das malhas."))
            with Image.open(output_path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                tensor = torch.from_numpy(rgb.copy()).unsqueeze(0)
        return (tensor,)


NODE_CLASS_MAPPINGS = {"BakeHighpolyNormal": BakeHighpolyNormal}
NODE_DISPLAY_NAME_MAPPINGS = {"BakeHighpolyNormal": "Bake Highpoly Normal Map"}

