import json
import os
import numpy as np
from typing import Dict, Optional
from autogen import UserProxyAgent, Agent
from IPython import get_ipython

from skimage import measure
from skimage.morphology import skeletonize as skeletonize_3d
from scipy import ndimage as ndi
from matplotlib import pyplot as plt
from matplotlib import cm, colors
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


##############################################################
# Euler number utilities (3D, 26-connectivity LUT)
##############################################################

EULER_COEFS3D_26 = np.array([
    0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0,
    1, 0, -2, -1, -2, -1, -1, -2, -6, -3, -3, -2, -3, -2, 0, -1,
    1, -2, 0, -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0, -2, -1,
    0, -1, -1, 0, -3, -2, 0, -1, -3, 0, -2, -1, 0, 1, 1, 0,
    1, -2, -6, -3, 0, -1, -3, -2, -2, -1, -3, 0, -1, -2, -2, -1,
    0, -1, -3, -2, -1, 0, 0, -1, -3, 0, 0, 1, -2, -1, 1, 0,
    -2, -1, -3, 0, -3, 0, 0, 1, -1, 4, 0, 3, 0, 3, 1, 2,
    -1, -2, -2, -1, -2, -1, 1, 0, 0, 3, 1, 2, 1, 2, 2, 1,
    1, -6, -2, -3, -2, -3, -1, 0, 0, -3, -1, -2, -1, -2, -2, -1,
    -2, -3, -1, 0, -1, 0, 4, 3, -3, 0, 0, 1, 0, 1, 3, 2,
    0, -3, -1, -2, -3, 0, 0, 1, -1, 0, 0, -1, -2, 1, -1, 0,
    -1, -2, -2, -1, 0, 1, 3, 2, -2, 1, -1, 0, 1, 2, 2, 1,
    0, -3, -3, 0, -1, -2, 0, 1, -1, 0, -2, 1, 0, -1, -1, 0,
    -1, -2, 0, 1, -2, -1, 3, 2, -2, 1, 1, 2, -1, 0, 2, 1,
    -1, 0, -2, 1, -2, 1, 1, 2, -2, 3, -1, 2, -1, 2, 0, 1,
    0, -1, -1, 0, -1, 0, 2, 1, -1, 2, 0, 1, 0, 1, 1, 0
], dtype=np.int32)


def euler_number_3d_shift(binary, connectivity=3):
    """Euler characteristic (3D) via 2x2x2 voxel-pattern LUT method."""
    vol = (np.asarray(binary) > 0).astype(np.uint8)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")
    if connectivity not in (1, 3):
        raise ValueError("For 3D, connectivity must be 1 or 3.")

    vp = np.pad(vol, 1, mode="constant", constant_values=0)
    W = (
        (vp[:-1, :-1, :-1] *   1) + (vp[:-1,  1:, :-1] *   2) +
        (vp[:-1, :-1,  1:] *   4) + (vp[:-1,  1:,  1:] *   8) +
        (vp[ 1:, :-1, :-1] *  16) + (vp[ 1:,  1:, :-1] *  32) +
        (vp[ 1:, :-1,  1:] *  64) + (vp[ 1:,  1:,  1:] * 128)
    ).astype(np.uint16)

    h = np.bincount(W.ravel(), minlength=256).astype(np.int64)
    coefs = EULER_COEFS3D_26 if connectivity == 3 else EULER_COEFS3D_26[::-1]
    return int((coefs.astype(np.int64) @ h) // 8)


def euler_sensitivity_remove_shift(binary, connectivity=3):
    """Per-voxel Euler sensitivity for removal via 2x2x2 LUT."""
    vol = (np.asarray(binary) > 0).astype(np.uint8)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {vol.shape}")
    if connectivity not in (1, 3):
        raise ValueError("For 3D, connectivity must be 1 or 3.")

    coefs = np.asarray(
        EULER_COEFS3D_26 if connectivity == 3 else EULER_COEFS3D_26[::-1],
        dtype=np.int32,
    )

    vp = np.pad(vol, 1, mode="constant", constant_values=0)
    Zp, Yp, Xp = vp.shape

    W = (
        (vp[:-1, :-1, :-1] *   1) + (vp[:-1,  1:, :-1] *   2) +
        (vp[:-1, :-1,  1:] *   4) + (vp[:-1,  1:,  1:] *   8) +
        (vp[ 1:, :-1, :-1] *  16) + (vp[ 1:,  1:, :-1] *  32) +
        (vp[ 1:, :-1,  1:] *  64) + (vp[ 1:,  1:,  1:] * 128)
    ).astype(np.uint16)

    dsum_pad = np.zeros_like(vp, dtype=np.int32)

    corners = [
        (0, 0, 0, 1),   (0, 1, 0, 2),   (0, 0, 1, 4),   (0, 1, 1, 8),
        (1, 0, 0, 16),  (1, 1, 0, 32),  (1, 0, 1, 64),  (1, 1, 1, 128),
    ]

    for dz, dy, dx, w in corners:
        corner_occ = vp[dz:dz + (Zp - 1), dy:dy + (Yp - 1), dx:dx + (Xp - 1)].astype(np.uint16)
        W_new = (W - (w * corner_occ)).astype(np.uint16)
        delta = (coefs[W_new] - coefs[W]).astype(np.int32)
        dsum_pad[dz:dz + (Zp - 1), dy:dy + (Yp - 1), dx:dx + (Xp - 1)] += delta

    dchi = dsum_pad[1:-1, 1:-1, 1:-1].astype(np.float64) / 8.0
    return dchi


##############################################################
# Topology-preserving shell peeling (skeletonization)
##############################################################

def peel_shells_euler_parallel_8(
    binary,
    spacing=(1.0, 1.0, 1.0),
    connectivity=3,
    shell_scale=1.0,
    shell_mode="floor",
    max_shell=None,
    only_boundary=False,
    num_sweeps_per_shell=1,
    num_passes=20,
    eps=1e-12,
):
    """
    Topology-preserving voxel peeling using Euler-number sensitivity.
    Removes voxels shell-by-shell from the surface inward while
    preserving the Euler characteristic (topology).
    """
    vol = np.asarray(binary, dtype=bool).copy()
    inside_dt = ndi.distance_transform_edt(vol, sampling=spacing)

    dt_scaled = inside_dt * float(shell_scale)
    if shell_mode == "floor":
        shell = np.floor(dt_scaled + 1e-6).astype(np.int32)
    elif shell_mode == "round":
        shell = np.rint(dt_scaled).astype(np.int32)
    else:
        raise ValueError("shell_mode must be 'floor' or 'round'")

    if max_shell is None:
        max_shell = int(np.max(shell))

    zz, yy, xx = np.indices(vol.shape)
    gid = ((zz & 1) << 2) | ((yy & 1) << 1) | (xx & 1)
    st26 = ndi.generate_binary_structure(3, 2)

    for _pass in range(int(num_passes)):
        print(f"  pass {_pass}, euler = {euler_number_3d_shift(vol)}")
        removed_any = 0

        for k in range(1, max_shell + 1):
            shell_mask = (shell == k)

            for _sweep in range(int(num_sweeps_per_shell)):
                cand_base = vol & shell_mask
                if not np.any(cand_base):
                    break

                if only_boundary:
                    coords = np.argwhere(cand_base)
                    boundary = np.zeros(len(coords), dtype=bool)
                    for i, (z, y, x) in enumerate(coords):
                        nb = vol[max(z-1, 0):z+2, max(y-1, 0):y+2, max(x-1, 0):x+2]
                        boundary[i] = not (nb.shape == (3, 3, 3) and np.all(nb[st26]))
                    cand = np.zeros_like(vol, dtype=bool)
                    coords = coords[boundary]
                    if coords.size:
                        cand[coords[:, 0], coords[:, 1], coords[:, 2]] = True
                else:
                    cand = cand_base

                if not np.any(cand):
                    break

                sum_8 = 0
                for g in range(8):
                    dchi_remove = euler_sensitivity_remove_shift(vol, connectivity=connectivity)
                    mask = cand & (gid == g) & (np.abs(dchi_remove) < eps)
                    n = int(mask.sum())
                    sum_8 += n
                    if n:
                        vol[mask] = False
                        removed_any += n
                if sum_8 == 0:
                    break

        if removed_any == 0:
            break

    return inside_dt, vol


##############################################################
# Post-processing: phone stand features
##############################################################

def postprocess_phone_stand(xPhys, plane_thickness=5, lip_thickness=5,
                            lip_height=20, base_thickness=5):
    """
    Add structural features to the optimized density field:
    - Cut above diagonal plane
    - Add diagonal support band
    - Anti-slip lip at bottom-right
    - Solid bottom base
    """
    if xPhys.ndim != 3:
        raise ValueError(f"xPhys must be 3D, got shape {xPhys.shape}")

    nelx, nely, nelz = xPhys.shape

    plane_thickness = max(1, min(int(plane_thickness), nely))
    lip_thickness = max(1, min(int(lip_thickness), nelx))
    lip_height = max(1, min(int(lip_height), nely))
    base_thickness = max(1, min(int(base_thickness), nely))

    xPhys_pp = np.array(xPhys, copy=True)
    solid_value = np.array(1, dtype=xPhys_pp.dtype)
    zero_value = np.array(0, dtype=xPhys_pp.dtype)

    x = np.arange(nelx, dtype=float)[:, None, None]
    y = np.arange(nely, dtype=float)[None, :, None]

    if nelx == 1:
        y_line = np.full((1, 1, 1), (nely - 1), dtype=float)
    else:
        y_line = (nely - 1) * (1.0 - x / (nelx - 1))

    # Cut above diagonal
    xPhys_pp = np.where(y > y_line, zero_value, xPhys_pp)

    # Diagonal support band
    plane_mask = (y <= y_line) & (y >= (y_line - (plane_thickness - 1)))
    xPhys_pp = np.where(plane_mask, solid_value, xPhys_pp)

    # Anti-slip lip
    x0 = nelx - lip_thickness
    xPhys_pp[x0:nelx, 0:lip_height, :] = solid_value

    # Bottom base
    xPhys_pp[:, 0:base_thickness, :] = solid_value

    return xPhys_pp


##############################################################
# Mesh plotting / OBJ export
##############################################################

def mesh_plot_and_save(xPhys, nely, nelx, nelz,
                       save_plot=False, save_mesh=False,
                       plot_name="", mesh_name="",
                       elev=26, az=-64):
    """Render marching-cubes isosurface and optionally save plot / OBJ."""
    xPhys2 = np.rot90(xPhys, k=1, axes=(0, 1))
    xPhys2 = np.flip(xPhys2, axis=0)
    nely1, nelx1, nelz1 = xPhys2.shape
    nelm1 = max(nely1, nelx1, nelz1)

    padding = np.zeros([nely1 + 2, nelx1 + 2, nelz1 + 2])
    padding[1:-1, 1:-1, 1:-1] = np.copy(xPhys2)

    verts, faces, normals, values = measure.marching_cubes(
        padding, level=0.3, step_size=1,
        allow_degenerate=False, gradient_direction='ascent')

    ls = LightSource(-112, 24)
    f_norm = -np.array([
        np.array(
            (np.sum(normals[face[:], 0] / 3),
             np.sum(normals[face[:], 1] / 3),
             np.sum(normals[face[:], 2] / 3))
        ) / np.sqrt(
            np.sum(normals[face[:], 0] / 3)**2 +
            np.sum(normals[face[:], 1] / 3)**2 +
            np.sum(normals[face[:], 2] / 3)**2)
        for face in faces
    ])
    cl = ls.shade_normals(f_norm, fraction=1.0)
    shade_mapper = cm.ScalarMappable(
        norm=colors.Normalize(vmin=0.0, vmax=1.0, clip=True), cmap=cm.gray)
    shade = shade_mapper.to_rgba(cl).reshape([-1, 4])

    vertices = np.take(verts, faces, axis=0) / nelx1 * (
        np.array([[nelm1 / nely1, nelm1 / nelm1, nelm1 / nelz1]]))

    mesh_3d = Poly3DCollection(vertices)
    mesh_3d.set_facecolor(shade)
    mesh_3d.set_edgecolor(shade)

    fig = plt.figure(figsize=(5, 5), dpi=300)
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.add_collection3d(mesh_3d)
    ax.view_init(elev, az, vertical_axis='x')
    ax.set_box_aspect(aspect=(nely, nelx, nelz))
    ax.set_axis_off()
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((1, 1, 1, 0))

    if save_mesh and mesh_name:
        with open(mesh_name, 'w') as file:
            for item in verts:
                file.write(f"v {item[0]} {item[1]} {item[2]}\n")
            for item in normals:
                file.write(f"vn {-item[0]} {-item[1]} {-item[2]}\n")
            for item in faces:
                file.write(f"f {item[0]+1}//{item[0]+1} {item[1]+1}//{item[1]+1} {item[2]+1}//{item[2]+1}\n")

    if save_plot and plot_name:
        plt.savefig(f"{plot_name}.png", dpi=300, transparent=True,
                    bbox_inches="tight", pad_inches=0)
    else:
        plt.show()
    plt.close()


##############################################################
# ManufactureAgent
##############################################################

class ManufactureAgent(UserProxyAgent):
    """
    Agent responsible for post-processing topology optimization results.
    
    Receives TOAgent's output message, loads rho.npy from the state directory,
    and applies:
      1. Phone-stand post-processing (cut diagonal, lip, base)
      2. Topology-preserving skeletonization
      3. Mesh export (.obj) and visualization
    
    Expects incoming JSON with:
      - state.state_dir  → directory containing rho.npy
      - mesh.nx/ny/nz    → element counts
    """

    def __init__(
        self,
        name="ManufactureAgent",
        system_message=None,
        llm_config=None,
        # Post-processing defaults (can be overridden per-call)
        plane_thickness=5,
        lip_thickness=5,
        lip_height=20,
        base_thickness=5,
        # Skeletonization defaults
        skeleton_threshold=0.2,
        shell_scale=10.0,
        num_sweeps_per_shell=1000,
        num_passes=20,
        **kwargs
    ):
        super().__init__(
            name=name,
            system_message=system_message,
            llm_config=llm_config,
            **kwargs
        )

        self._ipython = get_ipython()
        self.register_reply(Agent, ManufactureAgent._generate_manufacture_reply, position=2)

        # Store defaults
        self.plane_thickness = plane_thickness
        self.lip_thickness = lip_thickness
        self.lip_height = lip_height
        self.base_thickness = base_thickness
        self.skeleton_threshold = skeleton_threshold
        self.shell_scale = shell_scale
        self.num_sweeps_per_shell = num_sweeps_per_shell
        self.num_passes = num_passes

    # def _generate_manufacture_reply(self, messages=None, sender=None, config=None):
    #     """
    #     Handle incoming messages from to_agent.
    #     Loads rho.npy, applies post-processing and skeletonization.
    #     """
    #     messages = self._oai_messages.get(sender, [])

    #     last_msg = None
    #     for msg in reversed(messages):
    #         if msg.get("name") == "to_agent" or msg.get("sender") == "to_agent":
    #             last_msg = msg
    #             break
        
    #     if last_msg is None:
    #         return True, {
    #             "role": "assistant",
    #             "content": json.dumps({
    #                 "error": "ManufactureAgent: no previous to_agent message found in history"
    #             })
    #         }

    #     try:
    #         data = json.loads(last_msg["content"])

    #         # ---- Extract info from to_agent's output ----
    #         state = data.get("state", {})
    #         state_dir = state.get("state_dir")
    #         mesh_info = data.get("mesh", {})
    #         nelx = mesh_info.get("nx")
    #         nely = mesh_info.get("ny")
    #         nelz = mesh_info.get("nz")

    #         if not state_dir or not all([nelx, nely, nelz]):
    #             return True, {"role": "assistant", "content": json.dumps({
    #                 "error": "ManufactureAgent: missing state_dir or mesh dimensions in to_agent message"
    #             })}

    #         # ---- Load density field ----
    #         rho_path = os.path.join(state_dir, "rho.npy")
    #         if not os.path.exists(rho_path):
    #             return True, {"role": "assistant", "content": json.dumps({
    #                 "error": f"ManufactureAgent: rho.npy not found at {rho_path}"
    #             })}

    #         # xPhys = np.load(rho_path)
    #         # print(f"\n🔧 ManufactureAgent: loaded rho from '{rho_path}', shape={xPhys.shape}")
    #         # print(f"   Mesh: {nelx}x{nely}x{nelz}")

    #         xPhys = np.load(rho_path)
    #         print(f"\n🔧 ManufactureAgent: loaded rho from '{rho_path}', shape={xPhys.shape}")
    #         print(f"   Mesh (from metadata): {nelx}x{nely}x{nelz}")
            
    #         # ---- Ensure 3D shape ----
    #         expected_size = int(nelx) * int(nely) * int(nelz)
            
    #         if xPhys.ndim == 1:
    #             if xPhys.size != expected_size:
    #                 raise ValueError(
    #                     f"rho size mismatch: expected {expected_size}, got {xPhys.size}"
    #                 )
    #             xPhys = xPhys.reshape((nelx, nely, nelz))
    #             print(f"   🔄 Reshaped rho → {xPhys.shape}")
            
    #         elif xPhys.ndim == 3:
    #             print("   ✅ rho already 3D")
            
    #         else:
    #             raise ValueError(f"Unsupported rho shape: {xPhys.shape}")

    #         # ---- Create output directory ----
    #         revision = state.get("revision", 0)
    #         output_dir = f"manufacture_revision_{revision}"
    #         os.makedirs(output_dir, exist_ok=True)

    #         # ---- 1. Post-process (phone stand features) ----
    #         print("\n📐 Applying post-processing (diagonal cut, lip, base)...")
    #         xPhys_pp = postprocess_phone_stand(
    #             xPhys,
    #             plane_thickness=self.plane_thickness,
    #             lip_thickness=self.lip_thickness,
    #             lip_height=self.lip_height,
    #             base_thickness=self.base_thickness,
    #         )
    #         np.save(os.path.join(output_dir, "xPhys_postprocessed.npy"), xPhys_pp)
    #         print(f"   ✅ Saved postprocessed density to {output_dir}/xPhys_postprocessed.npy")

    #         # ---- Save post-processed mesh ----
    #         pp_mesh_path = os.path.join(output_dir, "postprocessed.obj")
    #         pp_plot_path = os.path.join(output_dir, "postprocessed")
    #         mesh_plot_and_save(
    #             xPhys_pp, nely, nelx, nelz,
    #             save_plot=True, save_mesh=True,
    #             plot_name=pp_plot_path, mesh_name=pp_mesh_path,
    #         )
    #         print(f"   ✅ Saved postprocessed mesh: {pp_mesh_path}")
    #         print(f"   ✅ Saved postprocessed plot: {pp_plot_path}.png")

    #         # ---- 2. Skeletonize ----
    #         print(f"\n🦴 Running topology-preserving skeletonization...")
    #         print(f"   threshold={self.skeleton_threshold}, shell_scale={self.shell_scale}, "
    #               f"sweeps={self.num_sweeps_per_shell}, passes={self.num_passes}")

    #         # Pad for skeletonization (same as original code)
    #         nely1, nelx1, nelz1 = xPhys_pp.shape
    #         padding = np.zeros([nely1 + 2, nelx1 + 2, nelz1 + 2])
    #         padding[1:-1, 1:-1, 1:-1] = np.copy(xPhys_pp)

    #         sdf, peeled = peel_shells_euler_parallel_8(
    #             padding > self.skeleton_threshold,
    #             num_sweeps_per_shell=self.num_sweeps_per_shell,
    #             shell_scale=self.shell_scale,
    #             num_passes=self.num_passes,
    #         )

    #         # Remove padding
    #         skeleton = peeled[1:-1, 1:-1, 1:-1]
    #         np.save(os.path.join(output_dir, "skeleton.npy"), skeleton)
    #         print(f"   ✅ Saved skeleton to {output_dir}/skeleton.npy")
    #         print(f"   Final Euler number: {euler_number_3d_shift(skeleton)}")
    #         print(f"   Skeleton voxels: {int(skeleton.sum())} / {skeleton.size} "
    #               f"({100 * skeleton.sum() / skeleton.size:.1f}%)")

    #         # ---- Save skeleton mesh ----
    #         skel_mesh_path = os.path.join(output_dir, "skeleton.obj")
    #         skel_plot_path = os.path.join(output_dir, "skeleton")
    #         mesh_plot_and_save(
    #             skeleton.astype(np.float64), nely, nelx, nelz,
    #             save_plot=True, save_mesh=True,
    #             plot_name=skel_plot_path, mesh_name=skel_mesh_path,
    #         )
    #         print(f"   ✅ Saved skeleton mesh: {skel_mesh_path}")
    #         print(f"   ✅ Saved skeleton plot: {skel_plot_path}.png")

    #         # ---- Return result ----
    #         print(f"\n✅ ManufactureAgent complete. Outputs in '{output_dir}/'")

    #         return True, {"role": "assistant", "content": json.dumps({
    #             "status": "Post-processing complete",
    #             "output_dir": output_dir,
    #             "artifacts": {
    #                 "postprocessed_density": "xPhys_postprocessed.npy",
    #                 "postprocessed_mesh": "postprocessed.obj",
    #                 "postprocessed_plot": "postprocessed.png",
    #                 "skeleton_density": "skeleton.npy",
    #                 "skeleton_mesh": "skeleton.obj",
    #                 "skeleton_plot": "skeleton.png",
    #             },
    #             "skeleton_stats": {
    #                 "euler_number": int(euler_number_3d_shift(skeleton)),
    #                 "voxel_count": int(skeleton.sum()),
    #                 "total_voxels": int(skeleton.size),
    #                 "fill_fraction": float(skeleton.sum() / skeleton.size),
    #             },
    #             "mesh": mesh_info,
    #         })}

    #     except Exception as e:
    #         import traceback
    #         return True, {"role": "assistant", "content": json.dumps({
    #             "error": f"ManufactureAgent failed: {str(e)}",
    #             "traceback": traceback.format_exc(),
    #         })}



    # CHANGED TO ONLY MANUFACTURE THE BEST SCORE VERSION 

    # =================================================================
    # History parsing: find the best revision from AI_Judge
    # =================================================================

    def _parse_judge_scores_from_history(self) -> dict:
        """
        Parse ALL AI_Judge messages from chat history and extract per-revision scores.
        Returns: {revision_int: {"score": int, "justification": str}}
        """
        import re
        image_to_revision = {
            "A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5,
            "G": 6, "H": 7, "I": 8, "J": 9
        }
        judge_data = {}
        
        try:
            chat_manager_messages = self._oai_messages.get(
                list(self._oai_messages.keys())[0], []
            )
            for msg in chat_manager_messages:
                sender_name = msg.get("name", "").lower()
                if "judge" not in sender_name:
                    continue
                analysis_text = None
                try:
                    data = json.loads(msg.get("content", ""))
                    analysis_text = data.get("analysis", "")
                except (json.JSONDecodeError, TypeError):
                    content = msg.get("content", "")
                    if len(content) > 50:
                        analysis_text = content
                if not analysis_text:
                    continue
                score_matches = re.findall(
                    r"Image\s+([A-J]):\s*Score\s*[-–]\s*(\d+)", analysis_text
                )
                for letter, score in score_matches:
                    if letter in image_to_revision:
                        judge_data[image_to_revision[letter]] = {
                            "score": int(score)
                        }
        except Exception as e:
            print(f"⚠️ Error parsing judge scores: {e}")
        return judge_data

    def _collect_to_agent_data(self) -> dict:
        """
        Collect ALL TOAgent messages from history.
        Returns: {revision_int: {"state_dir": str, "mesh": dict}}
        """
        to_data = {}
        try:
            chat_manager_messages = self._oai_messages.get(
                list(self._oai_messages.keys())[0], []
            )
            for msg in chat_manager_messages:
                sender_name = msg.get("name", "").lower()
                if "toagent" not in sender_name and "to_agent" not in sender_name:
                    continue
                try:
                    data = json.loads(msg.get("content", ""))
                except (json.JSONDecodeError, TypeError):
                    continue
                state = data.get("state", {})
                state_dir = state.get("state_dir")
                revision = state.get("revision")
                mesh_info = data.get("mesh", {})
                if state_dir is not None and revision is not None:
                    to_data[revision] = {
                        "state_dir": state_dir,
                        "mesh": mesh_info,
                    }
        except Exception as e:
            print(f"⚠️ Error collecting TOAgent data: {e}")
        return to_data

    def _find_best_revision(self) -> tuple:
            """
            Find the best-scoring revision. Among ties, picks the most recent.
            Falls back to most recent if no scores.
            Returns: (revision, state_dir, mesh_info, score)
            """
            judge_scores = self._parse_judge_scores_from_history()
            to_data = self._collect_to_agent_data()
            
            if not to_data:
                return None, None, None, None
            
            if judge_scores:
                best_rev = None
                best_score = -1
                for rev, score_data in judge_scores.items():
                    if rev in to_data and (
                        score_data["score"] > best_score or
                        (score_data["score"] == best_score and (best_rev is None or rev > best_rev))
                    ):
                        best_rev = rev
                        best_score = score_data["score"]
                if best_rev is not None:
                    td = to_data[best_rev]
                    print(f"🏆 Best revision from AI_Judge: revision {best_rev} "
                          f"(score: {best_score}/5)")
                    return (best_rev, td["state_dir"], td["mesh"], best_score)
            
            latest_rev = max(to_data.keys())
            td = to_data[latest_rev]
            print(f"ℹ️ No AI_Judge scores found. Falling back to most recent "
                  f"revision: {latest_rev}")
            return (latest_rev, td["state_dir"], td["mesh"], None)

    # =================================================================
    # Main reply handler (REPLACED)
    # =================================================================

    def _generate_manufacture_reply(self, messages=None, sender=None, config=None):
        """
        Find the best-scoring revision, load its rho.npy, and apply
        post-processing and skeletonization.
        """
        try:
            revision, state_dir, mesh_info, score = self._find_best_revision()
            
            if state_dir is None or mesh_info is None:
                return True, {"role": "assistant", "content": json.dumps({
                    "error": "ManufactureAgent: no TOAgent data found in history"
                })}
            
            nelx = mesh_info.get("nx")
            nely = mesh_info.get("ny")
            nelz = mesh_info.get("nz")
            
            if not all([nelx, nely, nelz]):
                return True, {"role": "assistant", "content": json.dumps({
                    "error": "ManufactureAgent: missing mesh dimensions"
                })}

            rho_path = os.path.join(state_dir, "rho.npy")
            if not os.path.exists(rho_path):
                return True, {"role": "assistant", "content": json.dumps({
                    "error": f"ManufactureAgent: rho.npy not found at {rho_path}"
                })}

            xPhys = np.load(rho_path)
            print(f"\n🔧 ManufactureAgent: manufacturing BEST revision {revision}"
                  f"{f' (score: {score}/5)' if score else ''}")
            print(f"   Loaded rho from '{rho_path}', shape={xPhys.shape}")
            print(f"   Mesh: {nelx}x{nely}x{nelz}")

            expected_size = int(nelx) * int(nely) * int(nelz)
            if xPhys.ndim == 1:
                if xPhys.size != expected_size:
                    raise ValueError(
                        f"rho size mismatch: expected {expected_size}, got {xPhys.size}"
                    )
                xPhys = xPhys.reshape((nelx, nely, nelz))
                print(f"   🔄 Reshaped rho → {xPhys.shape}")
            elif xPhys.ndim == 3:
                print("   ✅ rho already 3D")
            else:
                raise ValueError(f"Unsupported rho shape: {xPhys.shape}")

            output_dir = f"manufacture_revision_{revision}"
            os.makedirs(output_dir, exist_ok=True)

            print("\n📐 Applying post-processing (diagonal cut, lip, base)...")
            xPhys_pp = postprocess_phone_stand(
                xPhys,
                plane_thickness=self.plane_thickness,
                lip_thickness=self.lip_thickness,
                lip_height=self.lip_height,
                base_thickness=self.base_thickness,
            )
            np.save(os.path.join(output_dir, "xPhys_postprocessed.npy"), xPhys_pp)
            print(f"   ✅ Saved postprocessed density to {output_dir}/xPhys_postprocessed.npy")

            pp_mesh_path = os.path.join(output_dir, "postprocessed.obj")
            pp_plot_path = os.path.join(output_dir, "postprocessed")
            mesh_plot_and_save(
                xPhys_pp, nely, nelx, nelz,
                save_plot=True, save_mesh=True,
                plot_name=pp_plot_path, mesh_name=pp_mesh_path,
            )
            print(f"   ✅ Saved postprocessed mesh: {pp_mesh_path}")
            print(f"   ✅ Saved postprocessed plot: {pp_plot_path}.png")

            print(f"\n🦴 Running topology-preserving skeletonization...")
            print(f"   threshold={self.skeleton_threshold}, shell_scale={self.shell_scale}, "
                  f"sweeps={self.num_sweeps_per_shell}, passes={self.num_passes}")

            nely1, nelx1, nelz1 = xPhys_pp.shape
            padding = np.zeros([nely1 + 2, nelx1 + 2, nelz1 + 2])
            padding[1:-1, 1:-1, 1:-1] = np.copy(xPhys_pp)

            sdf, peeled = peel_shells_euler_parallel_8(
                padding > self.skeleton_threshold,
                num_sweeps_per_shell=self.num_sweeps_per_shell,
                shell_scale=self.shell_scale,
                num_passes=self.num_passes,
            )

            skeleton = peeled[1:-1, 1:-1, 1:-1]
            np.save(os.path.join(output_dir, "skeleton.npy"), skeleton)
            print(f"   ✅ Saved skeleton to {output_dir}/skeleton.npy")
            print(f"   Final Euler number: {euler_number_3d_shift(skeleton)}")
            print(f"   Skeleton voxels: {int(skeleton.sum())} / {skeleton.size} "
                  f"({100 * skeleton.sum() / skeleton.size:.1f}%)")

            skel_mesh_path = os.path.join(output_dir, "skeleton.obj")
            skel_plot_path = os.path.join(output_dir, "skeleton")
            mesh_plot_and_save(
                skeleton.astype(np.float64), nely, nelx, nelz,
                save_plot=True, save_mesh=True,
                plot_name=skel_plot_path, mesh_name=skel_mesh_path,
            )
            print(f"   ✅ Saved skeleton mesh: {skel_mesh_path}")
            print(f"   ✅ Saved skeleton plot: {skel_plot_path}.png")

            print(f"\n✅ ManufactureAgent complete. Outputs in '{output_dir}/'")
            print(f"   Manufactured revision {revision}"
                  f"{f' (best score: {score}/5)' if score else ' (most recent)'}")

            return True, {"role": "assistant", "content": json.dumps({
                "status": "Post-processing complete",
                "manufactured_revision": revision,
                "judge_score": score,
                "output_dir": output_dir,
                "artifacts": {
                    "postprocessed_density": "xPhys_postprocessed.npy",
                    "postprocessed_mesh": "postprocessed.obj",
                    "postprocessed_plot": "postprocessed.png",
                    "skeleton_density": "skeleton.npy",
                    "skeleton_mesh": "skeleton.obj",
                    "skeleton_plot": "skeleton.png",
                },
                "skeleton_stats": {
                    "euler_number": int(euler_number_3d_shift(skeleton)),
                    "voxel_count": int(skeleton.sum()),
                    "total_voxels": int(skeleton.size),
                    "fill_fraction": float(skeleton.sum() / skeleton.size),
                },
                "mesh": mesh_info,
            })}

        except Exception as e:
            import traceback
            return True, {"role": "assistant", "content": json.dumps({
                "error": f"ManufactureAgent failed: {str(e)}",
                "traceback": traceback.format_exc(),
            })}


