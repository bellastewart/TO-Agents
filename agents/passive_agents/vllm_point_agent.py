# imports for SAM2 
import torch
import matplotlib.pyplot as plt
import cv2
import re
import os
import json
import mpld3
from pathlib import Path
from IPython import get_ipython
from autogen import UserProxyAgent, Agent



from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    GenerationConfig,
    BitsAndBytesConfig
)

# Core pyFANTOM imports needed by TOAgent
from pyFANTOM.Physics import LinearElasticity
from pyFANTOM.CUDA import (
    StructuredMesh3D,
    GeneralMesh,
    StructuredStiffnessKernel, 
    UniformStiffnessKernel, 
    GeneralStiffnessKernel, 
    MultiGrid, 
    CG, 
    SPSOLVE,
    FiniteElement,
    StructuredFilter3D, 
    GeneralFilter,
    MinimumCompliance,
    PGD,
    MMA,
    OC
)

from pyFANTOM.visualizers import _3d
import cupy as cp
import numpy as np
import matplotlib.image as mpimg
from skimage.measure import find_contours
from skimage.transform import resize
import plotly.graph_objects as go
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_dilation, label
import k3d


class VLLMPointAgent(UserProxyAgent):
    """
    Agent responsible for setting up and running topology optimization.
    Handles mesh creation, boundary conditions, forces, and optimization execution.
    Tracks revision numbers to avoid overwriting previous results.
    """

    def __init__(self, name="VLLMPointAgent", system_message=None, llm_config=None, **kwargs):
        super().__init__(name=name, system_message=system_message, llm_config=llm_config, **kwargs)
        self._ipython = get_ipython()
        self.register_reply(Agent, VLLMPointAgent._generate_retrieve_user_reply, position=2)
        self.revision_number = 0  # 0 = original, 1+ = revisions

        # Plot folder setup
        try:
            self.base_dir = Path(__file__).resolve().parent
        except NameError:
            self.base_dir = Path.cwd()

        self.plot_dir = self.base_dir / "plots_html"
        self.plot_dir.mkdir(exist_ok=True)

        # SAM2 and Molmo placeholders
        self.predictor = SAM2ImagePredictor.from_pretrained(
            "facebook/sam2.1-hiera-large",
            device="cuda:1"
        )
        
        self.processor = AutoProcessor.from_pretrained(
            "allenai/Molmo-7B-O-0924",
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            "allenai/Molmo-7B-O-0924",
            trust_remote_code=True,
            torch_dtype=torch.float32,   # required for GPU memory, changed float16 to float32 otherwise this greatly affects output from models
        ).to("cuda:1")

    # ------------------------------
    # Helper to save matplotlib figures as HTML
    # ------------------------------
    def _save_mpl_fig(self, fig, name):
        html_path = self.plot_dir / f"{name}.html"
        mpld3.save_html(fig, str(html_path))
        plt.close(fig)

    # ------------------------------
    # STEP 0: Retrieve relevant information
    # ------------------------------
    def retrieve_information_from_state(self, state_dir):
        state_dir = Path(state_dir)
    
        nodes = np.load(state_dir / "nodes.npy")
        elements = np.load(state_dir / "elements.npy")
        rho = np.load(state_dir / "rho.npy")
    
        return nodes, elements, rho

    def path_to_2D_screenshot(self):
        return "/orcd/pool/007/istewart/decode/SAM_Molmo_Whisper/demo_data/download-2.png"

    # ------------------------------
    # STEP 1: Helpers for masks and points
    # ------------------------------
    def show_mask(self, mask, plt, random_color=False, borders=True):
        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
        else:
            color = np.array([255/255, 40/255, 50/255, 0.6])
        h, w = mask.shape[-2:]
        mask = mask.astype(np.uint8)
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)

        if borders:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            mask_image = cv2.drawContours(mask_image, contours, -1, (1, 0, 0, 1), thickness=2)
        plt.imshow(mask_image)

    def show_points(self, coords, labels, ax, marker_size=375):
        pos_points = coords[labels==1]
        neg_points = coords[labels==0]
        ax.scatter(pos_points[:,0], pos_points[:,1], color='green', marker='.', s=marker_size, edgecolor='white', linewidth=1.25)
        ax.scatter(neg_points[:,0], neg_points[:,1], color='red', marker='.', s=marker_size, edgecolor='white', linewidth=1.25)

    def show_box(self, box, ax):
        x0, y0 = box[0], box[1]
        w, h = box[2] - box[0], box[3] - box[1]
        ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))

    def show_masks(self, image, masks, scores, point_coords=None, box_coords=None, input_labels=None, borders=True):
        dpi = plt.rcParams['figure.dpi']
        figsize = image.shape[1]/dpi, image.shape[0]/dpi
        fig = plt.figure(figsize=figsize)
        plt.imshow(image)
        for i, (mask, score) in enumerate(zip(masks, scores)):
            if i==0:
                self.show_mask(mask, plt, random_color=False, borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            self.show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            self.show_box(box_coords, plt.gca())
        plt.tight_layout()
        plt.axis('off')
        self._save_mpl_fig(fig, "sam_mask")
        return fig

    # ------------------------------
    # STEP 2: Point and box parsing
    # ------------------------------
    def draw_points_and_box(self, image, points=None, box=None):
        vis = image.copy()
        if box is not None:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255,0,0), 3)
        if points is not None:
            for (x,y) in points:
                cv2.circle(vis, (int(x), int(y)), 5, (0,255,0), 5)
        fig = plt.figure()
        plt.imshow(vis[..., ::-1])
        plt.axis("off")
        self._save_mpl_fig(fig, "draw_points_box")

    def parse_points(self, output_string, image_shape):
        h, w = image_shape[:2]
        matches = re.findall(r'<point[^>]*x="([\d.]+)"[^>]*y="([\d.]+)"', output_string)
        if not matches:
            raise RuntimeError("No <point> tags emitted")
        pts = [(int(float(x)/100*w), int(float(y)/100*h)) for x,y in matches]
        return pts

    def parse_box(self, output_string, image_shape):
        h, w = image_shape[:2]
        matches = re.findall(r'x\d*="([\d.]+)"\s*y\d*="([\d.]+)"', output_string)
        if len(matches)<2:
            raise RuntimeError("Not enough box vertices")
        xs = [float(x)/100*w for x,_ in matches]
        ys = [float(y)/100*h for _,y in matches]
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))
        if x2<=x1 or y2<=y1:
            raise RuntimeError("Degenerate box")
        return np.array([x1, y1, x2, y2], dtype=np.int32)

    def canonical_pil(self, image):
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            return Image.fromarray(image, mode="RGB")
        return image
    
    
    def molmo_call(self, image, prompt):
        pil_image = self.canonical_pil(image)
    
        inputs = self.processor.process(
            images=[pil_image],
            text=prompt
        )
    
        batched = {}
        for k, v in inputs.items():
            if k == "input_ids":
                # [T] -> [1, T]
                batched[k] = v.unsqueeze(0)
    
            elif k in ("images", "image_input_idx", "image_masks"):
                batched[k] = v.unsqueeze(0)
    
            else:
                batched[k] = v
    
        # move to device (fp32 model, so no dtype casting needed)
        batched = {k: v.to(self.model.device) for k, v in batched.items()}
    
        # # --------------------------------------------------
        # # Safety invariants (keep while debugging)
        # # --------------------------------------------------
        # B = batched["input_ids"].shape[0]
    
        # assert batched["images"].dtype == torch.float32
        # assert batched["images"].ndim == 4
        # assert batched["input_ids"].ndim == 2
        # assert batched["image_input_idx"].shape[0] == B
        # assert batched["image_masks"].shape[0] == B
    
        output = self.model.generate_from_batch(
            batched,
            GenerationConfig(max_new_tokens=200),
            tokenizer=self.processor.tokenizer
        )

        gen = output[0, batched["input_ids"].size(1):]
        text = self.processor.tokenizer.decode(gen, skip_special_tokens=True)
    
        print("Molmo output:\n", text)
        return text


    def detect_box(self, image):
        prompt = """
Focus on the curved surface of interest.

Draw a tight bounding box around ONLY that curved surface.
Ignore all other geometry.

Return ONLY:
<box x1=".." y1=".." x2=".." y2=".."/>
"""
        output = self.molmo_call(image, prompt)
        return self.parse_box(output, image.shape)

    def detect_points_in_crop(self, image_crop):
        prompt = """
Place 4 points evenly spaced along the visible top curved surface.
Do NOT place points inside the solid.

Return ONLY:
<point x=".." y=".."/>
<point x=".." y=".."/>
...
"""
        output = self.molmo_call(image_crop, prompt)
        return self.parse_points(output, image_crop.shape)

    def segment(self, image_path):
        image = np.array(Image.open(image_path).convert("RGB"))
        box = self.detect_box(image)
        x1,y1,x2,y2 = box
        image_crop = image[y1:y2, x1:x2]
        points_local = self.detect_points_in_crop(image_crop)
        points_global = [(x+x1, y+y1) for x,y in points_local]
        self.draw_points_and_box(image, points=points_global, box=box)
        self.predictor.set_image(image_crop)
        point_coords = np.array(points_local, dtype=np.float32)
        point_labels = np.ones(len(point_coords), dtype=np.int32)
        masks, scores, _ = self.predictor.predict(point_coords=point_coords, point_labels=point_labels, multimask_output=True)
        best_idx = np.argmax(scores)
        mask_crop = masks[best_idx]
        H, W = image.shape[:2]
        mask_global = np.zeros((H,W), dtype=bool)
        mask_global[y1:y2, x1:x2] = mask_crop
        return mask_global, box, points_global

    # ------------------------------
    # STEP 3: Clean mask
    # ------------------------------
    def clean_mask(self, mask):
        mask_bridge = binary_dilation(mask, structure=np.ones((10,10)))
        labels_arr, num = label(mask_bridge)
        sizes = np.bincount(labels_arr.ravel())
        sizes[0] = 0
        largest_label = sizes.argmax()
        mask_final = (labels_arr==largest_label)
        fig = plt.figure(figsize=(12,4))
        plt.subplot(1,3,1)
        plt.imshow(mask, cmap="gray"); plt.title("Original mask"); plt.axis("off")
        plt.subplot(1,3,2)
        plt.imshow(mask_bridge, cmap="gray"); plt.title("Bridged mask"); plt.axis("off")
        plt.subplot(1,3,3)
        plt.imshow(mask_final, cmap="gray"); plt.title("Final cleaned mask"); plt.axis("off")
        plt.tight_layout()
        self._save_mpl_fig(fig, "mask_cleanup")
        return mask_final

    # ------------------------------
    # STEP 4: Extrude mask selection
    # ------------------------------
    def extruded_mask_selection(self, nodes, elements, rho, front_wire, bbox_min, bbox_max, rho_thresh=0.05):
        nodes_np = cp.asnumpy(nodes) if hasattr(nodes,"get") else nodes
        elements_np = cp.asnumpy(elements) if hasattr(elements,"get") else elements
        rho_np = cp.asnumpy(rho).flatten() if hasattr(rho,"get") else rho.flatten()
        centroids = np.mean(nodes_np[elements_np], axis=1).astype(np.float32)
        active = rho_np > rho_thresh
        z_inside = (centroids[:,2]>=bbox_min[2]) & (centroids[:,2]<=bbox_max[2])
        poly = MplPath(front_wire[:,:2])
        xy_inside = poly.contains_points(centroids[:,:2])
        selected = active & z_inside & xy_inside
        return selected

    def build_extruded_mask_wireframe(self, mask_final, cam_pos, fov_deg, image_height, image_width, z_min, z_max):
        contours = find_contours(mask_final.astype(float), level=0.5)
        contour = max(contours, key=len)
        h, w = image_height, image_width
        aspect = w/h
        f = 1.0 / np.tan(np.radians(fov_deg)*0.5)
        padding = 0.75
        rows, cols = contour[:,0], contour[:,1]
        nx = (cols/w)*2.0-1.0
        ny = 1.0-(rows/h)*2.0
        proj_x = nx*aspect
        proj_y = ny
        z_rel = -(z_max-cam_pos[2])
        rel_x = proj_x*z_rel/(f*padding)
        rel_y = proj_y*z_rel/(f*padding)
        xw = cam_pos[0]+rel_x
        yw = cam_pos[1]+rel_y
        bottom = np.column_stack([xw,yw,np.full_like(xw, z_min)])
        top = np.column_stack([xw,yw,np.full_like(xw, z_max)])
        return bottom, top

    def visualize_centroids_3d_with_extrusion(self, nodes, elements, rho, inside_pts, bottom_wire, top_wire, rho_thresh=0.05):
        nodes_np = cp.asnumpy(nodes) if hasattr(nodes,"get") else nodes
        elements_np = cp.asnumpy(elements) if hasattr(elements,"get") else elements
        rho_np = cp.asnumpy(rho).flatten() if hasattr(rho,"get") else rho.flatten()
        centroids = np.mean(nodes_np[elements_np], axis=1)
        active = rho_np > rho_thresh
        inside = active & inside_pts
        outside = active & ~inside_pts
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(x=centroids[outside,0], y=centroids[outside,1], z=centroids[outside,2], mode="markers",
                                   marker=dict(size=3,color="#39FF14",opacity=0.25), name="Outside"))
        fig.add_trace(go.Scatter3d(x=centroids[inside,0], y=centroids[inside,1], z=centroids[inside,2], mode="markers",
                                   marker=dict(size=5,color="red"), name="Inside"))
        fig.add_trace(go.Scatter3d(x=bottom_wire[:,0], y=bottom_wire[:,1], z=bottom_wire[:,2], mode="lines",
                                   line=dict(color="blue",width=4), name="Extrusion bottom"))
        fig.add_trace(go.Scatter3d(x=top_wire[:,0], y=top_wire[:,1], z=top_wire[:,2], mode="lines",
                                   line=dict(color="blue",width=4), name="Extrusion top"))
        fig.update_layout(scene=dict(aspectmode="data"), title="Centroids with Extruded Mask Wireframe (Perspective)",
                          margin=dict(l=0,r=0,t=40,b=0))
        html_path = self.plot_dir / "centroids_extrusion.html"
        fig.write_html(str(html_path))

    def visualize_centroids_3d(self, nodes, elements, rho, inside_pts, rho_thresh=0.05):
        nodes_np = cp.asnumpy(nodes) if hasattr(nodes,"get") else nodes
        elements_np = cp.asnumpy(elements) if hasattr(elements,"get") else elements
        rho_np = cp.asnumpy(rho).flatten() if hasattr(rho,"get") else rho.flatten()
        centroids = np.mean(nodes_np[elements_np], axis=1)
        if rho_np.shape[0]==nodes_np.shape[0]:
            rho_elem = rho_np[elements_np].mean(axis=1)
        else:
            rho_elem = rho_np
        active = rho_elem>rho_thresh
        inside = inside_pts & active
        outside = (~inside_pts) & active
        plot = k3d.plot(height=900, grid_visible=False, camera_auto_fit=True)
        if outside.any():
            plot += k3d.points(centroids[outside], color=0x888888, point_size=0.02, shader="3d")
        if inside.any():
            plot += k3d.points(centroids[inside], color=0xff0000, point_size=0.04, shader="3d")
        html_path = self.plot_dir / "centroids_k3d.html"
        with open(html_path, "w") as f:
            f.write(plot.get_snapshot())
        return plot

    def get_elements_inside(self, selected, elements):
        elements_np = cp.asnumpy(elements) if hasattr(elements,"get") else elements
        selected_np = cp.asnumpy(selected) if hasattr(selected,"get") else selected
        return elements_np[selected_np]

    # ------------------------------
    # STEP 7: Return only inside_elements
    # ------------------------------
    def _generate_retrieve_user_reply(self, messages=None, sender=None, config=None): 

        
        """Handle incoming setup messages and run full VLLM sequence"""
    
        
        try:            
            # STEP 0: Retrieve FE info from the previous TO agent. 
            last_msg = self._oai_messages[sender][-1]
            payload = json.loads(last_msg["content"])
            state_dir = payload["state"]["state_dir"]
            nodes, elements, rho = self.retrieve_information_from_state(state_dir)
    
            # STEP 1: Load 2D screenshot
            image_path = self.path_to_2D_screenshot()
    
            # STEP 2: Segment mask, box, points
            mask, box, points = self.segment(image_path)
    
            # STEP 3: Clean mask
            mask_final = self.clean_mask(mask)
    
            # STEP 4: Camera & geometry
            nodes_np = cp.asnumpy(nodes) if hasattr(nodes, "get") else nodes
            bbox_min = nodes_np.min(axis=0)
            bbox_max = nodes_np.max(axis=0)
            center = 0.5 * (bbox_min + bbox_max)
            size = np.linalg.norm(bbox_max - bbox_min)
    
            H_IMG, W_IMG = mpimg.imread(image_path).shape[:2]
            cam_pos = np.array([center[0], center[1], center[2] + size])
            z_min, z_max = nodes_np[:,2].min(), nodes_np[:,2].max()
    
            # STEP 5: Build extruded wireframe
            bottom_wire, top_wire = self.build_extruded_mask_wireframe(
                mask_final,
                cam_pos,
                fov_deg=45.0,
                image_height=H_IMG,
                image_width=W_IMG,
                z_min=z_min,
                z_max=z_max,
            )
    
            # STEP 6: Select elements inside extrusion
            inside_pts = self.extruded_mask_selection(
                nodes, elements, rho,
                front_wire=bottom_wire,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
            )
    
            # STEP 7: Extract elements inside
            self.inside_elements = self.get_elements_inside(inside_pts, elements)
    
            # STEP 8: Optionally visualize
            self.visualize_centroids_3d_with_extrusion(
                nodes, elements, rho, inside_pts, bottom_wire, top_wire
            )
            self.visualize_centroids_3d(nodes, elements, rho, inside_pts)

            # STEP 9: save the elements 
            inside_path = Path(state_dir) / "inside_elements.npy"
            np.save(inside_path, self.inside_elements)
    
            # Return only inside_elements
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "status": "Passive element selection complete",
                    "inside_elements_path": str(inside_path),
                    "num_inside_elements": int(self.inside_elements.shape[0]),
                })
            }
    
        except Exception as e:
            import traceback
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "error": str(e),
                    "traceback": traceback.format_exc()
                })
            }
