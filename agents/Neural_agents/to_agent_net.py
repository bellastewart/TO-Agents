import os
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


import time
import math as m
from matplotlib import pyplot as plt
from matplotlib import cm, colors
from skimage import measure
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import json
from typing import List, Dict
from IPython import get_ipython
from autogen import UserProxyAgent, Agent
from agents.Neural_agents.pydantic_agent_net import PydanticAgent
from agents.Neural_agents.pydantic_agent_net import PydanticStructure


import torch

DEVICE = torch.device("cuda")

# ----------------------------
# Unified device (assume CUDA available)
# ----------------------------
DEVICE = torch.device("cuda")

# For closer numeric behavior (TF32 can change results)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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


##############################################################
# FEA class — uses E0, Emin, nu, lx, ly, lz, multigrid
#              params from PydanticAgent config
##############################################################

class FEA:

    def __init__(self, nely, nelx, nelz, E0, Emin, nu,
                 lx, ly, lz, mg_tol, mg_maxiter,
                 loads, load_v, bcs, bc_c):
        self.nely, self.nelx, self.nelz = nely, nelx, nelz
        self.nele = nelx * nely * nelz
        self.penal = 2.0
        self.nu = nu
        self.E0 = E0
        self.Emin = Emin

        physics = LinearElasticity(E=E0, nu=nu)

        mesh = StructuredMesh3D(
            nx=nelx, ny=nely, nz=nelz,
            lx=float(lx), ly=float(ly), lz=float(lz),
            physics=physics
        )

        kernel = StructuredStiffnessKernel(mesh=mesh)
        solver = MultiGrid(kernel=kernel, mesh=mesh, tol=mg_tol, maxiter=mg_maxiter)
        self.FE = FiniteElement(mesh=mesh, kernel=kernel, solver=solver)

        self.FE.reset_dirichlet_boundary_conditions()
        self.FE.reset_forces()

        self.FE.add_dirichlet_boundary_condition(
            positions=bcs, dofs=bc_c, rhs=0.0,
        )
        self.FE.add_point_forces(
            positions=loads, forces=load_v,
        )

    def _to_numpy(self, a):
        try:
            import cupy as cp
            if isinstance(a, cp.ndarray):
                return cp.asnumpy(a)
            if hasattr(a, "get"):
                return a.get()
        except Exception:
            pass
        return np.asarray(a)

    def _to_float(self, x):
        x = self._to_numpy(x)
        return float(np.asarray(x).reshape(()))

    def yxz_to_xyz_flat(self, d_yxz: np.ndarray) -> np.ndarray:
        assert d_yxz.shape == (self.nely, self.nelx, self.nelz)
        d_xyz = np.transpose(d_yxz, (1, 0, 2))
        return d_xyz.reshape(-1, order="C")

    def xyz_flat_to_yxz_flat(self, v_xyz_flat: np.ndarray) -> np.ndarray:
        v_xyz = v_xyz_flat.reshape((self.nelx, self.nely, self.nelz), order="C")
        v_yxz = np.transpose(v_xyz, (1, 0, 2))
        return v_yxz.reshape(-1, order="C")

    # ---- PyTorch replacement for tf.custom_gradient ----
    class _ComplianceCP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_yxz, fea_obj):
            ctx.fea = fea_obj
            ctx.x_shape = tuple(x_yxz.shape)

            x_3d = x_yxz.reshape(fea_obj.nely, fea_obj.nelx, fea_obj.nelz)

            dens_opt_yxz = x_3d.detach().to("cpu").numpy().astype(np.float64)
            dens_fe_yxz = dens_opt_yxz[::-1, :, :]
            dens_np_xyz_flat = fea_obj.yxz_to_xyz_flat(dens_fe_yxz)

            rho_pen_flat = fea_obj.Emin + np.power(dens_np_xyz_flat, fea_obj.penal) * (fea_obj.E0 - fea_obj.Emin)
            U, residual = fea_obj.FE.solve(rho_pen_flat)
            c_val = fea_obj._to_float(fea_obj.FE.rhs.dot(U))

            df_pen = fea_obj._to_numpy(fea_obj.FE.kernel.process_grad(U)).astype(np.float64).reshape(-1).astype(np.float32)

            ctx.df_pen = torch.from_numpy(df_pen).to(DEVICE)
            ctx.penal = float(fea_obj.penal)
            ctx.E0 = float(fea_obj.E0)
            ctx.Emin = float(fea_obj.Emin)
            ctx.nely = int(fea_obj.nely)
            ctx.nelx = int(fea_obj.nelx)
            ctx.nelz = int(fea_obj.nelz)

            ctx.save_for_backward(x_yxz)

            out = torch.tensor(c_val, dtype=torch.float32, device=DEVICE)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (x_yxz,) = ctx.saved_tensors
            x_3d = x_yxz.reshape(ctx.nely, ctx.nelx, ctx.nelz)

            # dens_fe_yxz = reverse along y (axis 0)
            dens_fe_yxz = torch.flip(x_3d, dims=[0])

            # yxz_to_xyz_flat (torch version): transpose (1,0,2) then flatten
            dens_fe_xyz = dens_fe_yxz.permute(1, 0, 2).contiguous()
            dens_fe_xyz_flat = dens_fe_xyz.reshape(-1)

            # d_rho_pen/d_rho
            penal = ctx.penal
            d_rho_pen_d_rho_xyz = (penal * torch.pow(dens_fe_xyz_flat, penal - 1.0) * (ctx.E0 - ctx.Emin))

            g_xyz_flat = grad_out * d_rho_pen_d_rho_xyz * ctx.df_pen

            # xyz_flat_to_yxz_flat (torch): reshape (nelx,nely,nelz)->permute (1,0,2)->flatten
            g_xyz = g_xyz_flat.reshape(ctx.nelx, ctx.nely, ctx.nelz)
            g_yxz = g_xyz.permute(1, 0, 2).contiguous()

            # g_opt_yxz = reverse along y to undo FE flip
            g_opt_yxz = torch.flip(g_yxz, dims=[0])

            g_out = g_opt_yxz.reshape(ctx.x_shape)
            return g_out, None

    def compliance_cp(self, x_yxz):
        x_yxz = x_yxz.to(device=DEVICE, dtype=torch.float32)
        return FEA._ComplianceCP.apply(x_yxz, self)


##############################################################
# Helper functions for rotation / additive manufacturing
##############################################################

def r3d_tf(angle):
    sx = torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
    sy = torch.sin(angle[0, 0])
    sz = torch.sin(angle[0, 1])
    cx = torch.tensor(1.0, dtype=torch.float32, device=DEVICE)
    cy = torch.cos(angle[0, 0])
    cz = torch.cos(angle[0, 1])
    m00 = cy * cz
    m01 = (sx * sy * cz) - (cx * sz)
    m02 = (cx * sy * cz) + (sx * sz)
    m10 = cy * sz
    m11 = (sx * sy * sz) + (cx * cz)
    m12 = (cx * sy * sz) - (sx * cz)
    m20 = -sy
    m21 = sx * cy
    m22 = cx * cy
    matrix = torch.stack((m00, m10, m20, m01, m11, m21, m02, m12, m22), dim=-1)
    return matrix.reshape(3, 3).t()

def r3d_tf2(angle):
    return r3d_tf(angle * torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=DEVICE)) @ \
           r3d_tf(angle * torch.tensor([[0.0, 1.0]], dtype=torch.float32, device=DEVICE))

def euler2vec(rot):
    vecX = torch.sin(rot[:, 1:2])
    vecZ = -torch.cos(torch.tensor(0.5 * m.pi, device=DEVICE, dtype=torch.float32) - rot[:, 0:1]) * torch.cos(rot[:, 1:2])
    vecY = torch.sin(torch.tensor(0.5 * m.pi, device=DEVICE, dtype=torch.float32) - rot[:, 0:1]) * torch.cos(rot[:, 1:2])
    return torch.cat([vecY, vecX, vecZ], dim=1)


##############################################################
# nnopt class — uses E0, Emin, nu, lx, ly, lz, multigrid
#               params from PydanticAgent config
##############################################################

class nnopt:

    def __init__(self, nelx, nely, nelz, vf,
                 E0, Emin, nu,
                 lx, ly, lz,
                 mg_tol, mg_maxiter,
                 loads, load_v, bcs, bc_c,
                 w_SV, high_band, n_kernel, w_comp, w_vf,
                 directory_path, defer_c0=False):
        self.nely, self.nelx, self.nelz = nely, nelx, nelz
        self.nele = self.nelz * self.nely * self.nelx
        self.nelm = max(nelx, nely, nelz)
        self.volfrac = vf

        self.E0 = E0
        self.Emin = Emin
        self.nu = nu

        self.FEA = FEA(self.nely, self.nelx, self.nelz,
                       self.E0, self.Emin, self.nu,
                       lx, ly, lz,
                       mg_tol, mg_maxiter,
                       # loads, load_v, bcs, bc_c*0.0+1.0) # changed here
                       loads, load_v, bcs, bc_c)

        self.xPhys_final_np = np.ones([nely, nelx, nelz]) * vf
        self.m_dir = [0, 0, 0, 0, 0, 0]
        self.c_dir = [0, 0, 0]
        self.a_dir = [0, 0, 0, 0, 0, 0]
        self.soa = 45.0
        SV_init = 0.0
        self.SV_init = 0.0
        self.w_SV = w_SV
        self.SV_delta = (self.w_SV * 10.0 - self.SV_init) / 100.0
        self.SV_coeff = SV_init

        self.directory_path = directory_path
        self.unrestricted = True
        self.total_epoch = 0

        def dl_linspace(nele, SS):
            return np.linspace(-(nele - 1) / (2 * self.nelm), (nele - 1) / (2 * self.nelm), nele * SS)

        c_y, c_x, c_z = np.meshgrid(dl_linspace(nely, 1), dl_linspace(nelx, 1), dl_linspace(nelz, 1), indexing='ij')
        dlX = np.stack((c_y.reshape([-1]), c_x.reshape([-1]), c_z.reshape([-1])), axis=1).reshape([-1, 3])
        self.dlX = torch.tensor(dlX, dtype=torch.float32, device=DEVICE) * torch.tensor([[-1.0, 1.0, 1.0]], dtype=torch.float32, device=DEVICE)

        c_y, c_x, c_z = np.meshgrid(dl_linspace(nely, 2), dl_linspace(nelx, 2), dl_linspace(nelz, 2), indexing='ij')
        dlXSS = np.stack((c_y.reshape([-1]), c_x.reshape([-1]), c_z.reshape([-1])), axis=1).reshape([-1, 3])
        self.dlXSS = torch.tensor(dlXSS, dtype=torch.float32, device=DEVICE) * torch.tensor([[-1.0, 1.0, 1.0]], dtype=torch.float32, device=DEVICE)

        low_band = 0.0
        self.high_band = high_band
        self.n_kernel = n_kernel
        c_y, c_x, c_z = np.meshgrid(
            np.linspace([-self.high_band, low_band], [-low_band, self.high_band], self.n_kernel).reshape([-1]),
            np.linspace([-self.high_band, low_band], [-low_band, self.high_band], self.n_kernel).reshape([-1]),
            np.linspace([-self.high_band, low_band], [-low_band, self.high_band], self.n_kernel).reshape([-1]),
            indexing='ij')
        dlInit = np.stack((c_y.reshape([-1]), c_x.reshape([-1]), c_z.reshape([-1])), axis=0)

        self.kernel = torch.nn.Parameter(torch.tensor(dlInit, dtype=torch.float32, device=DEVICE), requires_grad=True)
        self.weights1 = torch.nn.Parameter(torch.zeros([dlInit.shape[1], 1], dtype=torch.float32, device=DEVICE), requires_grad=True)

        self.to_optimizer = torch.optim.Adam([self.weights1, self.kernel], lr=0.002, betas=(0.9, 0.999), eps=1e-7)
        self.lbd = 1.0

        self.penal_init = 2.0
        self.penal_max = 4.0
        self.penal_delta = 0.01

        self.alpha_init = 1
        self.alpha_max = 10
        self.alpha_delta = 0.05

        self.log_sv = []
        self.log_compliance = []
        self.log_vf = []
        self.debug = False

        self.w_comp = w_comp
        self.dlX_scale = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=DEVICE)
        self.w_vf = w_vf

        if defer_c0:
            self.c_0 = 1.0  # placeholder — must be set by caller after forces are applied
        else:
            with torch.no_grad():
                c0_t = self.FEA.compliance_cp(torch.ones([1, self.nele], dtype=torch.float32, device=DEVICE) * float(self.volfrac))
            self.c_0 = float(c0_t.detach().cpu().item())

    def init_3axis(self, m_dir):
        self.m_dir = m_dir
        self.unrestricted = False

    def init_m_additive(self, a_dir, soa=45.0):
        self.a_dir = a_dir
        self.soa = soa
        self.unrestricted = False

    def rbnn(self, coords):
        scale = np.sqrt(-(1 / (20.0))**2 / (2 * np.log(0.04)))
        layer1 = torch.cos(coords @ ((1.0 / scale) * self.kernel) + torch.ones([1, self.kernel.shape[1]], device=DEVICE, dtype=torch.float32))
        rho = torch.sigmoid(layer1 @ self.weights1)
        return rho

    def drbnn(self, coords):
        coords_ = coords.detach().clone().requires_grad_(True)
        xPhys = self.rbnn(coords_)
        grad = torch.autograd.grad(
            outputs=xPhys,
            inputs=coords_,
            grad_outputs=torch.ones_like(xPhys),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        return grad

    def apply_m_dir(self, xPhys_3d, axis, reverse):
        if reverse:
            P_c = torch.flip(torch.cumsum(torch.flip(xPhys_3d, dims=[axis]), dim=axis), dims=[axis])
        else:
            P_c = torch.cumsum(xPhys_3d, dim=axis)
        P_c_f = 1.0 / (1.0 + torch.exp(-10.0 * (P_c - 0.5)))
        sv = P_c_f * (1.0 - xPhys_3d)
        return sv

    def m_loss(self, xPhys_3d):
        sv = torch.ones([self.nely, self.nelx, self.nelz], dtype=torch.float32, device=DEVICE)
        if self.m_dir[0]: sv = sv * self.apply_m_dir(xPhys_3d, 0, True)
        if self.m_dir[1]: sv = sv * self.apply_m_dir(xPhys_3d, 0, False)
        if self.m_dir[2]: sv = sv * self.apply_m_dir(xPhys_3d, 1, False)
        if self.m_dir[3]: sv = sv * self.apply_m_dir(xPhys_3d, 1, True)
        if self.m_dir[4]: sv = sv * self.apply_m_dir(xPhys_3d, 2, False)
        if self.m_dir[5]: sv = sv * self.apply_m_dir(xPhys_3d, 2, True)
        return sv

    def overhang(self, xPhys, drho_dcoord, rx, rz, axis, reverse):
        angle = torch.tensor([[rx, rz]], dtype=torch.float32, device=DEVICE)
        dr_dcn = drho_dcoord / torch.sqrt(torch.sum(drho_dcoord**2.0, dim=1, keepdim=True) + 0.01)
        b = euler2vec(angle)
        cos_alpha_n = (b @ dr_dcn.t()).reshape(self.nely, self.nelx, self.nelz)
        cos_alpha_over = cos_alpha_n - torch.cos(torch.tensor(self.soa * 0.0174533, dtype=torch.float32, device=DEVICE))
        h_cos_alpha = 1.0 / (1.0 + torch.exp(-2.0 * 10.0 * (cos_alpha_over + 0.0)))
        P_alpha = h_cos_alpha * cos_alpha_n
        xPhys_3d = xPhys.reshape(self.nely, self.nelx, self.nelz)
        if reverse:
            P_c = torch.flip(torch.cumsum(torch.flip(P_alpha, dims=[axis]), dim=axis), dims=[axis])
        else:
            P_c = torch.cumsum(P_alpha, dim=axis)
        P_c_f = 1.0 / (1.0 + torch.exp(-10.0 * (P_c - 2.0)))
        sv = P_c_f * (1.0 - xPhys_3d)
        return sv

    def sv_loss(self, xPhys, drho_dcoord):
        sv = torch.ones([self.nely, self.nelx, self.nelz], dtype=torch.float32, device=DEVICE)
        if self.a_dir[0]: sv = sv * self.overhang(xPhys, drho_dcoord, 0.0, 0.0, 0, False)
        if self.a_dir[1]: sv = sv * self.overhang(xPhys, drho_dcoord, m.pi, 0, 0, True)
        if self.a_dir[2]: sv = sv * self.overhang(xPhys, drho_dcoord, 0, 0.5 * m.pi, 1, True)
        if self.a_dir[3]: sv = sv * self.overhang(xPhys, drho_dcoord, 0, -0.5 * m.pi, 1, False)
        if self.a_dir[4]: sv = sv * self.overhang(xPhys, drho_dcoord, -0.5 * m.pi, 0, 2, True)
        if self.a_dir[5]: sv = sv * self.overhang(xPhys, drho_dcoord, 0.5 * m.pi, 0, 2, False)
        return sv

    def model_loss(self, epoch):
        xPhys = self.rbnn(self.dlX)
        xPhys_3d = xPhys.reshape(self.nely, self.nelx, self.nelz)
        penal = min(self.penal_init + self.penal_delta * epoch, self.penal_max)
        alpha = min(self.alpha_init + self.alpha_delta * epoch, self.alpha_max)
        self.FEA.penal = penal
        c = self.FEA.compliance_cp(xPhys_3d)
        vf = torch.mean(xPhys)

        if epoch > 50:
            self.SV_coeff = max(min(self.SV_coeff + self.SV_delta, self.w_SV * 10.0), self.SV_init)
        else:
            self.SV_coeff = 0.0

        if self.unrestricted:
            loss_height = torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
            loss = self.w_comp * c / self.c_0 + self.w_vf * alpha * (vf / self.volfrac - 1.0)**2
        elif sum(self.m_dir) > 0:
            loss_height = torch.mean(self.m_loss(xPhys_3d))
            loss = (self.w_comp * c / self.c_0
                    + self.w_vf * alpha * (vf / self.volfrac - 1.0)**2
                    + self.SV_coeff * loss_height**2
                    + float(self.lbd) * loss_height)
            self.lbd = float(self.lbd) + float(self.SV_coeff) * float(loss_height.detach().cpu().item())
        elif sum(self.a_dir) > 0:
            drho_dcoord = self.drbnn(self.dlX)
            loss_height = torch.mean(self.sv_loss(xPhys, drho_dcoord))
            loss = (self.w_comp * c / self.c_0
                    + self.w_vf * alpha * (vf / self.volfrac - 1.0)**2
                    + self.SV_coeff * loss_height)

        if self.debug:
            print('Epoch:', epoch, ',Penal:', penal, ',Alpha:', alpha,
                  ',Lambda SV:', self.SV_coeff, ',Lambda:', self.lbd)
            print('Compliance:', float(c.detach().cpu().item()), ", VF:",
                  float(vf.detach().cpu().item()), ', Total Loss:',
                  float(loss.detach().cpu().item()), ', SV loss:',
                  float(loss_height.detach().cpu().item()))

        self.log_sv.append(float(loss_height.detach().cpu().item()))
        self.log_compliance.append(float(c.detach().cpu().item()))
        self.log_vf.append(float(vf.detach().cpu().item()))
        self.xPhys_final_np = xPhys.detach().cpu().numpy().reshape([self.nely, self.nelx, self.nelz])
        return loss

    def train_step(self, epoch):
        self.to_optimizer.zero_grad(set_to_none=True)
        loss = self.model_loss(epoch)
        loss.backward()
        self.to_optimizer.step()

    def plot_params(self):
        plt.figure(figsize=(20, 5))
        plt.subplot(1, 3, 1)
        plt.title('Volume Fraction vs Iteration')
        plt.xlabel('iteration'); plt.ylabel('VF')
        plt.plot(self.log_vf)
        plt.subplot(1, 3, 2)
        plt.title('Compliance vs Iteration')
        plt.xlabel('iteration'); plt.ylabel('Compliance')
        plt.plot(self.log_compliance)
        plt.subplot(1, 3, 3)
        plt.title('Manufacturing loss vs Iteration')
        plt.xlabel('iteration'); plt.ylabel('loss')
        plt.plot(self.log_sv)

    def display_seg(self, xPhys):
        plt.figure(figsize=(15, 15))
        xPhys = xPhys.reshape(self.nely, self.nelx, self.nelz)
        plt.imshow(torch.mean(xPhys, dim=2).detach().cpu().numpy(), vmin=0, vmax=1, cmap='seismic')
        plt.show()

    def plot_iso(self, xPhys, svs, elev=-26, az=66, roll=180, save_plot=True, save_mesh=False):
        fig = plt.figure(figsize=(2, 2), dpi=300)
        ax = fig.add_subplot(1, 1, 1, projection='3d')
        combined = [xPhys, svs]
        nely1, nelx1, nelz1 = xPhys.shape
        nelm1 = max(nely1, nelx1, nelz1)
        vvv = []
        fc = []
        for i, rho in enumerate(combined):
            if rho.any():
                padding = np.zeros([nely1 + 2, nelx1 + 2, nelz1 + 2])
                padding[1:-1, 1:-1, 1:-1] = np.copy(rho)
                verts, faces, normals, values = measure.marching_cubes(
                    padding, 0.2, step_size=1, allow_degenerate=False, gradient_direction='ascent')
                ls = LightSource(100, -30)
                f_norm = -np.array([np.array(
                    (np.sum(normals[face[:], 0] / 3),
                     np.sum(normals[face[:], 1] / 3),
                     np.sum(normals[face[:], 2] / 3))
                    / np.sqrt(np.sum(normals[face[:], 0] / 3)**2
                              + np.sum(normals[face[:], 1] / 3)**2
                              + np.sum(normals[face[:], 2] / 3)**2))
                    for face in faces])
                cl = ls.shade_normals(f_norm, fraction=1.0)
                vertices = np.take(verts, faces, axis=0) / nelx1 * (
                    np.array([[nelm1 / nely1, nelm1 / nelm1, nelm1 / nelz1]]))
                shade_mapper = cm.ScalarMappable(
                    norm=colors.Normalize(vmin=0.0, vmax=1.0, clip=True), cmap=cm.gray)
                shade = shade_mapper.to_rgba(cl).reshape([-1, 4])
                if i == 1:
                    shade = shade * np.array([[1.0, 0.1, 0.1, 1.0]])
                vvv.append(vertices)
                fc.append(shade)
        vvv = np.concatenate(vvv, axis=0)
        fcs = np.concatenate(fc, axis=0)
        mesh_3d = Poly3DCollection(vvv)
        mesh_3d.set_facecolor(fcs)
        mesh_3d.set_edgecolor(fcs)
        ax.add_collection3d(mesh_3d)
        ax.view_init(elev, az, roll, vertical_axis='x')
        ax.set_box_aspect(aspect=(nely1, nelx1, nelz1))
        ax.set_axis_off()
        if save_mesh:
            padding = np.zeros([nely1 + 2, nelx1 + 2, nelz1 + 2])
            padding[1:-1, 1:-1, 1:-1] = np.copy(xPhys)
            xPhysr = np.rot90(padding, k=3, axes=(0, 1))
            verts, faces, normals, values = measure.marching_cubes(xPhysr, 0.2)
            verts = (verts - 0.5) * (0.001 / 0.001)
            with open(os.path.join(self.directory_path, "xPhys_iso.obj"), 'w') as file:
                for item in verts:
                    file.write(f"v {item[0]} {item[1]} {item[2]}\n")
                for item in normals:
                    file.write(f"vn {-item[0]} {-item[1]} {-item[2]}\n")
                for item in faces:
                    idx_0 = item[0] + 1
                    idx_1 = item[1] + 1
                    idx_2 = item[2] + 1
                    file.write(f"f {idx_0}//{idx_0} {idx_1}//{idx_1} {idx_2}//{idx_2}\n")
        if not save_plot:
            plt.show()

    def fit(self, epochs):
        for epoch in range(epochs):
            self.total_epoch = self.total_epoch + 1
            self.train_step(self.total_epoch)
            print("Epoch: ", self.total_epoch)

    def m_sv(self, index):
        xPhys_3d = self.rbnn(self.dlX).reshape(self.nely, self.nelx, self.nelz)
        if index == 0: return self.apply_m_dir(xPhys_3d, 0, True)
        if index == 1: return self.apply_m_dir(xPhys_3d, 0, False)
        if index == 2: return self.apply_m_dir(xPhys_3d, 1, False)
        if index == 3: return self.apply_m_dir(xPhys_3d, 1, True)
        if index == 4: return self.apply_m_dir(xPhys_3d, 2, False)
        if index == 5: return self.apply_m_dir(xPhys_3d, 2, True)

    def save_result(self):
        np.save(os.path.join(self.directory_path, 'weights.npy'), self.weights1.detach().cpu().numpy())
        np.save(os.path.join(self.directory_path, 'kernel.npy'), self.kernel.detach().cpu().numpy())
        np.save(os.path.join(self.directory_path, 'loc_c.npy'), np.array(self.log_compliance))
        xPhys = self.rbnn(self.dlX).detach().cpu().numpy().reshape([self.nely, self.nelx, self.nelz])
        xPhysSS = self.rbnn(self.dlXSS).detach().cpu().numpy().reshape([self.nely * 2, self.nelx * 2, self.nelz * 2])
        np.save(os.path.join(self.directory_path, 'xPhys.npy'), xPhys)
        VIEWS_6 = [
            {"label": "x+", "elev": 0, "az": 180, "roll": 180},
            {"label": "x-", "elev": 0, "az": 0,   "roll": 180},
            {"label": "y+", "elev": 90, "az": 0,  "roll": -90},
            {"label": "y-", "elev": -90, "az": -180, "roll": 90},
            {"label": "z+", "elev": 0, "az": -90, "roll": 180},
            {"label": "z-", "elev": 0, "az": 90,  "roll": 180},
        ]
        for v in VIEWS_6:
            self.plot_iso(xPhys, xPhys * 0.0, elev=v["elev"], az=v["az"],
                          roll=v["roll"], save_plot=True, save_mesh=False)
            plt.savefig(os.path.join(self.directory_path, f"xPhys_iso_{v['label']}.png"))
            plt.close()
        self.plot_iso(xPhys, xPhys * 0.0, save_plot=True, save_mesh=True)
        plt.savefig(os.path.join(self.directory_path, "xPhys_iso.png"))
        plt.close()
        result_json = {
            "vf": np.array2string(np.array(self.log_vf[-1]), precision=2, separator=', '),
            "compliance": np.array2string(np.array(self.log_compliance[-1]), precision=2, separator=', '),
            "sv": np.array2string(np.array(self.log_sv[-1]), precision=4, separator=', ')
        }
        with open(os.path.join(self.directory_path, "opt_result.json"), "w") as f:
            json.dump(result_json, f, indent=4)


##############################################################
## TOAgent
##############################################################

class TOAgent(UserProxyAgent):

    DIRECTION_MAP = {"y+": 0, "y-": 1, "x+": 2, "x-": 3, "z+": 4, "z-": 5}

    def __init__(self, name="TOAgent", system_message=None, llm_config=None, **kwargs):
        super().__init__(name=name, system_message=system_message, llm_config=llm_config, **kwargs)
        self._ipython = get_ipython()
        self.register_reply(Agent, TOAgent._generate_retrieve_user_reply, position=2)
        self.revision_number = 0

    @staticmethod
    def _build_node_grid(mesh_params):
        nx, ny, nz = mesh_params["nx"], mesh_params["ny"], mesh_params["nz"]
        lx = float(mesh_params.get("lx", nx))
        ly = float(mesh_params.get("ly", ny))
        lz = float(mesh_params.get("lz", nz))
        xs = np.linspace(0, lx, nx + 1)
        ys = np.linspace(0, ly, ny + 1)
        zs = np.linspace(0, lz, nz + 1)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        return coords, (nx, ny, nz, lx, ly, lz)

    @staticmethod
    def _select_nodes(node_coords, rules, tol=1e-6):
        axis_map = {"x": 0, "y": 1, "z": 2}
        mask = np.ones(node_coords.shape[0], dtype=bool)
        for rule in rules:
            idx = axis_map[rule["axis"]]
            op = rule.get("operator", "equals")
            val = rule["value"]
            if op == "equals":     mask &= np.abs(node_coords[:, idx] - val) < tol
            elif op == "greater_than": mask &= node_coords[:, idx] > val
            elif op == "less_than":    mask &= node_coords[:, idx] < val
            elif op == "between":
                mask &= (node_coords[:, idx] > val) & (node_coords[:, idx] < rule.get("value_max"))
            else: raise ValueError(f"Unknown operator: {op}")
        return mask

    # def _resolve_bcs(self, node_coords, bc_list):
    #     dof_map = {"ux": 0, "uy": 1, "uz": 2}
    #     all_positions, all_dof_masks = [], []
    #     for bc in bc_list:
    #         sel = bc["selection"]
    #         mask = self._select_nodes(node_coords, sel.get("rules", []), sel.get("tolerance", 1e-6))
    #         selected = node_coords[mask]
    #         if selected.shape[0] == 0:
    #             print(f"⚠️ BC '{bc.get('name')}' selects no nodes."); continue
    #         for dof_name, dof_value in bc["dofs"].items():
    #             if dof_value is not None:
    #                 dof_mask = np.zeros((1, 3), dtype=np.int32)
    #                 dof_mask[0, dof_map[dof_name]] = 1
    #                 all_positions.append(selected.astype(np.float64))
    #                 all_dof_masks.append(dof_mask)
    #                 print(f"✅ BC '{bc.get('name')}': {selected.shape[0]} nodes, DOF {dof_name}={dof_value}")
    #     return all_positions, all_dof_masks

    def _resolve_bcs(self, node_coords, bc_list):
        dof_map = {"ux": 0, "uy": 1, "uz": 2}
        all_positions, all_dof_masks = [], []
        for bc in bc_list:
            sel = bc["selection"]
            mask = self._select_nodes(node_coords, sel.get("rules", []), sel.get("tolerance", 1e-6))
            selected = node_coords[mask]
            if selected.shape[0] == 0:
                print(f"⚠️ BC '{bc.get('name')}' selects no nodes."); continue
            
            # Combine all constrained DOFs into ONE mask
            dof_mask = np.zeros((1, 3), dtype=np.int32)
            for dof_name, dof_value in bc["dofs"].items():
                if dof_value is not None:
                    dof_mask[0, dof_map[dof_name]] = 1
            
            if dof_mask.sum() == 0:
                continue
                
            all_positions.append(selected.astype(np.float64))
            all_dof_masks.append(dof_mask)
            print(f"✅ BC '{bc.get('name')}': {selected.shape[0]} nodes, DOF mask={dof_mask[0]}")
        return all_positions, all_dof_masks
    

    def _resolve_forces(self, node_coords, force_list):
        """
        Resolve non-diagonal forces into (positions, force_vectors) pairs.
        Diagonal forces are skipped here and handled separately by
        _apply_diagonal_forces() after nnopt is created (needs mesh.nodes).

        Returns:
            all_positions, all_forces: lists for normal (non-diag) forces
            diag_force_specs: list of force specs that contain diag rules
        """
        all_positions, all_forces = [], []
        diag_force_specs = []

        for fs in force_list:
            sel = fs["selection"]
            rules = sel.get("rules", [])

            has_diag = any(r.get("axis") == "diag" for r in rules)
            if has_diag:
                diag_force_specs.append(fs)
                continue

            mask = self._select_nodes(node_coords, rules, sel.get("tolerance", 1e-3))
            selected = node_coords[mask]
            if selected.shape[0] == 0:
                print(f"⚠️ Force '{fs.get('name')}' selects no nodes."); continue
            fvec = np.array([[fs["forces"].get("fx") or 0.0, fs["forces"].get("fy") or 0.0,
                              fs["forces"].get("fz") or 0.0]], dtype=np.float64)
            if fs.get("divide_by_num_nodes", False):
                fvec = fvec / selected.shape[0]
            all_positions.append(selected.astype(np.float64))
            all_forces.append(fvec)
            print(f"✅ Force '{fs.get('name')}': {selected.shape[0]} nodes, F={fvec[0]}")

        return all_positions, all_forces, diag_force_specs

    @staticmethod
    def _apply_diagonal_forces(FE, mesh_nodes, diag_force_specs):
        """
        Apply diagonal forces using the actual mesh nodes.
        """
        try:
            import cupy as cp
            nodes_np = cp.asnumpy(mesh_nodes) if isinstance(mesh_nodes, cp.ndarray) else np.asarray(mesh_nodes)
        except ImportError:
            nodes_np = np.asarray(mesh_nodes)

        if len(diag_force_specs) == 0:
            return

        # diag_coord = nodes_np[:, 1] - (0.5 - 0.5 * nodes_np[:, 0])
        y_max = nodes_np[:, 1].max()
        x_max = nodes_np[:, 0].max()
        diag_coord = nodes_np[:, 1] - (y_max - y_max * (nodes_np[:, 0] / x_max))


        # diag_tol = 1e-3
        y_spacing = (nodes_np[:, 1].max() - nodes_np[:, 1].min()) / max(1, len(np.unique(nodes_np[:, 1])) - 1)
        diag_tol = 0.5 * y_spacing
        
        diag_node_ids = np.where(np.abs(diag_coord) < diag_tol)[0]

        x_coords = nodes_np[diag_node_ids, 0]
        x_min, x_max = nodes_np[:, 0].min(), nodes_np[:, 0].max()
        x_range = x_max - x_min
        filtered_mask = (x_coords > x_min + 0.05 * x_range) & (x_coords < x_max - 0.05 * x_range)
        filtered_node_ids = diag_node_ids[filtered_mask].astype(np.int32)

        if filtered_node_ids.size == 0:
            print("⚠️ No diagonal nodes found after filtering.")
            return

        for fs in diag_force_specs:
            forces = fs["forces"]
            n = len(filtered_node_ids)
            force_per_node = np.array([
                (forces.get("fx") or 0.0) / n,
                (forces.get("fy") or 0.0) / n,
                (forces.get("fz") or 0.0) / n,
            ], dtype=np.float64)
            force_vec = np.tile(force_per_node, (n, 1))

            FE.add_point_forces(
                node_ids=filtered_node_ids,
                forces=force_vec
            )

            total_f = [forces.get("fx") or 0.0, forces.get("fy") or 0.0, forces.get("fz") or 0.0]
            print(f"✅ Applied diagonal force '{fs.get('name')}': {n} nodes, "
                  f"total F={total_f}")

    # ------------------------------------------------------------------
    # Build & run
    # ------------------------------------------------------------------

    def build_and_run(self, TO_results: Dict):

        print(f"🔥 PyTorch using: {torch.cuda.get_device_name(0)}")
        print(f"🔥 GPU index (visible): {torch.cuda.current_device()}")
        print(f"🔥 CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    
        mesh_p = TO_results["mesh"]
        physics_p = TO_results["physics"]
        multigrid_p = TO_results.get("multigrid", {})
        mfg = TO_results.get("manufacturing", {})
        problem_p = TO_results.get("problem", {})
        opt_settings = TO_results.get("optimization_settings", {})

        nelx, nely, nelz = mesh_p["nx"], mesh_p["ny"], mesh_p["nz"]
        lx = float(mesh_p.get("lx", nelx))
        ly = float(mesh_p.get("ly", nely))
        lz = float(mesh_p.get("lz", nelz))

        E0 = float(physics_p.get("E", 1.0))
        nu = float(physics_p.get("nu", 0.3))
        Emin = E0 * 1e-6

        mg_tol = float(multigrid_p.get("tol", 1e-4))
        mg_maxiter = int(multigrid_p.get("maxiter", 200))

        volfrac = problem_p.get("volume_fraction", [0.2])[0]
        num_iterations = opt_settings.get("num_iterations", 200)

        node_coords, _ = self._build_node_grid(mesh_p)
        bc_positions, bc_dofs = self._resolve_bcs(node_coords, TO_results.get("bc", []))
        
        print("\n📌 Boundary Conditions Debug:")
        print(f"Number of BC groups: {len(bc_positions)}")
        for i, (pos, dof) in enumerate(zip(bc_positions, bc_dofs)):
            print(f"  BC[{i}] positions shape: {pos.shape}")
            print(f"  BC[{i}] dofs shape: {dof.shape}")
            print(f"  BC[{i}] positions sample:\n{pos[:5]}")
            print(f"  BC[{i}] dofs sample:\n{dof[:5]}")
    
        
        force_positions, force_vectors, diag_force_specs = self._resolve_forces(
            node_coords, TO_results.get("forces", []))

        # If the only forces are diagonal, we must defer c_0 (no real forces yet)
        has_only_diag_forces = len(force_positions) == 0 and len(diag_force_specs) > 0

        # When no normal forces exist, we still need a dummy force for FEA constructor,
        # but we must NOT compute c_0 with it (it would be zero/nan)
        init_bc_pos = bc_positions[0] if bc_positions else np.zeros((1, 3), dtype=np.float64)
        init_bc_dof = bc_dofs[0] if bc_dofs else np.ones((1, 3), dtype=np.int32)
        init_f_pos = force_positions[0] if force_positions else np.zeros((1, 3), dtype=np.float64)
        init_f_vec = force_vectors[0] if force_vectors else np.zeros((1, 3), dtype=np.float64)

        directory_path = "results" if self.revision_number == 0 else f"results_revision_{self.revision_number}"
        os.makedirs(directory_path, exist_ok=True)

        w_SV = mfg.get("w_SV", 0.0)
        high_band = mfg.get("high_band", 3.0)
        n_kernel = mfg.get("n_kernel", 10)
        w_comp = mfg.get("w_comp", 1.0)
        w_vf = mfg.get("w_vf", 1.0)

        print(f"\n🔧 Creating nnopt: {nelx}x{nely}x{nelz}, "
              f"lx={lx}, ly={ly}, lz={lz}, "
              f"E0={E0}, nu={nu}, Emin={Emin}, "
              f"mg_tol={mg_tol}, mg_maxiter={mg_maxiter}, vf={volfrac}")

        opt = nnopt(
            nelx=nelx, nely=nely, nelz=nelz, vf=volfrac,
            E0=E0, Emin=Emin, nu=nu,
            lx=lx, ly=ly, lz=lz,
            mg_tol=mg_tol, mg_maxiter=mg_maxiter,
            loads=init_f_pos, load_v=init_f_vec,
            bcs=init_bc_pos, bc_c=init_bc_dof,
            w_SV=w_SV, high_band=high_band, n_kernel=n_kernel,
            w_comp=w_comp, w_vf=w_vf,
            directory_path=directory_path,
            defer_c0=has_only_diag_forces,
        )

        for pos, dof in zip(bc_positions[1:], bc_dofs[1:]):
            opt.FEA.FE.add_dirichlet_boundary_condition(positions=pos, dofs=dof, rhs=0.0)
        for pos, fvec in zip(force_positions[1:], force_vectors[1:]):
            opt.FEA.FE.add_point_forces(positions=pos, forces=fvec)

        # ---- apply diagonal forces (requires real mesh nodes) ----
        if diag_force_specs:
            # If we had a dummy zero force from constructor, reset forces first
            if has_only_diag_forces:
                opt.FEA.FE.reset_forces()

            self._apply_diagonal_forces(
                opt.FEA.FE, opt.FEA.FE.mesh.nodes, diag_force_specs
            )
            # Compute (or recompute) c_0 now that real forces are applied
            with torch.no_grad():
                c0_t = opt.FEA.compliance_cp(torch.ones([1, opt.nele], dtype=torch.float32, device=DEVICE) * opt.volfrac)
            opt.c_0 = float(c0_t.detach().cpu().item())
            print(f"🔄 Computed c_0 = {opt.c_0:.4f} (after diagonal forces)")

        mfg_method = mfg.get("manufacturing_method", "Vanilla")
        direction = mfg.get("direction", "")
        if mfg_method in ("Subtractive", "Additive", "Casting", "Forging"):
            orientation_bool = self._direction_to_bool(direction)
            if mfg_method == "Subtractive":
                opt.init_3axis(orientation_bool)
            elif mfg_method == "Additive":
                opt.init_m_additive(orientation_bool)
            else:
                opt.init_3axis(orientation_bool)
            print(f"✅ Manufacturing: {mfg_method}, direction={direction}, bool={orientation_bool}")
        else:
            opt.unrestricted = True
            print("✅ Manufacturing: Unrestricted (Vanilla)")

        print(f"\n🚀 Running nnopt for {num_iterations} iterations...")
        start = time.time()
        opt.fit(num_iterations)
        elapsed = time.time() - start
        time_per_iter = elapsed / num_iterations

        print(f"\n💾 Saving results to '{directory_path}/'...")
        opt.save_result()

        opt.plot_params()
        plt.savefig(os.path.join(directory_path, "convergence.png"), dpi=150, bbox_inches="tight")
        plt.close()

        xPhys_np = opt.xPhys_final_np
        plt.figure(figsize=(15, 15))
        plt.imshow(np.mean(xPhys_np, axis=2), vmin=0, vmax=1, cmap="seismic")
        plt.colorbar(shrink=0.5); plt.title("Density mean projection (z-averaged)")
        plt.savefig(os.path.join(directory_path, "density_projection.png"), dpi=150, bbox_inches="tight")
        plt.close()

        objective_history = [float(c) for c in opt.log_compliance]
        vf_history = [float(v) for v in opt.log_vf]
        sv_history = [float(s) if not isinstance(s, (int, float)) else float(s) for s in opt.log_sv]

        state_dir = f"to_state_revision_{self.revision_number}"
        os.makedirs(state_dir, exist_ok=True)
        np.save(os.path.join(state_dir, "rho.npy"), opt.xPhys_final_np)

        self.opt = opt
        self.directory_path = directory_path
        return objective_history, vf_history, sv_history, time_per_iter, directory_path

    @staticmethod
    def _direction_to_bool(direction_str):
        m_names = np.array(['y+', 'y-', 'x+', 'x-', 'z+', 'z-'])
        orientation_bool = np.array([0, 0, 0, 0, 0, 0])
        if not direction_str: return orientation_bool.tolist()
        if isinstance(direction_str, list):
            dirs = [d.strip() for d in direction_str]
        else:
            dirs = [d.strip() for d in direction_str.replace(" ", "").split(",")]
        orientation_bool[np.where(np.isin(m_names, dirs))] = 1
        return orientation_bool.tolist()

    def _generate_retrieve_user_reply(self, messages=None, sender=None, config=None):
        last_msg = self._oai_messages[sender][-1]
        try:
            data = json.loads(last_msg["content"])
            is_revision = "revised_json" in data
            if is_revision:
                self.revision_number += 1
                print(f"\n🔄 Detected revision #{self.revision_number}")
                data = data["revised_json"]
            if isinstance(data.get("physics"), dict): data["physics"] = [data["physics"]]
            if isinstance(data.get("mesh"), dict):    data["mesh"] = [data["mesh"]]

            struct = PydanticStructure(**data)
            TO_results = {
                "physics": struct.physics[0].model_dump(),
                "mesh": struct.mesh[0].model_dump(),
                "multigrid": struct.multigrid.model_dump(),
                "bc": [bc.model_dump() for bc in struct.bc],
                "forces": [f.model_dump() for f in struct.forces] if struct.forces else [],
                "filter": struct.filter.model_dump() if struct.filter else {"r_min": 1.5},
                "problem": struct.problem.model_dump() if struct.problem else {},
                "optimizer": struct.optimizer.model_dump() if struct.optimizer else {},
                "optimization_settings": struct.optimization_settings.model_dump() if struct.optimization_settings else {},
                "manufacturing": struct.manufacturing.model_dump() if struct.manufacturing else {},
            }
            print("✅ Validated config:", json.dumps(TO_results, indent=2, default=str))

            if is_revision: print(f"\n🚀 Starting nnopt (Revision #{self.revision_number})...")
            else:           print("\n🚀 Starting nnopt (Original)...")

            objective_history, vf_history, sv_history, time_per_iter, directory_path = \
                self.build_and_run(TO_results)

            save_dir = "objective_history"
            os.makedirs(save_dir, exist_ok=True)
            version_number = self.revision_number + 1
            with open(os.path.join(save_dir, f"version_{version_number}.json"), "w") as f:
                json.dump({
                    "revision_number": self.revision_number, "version_number": version_number,
                    "objective_history": objective_history, "vf_history": vf_history,
                    "sv_history": sv_history, "time_per_iter": time_per_iter,
                    "num_iterations": len(objective_history),
                }, f, indent=2)

            return True, {"role": "assistant", "content": json.dumps({
                "status": "Optimization complete", "method": "nnopt",
                "state": {"revision": self.revision_number,
                           "state_dir": f"to_state_revision_{self.revision_number}",
                           "artifacts": ["rho.npy"]},
                "results_dir": directory_path,
                "screenshot_views": ["x+", "x-", "y+", "y-", "z+", "z-", "iso",
                                     "convergence", "density_projection"],
                "mesh": {"nx": TO_results["mesh"]["nx"], "ny": TO_results["mesh"]["ny"],
                         "nz": TO_results["mesh"]["nz"]},
                "physics": {"E": TO_results["physics"]["E"], "nu": TO_results["physics"]["nu"]},
                "num_bcs": len(TO_results["bc"]), "num_forces": len(TO_results["forces"]),
                "manufacturing": TO_results.get("manufacturing", {}),
                "volume_fraction": TO_results["problem"].get("volume_fraction", [0.2]),
                "num_iterations": len(objective_history), "time_per_iter": time_per_iter,
                "final_compliance": objective_history[-1] if objective_history else None,
                "final_vf": vf_history[-1] if vf_history else None,
                "final_sv": sv_history[-1] if sv_history else None,
                "objective_history": objective_history,
            })}

        except Exception as e:
            import traceback
            return True, {"role": "assistant", "content": json.dumps({
                "error": f"TOAgent failed: {str(e)}", "traceback": traceback.format_exc(),
            })}