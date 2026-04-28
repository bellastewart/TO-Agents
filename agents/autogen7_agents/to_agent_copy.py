import json
import numpy as np
from typing import List, Dict
from IPython import get_ipython
import asyncio
# import nest_asyncio
import time
import os
from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.messages import MultiModalMessage
from autogen_core import Image
from autogen_agentchat.base import Response


from agents.autogen7_agents.pydantic_agent_copy import PydanticStructure

# # Core pyFANTOM imports (updated)
from pyFANTOM.Physics import LinearElasticity
from pyFANTOM.CUDA import (
    StructuredMesh3D,
    StructuredStiffnessKernel, 
    MultiGrid, 
    FiniteElement,
    StructuredFilter3D, 
    MinimumCompliance,
    PGD,
    MMA,
    OC
)


class TOAgent(BaseChatAgent):
    """
    AutoGen 0.7+ compatible TOAgent
    """

# try  
    def __init__(
        self, 
        name="TOAgent", 
        description=None, 
        llm_config=None,         # Added to match PydanticAgent
        model_client=None,       # Added to match PydanticAgent
        llm_config_TO=None,      # Added for TO-specific logic
        **kwargs
    ):
        # Pass name, description, and extra kwargs to the base class
        super().__init__(name=name, description=description, **kwargs)

        # Mirroring the history and config storage of PydanticAgent
        self._history = []
        self.llm_config = llm_config
        self.model_client = model_client
        self.llm_config_TO = llm_config_TO

        # TOAgent specific tracking
        self.revision_number = 0
        self._ipython = get_ipython()


    async def on_messages(self, messages, cancellation_token):

        self._history.extend(messages)
        
        raw_last_msg = messages[-1].content
        if isinstance(raw_last_msg, list):
            last_msg = " ".join([item if isinstance(item, str) else "" for item in raw_last_msg])
        else:
            last_msg = str(raw_last_msg)

        try:
            # 2. Parse JSON
            try:
                data = json.loads(last_msg)
            except Exception:
                return Response(
                    chat_message=TextMessage(
                        content=json.dumps({"error": "Invalid JSON input"}), 
                        source=self.name
                    )
                )

            # Logic for revisions and normalization
            if "revised_json" in data:
                self.revision_number += 1
                data = data["revised_json"]

            if isinstance(data.get("physics"), dict):
                data["physics"] = [data["physics"]]
            if isinstance(data.get("mesh"), dict):
                data["mesh"] = [data["mesh"]]

            struct = PydanticStructure(**data)

            TO_results = {
                "physics": struct.physics[0].model_dump(),
                "mesh": struct.mesh[0].model_dump(),
                "multigrid": struct.multigrid.model_dump(),
                "bc": [bc.model_dump() for bc in struct.bc],
                "forces": [f.model_dump() for f in struct.forces] if struct.forces else [],
                "filter": struct.filter.model_dump(),
                "problem": struct.problem.model_dump(),
                "optimizer": struct.optimizer.model_dump(),
                "optimization_settings": struct.optimization_settings.model_dump(),
            }

            # 3. Async Wrapper for heavy computation
            physics, mesh, FE, filter_obj, problem, optimizer = await asyncio.to_thread(
                self.build_optimization, TO_results
            )

            self.physics, self.mesh, self.FE = physics, mesh, FE
            self.filter_obj, self.problem, self.optimizer = filter_obj, problem, optimizer
            self.num_iterations = TO_results["optimization_settings"]["num_iterations"]

            obj_history, time_per_iter, screenshot_dir = await self.run_optimization()

            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({
                        "status": "Optimization complete",
                        "revision": self.revision_number,
                        "objective_history": obj_history,
                        "time_per_iter": time_per_iter,
                        "screenshot_dir": screenshot_dir,
                        "original_json": TO_results 
                    })
                )
            )


            # return Response(
            #     chat_message=MultiModalMessage(
            #         source=self.name,
            #         content=[
            #             json.dumps({
            #                 "status": "Optimization complete",
            #                 "revision": self.revision_number,
            #                 "objective_history": obj_history,
            #                 "time_per_iter": time_per_iter,
            #                 "screenshot_dir": screenshot_dir,
            #                 "original_json": TO_results 
            #             }),
            #             Image.from_file(
            #                 "/orcd/pool/007/istewart/decode/LLM/screenshots/back.png"
            #                 if self.revision_number == 0
            #                 else f"/orcd/pool/007/istewart/decode/LLM/screenshots_revision_{self.revision_number}/back.png"
            #             )
            #         ]
            #     )
            # )

        except Exception as e:
            return Response(
                chat_message=TextMessage(
                    content=json.dumps({"error": f"TOAgent failed: {str(e)}"}),
                    source=self.name
                )
            )

    async def on_messages_stream(self, messages, cancellation_token):
        response = await self.on_messages(messages, cancellation_token)
        yield response

    # ----------------------------------------------------------

    def apply_boundary_conditions(self, FE, mesh, bc_list: List[Dict]):
        """Apply Dirichlet boundary conditions to the finite element model"""
        import cupy as cp
        
        axis_map = {"x": 0, "y": 1, "z": 2}
        dof_map = {"ux": 0, "uy": 1, "uz": 2}
        
        for bc in bc_list:
            selection = bc["selection"]
            dofs = bc["dofs"]
            tol = selection.get("tolerance", 1e-6)
            
            rules = selection.get("rules", [])
            mask = cp.ones(mesh.nodes.shape[0], dtype=bool)
            
            # Apply all selection rules with AND logic
            for rule in rules:
                idx = axis_map[rule["axis"]]
                operator = rule.get("operator", "equals")
                value = rule["value"]
                
                if operator == "equals":
                    mask &= cp.abs(mesh.nodes[:, idx] - value) < tol
                elif operator == "greater_than":
                    mask &= mesh.nodes[:, idx] > value
                elif operator == "less_than":
                    mask &= mesh.nodes[:, idx] < value
                elif operator == "between":
                    value_max = rule.get("value_max")
                    if value_max is None:
                        raise ValueError(f"'between' operator requires 'value_max' in rule: {rule}")
                    mask &= (mesh.nodes[:, idx] > value) & (mesh.nodes[:, idx] < value_max)
                else:
                    raise ValueError(f"Unknown operator: {operator}")
            
            node_ids = cp.where(mask)[0].get().astype(np.int32)
            
            if node_ids.size == 0:
                print(f"⚠️ BC '{bc.get('name')}' selects no nodes.")
                continue
            
            # Apply boundary condition for each constrained DOF separately
            for dof_name, dof_value in dofs.items():
                if dof_value is not None:
                    dof_idx = dof_map[dof_name]
                    
                    # Create DOF mask with only this DOF constrained
                    dof_mask = np.zeros((1, 3), dtype=np.int32)
                    dof_mask[0, dof_idx] = 1
                    
                    FE.add_dirichlet_boundary_condition(
                        node_ids=node_ids,
                        dofs=dof_mask,
                        rhs=float(dof_value)
                    )
            
            print(f"✅ Applied BC '{bc.get('name')}': {len(node_ids)} nodes, DOFs={dofs}")
    
    def apply_point_forces(self, FE, mesh, force_list: List[Dict]):
        """Apply point forces to the finite element model"""
        import cupy as cp
        
        axis_map = {"x": 0, "y": 1, "z": 2}
        
        for force_spec in force_list:
            selection = force_spec["selection"]
            forces = force_spec["forces"]
            tol = selection.get("tolerance", 1e-6)
            divide_by_num_nodes = force_spec.get("divide_by_num_nodes", False)
            
            rules = selection.get("rules", [])
            mask = cp.ones(mesh.nodes.shape[0], dtype=bool)
            
            # Apply all selection rules with AND logic
            for rule in rules:
                idx = axis_map[rule["axis"]]
                operator = rule.get("operator", "equals")
                value = rule["value"]
                
                if operator == "equals":
                    mask &= cp.abs(mesh.nodes[:, idx] - value) < tol
                elif operator == "greater_than":
                    mask &= mesh.nodes[:, idx] > value
                elif operator == "less_than":
                    mask &= mesh.nodes[:, idx] < value
                elif operator == "between":
                    value_max = rule.get("value_max")
                    if value_max is None:
                        raise ValueError(f"'between' operator requires 'value_max' in rule: {rule}")
                    mask &= (mesh.nodes[:, idx] > value) & (mesh.nodes[:, idx] < value_max)
                else:
                    raise ValueError(f"Unknown operator: {operator}")
            
            node_ids = cp.where(mask)[0].get().astype(np.int32)
            
            if node_ids.size == 0:
                print(f"⚠️ Force '{force_spec.get('name')}' selects no nodes.")
                continue
            
            # Build force vector
            force_vec = np.array([[
                forces.get("fx") or 0.0,
                forces.get("fy") or 0.0,
                forces.get("fz") or 0.0
            ]], dtype=np.float64)
            
            # Divide by number of nodes if requested
            if divide_by_num_nodes:
                force_vec = force_vec / len(node_ids)
            
            FE.add_point_forces(
                node_ids=node_ids,
                forces=force_vec
            )
            
            print(f"✅ Applied Force '{force_spec.get('name')}': {len(node_ids)} nodes, "
                  f"Force={force_vec[0]}, divide_by_nodes={divide_by_num_nodes}")

    def build_optimization(self, TO_results: Dict):
        """Build the complete optimization setup from configuration"""
        # Build FEA components
        physics_params = TO_results["physics"]
        mesh_params = TO_results["mesh"].copy()
        multigrid_params = TO_results["multigrid"]
        bc_list = TO_results.get("bc", [])
        force_list = TO_results.get("forces", [])
    
        physics = LinearElasticity(**physics_params)
        mesh_params.pop("physics", None)
        mesh = StructuredMesh3D(**mesh_params, physics=physics)
        kernel = StructuredStiffnessKernel(mesh=mesh)
        solver = MultiGrid(kernel=kernel, mesh=mesh, **multigrid_params)
        FE = FiniteElement(mesh=mesh, kernel=kernel, solver=solver)
    
        FE.reset_dirichlet_boundary_conditions()
        FE.reset_forces()
    
        if bc_list:
            self.apply_boundary_conditions(FE, mesh, bc_list)
        
        if force_list:
            self.apply_point_forces(FE, mesh, force_list)
    
        # Build filter
        filter_params = TO_results.get("filter", {"r_min": 1.5})
        filter_obj = StructuredFilter3D(mesh=mesh, r_min=filter_params["r_min"])
        
        # Build problem
        problem_params = TO_results.get("problem", {})
        problem = MinimumCompliance(
            FE=FE,
            filter=filter_obj,
            penalty_schedule=None,  # Always None for now
            void=problem_params.get("void", 1e-9),
            penalty=problem_params.get("penalty", 3.0),
            E_mul=problem_params.get("E_mul", [1.0]),
            volume_fraction=problem_params.get("volume_fraction", [0.2]),
            heavyside=problem_params.get("heavyside", True),
        )
        
        # Build optimizer
        optimizer_params = TO_results.get("optimizer", {})
        optimizer_type = optimizer_params.get("type", "PGD")
        
        change_tol = optimizer_params.get("change_tol")
        if change_tol is None:
            change_tol = np.inf
        
        if optimizer_type == "PGD":
            optimizer = PGD(
                problem=problem,
                change_tol=change_tol,
                fun_tol=optimizer_params.get("fun_tol", 1e-4),
            )
        elif optimizer_type == "MMA":
            optimizer = MMA(
                problem=problem,
                change_tol=change_tol,
                fun_tol=optimizer_params.get("fun_tol", 1e-4),
            )
        elif optimizer_type == "OC":
            optimizer = OC(
                problem=problem,
                change_tol=change_tol,
                fun_tol=optimizer_params.get("fun_tol", 1e-4),
            )
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        print(f"✅ Built optimization setup:")
        print(f"   Filter r_min: {filter_params['r_min']}")
        print(f"   Problem: {problem_params.get('type', 'MinimumCompliance')}")
        print(f"   Volume fraction: {problem_params.get('volume_fraction', [0.2])}")
        print(f"   Optimizer: {optimizer_type}")
        
        return physics, mesh, FE, filter_obj, problem, optimizer

        

#changing to asnyc
    async def run_optimization(self, num_iterations=None, screenshot_dir=None):
        # 1. Safety Checks & Setup
        if not hasattr(self, 'optimizer'):
            raise RuntimeError("Optimizer not initialized. Build the optimization setup first.")
        
        # Determine iteration count
        num_iterations = num_iterations or self.num_iterations
        if num_iterations is None:
            raise RuntimeError("num_iterations not specified.")

        # nest_asyncio.apply()
        start = time.time()
        objective_history = []

        # 2. Optimization Loop
        print(f"\n🚀 Starting optimization ({num_iterations} iterations)...")
        for i in range(num_iterations):
            self.optimizer.iter()
            objective_history.append(self.optimizer.logs()['objective'])
            
        end = time.time()
        time_per_iter = (end - start) / len(objective_history) if objective_history else 0
        
        print(f"✅ Optimization complete! Avg time/iter: {time_per_iter:.4f}s")

        # 3. Dynamic Screenshot Directory Handling
        if screenshot_dir is None:
            rev = getattr(self, 'revision_number', 0)
            screenshot_dir = "screenshots" if rev == 0 else f"screenshots_revision_{rev}"
        
        os.makedirs(screenshot_dir, exist_ok=True)
        
        # 4. Capture Screenshots
        print(f"📸 Capturing solution to {screenshot_dir}/...")
        await self.problem.capture_solution_screenshots(output_dir=screenshot_dir)

        # 5. Export State (Handling CuPy safely)
        state_dir = f"to_state_revision_{getattr(self, 'revision_number', 0)}"
        os.makedirs(state_dir, exist_ok=True)

        def to_numpy(x):
            return x.get() if hasattr(x, "get") else x

        # Save physics and design variables
        np.save(os.path.join(state_dir, "nodes.npy"), to_numpy(self.mesh.nodes))
        np.save(os.path.join(state_dir, "elements.npy"), to_numpy(self.mesh.elements))
        np.save(os.path.join(state_dir, "rho.npy"), to_numpy(self.problem.get_desvars()))
        
        print(f"💾 Exported TO state to '{state_dir}/'")

        return objective_history, time_per_iter, screenshot_dir

    @property
    def produced_message_types(self):
        # return [TextMessage, MultiModalMessage]
        return [TextMessage]
        
    async def on_reset(self):
        # clear internal state if any
        self._history = []