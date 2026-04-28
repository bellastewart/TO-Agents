import json
import numpy as np
from typing import List, Dict
from IPython import get_ipython
from autogen import UserProxyAgent, Agent
from agents.pydantic_agent import PydanticStructure
import asyncio
import nest_asyncio
import time
import os


#to_agent with multiscreenshots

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


class TOAgent(UserProxyAgent):
    """
    Agent responsible for setting up and running topology optimization.
    Handles mesh creation, boundary conditions, forces, and optimization execution.
    Tracks revision numbers to avoid overwriting previous results.
    """
    
    def __init__(
        self,
        name="TOAgent",
        system_message=None,
        llm_config=None,
        **kwargs
    ):
        super().__init__(
            name=name,
            system_message=system_message,
            llm_config=llm_config,
            **kwargs
        )

        self._ipython = get_ipython()
        self.register_reply(Agent, TOAgent._generate_retrieve_user_reply, position=2)
        
        # Track revision number
        self.revision_number = 0  # 0 = original, 1+ = revisions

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
    
        # axis_map = {"x": 0, "y": 1, "z": 2, "diag": 3}
        axis_map = {"x": 0, "y": 1, "z": 2}
    
        # Precompute diagonal coordinate once (y - (0.5 - 0.5*x))
        if "diag" in [rule["axis"] for f in force_list for rule in f["selection"].get("rules", [])]:
            diag_coord = mesh.nodes[:, 1] - (0.5 - 0.5*mesh.nodes[:, 0])
            mesh.diag_coord = diag_coord  # store separately
    
            # Filter out first and last 5% along x
            tol = 1e-3
            diag_nodes = np.where(np.abs(mesh.diag_coord) < tol)[0]
            x_coords = mesh.nodes[diag_nodes, 0]
            filtered_nodes = diag_nodes[(x_coords > 0.05) & (x_coords < 0.95)]
            mesh.diag_nodes_filtered = filtered_nodes  # store for later use
    
        for force_spec in force_list:
            selection = force_spec["selection"]
            forces = force_spec["forces"]
            tol = selection.get("tolerance", 1e-3)
            divide_by_num_nodes = force_spec.get("divide_by_num_nodes", False)
    
            rules = selection.get("rules", [])
            mask = cp.ones(mesh.nodes.shape[0], dtype=bool)
    

            for rule in rules:
       
                if rule["axis"] == "diag":
        
                    # diag_mask = cp.zeros(mesh.nodes.shape[0], dtype=bool)
                    # diag_mask[cp.asarray(mesh.diag_nodes_filtered)] = True
        
                    total_force = forces.get("fy", 0.0)
                    node_ids = mesh.diag_nodes_filtered.astype(np.int32)
        
                    n = len(node_ids)
                    
                    if n == 0:
                        print("⚠️ No diagonal nodes found, skipping diagonal force.")
                        mask = None
                        break
        
                    force_vec = np.tile([0.0, total_force / n, 0.0], (n, 1))
        
                    FE.add_point_forces(
                        node_ids=node_ids,
                        forces=force_vec
                    )
        
                    print(f"✅ Applied diagonal force: {n} nodes, total Fy={total_force}")
        
                    mask = None
                    break
        
                # normal axis logic continues here...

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
        
            # CRITICAL: skip normal processing if diagonal already handled
            if mask is None:
                continue
    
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

    
    # def apply_point_forces(self, FE, mesh, force_list: List[Dict]):
    #     """Apply point forces to the finite element model"""
    #     import cupy as cp
        
    #     axis_map = {"x": 0, "y": 1, "z": 2}
        
    #     for force_spec in force_list:
    #         selection = force_spec["selection"]
    #         forces = force_spec["forces"]
    #         tol = selection.get("tolerance", 1e-6)
    #         divide_by_num_nodes = force_spec.get("divide_by_num_nodes", False)
            
    #         rules = selection.get("rules", [])
    #         mask = cp.ones(mesh.nodes.shape[0], dtype=bool)
            
    #         # Apply all selection rules with AND logic
    #         for rule in rules:
    #             idx = axis_map[rule["axis"]]
    #             operator = rule.get("operator", "equals")
    #             value = rule["value"]
                
    #             if operator == "equals":
    #                 mask &= cp.abs(mesh.nodes[:, idx] - value) < tol
    #             elif operator == "greater_than":
    #                 mask &= mesh.nodes[:, idx] > value
    #             elif operator == "less_than":
    #                 mask &= mesh.nodes[:, idx] < value
    #             elif operator == "between":
    #                 value_max = rule.get("value_max")
    #                 if value_max is None:
    #                     raise ValueError(f"'between' operator requires 'value_max' in rule: {rule}")
    #                 mask &= (mesh.nodes[:, idx] > value) & (mesh.nodes[:, idx] < value_max)
    #             else:
    #                 raise ValueError(f"Unknown operator: {operator}")
            
    #         node_ids = cp.where(mask)[0].get().astype(np.int32)
            
    #         if node_ids.size == 0:
    #             print(f"⚠️ Force '{force_spec.get('name')}' selects no nodes.")
    #             continue
            
    #         # Build force vector
    #         force_vec = np.array([[
    #             forces.get("fx") or 0.0,
    #             forces.get("fy") or 0.0,
    #             forces.get("fz") or 0.0
    #         ]], dtype=np.float64)
            
    #         # Divide by number of nodes if requested
    #         if divide_by_num_nodes:
    #             force_vec = force_vec / len(node_ids)
            
    #         FE.add_point_forces(
    #             node_ids=node_ids,
    #             forces=force_vec
    #         )
            
    #         print(f"✅ Applied Force '{force_spec.get('name')}': {len(node_ids)} nodes, "
    #               f"Force={force_vec[0]}, divide_by_nodes={divide_by_num_nodes}")
        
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

    def run_optimization(self, num_iterations=None, screenshot_dir=None):
        """Run the optimization loop and capture screenshots"""    
        if not hasattr(self, 'optimizer'):
            raise RuntimeError("Optimizer not initialized. Process setup message first.")
        
        # Use stored num_iterations if not explicitly provided
        if num_iterations is None:
            num_iterations = self.num_iterations
            if num_iterations is None:
                raise RuntimeError("num_iterations not specified. Provide it in optimization_settings or pass it to run_optimization().")
        
        start = time.time()
        objective_history = []
        
        for i in range(num_iterations):  
            self.optimizer.iter()
            objective_history.append(self.optimizer.logs()['objective'])
            
        end = time.time()
        time_per_iter = (end - start) / len(objective_history)
        
        print(f"\n✅ Optimization complete!")
        print(f"   Total iterations: {num_iterations}")
        print(f"   Time per iteration: {time_per_iter:.4f}s")
        
        # Capture screenshots AFTER optimization
        if screenshot_dir is None:
            if self.revision_number == 0:
                screenshot_dir = "screenshots"
            else:
                screenshot_dir = f"screenshots_revision_{self.revision_number}"
        
        # Create directory if it doesn't exist
        os.makedirs(screenshot_dir, exist_ok=True)

        # CHANGE TO ENABLE AUTOMATED RUN TIME 
        try:
            asyncio.get_running_loop()
            nest_asyncio.apply()
        except RuntimeError:
            pass
        
        # ===== ORIGINAL (commented out for trial) =====
        # func = self.problem.capture_solution_screenshots
        # if asyncio.iscoroutinefunction(func):
        #     asyncio.run(func(output_dir=screenshot_dir))
        # else:
        #     func(output_dir=screenshot_dir)
        # ===== END ORIGINAL =====

        # ===== TRIAL: await the screenshot Task so PNGs actually get written =====
        # Previously the returned Task from Jupyter's running-loop branch was
        # discarded, so Playwright never finished before the agent moved on.
        result = self.problem.capture_solution_screenshots(output_dir=screenshot_dir)

        if asyncio.iscoroutine(result):
            asyncio.run(result)
        elif isinstance(result, asyncio.Task):
            loop = asyncio.get_event_loop()
            loop.run_until_complete(result)
        # ===== END TRIAL =====

        
    
        # print(f"\n📸 Capturing solution screenshots to {screenshot_dir}/...")
        # nest_asyncio.apply()
        # asyncio.run(self.problem.capture_solution_screenshots(output_dir=screenshot_dir))


        ###############################################################
        # 💾 EXPORT TOPOLOGY OPTIMIZATION STATE (for other agents)
        ###############################################################
        state_dir = f"to_state_revision_{self.revision_number}"
        os.makedirs(state_dir, exist_ok=True)

        # Handle CuPy → NumPy safely
        def to_numpy(x):
            return x.get() if hasattr(x, "get") else x

        np.save(os.path.join(state_dir, "nodes.npy"),
                to_numpy(self.mesh.nodes))

        np.save(os.path.join(state_dir, "elements.npy"),
                to_numpy(self.mesh.elements))

        np.save(os.path.join(state_dir, "rho.npy"),
                to_numpy(self.problem.get_desvars())
               )
        
        print(f"\n💾 Exported TO state to '{state_dir}/'")

        ###############################################################

        return objective_history, time_per_iter, screenshot_dir
    
    def _generate_retrieve_user_reply(self, messages=None, sender=None, config=None): 
        """Handle incoming setup messages and run optimization"""
        last_msg = self._oai_messages[sender][-1]
        
        try:
            data = json.loads(last_msg["content"])
            
            # Detect if this is a revision by checking for 'revised_json' field
            is_revision = "revised_json" in data
            
            if is_revision:
                self.revision_number += 1
                print(f"\n🔄 Detected revision #{self.revision_number}")
            
            # Check if this is from ReviseAgent (has 'revised_json' field)
            if "revised_json" in data:
                print("✅ Using revised_json from ReviseAgent")
                data = data["revised_json"]
            
            # Wrap physics and mesh in lists if they're dicts
            if isinstance(data.get("physics"), dict):
                data["physics"] = [data["physics"]]
            if isinstance(data.get("mesh"), dict):
                data["mesh"] = [data["mesh"]]
            
            # Convert to Pydantic which enforces correct types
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
            }
            
            print("✅ Structured and validated:", TO_results)
            
            physics, mesh, FE, filter_obj, problem, optimizer = self.build_optimization(TO_results)
    
            # Store components
            self.physics = physics
            self.mesh = mesh
            self.FE = FE
            self.filter_obj = filter_obj
            self.problem = problem
            self.optimizer = optimizer
            self.num_iterations = TO_results["optimization_settings"].get("num_iterations")

            # Run optimization automatically
            if is_revision:
                print(f"\n🚀 Starting optimization (Revision #{self.revision_number})...")
            else:
                print("\n🚀 Starting optimization (Original)...")
            
            objective_history, time_per_iter, screenshot_dir = self.run_optimization()

            ###############################################################
            # 💾 SAVE OBJECTIVE HISTORY AS version_X.json
            ###############################################################
            save_dir = "objective_history"
            os.makedirs(save_dir, exist_ok=True)
            
            # File numbering: version_1.json corresponds to revision_number 0
            version_number = self.revision_number + 1
            save_path = os.path.join(save_dir, f"version_{version_number}.json")
            
            objective_data = {
                "revision_number": self.revision_number,
                "version_number": version_number,
                "objective_history": objective_history,
                "time_per_iter": time_per_iter,
                "num_iterations": len(objective_history)
            }
            
            with open(save_path, "w") as f:
                json.dump(objective_data, f, indent=2)
            
            ###############################################################

            
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "status": "Optimization complete",
                    # "revision_number": self.revision_number,
                    "state": {
                        "revision": self.revision_number,
                        "state_dir": f"to_state_revision_{self.revision_number}",
                        "artifacts": ["nodes.npy", "elements.npy", "rho.npy"]
                    },
                    "screenshot_dir": screenshot_dir,
                    "mesh": {
                        "nx": TO_results["mesh"]["nx"],  
                        "ny": TO_results["mesh"]["ny"],  
                        "nz": TO_results["mesh"]["nz"]  
                    },
                    "num_bcs": len(TO_results["bc"]),
                    "num_forces": len(TO_results["forces"]),
                    "filter_r_min": TO_results["filter"]["r_min"],
                    "volume_fraction": TO_results["problem"]["volume_fraction"],
                    "optimizer": TO_results["optimizer"]["type"],
                    "num_iterations": TO_results["optimization_settings"].get("num_iterations"),
                    "time_per_iter": time_per_iter,
                    "objective_history": objective_history
                })
            }
        
        except Exception as e:
            import traceback
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "error": f"TOAgent failed: {str(e)}",
                    "traceback": traceback.format_exc()
                })
            }
