import json
import os
from typing import Optional
from autogen import UserProxyAgent, Agent
from openai import OpenAI


class VLLMAgent(UserProxyAgent):
    """
    Fully blind VLLMAgent — ablation baseline.
    
    Uses ONLY the task instructions. No screenshot, no problem description,
    no history, no judge. The vision model must suggest TO parameter changes
    with zero context about the current structure or problem setup.
    """
    
    def __init__(
        self,
        name="VLLMAgent",
        system_message=None,
        human_input_mode="NEVER",
        code_execution_config={"use_docker": False},
        llm_config=None,
        **kwargs
    ):
        super().__init__(
            name=name,
            system_message=system_message,
            human_input_mode=human_input_mode,
            code_execution_config=code_execution_config,
            llm_config=llm_config,
            **kwargs
        )
        
        print("⚠️ VLLMAgent: FULLY BLIND MODE — task instructions only")
        self.register_reply(Agent, VLLMAgent._generate_analysis_reply, position=2)

    def identify_problem_type(
        self,
        screenshot_path: str = 'screenshots/front.png',
        problem_description: Optional[str] = None,
        judge_analysis: Optional[str] = None,
        iteration_history: Optional[list] = None,
    ) -> Optional[str]:
        """
        Blind baseline: ignores all arguments and returns suggestions
        based on task instructions alone.
        
        Signature kept for compatibility with the runner script.
        """
        if self.llm_config is None:
            print("⚠️ No LLM configured, skipping analysis")
            return None
        
        config = self.llm_config["config_list"][0]
        max_tokens = self.llm_config.get("max_tokens", config.get("max_tokens", 300))
        
        client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
        
        prompt = (
            "### Task\n"
            "Recommend specific, actionable changes to topology optimization parameters "
            "that will produce a significantly more skeletal, highly branched structure "
            "with many thin members and multiple internal load paths.\n\n"

            "Your goal is to increase structural skeletonization AND skinny branching "
            "complexity. This means:\n"
            "- promoting formation of thin structural members instead of thick plates\n"
            "- encouraging splitting into multiple load paths rather than a single "
            "dominant path\n"
            "- increasing internal structural hierarchy and connectivity\n"
            "- reducing continuous sheet-like regions and promoting truss-like behavior\n\n"

            "### Rules: Strictly follow these restrictions.\n"
            "1. The design MUST remain functional as a phone stand where the phone "
            "lies along the diagonal surface.\n"
            "2. Volume fraction may be changed to meet the aesthetic requirement.\n"
            "3. Do NOT go below 1.5 in density filter radius.\n\n"
            
            # "### Available Configuration Parameters\n"
            # "The configuration has the following structure:\n"
            # "```json\n"
            # "{\n"
            # '  "physics": [{"E": float, "nu": float}],\n'
            # '  "mesh": [{"nx": int, "ny": int, "nz": int, "lx": float, "ly": float, "lz": float}],\n'
            # '  "multigrid": {"tol": float, "maxiter": int, "n_level": int},\n'
            # '  "bc": [\n'
            # "    {\n"
            # '      "name": "string",\n'
            # '      "selection": {\n'
            # '        "rules": [\n'
            # "          {\n"
            # '            "axis": "x"|"y"|"z",\n'
            # '            "operator": "equals"|"greater_than"|"less_than"|"between",\n'
            # '            "value": float,\n'
            # '            "value_max": float  // only for "between"\n'
            # "          }\n"
            # "        ],\n"
            # '        "tolerance": float\n'
            # "      },\n"
            # '      "dofs": {"ux": float|null, "uy": float|null, "uz": float|null}\n'
            # "    }\n"
            # "  ],\n"
            # '  "forces": [\n'
            # "    {\n"
            # '      "name": "string",\n'
            # '      "selection": {\n'
            # '        "rules": [/* same as bc.selection.rules */],\n'
            # '        "tolerance": float\n'
            # "      },\n"
            # '      "forces": {"fx": float|null, "fy": float|null, "fz": float|null},\n'
            # '      "divide_by_num_nodes": bool\n'
            # "    }\n"
            # "  ],\n"
            # '  "filter": {"r_min": float},\n'
            # '  "problem": {\n'
            # '    "type": "MinimumCompliance",\n'
            # '    "penalty_schedule": null,\n'
            # '    "void": float,\n'
            # '    "penalty": float,\n'
            # '    "E_mul": [float],\n'
            # '    "volume_fraction": [float],\n'
            # '    "heavyside": bool\n'
            # "  },\n"
            # '  "optimizer": {\n'
            # '    "type": "PGD"|"MMA"|"OC",\n'
            # '    "change_tol": float|null,\n'
            # '    "fun_tol": float\n'
            # "  },\n"
            # '  "optimization_settings": {\n'
            # '    "num_iterations": int\n'
            # "  }\n"
            # "}\n"
            # "```\n"
            # "Your recommendations should reference specific fields from this schema.\n"
        )


    ### PHONE STAND 
        # prompt += (
        #         "### The original Design Problem Description is as follows and these parameters can be changed. \n"
        #         "In this setup, the finite element analysis (FEA) uses linear elasticity "
        #         "physics with a Young's modulus E = 1.0 and a Poisson's ratio ν = 0.3. "
        #         "A three-dimensional structured mesh is defined with nx = 128, ny = 64, "
        #         "nz = 16 elements and physical dimensions lx = 1.0, ly = 0.5, lz = 0.125. "
        #         "The mesh is linked to the linear elastic physics so the material properties "
        #         "apply uniformly throughout the domain. A multigrid solver is configured with "
        #         "tol = 1e-4, maxiter = 50, and n_level = 5. One Dirichlet boundary condition "
        #         "is imposed: the bottom face (y = 0), where all nodes are fixed in the ux, uy, "
        #         "and uz directions. One force is applied along a diagonal: with a force of -1.0 "
        #         "in the y-direction distributed among all nodes. Use a density filter with "
        #         "radius 2.0. Set up a minimum compliance topology optimization problem with a "
        #         "volume fraction of 15%, SIMP penalty of 3.0, void material stiffness of 1e-9, "
        #         "and enable Heaviside projection. Use the PGD optimizer with a function tolerance "
        #         "of 1e-4 and no change tolerance.\n\n"
        #         "Your recommendations should reference specific fields from this schema." 
        #     )


    ### CANTILEVER 
        prompt += (
            "### The original Design Problem Description is as follows and these parameters can be changed. \n"
            "In this setup, the finite element analysis (FEA) uses linear elasticity "
            "physics with a Young's modulus E = 1.0 and a Poisson's ratio ν = 0.3. "
            "A three-dimensional structured mesh is defined with nx = 128, ny = 64, "
            "nz = 64 elements and physical dimensions lx = 1.0, ly = 0.5, lz = 0.5. "
            "The mesh is linked to the linear elastic physics so the material properties "
            "apply uniformly throughout the domain. A multigrid solver is configured with "
            "tol = 1e-4, maxiter = 200, and n_level = 5. Two Dirichlet boundary conditions "
            "are imposed: (1) Left face: nodes where x = 0 are fixed in the ux and uz "
            "directions while uy remains free, with zero displacement. (2) Right-bottom "
            "corner: nodes where x = 1.0 and y = 0 are fixed in the uy and uz directions "
            "while ux remains free, with zero displacement. One point force is applied: "
            "nodes where x = 0 and y = 0.5 have a force of -1.0 in the y-direction "
            "distributed among all nodes. Use a density filter with radius 1.5. Set up a "
            "minimum compliance topology optimization problem with a volume fraction of "
            "40%, SIMP penalty of 3.0, void material stiffness of 1e-9, and enable "
            "Heaviside projection. Use the PGD optimizer with a function tolerance of "
            "1e-4 and no change tolerance."
        )

        messages = [{
            "role": "user",
            "content": prompt
        }]
        
        try:
            response = client.chat.completions.create(
                model=config["model"],
                messages=messages,
                temperature=0.2,
                max_tokens=max_tokens
            )
            
            description = response.choices[0].message.content
            print("\n📝 Blind Suggestions:")
            print("-" * 60)
            print(description)
            print("-" * 60 + "\n")
            return description
        
        except Exception as e:
            print(f"⚠️ Generation failed: {e}")
            return None

    def _generate_analysis_reply(self, messages=None, sender=None, config=None):
        try:
            print("ℹ️ Fully blind mode: task instructions only")
            
            analysis = self.identify_problem_type()
            
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "status": "Analysis complete",
                    "analysis": analysis
                })
            }
            
        except Exception as e:
            import traceback
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "error": f"VisionAgent failed: {str(e)}",
                    "traceback": traceback.format_exc()
                })
            }