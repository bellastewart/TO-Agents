import instructor
# from Reasoning import make_structure_from_text
from typing import List, Dict, Optional, Literal
import numpy as np
from datetime import datetime
import time
import torch
import json
import os
from pydantic import BaseModel
from IPython import get_ipython
from agents.Reasoning.structure_generation import make_structure_from_text
import asyncio

# --- NEW AUTOGEN IMPORTS (0.7+) ---
from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import TextMessage, MultiModalMessage
from autogen_agentchat.base import Response

##############################################################
# Pydantic Set Up 
##############################################################
class Physics(BaseModel):
    E: float
    nu: float


class Mesh(BaseModel):
    nx: int
    ny: int
    nz: int
    lx: float
    ly: float
    lz: float


class Multigrid(BaseModel):
    tol: float
    maxiter: int
    n_level: int

class AxisRule(BaseModel):
    axis: Literal["x", "y", "z"]
    operator: Literal["equals", "greater_than", "less_than", "between"] = "equals"
    value: float
    value_max: Optional[float] = None  # For "between" operator


class BCSelection(BaseModel):
    rules: List[AxisRule]
    tolerance: float = 1e-6


class BoundaryCondition(BaseModel):
    name: Optional[str] = None
    selection: BCSelection
    dofs: Dict[Literal["ux", "uy", "uz"], Optional[float]]

class ForceSelection(BaseModel):
    rules: List[AxisRule]
    tolerance: float = 1e-6


class PointForce(BaseModel):
    name: Optional[str] = None
    selection: ForceSelection
    forces: Dict[Literal["fx", "fy", "fz"], Optional[float]]
    divide_by_num_nodes: bool = False  # If True, divide force by number of selected nodes


class Filter(BaseModel):
    r_min: float


class Problem(BaseModel):
    type: Literal["MinimumCompliance"]
    penalty_schedule: Optional[str] = None  # Keep this as None since it's always None
    void: float
    penalty: float
    E_mul: List[float]
    volume_fraction: List[float]
    heavyside: bool


class Optimizer(BaseModel):
    type: Literal["PGD", "MMA", "OC"]
    change_tol: Optional[float] = None  # Keep this as None (represents np.inf)
    fun_tol: float

class Optimization_settings(BaseModel): 
    num_iterations: int 


class PydanticStructure(BaseModel):
    physics: List[Physics]
    mesh: List[Mesh]
    multigrid: Multigrid
    bc: List[BoundaryCondition]
    forces: Optional[List[PointForce]] = []  
    filter: Filter  
    problem: Problem  
    optimizer: Optimizer
    optimization_settings: Optimization_settings


response_model = PydanticStructure

##############################################################
# System Prompt 
##############################################################

system_prompt = """
You are an expert in extracting parameters for topology optimization.
Always return valid JSON with the following structure:

{
  "physics": [...],
  "mesh": [...],
  "multigrid": {...},
  "bc": [...],
  "forces": [...],
  "filter": {
    "r_min": float 
  },
  "problem": {
    "type": "MinimumCompliance",
    "penalty_schedule": null,  
    "void": float,  // Void material stiffness
    "penalty": float,  // SIMP penalty parameter 
    "E_mul": [float],  // Young's modulus multiplier(s)
    "volume_fraction": [float],  // Target volume fraction(s)
    "heavyside": bool  // Use Heaviside projection (default: true)
  },
  "optimizer": {
    "type": "PGD" | "MMA" | "OC",  // Optimizer type 
    "change_tol": float or null,  // null means infinity 
    "fun_tol": float  // Function tolerance 
  },
  "optimization_settings": {
    "num_iterations": int  // Number of optimization iterations to run
    }
}

Rules:
- ... (existing rules) ...
- For filter:
    - Extract r_min (filter radius) if mentioned
- For problem:
    - Extract void material stiffness if mentioned 
    - Extract SIMP penalty if mentioned 
    - Extract volume fraction if mentioned 
    - E_mul is typically [1.0] for single material
    - heavyside should be true unless explicitly stated otherwise
- For optimizer:
    - Extract optimizer type if mentioned (PGD, MMA, or OC)
    - change_tol should be null (infinity) unless explicitly specified
    - fun_tol (function tolerance) default is 1e-4
- Example interpretations:
    - "filter radius of 2.0" → r_min: 2.0
    - "20% volume fraction" → volume_fraction: [0.2]
    - "volume fraction of 0.3" → volume_fraction: [0.3]
    - "SIMP penalty of 3" → penalty: 3.0
    - "use PGD optimizer" → type: "PGD"
    - "convergence tolerance of 1e-5" → fun_tol: 1e-5
- For optimization_settings:
    - Extract num_iterations if mentioned (e.g., "run for 100 iterations")

"""


##############################################################
# Set up Pydanitc Agent  (AutoGen 0.7+)
##############################################################

class PydanticAgent(BaseChatAgent):
    def __init__(
        self,
        name="PydanticAgent",
        human_input_mode="NEVER",  # ✅ kept (unused by BaseChatAgent, but harmless)
        code_execution_config={"use_docker": False},  # ✅ kept (unused here)
        description = None, 
        generate=None,
        generate_pydantic=None,  # ✅ kept (unused; method exists below)
        llm_config=None,
        model_client=None,
        llm_config_TO=None,
        **kwargs
    ):
        # BaseChatAgent accepts name + system_message; keep kwargs for compatibility
        super().__init__(name=name, description=description, **kwargs)
        self._history = []
        self.generate = generate
        self.llm_config = llm_config
        self.model_client = model_client
        self.llm_config_TO = llm_config_TO

        self._ipython = get_ipython()


    async def on_messages(self, messages, cancellation_token):
            print(f"✅ PydanticAgent received {len(messages)} message(s)")
        
            try:
                if not messages:
                    print("❌ PydanticAgent.on_messages called with EMPTY messages")
                    return Response(chat_message=TextMessage(content="No messages received", source=self.name))
                
                last_msg_raw = messages[-1].content
                
                # Helper to extract text from MultiModal lists
                def extract_text(content):
                    if isinstance(content, list):
                        return " ".join([item for item in content if isinstance(item, str)])
                    return str(content)
    
                prompt = extract_text(last_msg_raw)

    
                # If the prompt looks like raw JSON, it's probably a previous agent's output.
                # We want the natural language instructions.
                if prompt.strip().startswith("{"):
                    for m in reversed(messages):
                        text = extract_text(m.content)
                        if not text.strip().startswith("{"):
                            prompt = text
                            break

                print(f"📥 Processing Prompt (First 100 chars): {prompt[:100]}...")
                
                # 2. Run the Pydantic Logic
                # Using asyncio.to_thread because make_structure_from_text 
                # involves blocking LLM calls/torch logic.
                params = await asyncio.to_thread(self.make_pydantic, prompt)
    
                if params is None:
                    raise ValueError("Pydantic structure generation returned None")
    
                TO_results = self.TOsolve(params)
                TO_results = self._convert_numpy(TO_results)
                self._save_json(TO_results)
    
                print("🎉 PydanticAgent SUCCEEDED")
                return Response(
                    chat_message=TextMessage(
                        content=json.dumps(TO_results), 
                        source=self.name,
                    )
                )
    
            except Exception as e:
                print(f"❌ Error in PydanticAgent: {e}")
                # ✅ WRAP ERROR IN RESPONSE
                return Response(
                    chat_message=TextMessage(
                        content=json.dumps({"error": str(e)}),
                        source=self.name,
                    )
                )

    async def on_messages_stream(self, messages, cancellation_token):
            response = await self.on_messages(messages, cancellation_token)
            yield response


    # def generate_pydantic(self, system_prompt=system_prompt, prompt="", temperature=0.333,
    #                           max_tokens=4096, response_model=PydanticStructure):
            
    #         from openai import OpenAI
    #         import instructor
    #         import os
    
    #         # 1. Explicitly pass the API key to the constructor
    #         # This stops the "api_key client option must be set" error
    #         api_key_val = os.getenv("TOGETHER_API_KEY")
            
    #         if not api_key_val:
    #              raise ValueError("API Key 'TOGETHER_API_KEY' not found in environment variables!")
    
    #         raw_client = OpenAI(
    #             base_url="https://api.together.xyz/v1",
    #             api_key=api_key_val
    #         )
    
    #         # 2. Wrap the client
    #         client = instructor.from_openai(raw_client)
    
    #         # 3. Proceed with the call
    #         return client.create(
    #             model=self.llm_config_TO["model_TO"],
    #             response_model=response_model,
    #             messages=[
    #                 {"role": "system", "content": system_prompt},
    #                 {"role": "user", "content": prompt},
    #             ],
    #             max_tokens=max_tokens,
    #             temperature=temperature,
    #             max_retries=3 
    #         )

    def generate_pydantic(self, system_prompt=system_prompt, prompt="", temperature=0.333,
                      max_tokens=4096, response_model=PydanticStructure):
        if system_prompt is None:
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
    
        client = self.llm_config_TO["client_TO"]
        model = self.llm_config_TO["model_TO"]
        max_tokens = self.llm_config_TO["max_tokens_TO"]
    
        create = instructor.patch(
            create=client.chat.completions.create,
            mode=instructor.Mode.JSON_SCHEMA,
        )
    
        return create(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_model=response_model,
        )

    def make_pydantic(self, message):
        with torch.no_grad():
            try:
                now = datetime.now()
                result = make_structure_from_text(message, self.generate_pydantic)
                print("Time: ", datetime.now() - now)
                return result
            except Exception as e:
                print("Error or rate limit:", e)
                time.sleep(60)
                return None

    def TOsolve(self, params: PydanticStructure):
        params_dict = params.model_dump()
        return {
            "physics": params_dict["physics"],
            "mesh": params_dict["mesh"],
            "multigrid": params_dict["multigrid"],
            "bc": params_dict["bc"],
            "forces": params_dict.get("forces", []),
            "filter": params_dict.get("filter", {"r_min": 1.5}),  # ✅ Add filter
            "problem": params_dict.get("problem", {  # ✅ Add problem with defaults
                "type": "MinimumCompliance",
                "penalty_schedule": None,
                "void": 1e-9,
                "penalty": 3.0,
                "E_mul": [1.0],
                "volume_fraction": [0.2],
                "heavyside": True
            }),
            "optimizer": params_dict.get("optimizer", {  # ✅ Add optimizer with defaults
                "type": "PGD",
                "change_tol": None,
                "fun_tol": 1e-4
            }),
            "optimization_settings": params_dict.get("optimization_settings", {
                "num_iterations": 100
            }),
        }

    # --- Helpers (unchanged behavior) ---
    def _convert_numpy(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy(v) for v in obj]
        return obj

    def _save_json(self, TO_results):
        save_dir = "original_TO_JSON"
        os.makedirs(save_dir, exist_ok=True)

        existing = [
            f for f in os.listdir(save_dir)
            if f.startswith("version_") and f.endswith(".json")
        ]

        if not existing:
            next_version = 1
        else:
            nums = [
                int(f.replace("version_", "").replace(".json", ""))
                for f in existing
                if f.replace("version_", "").replace(".json", "").isdigit()
            ]
            next_version = max(nums) + 1

        save_path = os.path.join(save_dir, f"version_{next_version}.json")

        with open(save_path, "w") as f:
            json.dump(TO_results, f, indent=2)

    @property
    def produced_message_types(self):
        return [TextMessage]

    async def on_reset(self):
        # clear internal state if any
        self._history = []
