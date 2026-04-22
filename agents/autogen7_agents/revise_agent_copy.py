import json
import os
import numpy as np
from typing import Dict, Optional
import instructor
import asyncio
from openai import OpenAI #do I need this?? 


# 🔁 NEW AUTOGEN IMPORTS
from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import MultiModalMessage, TextMessage
from autogen_agentchat.base import Response


# # Import all Pydantic models from pydantic_agent
from agents.autogen7_agents.pydantic_agent_copy import (
    PydanticStructure,
    Physics,
    Mesh,
    Multigrid,
    AxisRule,
    BCSelection,
    BoundaryCondition,
    ForceSelection,
    PointForce,
    Filter,
    Problem,
    Optimizer,
    Optimization_settings
)


class ReviseAgent(BaseChatAgent):
    """
    Agent responsible for parsing VLLMAgent suggestions and revising PydanticAgent JSON.
    AutoGen 0.7+ compatible version.
    """

    def __init__(
        self,
        name="ReviseAgent",
        description=None,
        llm_config=None,
        llm_config_TO=None,
        generate=None,
        model_client=None,
        **kwargs
    ):
        super().__init__(name=name, description=description, **kwargs)

        self.llm_config_TO = llm_config_TO
        self.generate = generate

        # 🧠 store all received messages (replaces _oai_messages)
        self._history = []


    async def on_messages(self, messages, cancellation_token):
        # ... (imports stay the same) ...

        self._history.extend(messages)
        
        # 1. 🛠️ UNWRAP CONTENT: MultiModal content is often a list
        raw_last_msg = messages[-1].content
        if isinstance(raw_last_msg, list):
            # Extract just the text parts to parse JSON
            last_msg = " ".join([item if isinstance(item, str) else "" for item in raw_last_msg])
        else:
            last_msg = str(raw_last_msg)

        try:
            # 2. 🛡️ ROBUST TRY-EXCEPT: Ensure we always return a message
            try:
                data = json.loads(last_msg)
                original_json = data.get("original_json")
                suggestions = data.get("suggestions")
            except Exception:
                original_json = None
                suggestions = None

            if not original_json or not suggestions:
                original_json, suggestions = self.retrieve_from_history()

            if not original_json or not suggestions:
                return [
                    TextMessage(
                        content=json.dumps({ # ✅ Wrap in list
                            "error": "Missing required data: could not find original_json or suggestions"
                        }),
                        source=self.name,
                    )
                ]

            # 🔥 run blocking revision safely
            revised_json = await asyncio.to_thread(
                self.parse_and_revise_json,
                original_json,
                suggestions
            )

            if revised_json is None:
                raise ValueError("Revision process returned None")

            revised_json = self._convert_numpy(revised_json)
            self._save_revision(revised_json)

            print("✅ ReviseAgent: Revision completed and saved successfully")


# ✅ SUCCESS RETURN: Wrapped in Response
            return Response(
                chat_message=TextMessage(
                    content=json.dumps({ 
                        "status": "Revision complete",
                        "revised_json": revised_json,
                        "validation_passed": True,
                        "original_json": original_json,
                        "suggestions_applied": suggestions
                    }),
                    source=self.name,
                )
            )
            
        except Exception as e:
            # ✅ FALLBACK RETURN: Wrapped in Response
            return Response(
                chat_message=TextMessage(
                    content=json.dumps({"error": f"ReviseAgent failed: {str(e)}"}),
                    source=self.name,
                )
            )

    # 🌊 Update the stream handler to yield the single Response object
    async def on_messages_stream(self, messages, cancellation_token):
        response = await self.on_messages(messages, cancellation_token)
        yield response

    def retrieve_from_history(self):
        pydantic_json = None
        vllm_suggestions = None

        for msg in reversed(self._history):
            sender_name = msg.source.lower()
            
            # 🛠️ FIX: Content is a list in AutoGen 0.7+
            raw_content = msg.content
            if isinstance(raw_content, list):
                # Join text parts, ignore images for JSON parsing
                content = " ".join([item for item in raw_content if isinstance(item, str)])
            else:
                content = str(raw_content)

            if not content:
                continue

            if ("vllm" in sender_name or "vision" in sender_name) and not vllm_suggestions:
                try:
                    data = json.loads(content)
                    vllm_suggestions = data.get("analysis") or data.get("suggestions")
                except:
                    if len(content) > 50:
                        vllm_suggestions = content

            if ("pydantic" in sender_name) and not pydantic_json:
                try:
                    data = json.loads(content)
                    # Check if it looks like our TO config
                    if isinstance(data, dict) and "physics" in data and "mesh" in data:
                        pydantic_json = data
                except:
                    pass

            if pydantic_json and vllm_suggestions:
                break

        return pydantic_json, vllm_suggestions

    # ======================================================
    # 🧠 REVISION LOGIC
    # ======================================================
    def parse_and_revise_json(self, original_json: Dict, suggestions_text: str) -> Optional[Dict]:
        if self.llm_config_TO is None:
            print("⚠️ No llm_config_TO configured")
            return None
    
        client = self.llm_config_TO["client_TO"]
        model = self.llm_config_TO["model_TO"]
        max_tokens = self.llm_config_TO["max_tokens_TO"]
    
        system_prompt = """You are an expert at parsing natural language descriptions of topology optimization modifications and applying them to structured JSON configurations.

Your task is to intelligently map suggested changes to the correct JSON fields and output a revised configuration that conforms to the PydanticStructure schema.

## JSON Structure Reference

The configuration has the following structure:

{
  "physics": [{"E": float, "nu": float}],
  "mesh": [{"nx": int, "ny": int, "nz": int, "lx": float, "ly": float, "lz": float}],
  "multigrid": {"tol": float, "maxiter": int, "n_level": int},
  "bc": [
    {
      "name": "string",
      "selection": {
        "rules": [
          {
            "axis": "x"|"y"|"z",
            "operator": "equals"|"greater_than"|"less_than"|"between",
            "value": float,
            "value_max": float  // only for "between"
          }
        ],
        "tolerance": float
      },
      "dofs": {"ux": float|null, "uy": float|null, "uz": float|null}
    }
  ],
  "forces": [
    {
      "name": "string",
      "selection": {
        "rules": [/* same as bc.selection.rules */],
        "tolerance": float
      },
      "forces": {"fx": float|null, "fy": float|null, "fz": float|null},
      "divide_by_num_nodes": bool
    }
  ],
  "filter": {"r_min": float},
  "problem": {
    "type": "MinimumCompliance",
    "penalty_schedule": null,
    "void": float,
    "penalty": float,
    "E_mul": [float],
    "volume_fraction": [float],
    "heavyside": bool
  },
  "optimizer": {
    "type": "PGD"|"MMA"|"OC",
    "change_tol": float|null,
    "fun_tol": float
  },
  "optimization_settings": {
    "num_iterations": int
  }
}

## Mapping Guidelines

When you see phrases like:
- "fix the right face" → Add/modify entry in "bc" array with selection rules for x=lx (use the lx value from mesh)
- "add support at the right face" → Add new BC with rules=[{"axis": "x", "operator": "equals", "value": lx}]
- "change force magnitude to -2.0" → Modify "forces" array, update fx/fy/fz
- "increase volume fraction to 30%" → Change "problem.volume_fraction" to [0.3]
- "use MMA optimizer" → Change "optimizer.type" to "MMA"
- "add support at bottom" → Add new entry to "bc" array with y=0 selection
- "move force to center" → Modify "forces" array selection rules to point to center coordinates
- "make mesh finer" → Increase "mesh" nx/ny/nz values proportionally
- "relax convergence" → Increase "optimizer.fun_tol" or "multigrid.tol"
- "add additional boundary constraint" → Add new entry to "bc" array
- "remove force at location X" → Remove corresponding entry from "forces" array
- "constrain all DOFs at right face" → Add BC with all dofs set to 0.0

## CRITICAL RULES

1. Parse the suggestions to understand what needs to change
2. Apply ONLY the changes mentioned in the suggestions
3. Keep all other fields exactly as they were in the original JSON
4. Maintain the exact JSON structure and field names
5. Ensure all numerical values are valid (no null for required fields)
6. When modifying arrays (bc, forces), preserve existing entries unless explicitly told to remove them
7. When adding new BCs or forces, use values from the mesh dimensions (lx, ly, lz) as appropriate
8. The output will be validated against PydanticStructure schema, so ensure compliance
9. For boundary conditions, remember that dofs can be null (meaning unconstrained) or a float (typically 0.0 for fixed)
10. **CRITICAL: Maintain physics logic. (e.g. If a force is applied in a direction (fx/fy/fz) at a location, that same DOF (ux/uy/uz) must NOT be constrained (0.0) at overlapping nodes. For example, if fy is applied at x=0, then uy must be null (free) at x=0.**

If suggestions are vague, make reasonable engineering assumptions based on standard topology optimization practices."""
    
        user_prompt = f"""### Original JSON Configuration
    ```json
    {json.dumps(original_json, indent=2)}
    ```
    
    ### VLLMAgent Suggestions
    {suggestions_text}
    
    ### Task
    Parse the suggestions above and output the complete revised JSON configuration with those changes applied.
    
    IMPORTANT: 
    - Keep everything else exactly the same, only modify what's mentioned in the suggestions
    - When referencing mesh boundaries (e.g., "right face"), use the actual lx/ly/lz values from the mesh
    - Preserve all existing BCs and forces unless explicitly told to remove them
    - Output a valid PydanticStructure configuration
    
    Output the revised configuration:"""


        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    
        try:
            create = instructor.patch(
                create=client.chat.completions.create,
                mode=instructor.Mode.JSON_SCHEMA,
            )
    
            result = create(
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                temperature=0.1,
                response_model=PydanticStructure,
            )
    
            return self._pydantic_to_dict(result)
    
        except Exception as e:
            print(f"⚠️ Revision failed: {e}")
            return None
    
    def _pydantic_to_dict(self, params: "PydanticStructure") -> Dict: #changed to string
        params_dict = params.model_dump()
        return {
            "physics": params_dict["physics"],
            "mesh": params_dict["mesh"],
            "multigrid": params_dict["multigrid"],
            "bc": params_dict["bc"],
            "forces": params_dict.get("forces", []),
            "filter": params_dict.get("filter", {"r_min": 1.5}),
            "problem": params_dict.get("problem", {
                "type": "MinimumCompliance",
                "penalty_schedule": None,
                "void": 1e-9,
                "penalty": 3.0,
                "E_mul": [1.0],
                "volume_fraction": [0.2],
                "heavyside": True
            }),
            "optimizer": params_dict.get("optimizer", {
                "type": "PGD",
                "change_tol": None,
                "fun_tol": 1e-4
            }),
            "optimization_settings": params_dict.get("optimization_settings", {
                "num_iterations": 100
            }),
        }
    
    # ======================================================
    # 🧰 HELPERS
    # ======================================================
    def _convert_numpy(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: self._convert_numpy(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._convert_numpy(v) for v in obj]
        return obj
    
    def _save_revision(self, revised_json):
        save_dir = "revised_TO_JSON"
        os.makedirs(save_dir, exist_ok=True)
    
        existing = [f for f in os.listdir(save_dir) if f.startswith("revision_")]
        next_revision = len(existing) + 1
    
        save_path = os.path.join(save_dir, f"revision_{next_revision}.json")
    
        with open(save_path, "w") as f:
            json.dump(revised_json, f, indent=2)
    
    @property
    def produced_message_types(self):
        return [TextMessage]

    async def on_reset(self):
        # clear internal state if any
        self._history = []
            