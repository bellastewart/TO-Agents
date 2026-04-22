import json
import os
import io
import base64
from typing import Optional
from PIL import Image
from autogen import UserProxyAgent, Agent
from openai import OpenAI


class VLLMAgent(UserProxyAgent):
    """
    Minimal VLLMAgent — fully stateless baseline.
    
    Uses ONLY:
    - Hardcoded problem setup description
    - Current iteration screenshot
    - Task instructions
    
    No history, no judge feedback, no dynamic config retrieval.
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
        
        print("⚠️ VLLMAgent: MINIMAL MODE — hardcoded setup + current screenshot only")
        self.register_reply(Agent, VLLMAgent._generate_analysis_reply, position=2)

    def retrieve_latest_screenshot_dir_from_history(self) -> str:
        """Retrieve the most recent screenshot_dir from TOAgent history."""
        try:
            chat_manager_messages = self._oai_messages.get(
                list(self._oai_messages.keys())[0], []
            )
            for msg in reversed(chat_manager_messages):
                sender_name = msg.get("name", "").lower()
                if "toagent" in sender_name or "to_agent" in sender_name:
                    try:
                        data = json.loads(msg.get("content", ""))
                        if "screenshot_dir" in data:
                            print(f"✅ Retrieved screenshot_dir from TOAgent: {data['screenshot_dir']}")
                            return data["screenshot_dir"]
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"⚠️ Error retrieving screenshot dir: {e}")
        return "screenshots"

    def identify_problem_type(
        self, 
        screenshot_path: str = 'screenshots/front.png',
    ) -> Optional[str]:
        """
        Analyze current screenshot with hardcoded problem setup only.
        No history, no judge, no dynamic config.
        """
        if self.llm_config is None:
            print("⚠️ No LLM configured, skipping analysis")
            return None
        
        config = self.llm_config["config_list"][0]
        max_tokens = self.llm_config.get("max_tokens", config.get("max_tokens", 300))
        
        client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
        
        if not os.path.exists(screenshot_path):
            print(f"⚠️ Screenshot not found: {screenshot_path}")
            return None
        
        with Image.open(screenshot_path) as img:
            img = img.convert("L")
            img.thumbnail((256, 256))
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=70)
            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        base_prompt = (
            "You are analyzing the result of a **3D topology optimization problem**.\n\n"

            "### Design Problem Description\n"
            "In this setup, the finite element analysis (FEA) uses linear elasticity "
            "physics with a Young's modulus E = 1.0 and a Poisson's ratio ν = 0.3. "
            "A three-dimensional structured mesh is defined with nx = 128, ny = 64, "
            "nz = 16 elements and physical dimensions lx = 1.0, ly = 0.5, lz = 0.125. "
            "The mesh is linked to the linear elastic physics so the material properties "
            "apply uniformly throughout the domain. A multigrid solver is configured with "
            "tol = 1e-4, maxiter = 50, and n_level = 5. One Dirichlet boundary condition "
            "is imposed: the bottom face (y = 0), where all nodes are fixed in the ux, uy, "
            "and uz directions. One force is applied along a diagonal: with a force of -1.0 "
            "in the y-direction distributed among all nodes. Use a density filter with "
            "radius 2.0. Set up a minimum compliance topology optimization problem with a "
            "volume fraction of 15%, SIMP penalty of 3.0, void material stiffness of 1e-9, "
            "and enable Heaviside projection. Use the PGD optimizer with a function tolerance "
            "of 1e-4 and no change tolerance.\n\n"

            "### Task\n"
            "Analyze the optimized structure shown in the image and recommend specific, "
            "actionable changes to the optimization parameters that will produce a "
            "significantly more skeletal, highly branched structure with many thin members "
            "and multiple internal load paths.\n\n"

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
            "3. Do NOT go below 1.5 in density filter radius.\n"
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": base_prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
                }
            ]
        }]
        
        try:
            response = client.chat.completions.create(
                model=config["model"],
                messages=messages,
                temperature=0.2,
                max_tokens=max_tokens
            )
            
            description = response.choices[0].message.content
            print("\n📝 Problem Type Identification:")
            print("-" * 60)
            print(description)
            print("-" * 60 + "\n")
            return description
        
        except Exception as e:
            print(f"⚠️ Identification failed: {e}")
            return None

    def _generate_analysis_reply(self, messages=None, sender=None, config=None):
        last_msg = self._oai_messages[sender][-1]
        
        try:
            screenshot_dir = self.retrieve_latest_screenshot_dir_from_history()
            screenshot_path = screenshot_dir + "/front.png"
            
            print("ℹ️ Minimal mode: no history, no judge, no dynamic config")
            
            analysis = self.identify_problem_type(
                screenshot_path=screenshot_path,
            )
            
            return True, {
                "role": "assistant",
                "content": json.dumps({
                    "status": "Analysis complete",
                    "screenshot_path": screenshot_path,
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
