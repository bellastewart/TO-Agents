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
    Agent responsible for analyzing topology optimization results using vision models.
    Identifies problem characteristics and suggests modifications based on visual inspection.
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
        
        # Register reply handler
        self.register_reply(Agent, VLLMAgent._generate_analysis_reply, position=2)
    
    def identify_problem_type(
        self, 
        screenshot_path: str = 'screenshots/front.png',
        problem_description: Optional[str] = None
    ) -> Optional[str]:
        """
        Identify structural problem characteristics from optimization result screenshot.
        
        Args:
            screenshot_path: Path to the screenshot file
            problem_description: Optional text description of the problem setup
            
        Returns:
            Analysis text or None if analysis fails
        """
        if self.llm_config is None:
            print("⚠️ No LLM configured, skipping analysis")
            return None
        
        # Extract config - matches TOAgent pattern
        config = self.llm_config["config_list"][0]
        max_tokens = self.llm_config.get("max_tokens", config.get("max_tokens", 300))
        
        # Create OpenAI client
        client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
        
        if not os.path.exists(screenshot_path):
            print(f" Screenshot not found: {screenshot_path}")
            return None
        
        # Load and process image
        with Image.open(screenshot_path) as img:
            img = img.convert("L")  # grayscale
            img.thumbnail((256, 256))  # resize keeping aspect ratio
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=70)
            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        # Build prompt
        base_prompt = (
            "You are analyzing the result of a **3D topology optimization problem**.\n\n"
        )
        
        if problem_description:
            base_prompt += f"### Problem Setup\n{problem_description}\n\n"
        else:
            # Default problem description 
            base_prompt += (
                "### Design Problem Description\n"
                "This problem uses linear elasticity for finite element analysis (FEA) with a Young's modulus of E = 1.0 and Poisson's ratio ν = 0.3. "
                "The domain is discretized into a 3D structured mesh with nx = 128, ny = 64, and nz = 64 elements, spanning physical dimensions "
                "lx = 1.0, ly = 0.5, and lz = 0.5. Material properties are applied uniformly across the domain. "
                "A multigrid solver is used with parameters tol = 1e-4, maxiter = 200, and n_level = 5.\n\n"
                "Two Dirichlet boundary conditions are imposed:\n"
                "1. **Left face (x = 0):** Fixed in the ux and uz directions (uy remains free).\n"
                "2. **Right-bottom corner (x = 1.0, y = 0):** Fixed in the uy and uz directions (ux remains free).\n\n"
                "A single point load is applied at nodes where x = 0 and y = 0.5, acting in the negative y-direction (fy = -1.0) and distributed across all selected nodes. "
                "A density filter with radius r_min = 1.5 is used. The optimization minimizes compliance (maximum stiffness) under a volume fraction of 20%, "
                "with a SIMP penalty factor of 3.0, void stiffness of 1e-9, and Heaviside projection enabled. "
                "The PGD optimizer runs with a function tolerance of 1e-4 and no change tolerance.\n\n"
            )

        
        # base_prompt += (
        #     "### Task\n"
        #     "Based on this setup and the image of the optimized structure shown below, suggest *specific changes to the problem description* "
        #     "that would transform this structure into a more simple structure with less branching complexity."
        # )
        
        # base_prompt += (
        #     "### Task\n"
        #     "Based on this setup and the image of the optimized structure shown below, suggest *specific changes to the problem description* "
        #     "that would aggressively transform this structure into a more intricate, complex structure with more branching complexity."
        # )

        base_prompt += (
            "### Task\n"
            "Analyze the optimized structure shown in the image and recommend specific, actionable changes to the optimization parameters "
            "that will produce a significantly more skeletal, highly branched structure with many thin members and multiple internal load paths.\n\n"
        
            "Your goal is to increase structural skeletonization AND branching complexity. This means:\n"
            "- promoting formation of thin structural members instead of thick plates\n"
            "- encouraging splitting into multiple load paths rather than a single dominant path\n"
            "- increasing internal structural hierarchy and connectivity\n"
            "- reducing continuous sheet-like regions and promoting truss-like behavior\n\n"
        )
        
        # base_prompt += (
        #     "### Task\n"
        #     "Based on this setup and the image of the optimized structure shown below, suggest *specific changes to the problem description* "
        #     "that would add more internal branching to the skeleton of this structure with more thinner structural members, more branching and splitting."
        # )

        base_prompt += (
            "### Rules: Strictly follow these restrictions.\n"
            "1. The domain or mesh dimensions must NOT be changed.\n"
            "2. The volume fraction must NOT be changed.\n"
            "3. The objective function must NOT be changed "
            "(The optimization is always compliance minimization.)\n"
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
        """
        Handle incoming requests for vision analysis.
        Expects JSON with 'screenshot_path' and optional 'problem_description'.
        """
        last_msg = self._oai_messages[sender][-1]
        
        try:
            data = json.loads(last_msg["content"])
            screenshot_path = data.get("screenshot_path", "screenshots/front.png")
            problem_description = data.get("problem_description")
            
            analysis = self.identify_problem_type(
                screenshot_path=screenshot_path,
                problem_description=problem_description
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