import json
import os
import io
import base64
from typing import Optional
from PIL import Image as PILImage 
from openai import OpenAI

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import MultiModalMessage, TextMessage
from autogen_agentchat.base import Response
from autogen_core import Image as AutoGenImage
from autogen_core.models import UserMessage
import tempfile


#This newer version accepts a user input as the base prompt instead of directly defining it here. 


# import asyncio

class VLLMAgent(BaseChatAgent):
    """
    Agent responsible for analyzing topology optimization results using vision models.
    AutoGen 0.7+ compatible version.
    """

    def __init__(self, name="VLLMAgent", description=None, model_client=None, **kwargs):
        super().__init__(name=name, description=description, **kwargs)
        self._history = []
        self.model_client = model_client

    
    async def on_messages(self, messages, cancellation_token):

        ### ADDING STUFF 

        print(f"GREAT! VLLMAgent received {len(messages)} message(s)")
        admin_prompt = None
        if not messages:
            print("❌ VLLMAgent.on_messages called with EMPTY messages")
            return Response(chat_message=TextMessage(content="No messages received", source=self.name))
        
        last_msg_raw = messages[-1].content
        
        # Helper to extract text from MultiModal lists
        def extract_text(content):
            if isinstance(content, list):
                return " ".join([item for item in content if isinstance(item, str)])
            return str(content)

        admin_prompt = extract_text(last_msg_raw)

        if admin_prompt.strip().startswith("{"):
            for m in reversed(messages):
                text = extract_text(m.content)
                if not text.strip().startswith("{"):
                    admin_prompt = text
                    break

        print(f"📥 Processing Message (First 100 chars): {admin_prompt[:100]}...")

            
        ### ADDING STUFF 

        
        self._history.extend(messages)

        # # 1. 🛠️ UNWRAP CONTENT
        # raw_last_msg = messages[-1].content

        # GET TWO MESSAGES PRIOR
        raw_last_msg = messages[-2].content
        if isinstance(raw_last_msg, list):
            last_msg = " ".join([item if isinstance(item, str) else "" for item in raw_last_msg])
        else:
            last_msg = str(raw_last_msg)
    
    ###

        try:
            # 1️⃣ Parse JSON
            data = json.loads(last_msg)
        
            screenshot_dir = data.get("screenshot_dir", "screenshots")
            screenshot_path = data.get("screenshot_path", f"{screenshot_dir}/front.png")
            problem_description = data.get(
                "problem_description",
                "Analyze the topology optimization."
            )
        
            # 2️⃣ Async inference
            analysis = await self.identify_problem_type(
                screenshot_path=screenshot_path,
                problem_description=problem_description,
                admin_prompt=admin_prompt
            )
        
            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({
                        "status": "Analysis complete",
                        "screenshot_path": screenshot_path,
                        "analysis": analysis,
                        "original_json": data.get("original_json")
                    })
                )
            )
        
        except json.JSONDecodeError:
            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({"error": "Invalid JSON input"})
                )
            )
        
        except Exception as e:
            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({"error": f"VLLMAgent failure: {str(e)}"})
                )
            )


    # 5. 🌊 THE CRITICAL STREAM HANDLER: Yield the single response object
    async def on_messages_stream(self, messages, cancellation_token):
        response = await self.on_messages(messages, cancellation_token)
        # No more loop; just yield the single Response object
        yield response

    # ======================================================
    # 🧠 VISION ANALYSIS (UNCHANGED)
    # ======================================================

    async def identify_problem_type(
        self,
        screenshot_path: str = "screenshots/front.png",
        problem_description: Optional[str] = None,
        admin_prompt: Optional[str] = None
    ) -> Optional[str]:

        if self.model_client is None:
            print("⚠️ No LLM configured, skipping analysis")
            return None

        processed_image_path = None

        if not os.path.exists(screenshot_path):
            print(f"⚠️ Screenshot not found: {screenshot_path}")
            return None


        # --------------------------------------------------
        # Prompt (UNCHANGED)
        # --------------------------------------------------
        base_prompt = "You are analyzing the result of a **3D topology optimization problem**.\n\n"

        if problem_description:
            base_prompt += f"### Problem Setup\n{problem_description}\n\n"
        else:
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
                "A density filter with radius r_min = 1.5 is used. The optimization minimizes compliance under a volume fraction of 20%, "
                "with a SIMP penalty factor of 3.0, void stiffness of 1e-9, and Heaviside projection enabled. "
                "The PGD optimizer runs with a function tolerance of 1e-4 and no change tolerance.\n\n"
            )

        # base_prompt += (
        #     "### Task\n"
        #     "Based on this setup and the image of the optimized structure shown below, suggest *specific changes to the problem description* "
        #     "that would transform this structure into a more intricate, complex structure with more branching complexity.\n\n"
        #     "### Rules\n"
        #     "1. The domain or mesh dimensions must NOT be changed.\n"
        #     "2. The volume fraction must NOT be changed.\n"
        #     "3. The objective function must NOT be changed.\n"
        # )

        # REPLACE WITH ADMIN PROMPT
        if admin_prompt:
            base_prompt += admin_prompt

        try:
            # 2. IMAGE PROCESSING
            with PILImage.open(screenshot_path) as img:
                img = img.convert("L")
                img.thumbnail((256, 256))
                width, height = img.size
                print(f"DEBUG: Final image dimensions are {width}x{height}")
    
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=70)
        
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(buffer.getvalue())
                processed_image_path = tmp.name
            
            # 3. Create AutoGen image from file (SUPPORTED)
            vision_image = AutoGenImage.from_file(processed_image_path)
        
            # 3. WRAP IN USERMESSAGE
            model_input = UserMessage(
                source=self.name,
                content=[base_prompt, vision_image]
            )



            # --- DEBUG CHECK ---
            print(f"DEBUG: Message source: {model_input.source}")
            print(f"DEBUG: Number of content items: {len(model_input.content)}")
            
            for i, item in enumerate(model_input.content):
                if isinstance(item, str):
                    print(f"DEBUG: Item {i} is TEXT (Length: {len(item)})")
                else:
                    # This checks the AutoGen Image object
                    print(f"DEBUG: Item {i} is IMAGE (Data URI/Path exists: {hasattr(item, 'data_uri') or hasattr(item, 'image_path')})")
            # --------------------


        
            # 4. EXECUTE INFERENCE
            response = await self.model_client.create(
                messages=[model_input]
            )
        
            print("✅ VLLMAgent vision analysis completed successfully")
        
            if isinstance(response.content, list):
                return " ".join(str(x) for x in response.content)
            return str(response.content)
        
        except Exception as e:
            print(f"⚠️ Identification failed: {e}")
            return f"Error: {str(e)}"

        finally:
            if processed_image_path and os.path.exists(processed_image_path):
                os.remove(processed_image_path)
                # print(f"MANUAL CHECK: File preserved at {processed_image_path}")

    @property
    def produced_message_types(self):
        return [TextMessage]

    async def on_reset(self):
        # clear internal state if any
        self._history = []