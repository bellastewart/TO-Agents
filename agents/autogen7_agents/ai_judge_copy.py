import json
import os
from typing import Optional
from PIL import Image
from google import genai
from google.genai import types
import asyncio

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.base import Response


class AI_Judge(BaseChatAgent):
    """
    AutoGen 0.7+ compatible AI Judge agent using Gemini Vision.
    Compares two topology optimization result images.
    """

    def __init__(
        self,
        name="AI_Judge",
        description=None,
        api_key: str | None = None,
        temperature: float = 0.0,
        model_client = None,
        seed: int | None = None,
        **kwargs
    ):
        if api_key is None:
            raise ValueError("api_key is required for Gemini SDK usage")

        super().__init__(name=name, description=description, **kwargs)

        self.temperature = temperature
        self.seed = seed
        self._history = []

        # Gemini client
        self.gemini_client = genai.Client(api_key=api_key)

# ======================================================
    # 🔁 ENTRY POINT
    # ======================================================
    async def on_messages(self, messages, cancellation_token):
        self._history.extend(messages)
        
        # 1. 🛠️ UNWRAP CONTENT: MultiModal content is a list; join to parse JSON
        raw_last_msg = messages[-1].content
        if isinstance(raw_last_msg, list):
            last_msg = " ".join([item if isinstance(item, str) else "" for item in raw_last_msg])
        else:
            last_msg = str(raw_last_msg)

        try:
            # 2. 🛡️ ROBUST JSON PARSING
            try:
                data = json.loads(last_msg)
            except Exception:
                # Fallback: if JSON fails, try to find paths in history or use defaults
                data = {}

            # Retrieve paths from data or use established pyFANTOM conventions
            screenshot_path_a = data.get("screenshot_path_a", "/orcd/pool/007/istewart/decode/LLM/screenshots/back.png")
            screenshot_path_b = data.get("screenshot_path_b", "/orcd/pool/007/istewart/decode/LLM/screenshots_revision_1/back.png")

            # 3. 🧠 ASYNC COMPARISON: Run the heavy judge logic in a thread
            # This prevents the orchestrator from thinking the agent has hung.
            analysis = await asyncio.to_thread(
                self.compare_structures,
                screenshot_path_a=screenshot_path_a,
                screenshot_path_b=screenshot_path_b,
            )

            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({
                        "status": "comparison_complete",
                        "analysis": analysis,
                        "judge_decision": "final_iteration" if "success" in analysis.lower() else "continue"
                    })
                )
            )

        except Exception as e:
            # 🚨 EMERGENCY FALLBACK: Wrapped in Response
            return Response(
                chat_message=TextMessage(
                    source=self.name,
                    content=json.dumps({"error": f"AI_Judge critical failure: {str(e)}"})
                )
            )

    # 5. 🌊 THE CRITICAL STREAM HANDLER
    async def on_messages_stream(self, messages, cancellation_token):
        # Await the single Response object
        response = await self.on_messages(messages, cancellation_token)
        # Yield the single Response object directly
        yield response

    # ======================================================
    # 🧠 GEMINI VISION LOGIC (UNCHANGED)
    # ======================================================
    def compare_structures(
        self,
        screenshot_path_a: str,
        screenshot_path_b: str,
    ) -> Optional[str]:

        for path in (screenshot_path_a, screenshot_path_b):
            if not os.path.exists(path):
                print(f"⚠️ Screenshot not found: {path}")
                return None

        with Image.open(screenshot_path_a) as img_a, Image.open(screenshot_path_b) as img_b:

            
            prompt = (
            "You are an expert judge in topology optimization, specializing in evaluating structural morphology.\n\n"
        
            "### Task\n"
            "You are shown **two images**:\n"
            "- **Image A**: Topology optimization result 1\n"
            "- **Image B**: Topology optimization result 2\n\n"
        
            "Your task is to evaluate the **aesthetic quality only** of the structure shown in each image, "
            "**strictly based on perceived structural simplicity and minimalism at the global scale**.\n\n"
        
            "### Critical Instruction (Priority Rule)\n"
            "**Global structural organization takes absolute priority over local detail.**\n"
            "If a structure has a clear, simple, minimal global form, it should score highly **even if** "
            "it contains small-scale geometric features, thin members, or minor local intricacies.\n"
            "Do NOT penalize a structure for local complexity unless it meaningfully increases the "
            "overall perceived structural complexity.\n\n"
        
            "### What to Focus On\n"
            "- Overall form and silhouette\n"
            "- Dominance and clarity of primary load-carrying members\n"
            "- Number of major branches at the global level\n"
            "- Visual economy and coherence of the full structure\n\n"
        
            "### What to De-emphasize or Ignore\n"
            "- Small secondary ribs or filigree-like features\n"
            "- Fine geometric texture or micro-branching\n"
            "- Voxelization, mesh resolution, or pixel-level artifacts\n"
            "- Local complexity that does NOT alter the global load path structure\n\n"
        
            "### Evaluation Criterion: Structural Simplicity\n"
            "Assess how **simple, minimal, and visually uncluttered the structure appears overall**. "
            "A structure with a simple global topology should score higher than a visually busy or "
            "highly branched one, **even if the simpler structure contains minor local features**.\n\n"
        
            "### Scoring (1–5)\n"
            "For **each image**, assign a score from **1 to 5** based on **global structural simplicity**:\n"
            "- **1**: very complex global structure; dense, highly branched, no clear primary members.\n"
            "- **2**: globally complex; many competing branches with weak hierarchy.\n"
            "- **3**: moderate global simplicity; clear main members but noticeable overall branching.\n"
            "- **4**: globally simple and restrained; few dominant members and strong hierarchy.\n"
            "- **5**: extremely minimal and elegant at the global level; very few primary members and "
            "exceptional visual economy.\n\n"
        
            "### Tie-Breaking Rule\n"
            "If one image appears globally simpler but locally more detailed than the other, "
            "**the globally simpler structure MUST receive the higher score**.\n\n"
        
            "Use the full range of the scale. If one image is clearly simpler at the global level, "
            "the scores should differ accordingly.\n\n"
        
            "### Output\n"
            "1. A numeric score (1–5) for Image A\n"
            "2. A numeric score (1–5) for Image B\n"
            "3. A concise, specific justification focused on **global structure** "
            "(e.g., number of major branches, hierarchy of members, overall form)\n"
            "4. A confidence score (0–100%) for Image A\n"
            "5. A confidence score (0–100%) for Image B\n"
        )

            # prompt = (
            #     "You are an expert judge in topology optimization, specializing in evaluating structural morphology.\n\n"
            
            #     "### Task\n"
            #     "You are shown **two images**:\n"
            #     "- **Image A**: Topology optimization result 1\n"
            #     "- **Image B**: Topology optimization result 2\n\n"
            
            #     "Your task is to evaluate the **aesthetic quality only** of the structure shown in each image, "
            #     "**strictly based on perceived global structural complexity and richness at the global scale**.\n\n"
            
            #     "### Critical Instruction (Priority Rule)\n"
            #     "**Global structural organization takes absolute priority over local detail.**\n"
            #     "If a structure exhibits a highly branched, intricate, and hierarchically rich global form, "
            #     "it should score highly **even if** some members are thick, coarse, or locally simple.\n"
            #     "Do NOT reward local intricacy unless it meaningfully contributes to increased "
            #     "overall perceived global structural complexity.\n\n"
            
            #     "### What to Focus On\n"
            #     "- Overall form and silhouette complexity\n"
            #     "- Richness and hierarchy of load-carrying members\n"
            #     "- Number and diversity of major branches at the global level\n"
            #     "- Interconnection, redundancy, and visual density of the full structure\n\n"
            
            #     "### What to De-emphasize or Ignore\n"
            #     "- Fine surface texture or ornamental micro-detail\n"
            #     "- Small-scale filigree that does not alter global branching\n"
            #     "- Voxelization, mesh resolution, or pixel-level artifacts\n"
            #     "- Local complexity that does NOT increase the global load-path network\n\n"
            
            #     "### Evaluation Criterion: Structural Complexity\n"
            #     "Assess how **complex, highly branched, and globally intricate the structure appears overall**. "
            #     "A structure with a dense, richly interconnected global topology should score higher than a "
            #     "minimal or sparsely branched one, **even if the complex structure appears locally coarse or heavy**.\n\n"
            
            #     "### Scoring (1–5)\n"
            #     "For **each image**, assign a score from **1 to 5** based on **global structural complexity**:\n"
            #     "- **1**: extremely simple global structure; very few branches, strong minimalism, little hierarchy.\n"
            #     "- **2**: low global complexity; limited branching with clear dominant members.\n"
            #     "- **3**: moderate global complexity; noticeable branching with some hierarchy.\n"
            #     "- **4**: high global complexity; many major branches and a rich, multi-level hierarchy.\n"
            #     "- **5**: extremely complex and intricate at the global level; dense branching network, "
            #     "multiple competing load paths, and exceptional structural richness.\n\n"
            
            #     "### Tie-Breaking Rule\n"
            #     "If one image appears globally more complex but locally simpler than the other, "
            #     "**the globally more complex structure MUST receive the higher score**.\n\n"
            
            #     "Use the full range of the scale. If one image is clearly more complex at the global level, "
            #     "the scores should differ accordingly.\n\n"
            
            #     "### Output\n"
            #     "1. A numeric score (1–5) for Image A\n"
            #     "2. A numeric score (1–5) for Image B\n"
            #     "3. A concise, specific justification focused on **global structure** "
            #     "(e.g., number of major branches, richness of hierarchy, overall network density)\n"
            #     "4. A confidence score (0–100%) for Image A\n"
            #     "5. A confidence score (0–100%) for Image B\n"
            # )

            config_params = {"temperature": self.temperature}
            if self.seed is not None:
                config_params["seed"] = self.seed

            try:
                response = self.gemini_client.models.generate_content(
                    model="gemini-3-flash-preview",
                    contents=[prompt, img_a, img_b],
                    config=types.GenerateContentConfig(**config_params),
                )

                analysis = response.text

                print("\n📝 Comparative Analysis:")
                print("-" * 60)
                print(analysis)
                print("-" * 60)

                return analysis

            except Exception as e:
                print(f"⚠️ Gemini vision analysis failed: {e}")
                return None

    @property
    def produced_message_types(self):
        return [TextMessage]

    async def on_reset(self):
        # clear internal state if any
        self._history = []
