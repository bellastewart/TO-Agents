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
            "3. Do NOT go below 1.5 in density filter radius.\n"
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