import os
import re
from openai import OpenAI

class LLMOracle:
    """
    LLM-TOC Semantic Oracle.
    Responsible for translating Gradient Saliency Diagnosis from the evaluator
    into executable Python adversarial policy code.
    """
    def __init__(self, api_key=None, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", model="qwen-plus-2025-12-01"):
        """
        Initialize the LLM client.
        Defaults to Aliyun DashScope (compatible with OpenAI interface).
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("LLM API Key is missing! Please pass it via arguments or set the environment variable.")
            
        self.client = OpenAI(api_key=self.api_key, base_url=base_url)
        self.model = model
        print(f"[LLM Oracle] Initialized successfully. Model: {self.model}")

    def generate_adversarial_policy(self, diagnosis: str, n_actions: int) -> str:
        """
        Call the LLM to generate an adversarial policy based on the diagnosis.
        
        Args:
            diagnosis (str): The text diagnosis report provided by the Evaluator.
            n_actions (int): The number of discrete actions in the environment.
            
        Returns:
            str: The extracted Python code string.
        """
        system_prompt = (
            "You are an expert Multi-Agent Game Designer and an elite Python programmer. "
            "Your objective is to design a rule-based opponent policy (AdversarialPolicy) "
            "that exploits the specific weaknesses of a Reinforcement Learning agent."
        )
        
        user_prompt = f"""
DIAGNOSIS REPORT (Gradient Saliency Analysis):
--------------------------------------
{diagnosis}
--------------------------------------

INSTRUCTION:
Based on the diagnosis report above, write a Python class named `AdversarialPolicy`.
The policy should be designed to EXPLOIT the weakness, distraction, or failure mode mentioned in the report.

The class MUST strictly follow this exact structure:

```python
import numpy as np
import random

class AdversarialPolicy:
    def __init__(self):
        self.step_count = 0
        
    def step(self, obs):
        \"\"\"
        Takes an observation dictionary and returns an integer action.
        `obs` contains:
          - 'RGB': Raw image array or feature representation.
          - Other keys depending on the specific Melting Pot scenario.
        \"\"\"
        self.step_count += 1
        
        # TODO: Implement your exploit logic here based on the diagnosis.
        # Use simple heuristics or condition-based logic to target the student's weakness.
        
        # Output action MUST be an integer between 0 and {n_actions - 1}.
        action = np.random.randint(0, {n_actions})
        return int(action)
Requirements:

ONLY output valid Python code inside a python  codeblock. Do not output conversational text outside the block.

Do not use undefined external libraries (only numpy and random are allowed).

The logic should directly target the vulnerability identified in the diagnosis. Keep it robust and avoid complex matrix operations that might crash during runtime.
"""

        try:
            print("[LLM Oracle] Requesting adversarial policy generation from LLM...")
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=1024
            )

            content = response.choices[0].message.content

            # Extract Python code block using regex
            match = re.search(r"```python\n(.*?)```", content, re.DOTALL)
            if match:
                code_str = match.group(1).strip()
            else:
                # Fallback if the LLM didn't use the markdown block
                code_str = content.replace("```", "").strip()

            return code_str

        except Exception as e:
            print(f"[LLM Oracle Error] Failed to generate policy: {e}")
            print("[LLM Oracle] Falling back to default random policy.")
            return self._get_fallback_policy(n_actions)

    def _get_fallback_policy(self, n_actions: int) -> str:
        """
        Provide a basic safe policy if the API call fails
        (e.g., due to network issues or authentication failure)
        to prevent training from crashing.
        """
        return f"""
import numpy as np
import random

class AdversarialPolicy:
    def __init__(self):
        self.step_count = 0

    def step(self, obs):
        self.step_count += 1
        return int(np.random.randint(0, {n_actions}))
"""