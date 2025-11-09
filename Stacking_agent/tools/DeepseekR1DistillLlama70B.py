from openai import OpenAI
from dotenv import load_dotenv
import os
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("Please set your OPENROUTER_API_KEY in file .env")


def get_deepseek_r1_distill_llama_70b(query):
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    try:
        completion = client.chat.completions.create(
            model="deepseek/deepseek-r1-distill-llama-70b",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": query}
            ],
            stream=False,
            extra_body={
                "provider": {
                    "order": ["deepinfra"],
                    "allow_fallbacks": True,
                    "quantizations": ["fp8"]
                }
            }
        )

        return completion.choices[0].message.content

    except Exception as e:
        print(f"Error calling OpenRouter API for DeepSeek R1 Distill Llama 70B: {e}")
        return "Error"


class DeepseekR1DistillLlama70B():
    name: str = "DeepseekR1DistillLlama70B"
    description: str = "Input the question, returns answers using DeepSeek R1 Distill Llama 70B model. Note: Please only output the final answer, no other information and explanation."

    def __init__(self, **tool_args):
        super(DeepseekR1DistillLlama70B, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        return get_deepseek_r1_distill_llama_70b(query)

    def __str__(self):
        return "DeepseekR1DistillLlama70B"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            return get_deepseek_r1_distill_llama_70b(query), 0
        except:
            return "Error", 0
