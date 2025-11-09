from openai import OpenAI
from dotenv import load_dotenv
import os
import re
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("Please set your OPENROUTER_API_KEY in file .env")


def extract_final_answer(text):
    """
    Extract the final answer from DeepSeek R1's reasoning output.
    DeepSeek R1 often outputs answers in \\boxed{} format or as the last number.
    """
    # Try to find answer in \boxed{} format
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        return boxed_match.group(1).strip()

    # Try to find the last line that looks like an answer
    lines = text.strip().split('\n')
    for line in reversed(lines):
        line = line.strip()
        # Skip empty lines and lines that are just formatting
        if not line or line in ['', '\\[', '\\]']:
            continue
        # If line is just a number or simple expression, use it
        if re.match(r'^-?\d+\.?\d*$', line):
            return line
        # Try to extract number from the line
        number_match = re.search(r'(?:is|=|:|answer)\s*([−-]?\d+\.?\d*)', line, re.IGNORECASE)
        if number_match:
            return number_match.group(1).replace('−', '-')

    # If nothing found, return the original text
    return text.strip()


def get_deepseek_r1_distill_llama_70b(query):
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    try:
        completion = client.chat.completions.create(
            model="deepseek/deepseek-r1-distill-llama-70b:free",
            messages=[
                {"role": "system", "content": "You are a mathematics problem solver. Output ONLY the final numerical answer or expression."},
                {"role": "user", "content": query + "\n\nIMPORTANT: Output ONLY the final answer. No explanation, no reasoning, just the answer itself."}
            ],
            stream=False
        )

        response_text = completion.choices[0].message.content.strip()
        # Extract final answer from reasoning output
        final_answer = extract_final_answer(response_text)
        return final_answer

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
