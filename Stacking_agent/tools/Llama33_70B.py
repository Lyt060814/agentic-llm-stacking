from openai import OpenAI
from dotenv import load_dotenv
import os
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("Please set your OPENROUTER_API_KEY in file .env")


def get_llama33_70b(query):
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    try:
        completion = client.chat.completions.create(
            model="meta-llama/llama-3.3-70b-instruct",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Note: Please only output the final answer, no other information and explaination."},
                {"role": "user", "content": query + "\nNote: Please only output the final answer, no other information and explaination."}
            ],
            stream=False
        )

        return completion.choices[0].message.content

    except Exception as e:
        print(f"Error calling OpenRouter API for Llama 3.3 70B: {e}")
        return "Error"


class Llama33_70B():
    name: str = "Llama33_70B"
    description: str = "Input the question, returns answers using Llama 3.3 70B Instruct model. Note: Please only output the final answer, no other information and explanation."

    def __init__(self, **tool_args):
        super(Llama33_70B, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        return get_llama33_70b(query)

    def __str__(self):
        return "Llama33_70B"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            return get_llama33_70b(query), 0
        except:
            return "Error", 0
