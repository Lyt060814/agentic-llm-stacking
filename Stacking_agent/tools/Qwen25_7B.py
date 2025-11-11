from openai import OpenAI
from dotenv import load_dotenv
import os
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
if not OPENAI_API_KEY:
    raise ValueError("Please set your OPENAI_API_KEY in file .env")
if not OPENAI_BASE_URL:
    raise ValueError("Please set your OPENAI_BASE_URL in file .env")


def get_qwen25_7b(query):
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )

    try:
        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. "},
                {"role": "user", "content": query}
            ],
            stream=False,
        )

        return completion.choices[0].message.content

    except Exception as e:
        print(f"Error calling Qwen 2.5 7B API: {e}")
        return "Error"


class Qwen25_7B():
    name: str = "Qwen25_7B"
    description: str = "Input the question, returns answers using Qwen 2.5 7B model. Note: Please only output the final answer, no other information and explanation."

    def __init__(self, **tool_args):
        super(Qwen25_7B, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        return get_qwen25_7b(query)

    def __str__(self):
        return "Qwen25_7B"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            return get_qwen25_7b(query), 0
        except:
            return "Error", 0
