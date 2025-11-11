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


def get_gemma3_12b(query):
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )

    try:
        completion = client.chat.completions.create(
            model="gemma-3-12b-it",
            messages=[
                {"role": "system", "content": "You are a helpful assistant. "},
                {"role": "user", "content": query}
            ],
            stream=False
        )

        return completion.choices[0].message.content

    except Exception as e:
        print(f"Error calling OpenRouter API for Gemma 3 12B: {e}")
        return "Error"


class Gemma3_12B():
    name: str = "Gemma3_12B"
    description: str = "Input the question, returns answers using Gemma 3 12B model. Note: Please only output the final answer, no other information and explanation."

    def __init__(self, **tool_args):
        super(Gemma3_12B, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        return get_gemma3_12b(query)

    def __str__(self):
        return "Gemma3_12B"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            return get_gemma3_12b(query), 0
        except:
            return "Error", 0
