"""
GPT-4o Baseline Experiment for MATH-500

This script runs GPT-4o directly on MATH-500 test data without any tool stacking,
serving as a baseline for comparison with the stacking approach.

Usage:
    python gpt4o.py
"""

import json
import os
import time
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from Stacking_agent.utils import calculate_exact, task2query

# Load environment variables
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

if not OPENAI_API_KEY:
    raise ValueError("Please set your OPENAI_API_KEY in file .env")
if not OPENAI_BASE_URL:
    raise ValueError("Please set your OPENAI_BASE_URL in file .env")


def get_gpt4o_response(query: str, model: str = "gpt-4o", temperature: float = 0.7) -> tuple:
    """
    Get response from GPT-4o via OpenRouter API.

    Args:
        query: The question to ask
        model: Model name (default: openai/gpt-4o)
        temperature: Sampling temperature

    Returns:
        tuple: (response_text, total_tokens)
    """
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful mathematics assistant. Solve the problem and provide only the final answer without showing work or explanation."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            temperature=temperature
        )

        total_tokens = response.usage.total_tokens
        answer = response.choices[0].message.content

        return answer, total_tokens

    except Exception as e:
        print(f"Error calling GPT-4o API: {e}")
        return "Error", 0


def run_baseline_experiment(
    task: str = "MATH-500",
    model: str = "gpt-4o",
    temperature: float = 0.7,
    save_dir: str = "./Result/Baseline"
):
    """
    Run baseline experiment using GPT-4o directly.

    Args:
        task: Task name (default: MATH-500)
        model: Model to use (default: gpt-4o)
        temperature: Sampling temperature
        save_dir: Directory to save results
    """
    print("=" * 70)
    print(f"GPT-4o Baseline Experiment - {task}")
    print("=" * 70)
    print(f"Model: {model}")
    print(f"Temperature: {temperature}")
    print()

    # Get task query template
    task_query, _ = task2query(task)

    # Load test data
    test_data_path = f'./Dataset/{task}/test.json'
    print(f"Loading test data from: {test_data_path}")

    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    print(f"Loaded {len(test_data)} test samples")
    print()

    # Create output directory
    output_dir = f"{save_dir}/{task}"
    os.makedirs(output_dir, exist_ok=True)

    # Process each test sample
    total_score = 0
    total_tokens = 0

    print("Processing test samples...")
    for i, sample in enumerate(tqdm(test_data)):
        # Construct query
        problem = sample['problem']
        gold_answer = sample['answer']
        query = task_query + problem

        # Get GPT-4o response
        start_time = time.time()
        model_answer, tokens = get_gpt4o_response(query, model=model, temperature=temperature)
        elapsed_time = time.time() - start_time

        # Calculate exact match
        exact_match = calculate_exact(model_answer, gold_answer)

        # Store results
        sample['model_answer'] = model_answer
        sample['exact_match'] = exact_match
        sample['tokens'] = tokens
        sample['time'] = elapsed_time

        # Update statistics
        total_score += exact_match
        total_tokens += tokens

        # Save incrementally
        output_path = f"{output_dir}/gpt4o_results.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=4, ensure_ascii=False)

        # Rate limiting: sleep 3 seconds between API calls
        if i < len(test_data) - 1:  # Don't sleep after the last sample
            time.sleep(3)

    # Calculate final metrics
    accuracy = total_score / len(test_data) if test_data else 0
    avg_tokens = total_tokens / len(test_data) if test_data else 0

    # Print summary
    print("\n" + "=" * 70)
    print("Results Summary")
    print("=" * 70)
    print(f"Task: {task}")
    print(f"Model: {model}")
    print(f"Total samples: {len(test_data)}")
    print(f"Correct answers: {total_score}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Total tokens: {total_tokens}")
    print(f"Average tokens per sample: {avg_tokens:.2f}")
    print(f"\nResults saved to: {output_path}")
    print("=" * 70)

    # Save summary log
    log_path = f"{output_dir}/gpt4o_summary.txt"
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"GPT-4o Baseline Experiment - {task}\n")
        f.write("=" * 70 + "\n")
        f.write(f"Model: {model}\n")
        f.write(f"Temperature: {temperature}\n")
        f.write(f"Total samples: {len(test_data)}\n")
        f.write(f"Correct answers: {total_score}\n")
        f.write(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"Total tokens: {total_tokens}\n")
        f.write(f"Average tokens per sample: {avg_tokens:.2f}\n")
        f.write(f"Results file: {output_path}\n")

    print(f"Summary saved to: {log_path}")

    return test_data, accuracy


if __name__ == "__main__":
    # Run the baseline experiment
    run_baseline_experiment(
        task="MATH-500",
        model="gpt-4o",
        temperature=0.7
    )
