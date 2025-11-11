"""
GPT-4o Baseline Experiment for MATH-500

This script runs GPT-4o directly on MATH-500 test data without any tool stacking,
serving as a baseline for comparison with the stacking approach.

Usage:
    python gpt4o.py
"""

import json
import os
from pdb import run
import time
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from Stacking_agent.utils import llm_as_a_judge, task2query
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load environment variables
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

if not OPENAI_API_KEY:
    raise ValueError("Please set your OPENAI_API_KEY in file .env")
if not OPENAI_BASE_URL:
    raise ValueError("Please set your OPENAI_BASE_URL in file .env")


def get_model_response(query: str, model: str = "gpt-4o", temperature: float = 1.0) -> tuple:
    """
    Get response from model via OpenAI API.

    Args:
        query: The question to ask
        model: Model name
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
                    "role": "user",
                    "content": query
                }
            ],
            temperature=temperature,
        )

        total_tokens = response.usage.total_tokens
        return response.choices[0].message.content, total_tokens

    except Exception as e:
        print(f"Error calling {model} API: {e}")
        return "Error", 0

def run_baseline_experiment(
    task: str = "MATH-500",
    model: str = "gpt-4o",
    temperature: float = 1.0,
    save_dir: str = "./Result/Baseline"
):
    """
    Run baseline experiment using model directly.

    Args:
        task: Task name (default: MATH-500)
        model: Model to use
        temperature: Sampling temperature
        save_dir: Directory to save results
    """
    print("=" * 70)
    print(f"{model} Baseline Experiment - {task}")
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
        query = task_query["query_template"].format(Question=problem)
        # Get model response
        start_time = time.time()
        model_answer, tokens = get_model_response(query, model=model, temperature=temperature)
        match = re.search(task_query["answer_pattern"], model_answer)
        extracted_answer = match.group(1) if match else None
        elapsed_time = time.time() - start_time

        # Calculate exact match
        exact_match = 1.0 if llm_as_a_judge(gold_answer, extracted_answer) else 0.0

        # Store results
        sample['model_answer'] = model_answer
        sample['extracted_answer'] = extracted_answer or "N/A"
        sample['exact_match'] = exact_match
        sample['tokens'] = tokens
        sample['time'] = elapsed_time

        # Update statistics
        total_score += exact_match
        total_tokens += tokens

        # Save incrementally
        output_path = f"{output_dir}/{model}_results.json"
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
    log_path = f"{output_dir}/{model}_summary.txt"
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"{model} Baseline Experiment - {task}\n")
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
    # Define experiments to run in parallel
    experiments = [
        {"task": "MATH-500", "model": "gpt-4o", "temperature": 1.0},
        {"task": "MATH-500", "model": "gpt-5", "temperature": 1.0},
        {"task": "MATH-500", "model": "claude-3-7-sonnet", "temperature": 1.0},
        {"task": "MATH-500", "model": "claude-sonnet-4-5", "temperature": 1.0},
    ]

    print("=" * 70)
    print("Running baseline experiments in parallel")
    print(f"Total experiments: {len(experiments)}")
    print("=" * 70)
    print()

    # Run experiments in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Submit all experiments
        future_to_exp = {
            executor.submit(run_baseline_experiment, **exp): exp
            for exp in experiments
        }

        # Wait for all experiments to complete
        for future in as_completed(future_to_exp):
            exp = future_to_exp[future]
            try:
                test_data, accuracy = future.result()
                print(f"\n✓ Completed: {exp['model']} (Accuracy: {accuracy:.4f})")
            except Exception as e:
                print(f"\n✗ Failed: {exp['model']} - Error: {e}")

    print("\n" + "=" * 70)
    print("All experiments completed!")
    print("=" * 70)