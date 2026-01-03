# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**LLM Stacking Framework** is a hierarchical tool stacking framework that explores whether multiple small language models can collaborate to achieve performance comparable to large frontier models like GPT-4o. The system uses a "warm-up" phase to evaluate individual models, then progressively stacks them in layers to find optimal combinations.

## Key Architecture

### Core Components

1. **Stacking Framework** (`Stacking_agent/Stacking.py`)
   - Implements hierarchical tool stacking algorithm
   - Evaluates model combinations iteratively, stopping when performance plateaus
   - Uses top-N performing models from warm-up phase
   - Stacks models in layers until score stops improving

2. **Warm-Up Phase** (`Stacking_agent/warmup.py`)
   - Tests individual models independently on training samples
   - Creates progressive stacks for each model (layer 0, 1, 2...)
   - Returns ranked list of models by performance
   - Uses concurrent execution for parallel model evaluation

3. **Agent System** (`Stacking_agent/agent.py`)
   - ReAct-style agent with Thought-Action-Observation loop
   - Maximum 15 iterations per query
   - Parses model calls from agent responses
   - Handles model execution and error recovery

4. **Tool Generator** (`Stacking_agent/generator.py`)
   - Dynamically generates agent code from stacking specifications
   - Parses model names with layer notation (e.g., `Qwen25_72B_2` means Qwen2.5-72B at layer 2)
   - Handles nested model combinations
   - Returns executable agent instances

5. **Agent Tool Wrapper** (`Stacking_agent/tools/Agent_tool.py`)
   - Wraps agents as callable tools for stacking
   - Caches training data results for efficiency
   - Supports both cached (`_run`) and live (`test_run`) execution modes
   - Uses class-level counters for unique naming

### Model System

Models are located in `Stacking_agent/tools/` and registered in `Stacking_agent/generator.py`:
- Each model implements `_run()` method
- Has `name` and `description` attributes
- All are LLMs accessed through OpenRouter API

**Available Models:**
- **Llama33_70B**: Llama-3.3-70B-Instruct (Meta)
- **Qwen25_72B**: Qwen2.5-72B-Instruct (Alibaba)
- **DeepseekR1DistillQwen32B**: DeepSeek-R1-Distill-Qwen-32B
- **DeepseekR1DistillLlama70B**: DeepSeek-R1-Distill-Llama-70B
- **Qwen3_32B**: Qwen-2.5-32B-Instruct

**Adding new models:**
1. Create `.py` file in `Stacking_agent/tools/`
2. Implement model class with `name`, `description`, and `_run()` method
3. Import in `Stacking_agent/tools/__init__.py`
4. Register in `Stacking_agent/generator.py` tool_mapping

## Supported Tasks

- **MATH-500**: Mathematical reasoning problems requiring multi-step solutions
- **GPQA**: Graduate-level science questions (Physics, Chemistry, Biology)

Task queries and descriptions are defined in `Stacking_agent/utils.py:task2query()`.

**Note on Legacy Chemistry Tasks:**
This codebase also contains legacy support for chemistry tasks (Molecule_Design, Molecule_captioning, ReactionPrediction, etc.) from the original ChemAmp project. These are preserved but not actively used in the current general-domain experiments.

## Development Commands

### Setup

```bash
conda create -n llm-stacking python=3.10
conda activate llm-stacking
pip install -r requirements.txt
```

### Configuration

Copy `template.env` to `.env` and add your OpenRouter API key:

```bash
OPENROUTER_API_KEY="your_key_here"
```

### Running Experiments

**Full training + testing (automatic stacking):**

```bash
python main.py --Task "MATH-500" \
  --tools "['Llama33_70B','DeepseekR1DistillQwen32B','Qwen25_72B','DeepseekR1DistillLlama70B','Qwen3_32B']" \
  --topN 5 \
  --tool_number 2 \
  --train_data_number 20
```

**Test specific stacking structure (no training):**

```bash
python main.py --Task "MATH-500" \
  --no_train \
  --Stacking "['Qwen25_72B_2','Llama33_70B_1']" \
  --topN 5 \
  --tool_number 2
```

**GPQA task:**

```bash
python main.py --Task "GPQA" \
  --tools "['Llama33_70B','DeepseekR1DistillQwen32B','Qwen25_72B','DeepseekR1DistillLlama70B','Qwen3_32B']" \
  --topN 5 \
  --tool_number 2 \
  --train_data_number 20
```

**Baseline experiments:**

```bash
# GPT-4o baseline for MATH-500
python baseline/MATH-500/gpt4o.py

# GPT-4o baseline for GPQA
python baseline/GPQA/gpt4o.py
```

### Understanding Model Notation

- `Qwen25_72B_0`: Base model (no stacking)
- `Qwen25_72B_1`: Agent([Qwen25_72B_0, Qwen25_72B_0])
- `Qwen25_72B_2`: Agent([Qwen25_72B_1, Qwen25_72B_0])
- `[['Qwen25_72B_1','Llama33_70B_0'], 'Qwen25_72B_0']`: Nested stacking structure

## Data Flow

1. **Training Phase (if not --no_train):**
   - Sample training data from `Dataset/{Task}/train.json`
   - Run warm-up: test each model independently, build progressive stacks
   - Run stacking: combine top-N models in all combinations
   - Continue layering until performance stops improving
   - Return best performing structure

2. **Testing Phase:**
   - Load test data from `Dataset/{Task}/test.json`
   - Generate final agent from best structure using ToolGenerator
   - Run agent on each test sample
   - Calculate task-specific metrics (exact match, accuracy, etc.)
   - Save results to `Result/Stacking/{Task}/`

## Detailed Execution Flow Example

This section provides a step-by-step walkthrough of the complete execution flow using a concrete example.

### Example Command

```bash
python main.py --Task "MATH-500" \
  --tools "['Llama33_70B','Qwen25_72B']" \
  --topN 5 \
  --tool_number 2 \
  --train_data_number 20
```

**Parameters:**
- `Task`: "MATH-500" - Mathematical reasoning problems
- `tools`: Two models - Llama33_70B and Qwen25_72B
- `topN`: 5 - Select top 5 performing models from warm-up
- `tool_number`: 2 - Each agent uses 2 models
- `train_data_number`: 20 - Use 20 training samples
- `no_train`: Not specified (defaults to False) - Run full training phase

### Phase 0: Initialization (main.py:14-61)

**Step 1: Parse Arguments and Instantiate Models**

```python
# Convert model name strings to model instances
tools = [Llama33_70B(), Qwen25_72B()]
```

**Step 2: Configure Task**

From `utils.py:task2query()`:

```python
query = "Given the following problem, provide a step-by-step solution..."
description = "Solves mathematical problems and returns the final answer..."
```

Set global configurations:

```python
Agent_tool.set_description(task_description)
Agent_tool.set_task_name("MATH-500")
```

### Phase 1: Warm-Up Phase (warmup.py:13-174)

**Purpose:** Test each tool individually and build progressive stacks to find optimal layer depth.

#### Step 1.1: Data Sampling (warmup.py:24-33)
- Load from `Dataset/Molecule_captioning/train.json`
- Randomly sample 20 training samples
- Each sample contains: `{"SMILES": "...", "description": "..."}`

#### Step 1.2: Parallel Tool Evaluation (warmup.py:145-174)

Using `ThreadPoolExecutor`, test both tools concurrently:

**For Tool: SMILES2Description**

**Layer 0 - Base Tool (wo_agent=True)**
```python
# Direct tool call without agent framework
for sample in 20_samples:
    query = task_query + sample['SMILES']
    answer, tokens = SMILES2Description().wo_run(query)
    # Queries PubChem API for molecule description
    bleu2 = calculate_BLEU(answer, sample['description'], 2)
    time.sleep(5)  # API rate limiting
score_0 = average(bleu2_scores)  # e.g., 0.35
```
Save: `Result/Stacking/Molecule_captioning/warmup_SMILES2Description_0.json`

**Layer 1 - Single Tool Agent (wo_agent=False)**
```python
# Create agent with single tool
agent = Agent([SMILES2Description_0])
for sample in 20_samples:
    # ReAct loop: Thought → Action → Observation → Final Answer
    final_answer, _, _, tokens = agent._run(query, debug=False)
    # Agent decides when to call tool and how to use results
    bleu2 = calculate_BLEU(final_answer, sample['description'], 2)
    time.sleep(3)  # Between agent iterations
score_1 = average(bleu2_scores)  # e.g., 0.42
```
If `score_1 > score_0`:
- Wrap agent as `Agent_tool` (caches 20 sample results)
- Continue to Layer 2

**Layer 2 - Recursive Stacking**
```python
# Agent can call: base tool + previous layer agent
agent = Agent([SMILES2Description_0, Agent_tool(Layer1_agent)])
# Test on same 20 samples
score_2 = ...  # e.g., 0.48
```
Continue until score stops improving.

**Result for SMILES2Description:**
```python
[
    {"agent_tool": SMILES2Description_0, "score": 0.35, "tool": "SMILES2Description_0"},
    {"agent_tool": Agent_tool(Layer1), "score": 0.42, "tool": "SMILES2Description_1"},
    {"agent_tool": Agent_tool(Layer2), "score": 0.48, "tool": "SMILES2Description_2"},
]
```

**For Tool: TextChemT5**

Similar process, but using T5 model:

**Layer 0 (wo_agent=True)**
```python
for sample in 20_samples:
    answer, tokens = TextChemT5().wo_run(query)
    # Loads pretrained model or uses cached results
    # Input: "Caption the following molecule: {SMILES}"
    # Output: Generated description
score_0 = 0.55  # T5 model performs better
```

**Layer 1-2**
Build progressive stacks, achieving scores: 0.62, 0.70

**Result for TextChemT5:**
```python
[
    {"agent_tool": TextChemT5_0, "score": 0.55, "tool": "TextChemT5_0"},
    {"agent_tool": Agent_tool(Layer1), "score": 0.62, "tool": "TextChemT5_1"},
    {"agent_tool": Agent_tool(Layer2), "score": 0.70, "tool": "TextChemT5_2"},
]
```

#### Step 1.3: Warm-Up Results

Combined and sorted by score (descending):
```python
warmup_results = [
    {"score": 0.70, "tool": "TextChemT5_2"},          # Best
    {"score": 0.62, "tool": "TextChemT5_1"},
    {"score": 0.55, "tool": "TextChemT5_0"},
    {"score": 0.48, "tool": "SMILES2Description_2"},
    {"score": 0.42, "tool": "SMILES2Description_1"},
    {"score": 0.35, "tool": "SMILES2Description_0"},
]
```

### Phase 2: Stacking Phase (Stacking.py:16-192)

**Purpose:** Combine top-N tools to find optimal tool combinations.

#### Step 2.1: Layer 1 Stacking (Stacking.py:88-141)

**Select Top 5 Tools:**
```python
top_5 = warmup_results[:5]  # All except SMILES2Description_0
best_tool = top_5[0]  # TextChemT5_2 (score: 0.70)
remaining = top_5[1:]  # 4 tools
```

**Exclusion Rule (Stacking.py:103-110):**
```python
# TextChemT5_2 already contains TextChemT5_0, remove it from remaining
remaining.remove("TextChemT5_0")
# Now: [TextChemT5_1, SMILES2Description_2, SMILES2Description_1]
```

**Generate Combinations:**
Select (tool_number - 1) = 1 tool from remaining:
```python
combinations = [
    [TextChemT5_2, TextChemT5_1],
    [TextChemT5_2, SMILES2Description_2],
    [TextChemT5_2, SMILES2Description_1],
]
```

**Test Each Combination:**
```python
for combo in combinations:
    agent = Agent(combo)  # Agent can call both tools
    for sample in 20_samples:
        # LLM decides which tool to call, when, and how many times
        final_answer, _, _, tokens = agent._run(query)
        # Example execution:
        # Thought: Need molecule description
        # Action: TextChemT5_2
        # Observation: [T5 output]
        # Thought: Cross-check with database
        # Action: SMILES2Description_2
        # Observation: [PubChem output]
        # Thought: Combine results
        # Final Answer: [Integrated description]
        bleu2 = calculate_BLEU(final_answer, sample['description'], 2)
    combo_score = average(bleu2_scores)
```

**Layer 1 Results (Example):**
```python
[
    {"score": 0.75, "tool": ["TextChemT5_2", "SMILES2Description_2"]},  # Best!
    {"score": 0.72, "tool": ["TextChemT5_2", "TextChemT5_1"]},
    {"score": 0.68, "tool": ["TextChemT5_2", "SMILES2Description_1"]},
]
```
Save each to: `Result/Stacking/Molecule_captioning/Stacking_{tools}.json`

#### Step 2.2: Check for Next Layer

**Stopping Condition Check (Stacking.py:169-174):**
```python
if best_score_layer1 (0.75) > best_score_warmup (0.70):
    # Continue to Layer 2
    # Wrap Layer 1 agents as Agent_tools
    for result in layer1_results:
        result['agent_tool'] = Agent_tool([result['agent_tool']], data=cached_results)

    # Merge with warmup results and re-sort
    all_tools = warmup_results + layer1_results
    all_tools = sorted_by_score(all_tools)

    # Repeat combination process with new top-5
else:
    # Stop stacking
```

**If Layer 2 score ≤ Layer 1 score:** Stop and return Layer 1 best result.

**Final Stacking Result:**
```python
best_structure = ["TextChemT5_2", "SMILES2Description_2"]
best_score = 0.75
```

### Phase 3: Testing Phase (main.py:122-171)

#### Step 3.1: Generate Final Agent (generator.py:80-90)

**Parse and Generate Code:**
```python
generator = ToolGenerator()
final_agent, wo = generator.generate(["TextChemT5_2", "SMILES2Description_2"])

# Dynamically generates:
textchemt5_0 = TextChemT5()
textchemt5_1 = Agent_tool(Agent([textchemt5_0, textchemt5_0]))
textchemt5_2 = Agent_tool(Agent([textchemt5_1, textchemt5_0]))

smiles2description_0 = SMILES2Description()
smiles2description_1 = Agent_tool(Agent([smiles2description_0, smiles2description_0]))
smiles2description_2 = Agent_tool(Agent([smiles2description_1, smiles2description_0]))

final_agent = Agent_tool(Agent([textchemt5_2, smiles2description_2]))
# wo = False (uses agent framework, not direct tool call)
```

**Execution via `exec()`:**
```python
exec(generated_code, globals())
# final_agent now exists in global scope
```

#### Step 3.2: Evaluate on Test Set

**Load Test Data:**
```python
test_data = json.load('Dataset/Molecule_captioning/test.json')
# Typically 100-500 samples
```

**For Each Test Sample:**
```python
for sample in test_data:
    start_time = time.time()

    # 1. Construct query
    query = task_query + sample['SMILES']

    # 2. Run agent (ReAct loop with tool calls)
    final_answer, all_tokens = final_agent.test_run(query, debug=True)

    # Example execution trace:
    # Thought: I need to generate a description for this SMILES
    # Action: textchemt5_2
    # Action Input: {"query": "CC(C)Cc1ccc..."}
    # Observation: [Nested agent call → textchemt5_1 → textchemt5_0 → T5 model output]
    # Thought: Let me verify with database information
    # Action: smiles2description_2
    # Observation: [Nested agent call → ... → PubChem API output]
    # Thought: I have comprehensive information
    # Final Answer: The molecule is ibuprofen, a nonsteroidal anti-inflammatory...

    # 3. Calculate metrics
    sample['answer'] = final_answer
    sample['all_tokens'] = all_tokens
    sample['time'] = time.time() - start_time
    sample['bleu_2'] = calculate_BLEU(final_answer, sample['description'], 2)
    sample['bleu_4'] = calculate_BLEU(final_answer, sample['description'], 4)
    sample['rouge_2'], sample['rouge_4'], sample['rouge_L'] = calculate_rouge(...)
    sample['meteor'] = calculate_meteor(final_answer, sample['description'])

    # 4. Save incrementally
    with open(f"Result/Stacking/Molecule_captioning/{best_structure}_5_2_20.json", 'w') as f:
        json.dump(test_data, f, indent=4)

    time.sleep(5)  # Rate limiting
```

#### Step 3.3: Final Metrics

```python
print(f"Bleu_2: {calculate_avg(test_data, 'bleu_2')}")   # e.g., 0.73
print(f"Bleu_4: {calculate_avg(test_data, 'bleu_4')}")   # e.g., 0.65
print(f"rouge_2: {calculate_avg(test_data, 'rouge_2')}") # e.g., 0.68
print(f"rouge_4: {calculate_avg(test_data, 'rouge_4')}") # e.g., 0.60
print(f"rouge_L: {calculate_avg(test_data, 'rouge_L')}") # e.g., 0.70
print(f"meteor: {calculate_avg(test_data, 'meteor')}")   # e.g., 0.72
```

**Save Log:**
```python
with open(f'log/Molecule_captioning_{timestamp}.txt', 'w') as f:
    f.write(str(stacking_results))
```

### Key Technical Details

#### 1. ReAct Agent Execution (agent.py:86-113)

**Prompt Structure (ReAct_prompt.py:6-28):**
```
You are an expert chemist. You have access to the following tools.
And you must call the following tools at least once:

textchemt5_2: [description]
smiles2description_2: [description]

Use the following format:
Thought: [your reasoning]
Action: [tool name]
Action Input: [JSON object]
Observation: [tool output]
...
Final Answer: [answer]

Utilize the results returned by this tool as much as possible!
```

**Critical Constraints:**
1. **"must call the following tools at least once"** - Prevents LLM from skipping tools
2. **"Utilize the results...as much as possible"** - Forces agent to use tool outputs

**Execution Loop:**
```python
for iteration in range(15):  # Max 15 iterations
    response = LLM.chat(query, history, system_prompt, stop_word="Observation")
    plugin_name, plugin_args = parse_action(response)

    if plugin_name:
        observation = call_tool(plugin_name, plugin_args)
        response += observation

    if "Final Answer:" in response:
        return extract_final_answer(response)

    query += '\n' + response  # Append to history
    time.sleep(3)
```

#### 2. Agent_tool Caching Mechanism (Agent_tool.py:10-28)

**Training Mode (_run):**
```python
def _run(self, query, data_index=0, **tool_args):
    # Return pre-computed result from training data
    return self.data[data_index]["answer"]
    # Fast: O(1) lookup, no API calls
```

**Testing Mode (test_run):**
```python
def test_run(self, query, debug=True, **tool_args):
    # Actually execute the underlying agent
    final, _, _, tokens = self.agent._run(query, [], debug=debug, test=True)
    return final, tokens
    # Slow: Full ReAct execution with tool calls
```

**Why this design?**
- During stacking, same 20 samples tested repeatedly
- Caching saves ~95% of API calls
- Only test set uses live execution

#### 3. Tool Stacking Hierarchy Visualization

**Structure: `["TextChemT5_2", "SMILES2Description_2"]`**

```
final_agent (Agent_tool)
├── Agent([textchemt5_2, smiles2description_2])
    ├── textchemt5_2 (Agent_tool)
    │   └── Agent([textchemt5_1, textchemt5_0])
    │       ├── textchemt5_1 (Agent_tool)
    │       │   └── Agent([textchemt5_0, textchemt5_0])
    │       │       └── textchemt5_0 (TextChemT5 base tool)
    │       └── textchemt5_0 (TextChemT5 base tool)
    │
    └── smiles2description_2 (Agent_tool)
        └── Agent([smiles2description_1, smiles2description_0])
            ├── smiles2description_1 (Agent_tool)
            │   └── Agent([smiles2description_0, smiles2description_0])
            │       └── smiles2description_0 (SMILES2Description base tool)
            └── smiles2description_0 (SMILES2Description base tool)
```

**Call Chain Example:**
```
User Query: "Describe SMILES: CC(C)Cc1ccc(C(C)C(O)=O)cc1"
  ↓
final_agent decides to call textchemt5_2
  ↓
textchemt5_2 (cached in training, live in testing)
  ↓
Agent decides to call textchemt5_1
  ↓
textchemt5_1's agent calls textchemt5_0 (T5 model)
  ↓
Returns: "The molecule is ibuprofen..."
  ↓
Observation propagates back up
  ↓
final_agent may call smiles2description_2 for verification
  ↓
Final Answer: Integrated description
```

#### 4. Estimated Execution Time

Assuming test set has 100 samples:

**Warm-up Phase:**
- 2 tools × 3 layers (avg) × 20 samples × 8 sec/sample = **16 minutes**
- Parallel execution: ~**8-10 minutes**

**Stacking Phase:**
- Layer 1: 3 combinations × 20 samples × 10 sec/sample = **10 minutes**
- Layer 2 (if triggered): +10 minutes

**Testing Phase:**
- 100 samples × 8 sec/sample = **13 minutes**

**Total: ~30-40 minutes** (varies by API latency and model loading time)

### Output Files Structure

```
Result/Stacking/Molecule_captioning/
├── warmup_SMILES2Description_0.json       # Layer 0 results
├── warmup_SMILES2Description_1.json       # Layer 1 results
├── warmup_SMILES2Description_2.json       # Layer 2 results
├── warmup_TextChemT5_0.json
├── warmup_TextChemT5_1.json
├── warmup_TextChemT5_2.json
├── Stacking_['TextChemT5_2', 'SMILES2Description_2'].json  # Stacking result
├── Stacking_['TextChemT5_2', 'TextChemT5_1'].json
├── Stacking_['TextChemT5_2', 'SMILES2Description_1'].json
└── ['TextChemT5_2', 'SMILES2Description_2']_5_2_20.json    # Final test results

log/
└── Molecule_captioning_2025-11-05_14:30:22.txt  # Complete stacking results

Each result file contains:
{
    "SMILES": "...",
    "description": "...",
    "answer": "...",
    "all_tokens": 1234,
    "time": 8.5,
    "bleu_2": 0.73,
    "bleu_4": 0.65,
    "rouge_2": 0.68,
    "rouge_4": 0.60,
    "rouge_L": 0.70,
    "meteor": 0.72
}
```

### ReAct Prompt Details

The system uses `REACT_PROMPT` from `Stacking_agent/prompt/ReAct_prompt.py:6-28`.

**Key Differences from Standard ReAct:**
1. **"And you must call the following tools at least once"** (line 9)
   - Enforces tool usage
   - Prevents LLM from answering directly without tools

2. **"Utilize the results returned by this tool as much as possible!"** (line 27)
   - Forces agent to incorporate tool outputs
   - Reduces hallucination

**Why These Constraints Matter:**
Without them, LLM might:
```
Thought: This SMILES looks like ibuprofen
Final Answer: The molecule is ibuprofen...
```
With constraints:
```
Thought: I must use the available tools
Action: TextChemT5_2
Observation: [Model output]
Action: SMILES2Description_2
Observation: [Database output]
Thought: Based on both tool results...
Final Answer: [Integrated answer]
```

**Note:** There's an unused `REACT_PROMPT_` (line 30-52) without these constraints - it's legacy code not used in execution.

## Code Architecture Notes

- **Concurrent Tool Evaluation**: Warm-up phase uses ThreadPoolExecutor for parallel tool testing
- **Result Caching**: Agent_tool caches training results in `data` attribute for efficient stacking
- **Dynamic Code Generation**: ToolGenerator uses `exec()` to dynamically create agent hierarchies
- **ReAct Pattern**: Agents follow Thought→Action→Action Input→Observation→repeat cycle
- **Stop Conditions**:
  - Stacking stops when new layer score ≤ previous layer
  - Agent stops on "Final Answer:" or max 15 iterations
  - Individual tool stacking stops when score doesn't improve

## LLM Integration

Base model configuration in `Stacking_agent/Basemodel.py`:
- Uses OpenRouter API (supports GPT-4o, Llama, Deepseek)
- Default model: `openai/gpt-4o`
- Temperature: 0.7
- Stop word: "Observation" (for ReAct loop)

To use different API providers, modify `Basemodel.py` and corresponding tool files.

## Evaluation Metrics

Located in `Stacking_agent/utils.py`:
- **BLEU-2/4**: For sequence generation tasks
- **ROUGE-2/4/L**: For text generation
- **METEOR**: For text similarity
- **Exact Match**: Binary exact match
- **Edit Distance**: Levenshtein distance
- **Validity**: SMILES validity check using RDKit
- **Fingerprint Similarity**: MACCS, RDK, Morgan fingerprints
- **Accuracy/F1/AUC**: For classification tasks

## Important Implementation Details

- Sleep delays (3-5s) between API calls to avoid rate limiting
- Result files include token counts for cost tracking
- Debug mode can be toggled in agent `_run()` method
- Tool combinations exclude redundant pairings (e.g., tool_1 won't stack with its own base form)
- Global state in Agent_tool class for consistent naming across instances

## Legacy Chemistry Code

**Note:** This repository contains legacy code from the original **ChemAmp** (Chemical Amplified Chemistry Tools) project. The following files/directories are preserved but NOT used in the current general-domain LLM stacking experiments:

- Chemistry-specific tools in `Stacking_agent/tools/` (ChemT5, MolXPT, UniMol, Chemformer, etc.)
- Chemistry task datasets (Molecule_Design, Molecule_captioning, ReactionPrediction, etc.)
- Chemistry-specific metrics (SMILES validity, fingerprint similarity, etc.)
- Detailed execution flow examples in this file (Sections on Molecule_captioning, SMILES2Description, etc.)

These can be safely ignored when working on MATH-500 and GPQA tasks. They remain in the codebase for reference and potential future chemistry applications.

The detailed execution flow examples (Phase 1-3) in this document use chemistry tasks for illustration, but the **same mechanism applies to MATH-500 and GPQA** tasks - just replace:
- Tool names (SMILES2Description → Llama33_70B, TextChemT5 → Qwen25_72B)
- Task queries (molecular SMILES → math problems)
- Metrics (BLEU scores → exact match accuracy)

## Testing

Test files are located in the `test/` directory. All new test files should be placed there.

### Running Tests

```bash
# Run specific test
conda run -n llm-stacking python test/<test_file>.py
```

### Available Tests

- Tests are currently focused on chemistry tools (legacy)
- New tests for general-domain LLM stacking should be added as needed

See `test/README.md` for more details (if exists).
