# About This Project

## Project Name

**LLM Stacking Framework** - Hierarchical tool stacking for small model collaboration

## Research Question

**Can multiple small language models collaboratively approach the performance of large frontier models like GPT-4o?**

This project explores whether coordinated small models (e.g., Llama-3.3-70B, Qwen2.5-72B, DeepSeek-R1-Distill models) can match the capabilities of GPT-4o on complex reasoning tasks through hierarchical stacking.

## Core Concept

Instead of relying on a single large model, we:

1. **Warm-up**: Evaluate multiple small models independently
2. **Stack**: Combine top-performing models in hierarchical layers
3. **Collaborate**: Allow models to call each other as tools through a ReAct agent framework

## Current Experimental Tasks

### MATH-500
- **Domain**: Mathematical reasoning
- **Challenge**: 500 multi-step math problems
- **Baseline**: GPT-4o accuracy

### GPQA (Graduate-Level Google-Proof Q&A)
- **Domain**: Graduate-level science (Physics, Chemistry, Biology)
- **Challenge**: Expert-written questions requiring deep domain knowledge
- **Baseline**: GPT-4o accuracy

## Key Findings

- **Stacking Effectiveness**: Model stacking typically improves performance for 1-3 layers before plateauing
- **Collaborative Gains**: Small models can complement each other's strengths when properly orchestrated
- **Cost-Performance Tradeoffs**: Potential to achieve comparable performance at reduced cost

## Project Origins

This framework was originally developed as **ChemAmp** (Chemical Amplified Chemistry Tools) for chemistry tasks (molecule design, reaction prediction, etc.). The general-domain experiments (MATH-500, GPQA) are in the `experiment/general-domain-llm-stacking` branch.

**Legacy chemistry code remains in the codebase for reference** but is not actively used in current experiments.

## Technical Stack

- **Agent Framework**: ReAct (Reasoning + Acting) with up to 15 iterations
- **API Provider**: OpenRouter (unified access to multiple LLMs)
- **Orchestrator**: GPT-4o (coordinates tool calls in agent framework)
- **Worker Models**: Small models (Llama, Qwen, DeepSeek) as callable tools
- **Evaluation**: Task-specific metrics (exact match, accuracy, etc.)

## Repository Structure

```
.
├── main.py                   # Main experiment runner
├── Stacking_agent/
│   ├── Stacking.py          # Hierarchical stacking algorithm
│   ├── warmup.py            # Warm-up phase evaluation
│   ├── agent.py             # ReAct agent implementation
│   ├── generator.py         # Dynamic code generation
│   └── tools/               # LLM models (Llama, Qwen, DeepSeek, etc.)
├── Dataset/
│   ├── MATH-500/            # Mathematical reasoning dataset
│   └── GPQA/                # Graduate-level science Q&A
├── baseline/                # GPT-4o baseline scripts
└── docs/                    # Detailed guides
```

## Quick Start

```bash
# Setup
conda create -n llm-stacking python=3.10
conda activate llm-stacking
pip install -r requirements.txt

# Configure API (OpenRouter)
cp template.env .env
# Add your OPENROUTER_API_KEY to .env

# Run experiment
python main.py \
  --Task "MATH-500" \
  --tools "['Llama33_70B','Qwen25_72B','DeepseekR1DistillQwen32B']" \
  --topN 5 \
  --tool_number 2 \
  --train_data_number 20
```

## Documentation

- [README.md](README.md) - Full project documentation
- [CLAUDE.md](CLAUDE.md) - Developer guide for Claude Code
- [docs/ADD_NEW_TOOL.md](docs/ADD_NEW_TOOL.md) - Adding new LLM models
- [docs/ADD_NEW_TASK.md](docs/ADD_NEW_TASK.md) - Adding new tasks/datasets

## Research Context

This work investigates:
- **Emergent Collaboration**: Can model synergy emerge from hierarchical stacking?
- **Cost Efficiency**: Can we achieve large model performance at lower cost?
- **Architectural Insights**: What stacking depths are optimal?
- **Complementary Strengths**: How do different model architectures collaborate?

## Current Status

**Active Branch**: `experiment/general-domain-llm-stacking`

**Experiments**:
- ✅ MATH-500 experiments complete
- ✅ GPQA experiments complete
- ✅ Baseline (GPT-4o) comparisons
- 📊 Analysis and paper writing in progress

## Citation

```bibtex
@software{llm-stacking-framework,
  title = {LLM Stacking Framework: Hierarchical Tool Stacking for Small Model Collaboration},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/llm-stacking-framework}
}
```

## License

[To be specified]

## Contact

For questions or collaboration opportunities: [Your Contact Info]

---

**Note**: This is a research project exploring the limits of small model collaboration. Results may vary across different tasks and model combinations.
