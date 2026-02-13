# MARL for Melting Pot with LLM-TOC

This repository contains the official implementation of **LLM-TOC** (LLM-Driven Theory-of-Mind Adversarial Curriculum), as well as standard Multi-Agent Reinforcement Learning (MARL) baselines (MAPPO, IPPO, QMIX, VDN) tailored for the DeepMind Melting Pot 2.0 benchmark.

## Overview

Traditional MARL agents trained via Self-Play often overfit to specific Nash equilibria, failing to generalize to unseen behaviors (the Zero-Shot Generalization gap). 

To solve this, **LLM-TOC** introduces a bi-level Stackelberg game formulation:
1. **Inner Loop (Follower):** A lightweight MARL agent (e.g., MAPPO) minimizes regret against a fixed population of opponents.
2. **Outer Loop (Leader):** A Large Language Model (LLM) acts as a Semantic Oracle. Guided by a novel **Gradient Saliency Feedback** mechanism, the LLM writes executable Python code to generate highly targeted adversarial or cooperative policies, continuously expanding the robust hull of the student agent.

### Observation Processing (Feature Maps)
To bridge the modality gap between pixel environments and LLM reasoning, raw `88x88` RGB pixels are downsampled and converted into `11x11` semantic feature maps with frame stacking. This provides the MARL agent with structured input that aligns seamlessly with the LLM's reasoning granularity.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/marl_for_meltingpot.git
cd marl_for_meltingpot
```

### 2. Install Python Dependencies
Ensure you have Python 3.9 or higher installed. Install the required reinforcement learning packages and the OpenAI SDK (required for the Semantic Oracle):

```bash
pip install -r requirements.txt
pip install openai
```

### 3. Install Melting Pot 2.0
The DeepMind Melting Pot environment must be installed separately. Follow the official instructions from the DeepMind Melting Pot Repository. Typically, you can install it via:

```bash
# Clone Melting Pot
git clone -b main https://github.com/google-deepmind/meltingpot
cd meltingpot

# Install via pip
pip install .
```

## Usage

### 1. Training LLM-TOC (Bi-Level Optimization)
To run the complete LLM-TOC framework, you need an API key compatible with the OpenAI SDK format (e.g., Aliyun Bailian for Qwen, or OpenAI for GPT-4).

The top-level script `train_llm_toc.py` handles the inner MARL training, the gradient saliency extraction, and the LLM code generation loop.

```bash
# Run LLM-TOC on the "Running with Scissors (Arena)" substrate
python train_llm_toc.py \
    --env_name "running_with_scissors_in_the_matrix__arena" \
    --llm_api_key "YOUR_API_KEY_HERE" \
    --outer_epochs 5 \
    --inner_steps 100000 \
    --llm_model "qwen-plus-2025-12-01"
```

### 2. Training Standard MARL Baselines
You can also run the standard On-Policy (MAPPO/IPPO) or Off-Policy (QMIX/VDN) baselines directly using the `run.py` script.

**Example: Run MAPPO on Collaborative Cooking**

```bash
python run.py \
    --algo mappo \
    --env_name collaborative_cooking__asymmetric \
    --max_steps 5000000 \
    --seed 42
```

**Example: Run VDN on Running with Scissors**

```bash
python run.py \
    --algo vdn \
    --env_name running_with_scissors_in_the_matrix__repeated \
    --max_steps 5000000 \
    --seed 100
```

## Code Structure

- **`train_llm_toc.py`**: The top-level execution script for the bi-level LLM-TOC optimization.
- **`utils/llm_oracle.py`**: Interfaces with the LLM API to generate Python adversarial policies based on semantic diagnosis.
- **`utils/evaluator.py`**: Conducts evaluation, computes Value Surprises, and extracts Jacobian Saliency Maps to diagnose agent failures.
- **`envs/MeltingPotWrapper.py`**: Handles environment instantiation, feature map discretization, frame stacking, and dynamic Python Bot injection.
- **`algorithms/`**: Implementations of the core MARL algorithms (MAPPO, IPPO, VDN, QMIX).
- **`networks/`**: Neural network architectures, including CNN Encoders and RNNs (GRU/LSTM) for handling partial observability.
- **`train_onpolicy.py` / `train_offpolicy.py`**: Standard training loops for the MARL algorithms.

## Logging and Visualization

Training metrics (Rewards, Episode Lengths, Evaluation Returns) are automatically logged using SwanLab (or WandB, depending on your configuration). You can view the training curves and system metrics in your browser during training.

## Citation

If you find this code useful or use it in your research, please consider citing our paper:

```bibtex
@article{llm_toc_2026,
  title={LLM-TOC: LLM-Driven Theory-of-Mind Adversarial Curriculum for Multi-Agent Generalization},
  author={Wang, Chenxu and Yuan, Jiang and Yu, Tianqi and others},
  year={2026}
}
```
