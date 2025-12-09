# MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in Large Language Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

MedHallu is the first benchmark specifically designed for medical hallucination detection in Large Language Models (LLMs). This repository contains the dataset and code for detecting hallucinations in medical question-answering systems.

## Key Features

- **10,000 high-quality QA pairs** derived from PubMedQA, with systematically generated hallucinated answers
- **Multi-level difficulty classification** (easy, medium, hard) based on hallucination subtlety
- **Four medical-specific hallucination categories**:
  - Misinterpretation of Question
  - Incomplete Information
  - Mechanism and Pathway Misattribution
  - Methodological and Evidence Fabrication
- **Comprehensive evaluation tools** for benchmarking LLM performance

## Dataset and Code

The repository includes:
- Dataset generation pipeline
- Detection evaluation scripts
- Bidirectional entailment checking tools
- Medical category (MeSH) analysis utilities
- **Bedrock evaluation system** for AWS-hosted models (NEW)

## Key Findings

- State-of-the-art LLMs (including GPT-4o, Llama-3.1, UltraMedical) struggle with hard hallucination categories (best F1 score: 0.625)
- General-purpose LLMs outperform medical fine-tuned LLMs when provided with domain knowledge
- Harder-to-detect hallucinations are semantically closer to ground truth
- Adding a "not sure" response option improves precision by up to 38%

## Usage

### Requirements

- Python 3.8+
- PyTorch
- Transformers
- vLLM
- Sentence-Transformers

For Bedrock evaluation:
- boto3
- AWS account with Bedrock access

### Quick Start

Clone the repository:
```bash
git clone https://github.com/medhallu/medhallu.git
cd medhallu
```

### Bedrock Evaluation (NEW)

Evaluate models hosted on AWS Bedrock:

```bash
cd Bedrock

# Install dependencies
pip install -r requirements.txt

# Run evaluation
python bedrock_evaluation.py \
    --dataset-path /path/to/medhallu.csv \
    --models nova-pro claude-3-5-sonnet \
    --output-path results.csv

# Or use the interactive notebook
jupyter notebook bedrock_benchmarking.ipynb
```

Supported model families:
- Amazon Nova (Pro, Lite, Micro)
- Anthropic Claude (3.5 Sonnet, 3.5 Haiku, 3 Opus/Sonnet/Haiku)
- Mistral (Large, Small)
- Meta Llama (3.2 90B/11B, 3.1 70B)

See [Bedrock/README.md](Bedrock/README.md) for detailed documentation.

## Citation

```
@article{pandit2025medhallu,
  title={MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in Large Language Models},
  author={Pandit, Shrey and Xu, Jiawei and Hong, Junyuan and Wang, Zhangyang and Chen, Tianlong and Xu, Kaidi and Ding, Ying},
  journal={arXiv preprint arXiv:2502.14302},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
