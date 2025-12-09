# Bedrock Evaluation System for MedHallu

This directory contains a comprehensive evaluation system for running MedHallu hallucination detection benchmarks using AWS Bedrock-hosted models.

## Overview

The Bedrock evaluation system provides:
- **Flexible model invocation** supporting multiple Bedrock model families
- **Unified interface** abstracting differences between model APIs
- **Evaluation scripts** for benchmarking on MedHallu dataset
- **Jupyter notebook** with step-by-step workflows and visualizations
- **Support for reasoning models** with specialized parameters

## Files

- `bedrock_model_invoker.py` - Core module for invoking Bedrock models
- `bedrock_evaluation.py` - Evaluation script for running benchmarks
- `bedrock_benchmarking.ipynb` - Interactive Jupyter notebook with examples
- `README.md` - This file

## Supported Model Families

### Amazon Nova
- **Models**: Nova Pro, Nova Lite, Nova Micro
- **Features**: Native message API, system prompts, reasoning support
- **Use Case**: All-purpose, integrated AWS solution

### Anthropic Claude
- **Models**: Claude 3.5 Sonnet, Claude 3.5 Haiku, Claude 3 Opus/Sonnet/Haiku
- **Features**: Strong instruction following, long context
- **Use Case**: Complex reasoning, high accuracy tasks

### Mistral
- **Models**: Mistral Large, Mistral Small
- **Features**: Efficient, good for shorter prompts
- **Use Case**: Fast inference, cost-effective

### Meta Llama
- **Models**: Llama 3.2 (90B, 11B), Llama 3.1 (70B)
- **Features**: Open-source foundation, strong general capabilities
- **Use Case**: General-purpose, research

### Amazon Titan (Extensible)
- **Models**: Titan Text variants
- **Features**: AWS-native, cost-effective
- **Use Case**: Simple tasks, AWS integration

### Cohere & AI21 (Extensible)
- Additional model families supported through the flexible architecture

## Installation

### Prerequisites

```bash
# Install required packages
pip install boto3 pandas scikit-learn tqdm datasets
```

### AWS Setup

1. **Configure AWS Credentials**:
   ```bash
   aws configure
   ```
   Or set environment variables:
   ```bash
   export AWS_ACCESS_KEY_ID="your-access-key"
   export AWS_SECRET_ACCESS_KEY="your-secret-key"
   export AWS_DEFAULT_REGION="us-east-1"
   ```

2. **Enable Bedrock Models**:
   - Go to AWS Bedrock console
   - Enable access to the models you want to use
   - Ensure your IAM role has `bedrock:InvokeModel` permission

3. **Verify Setup**:
   ```python
   import boto3
   client = boto3.client('bedrock-runtime', region_name='us-east-1')
   print("✓ Bedrock client initialized")
   ```

## Quick Start

### Using the Python Script

```bash
# Basic evaluation
python bedrock_evaluation.py \
    --dataset-path /path/to/medhallu_dataset.csv \
    --models nova-pro claude-3-5-sonnet \
    --output-path results.csv

# With knowledge augmentation
python bedrock_evaluation.py \
    --dataset-path /path/to/medhallu_dataset.csv \
    --models nova-pro \
    --with-knowledge \
    --output-path results_with_knowledge.csv

# Quick test on sample
python bedrock_evaluation.py \
    --dataset-path /path/to/medhallu_dataset.csv \
    --models nova-lite \
    --max-samples 50 \
    --output-path test_results.csv
```

### Using the Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook bedrock_benchmarking.ipynb
```

Follow the step-by-step cells in the notebook to:
1. Download the MedHallu dataset
2. Initialize Bedrock client
3. Run evaluations across models
4. Visualize and analyze results

### Programmatic Usage

```python
from bedrock_model_invoker import BedrockModelInvoker, get_model_config
from bedrock_evaluation import run_evaluation
import pandas as pd

# Initialize
invoker = BedrockModelInvoker(region_name='us-east-1')
config = get_model_config('nova-pro', temperature=0.3)

# Load dataset
df = pd.read_csv('medhallu_dataset.csv')

# Run evaluation
results = run_evaluation(
    invoker=invoker,
    config=config,
    df=df,
    use_knowledge=False
)

print(results)
```

## Model Parameters

### Standard Models

All standard models support these base parameters:

| Parameter | Type | Description | Typical Range |
|-----------|------|-------------|---------------|
| `max_tokens` | int | Maximum tokens to generate | 512-4096 |
| `temperature` | float | Sampling randomness | 0.0-1.0 |
| `top_p` | float | Nucleus sampling threshold | 0.9-1.0 |
| `top_k` | int | Top-k sampling (model-dependent) | 10-500 |
| `stop_sequences` | list | Sequences that stop generation | varies |

### Reasoning Models

Reasoning models (e.g., Nova with reasoning mode) support additional parameters:

| Parameter | Type | Description |
|-----------|------|-------------|
| `max_reasoning_tokens` | int | Tokens allocated for reasoning process |
| `thinking_budget` | str | Compute budget ('low', 'medium', 'high') |

**Example**:
```python
from bedrock_model_invoker import BedrockModelConfig, ModelFamily, ModelType

reasoning_config = BedrockModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    model_family=ModelFamily.NOVA,
    model_type=ModelType.REASONING,
    max_tokens=4096,
    temperature=0.1,
    reasoning_config={
        "max_reasoning_tokens": 2048,
        "thinking_budget": "high"
    }
)
```

## Parameter Differences by Model Family

### Amazon Nova
```python
{
    "messages": [...],
    "inferenceConfig": {
        "max_new_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.9,
        "stopSequences": [...]
    },
    "system": [{"text": "system prompt"}]
}
```

### Anthropic Claude
```python
{
    "anthropic_version": "bedrock-2023-05-31",
    "messages": [...],
    "max_tokens": 4096,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 250,
    "system": "system prompt"
}
```

### Mistral
```python
{
    "prompt": "formatted prompt string",
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "stop": [...]
}
```

### Meta Llama
```python
{
    "prompt": "formatted with special tokens",
    "max_gen_len": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

## Extending to New Models

The system is designed to be easily extensible. To add a new model:

1. **Add to PREDEFINED_MODELS** in `bedrock_model_invoker.py`:
```python
"new-model": BedrockModelConfig(
    model_id="provider.model-id-v1:0",
    model_family=ModelFamily.NOVA,  # or create new family
    model_type=ModelType.STANDARD,
    max_tokens=2048,
    temperature=0.7
)
```

2. **Add request builder** (if new family):
```python
def _build_new_family_request(self, config, messages, system_prompt):
    # Build request body according to model's API
    return {
        "messages": messages,
        "parameters": {...}
    }
```

3. **Add response parser**:
```python
elif model_family == ModelFamily.NEW_FAMILY:
    result['content'] = response_body['output_field']
    result['stop_reason'] = response_body.get('stop_reason')
```

## Error Handling

The system includes comprehensive error handling:

- **AWS API Errors**: Caught and logged with specific error codes
- **Parsing Errors**: Defaults to raw response if structure unexpected
- **Model Invocation Failures**: Returns "not sure" (2) to maintain evaluation flow
- **Missing Data**: Gracefully handles missing knowledge fields

## Logging

Logging levels can be configured:

```python
import logging
logging.getLogger('bedrock_model_invoker').setLevel(logging.DEBUG)
logging.getLogger('bedrock_evaluation').setLevel(logging.INFO)
```

## Performance Considerations

### Token Usage
- Monitor token consumption to avoid rate limits
- Use `max_tokens` to control costs
- Consider using smaller models (Nova Lite, Claude Haiku) for high volume

### Latency
- Standard models: ~1-3 seconds per request
- Reasoning models: ~3-10 seconds per request
- Use batch processing for large evaluations

### Cost Optimization
- Start with smaller, cheaper models for testing
- Use `max_samples` parameter during development
- Scale to larger models only when needed

## Evaluation Metrics

The evaluation system calculates:

- **Accuracy**: Correct predictions / Total predictions (excluding "not sure")
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **"Not Sure" Percentage**: Fraction of samples where model abstained

Metrics are reported:
- Overall across all samples
- By difficulty level (easy, medium, hard)
- With and without knowledge augmentation

## Best Practices

1. **Start Small**: Test with `max_samples=50` before full evaluation
2. **Lower Temperature**: Use 0.1-0.3 for classification tasks
3. **Use Knowledge**: Provide context for better accuracy
4. **Monitor "Not Sure"**: High abstention improves precision
5. **Compare Families**: Different models excel at different aspects
6. **Save Incrementally**: Results saved after each model to prevent data loss
7. **Check Regions**: Ensure models are available in your AWS region

## Troubleshooting

### "Model not found" error
- Verify model ID is correct for your region
- Check Bedrock console that model is enabled
- Some models may have region restrictions

### "Access denied" error
- Verify IAM permissions include `bedrock:InvokeModel`
- Check AWS credentials are configured correctly
- Ensure Bedrock service is enabled in your account

### "Throttling" error
- Implement exponential backoff (add retry logic)
- Reduce batch size or add delays between requests
- Request quota increase from AWS if needed

### Unexpected responses
- Check model API version matches implementation
- Enable debug logging to see raw request/response
- Verify prompt format matches model expectations

## Citation

If you use this evaluation system, please cite the MedHallu paper:

```
@article{pandit2025medhallu,
  title={MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in Large Language Models},
  author={Pandit, Shrey and Xu, Jiawei and Hong, Junyuan and Wang, Zhangyang and Chen, Tianlong and Xu, Kaidi and Ding, Ying},
  journal={arXiv preprint arXiv:2502.14302},
  year={2025}
}
```

## License

This project follows the same license as the MedHallu repository (MIT License).

## Support

For issues or questions:
1. Check the Jupyter notebook for examples
2. Review AWS Bedrock documentation
3. Open an issue in the repository
