# Bedrock Model Reference Guide

This document provides detailed information about supported Bedrock models, their parameters, and usage recommendations for the MedHallu evaluation system.

## Table of Contents

1. [Model Families Overview](#model-families-overview)
2. [Amazon Nova Models](#amazon-nova-models)
3. [Anthropic Claude Models](#anthropic-claude-models)
4. [Mistral Models](#mistral-models)
5. [Meta Llama Models](#meta-llama-models)
6. [Parameter Comparison](#parameter-comparison)
7. [Reasoning vs Standard Models](#reasoning-vs-standard-models)
8. [Performance & Cost Considerations](#performance--cost-considerations)

---

## Model Families Overview

| Family | Provider | Key Strengths | Best Use Cases |
|--------|----------|---------------|----------------|
| **Nova** | Amazon | AWS native, reasoning support | General-purpose, integrated workflows |
| **Claude** | Anthropic | Instruction following, safety | Complex reasoning, medical accuracy |
| **Mistral** | Mistral AI | Efficiency, speed | Fast inference, cost-effective |
| **Llama** | Meta | Open-source, versatile | Research, general-purpose |
| **Titan** | Amazon | Cost-effective, simple | Basic tasks, high volume |

---

## Amazon Nova Models

### Available Models

#### Nova Pro
- **Model ID**: `us.amazon.nova-pro-v1:0`
- **Size**: Large (exact parameters not disclosed)
- **Context Window**: Up to 300K tokens
- **Strengths**: Best balance of capability and speed
- **Recommended for**: Production hallucination detection

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

#### Nova Lite
- **Model ID**: `us.amazon.nova-lite-v1:0`
- **Size**: Medium
- **Context Window**: Up to 300K tokens
- **Strengths**: Fast, cost-effective
- **Recommended for**: High-volume screening

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

#### Nova Micro
- **Model ID**: `us.amazon.nova-micro-v1:0`
- **Size**: Small
- **Context Window**: Up to 128K tokens
- **Strengths**: Lowest cost, fastest inference
- **Recommended for**: Simple classification, batch processing

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

### Nova-Specific Features

1. **Native Message API**: Supports structured message format
2. **System Prompts**: First-class support for system instructions
3. **Reasoning Mode**: Can be configured for extended reasoning
4. **Multimodal**: Supports text and images (not used in MedHallu)

### Nova Request Format

```json
{
    "messages": [
        {"role": "user", "content": "Question text"}
    ],
    "inferenceConfig": {
        "max_new_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.9,
        "stopSequences": []
    },
    "system": [{"text": "System prompt"}]
}
```

### Nova Reasoning Configuration

For complex medical reasoning:

```python
BedrockModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    model_family=ModelFamily.NOVA,
    model_type=ModelType.REASONING,
    max_tokens=4096,
    temperature=0.2,
    reasoning_config={
        "max_reasoning_tokens": 2048,
        "thinking_budget": "high"
    }
)
```

---

## Anthropic Claude Models

### Available Models

#### Claude 3.5 Sonnet (Latest)
- **Model ID**: `anthropic.claude-3-5-sonnet-20241022-v2:0`
- **Context Window**: 200K tokens
- **Strengths**: Best-in-class reasoning, instruction following
- **Recommended for**: High-accuracy medical hallucination detection

**Default Configuration**:
```python
{
    "max_tokens": 4096,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 250
}
```

#### Claude 3.5 Haiku
- **Model ID**: `anthropic.claude-3-5-haiku-20241022-v1:0`
- **Context Window**: 200K tokens
- **Strengths**: Fast, efficient, still highly capable
- **Recommended for**: Balanced performance/cost

**Default Configuration**:
```python
{
    "max_tokens": 4096,
    "temperature": 0.7,
    "top_p": 0.9
}
```

#### Claude 3 Opus
- **Model ID**: `anthropic.claude-3-opus-20240229-v1:0`
- **Context Window**: 200K tokens
- **Strengths**: Most capable Claude 3 model
- **Recommended for**: Complex medical reasoning

#### Claude 3 Sonnet
- **Model ID**: `anthropic.claude-3-sonnet-20240229-v1:0`
- **Context Window**: 200K tokens
- **Strengths**: Good balance
- **Recommended for**: General purpose

#### Claude 3 Haiku
- **Model ID**: `anthropic.claude-3-haiku-20240307-v1:0`
- **Context Window**: 200K tokens
- **Strengths**: Fastest Claude 3
- **Recommended for**: Speed-critical applications

### Claude-Specific Features

1. **Extended Context**: 200K token context window
2. **Constitutional AI**: Built-in safety features
3. **JSON Mode**: Can enforce JSON output
4. **Vision**: Supports image inputs (not used in MedHallu)

### Claude Request Format

```json
{
    "anthropic_version": "bedrock-2023-05-31",
    "messages": [
        {"role": "user", "content": "Question text"}
    ],
    "max_tokens": 4096,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 250,
    "system": "System prompt text"
}
```

### Recommended Claude Settings for MedHallu

**High Precision**:
```python
config = get_model_config(
    'claude-3-5-sonnet',
    temperature=0.1,
    top_p=0.95,
    top_k=100,
    max_tokens=512
)
```

**Balanced**:
```python
config = get_model_config(
    'claude-3-5-haiku',
    temperature=0.3,
    top_p=0.9,
    max_tokens=1024
)
```

---

## Mistral Models

### Available Models

#### Mistral Large
- **Model ID**: `mistral.mistral-large-2407-v1:0`
- **Size**: ~70B parameters (estimated)
- **Context Window**: 32K tokens
- **Strengths**: Strong reasoning, efficient
- **Recommended for**: General medical evaluation

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50
}
```

#### Mistral Small
- **Model ID**: `mistral.mistral-small-2402-v1:0`
- **Size**: ~7B parameters (estimated)
- **Context Window**: 32K tokens
- **Strengths**: Fast, cost-effective
- **Recommended for**: Simple classification tasks

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

### Mistral-Specific Features

1. **Prompt-Based API**: Uses formatted prompts instead of messages
2. **Efficient Architecture**: Good performance per token
3. **Multilingual**: Strong in multiple languages (not critical for English medical text)

### Mistral Request Format

```json
{
    "prompt": "System: [system prompt]\n\nUser: [user message]\n\nAssistant:",
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "stop": ["</s>"]
}
```

---

## Meta Llama Models

### Available Models

#### Llama 3.2 90B Instruct
- **Model ID**: `us.meta.llama3-2-90b-instruct-v1:0`
- **Size**: 90B parameters
- **Context Window**: 128K tokens
- **Strengths**: Most capable Llama model on Bedrock
- **Recommended for**: High-accuracy evaluation

**Default Configuration**:
```python
{
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

#### Llama 3.2 11B Instruct
- **Model ID**: `us.meta.llama3-2-11b-instruct-v1:0`
- **Size**: 11B parameters
- **Context Window**: 128K tokens
- **Strengths**: Efficient mid-size model
- **Recommended for**: Balanced workloads

#### Llama 3.1 70B Instruct
- **Model ID**: `us.meta.llama3-1-70b-instruct-v1:0`
- **Size**: 70B parameters
- **Context Window**: 128K tokens
- **Strengths**: Strong general capabilities

### Llama-Specific Features

1. **Special Tokens**: Uses `<s>`, `[INST]`, `</s>` formatting
2. **Long Context**: Up to 128K tokens
3. **Open Source**: Underlying model is open for research

### Llama Request Format

```json
{
    "prompt": "<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_message} [/INST]",
    "max_gen_len": 2048,
    "temperature": 0.7,
    "top_p": 0.9
}
```

---

## Parameter Comparison

### Common Parameters

| Parameter | Nova | Claude | Mistral | Llama | Description |
|-----------|------|--------|---------|-------|-------------|
| Max Tokens | `max_new_tokens` | `max_tokens` | `max_tokens` | `max_gen_len` | Maximum generation length |
| Temperature | ✓ | ✓ | ✓ | ✓ | Sampling randomness (0.0-1.0) |
| Top P | ✓ | ✓ | ✓ | ✓ | Nucleus sampling threshold |
| Top K | ✗ | ✓ | ✓ | ✗ | Top-k sampling |
| Stop Sequences | ✓ | ✓ | ✓ | ✗ | Custom stop strings |

### Temperature Guidelines

| Task Type | Recommended Temperature | Rationale |
|-----------|------------------------|-----------|
| Classification (0/1) | 0.1 - 0.3 | More deterministic, consistent |
| Short Answers | 0.3 - 0.5 | Balanced |
| Detailed Explanations | 0.5 - 0.7 | More natural language |
| Creative Writing | 0.7 - 1.0 | More diverse outputs |

### Top-P Guidelines

- **0.9**: Recommended default, good balance
- **0.95**: Slightly more diverse
- **1.0**: Maximum diversity (not recommended for classification)

### Top-K Guidelines (Claude, Mistral)

- **50**: More focused, deterministic
- **100-250**: Balanced (Claude default)
- **500+**: More creative outputs

---

## Reasoning vs Standard Models

### Standard Models

**Characteristics**:
- Direct generation without explicit reasoning steps
- Faster inference (1-3 seconds typical)
- Lower cost per request
- Suitable for most tasks

**Best For**:
- Classification tasks
- Simple QA
- High-volume processing

**Configuration Example**:
```python
BedrockModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    model_family=ModelFamily.NOVA,
    model_type=ModelType.STANDARD,
    max_tokens=512,
    temperature=0.3
)
```

### Reasoning Models

**Characteristics**:
- Explicit reasoning/thinking phase
- Slower inference (3-10 seconds typical)
- Higher cost per request
- Better for complex problems

**Best For**:
- Complex medical diagnosis
- Multi-step reasoning
- Ambiguous cases
- Error analysis

**Configuration Example**:
```python
BedrockModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    model_family=ModelFamily.NOVA,
    model_type=ModelType.REASONING,
    max_tokens=2048,
    temperature=0.2,
    reasoning_config={
        "max_reasoning_tokens": 2048,
        "thinking_budget": "high"
    }
)
```

### Reasoning Parameters

| Parameter | Description | Values |
|-----------|-------------|--------|
| `max_reasoning_tokens` | Tokens for reasoning process | 512-4096 |
| `thinking_budget` | Compute allocation | "low", "medium", "high" |

### When to Use Reasoning Models

✅ **Use Reasoning When**:
- Task requires multi-step thinking
- Explaining the decision is important
- Dealing with ambiguous medical cases
- Need to trace decision process
- Accuracy is more important than speed

❌ **Use Standard When**:
- Simple classification
- High-volume processing
- Latency-sensitive applications
- Clear-cut cases
- Cost is a constraint

---

## Performance & Cost Considerations

### Inference Latency (Typical)

| Model Tier | Latency | Use Case |
|------------|---------|----------|
| Micro/Small (Nova Micro, Mistral Small) | 0.5-1.5s | High-volume, simple tasks |
| Medium (Nova Lite, Claude Haiku) | 1-2s | Balanced workflows |
| Large (Nova Pro, Claude Sonnet) | 2-4s | High-accuracy tasks |
| XLarge (Claude Opus, Llama 90B) | 3-6s | Complex reasoning |
| Reasoning Models | 5-15s | Multi-step analysis |

### Cost Optimization Strategies

1. **Model Size Selection**
   - Start with smaller models (Nova Micro, Claude Haiku)
   - Scale up only if accuracy insufficient
   - Use larger models only for "hard" difficulty samples

2. **Token Management**
   - Set `max_tokens` appropriate to task:
     - Classification: 10-50 tokens
     - Short answer: 100-200 tokens
     - Detailed: 500-2000 tokens
   - Use stop sequences to prevent over-generation

3. **Batch Processing**
   - Group similar samples
   - Process in batches to amortize overhead
   - Use async processing where possible

4. **Intelligent Routing**
   - Easy samples → Smaller models
   - Medium samples → Mid-tier models
   - Hard samples → Large models or reasoning mode
   - "Not sure" cases → Escalate to larger model

### Accuracy vs Cost Trade-offs

Based on MedHallu evaluation patterns:

| Strategy | Relative Cost | Expected F1 | Best For |
|----------|---------------|-------------|----------|
| Nova Micro only | 1x (baseline) | 0.55-0.65 | Budget-constrained |
| Nova Lite only | 2-3x | 0.60-0.70 | Balanced |
| Nova Pro only | 4-6x | 0.65-0.75 | High accuracy |
| Claude 3.5 Sonnet | 6-10x | 0.70-0.80 | Best accuracy |
| Tiered approach | 2-4x | 0.65-0.75 | Optimal ROI |
| With knowledge | +20-30% | +0.05-0.10 F1 | When available |

### Regional Availability

Not all models are available in all regions. As of 2024:

| Region | Nova | Claude 3.5 | Mistral | Llama |
|--------|------|------------|---------|-------|
| us-east-1 | ✓ | ✓ | ✓ | ✓ |
| us-west-2 | ✓ | ✓ | ✓ | ✓ |
| eu-west-1 | ✓ | ✓ | ✓ | ✗ |
| ap-southeast-1 | ✓ | ✓ | ✗ | ✗ |

**Note**: Check AWS Bedrock console for current availability in your region.

---

## Recommendations for MedHallu Evaluation

### Quick Testing
- **Model**: nova-lite or claude-3-5-haiku
- **Samples**: 50-100
- **Temperature**: 0.3
- **Knowledge**: No (faster)

### Production Evaluation
- **Model**: nova-pro or claude-3-5-sonnet
- **Samples**: Full dataset
- **Temperature**: 0.2-0.3
- **Knowledge**: Yes (better accuracy)

### Research/Analysis
- **Models**: Compare multiple (Nova Pro, Claude 3.5 Sonnet, Mistral Large)
- **Samples**: Full dataset
- **Temperature**: Test multiple (0.1, 0.3, 0.5)
- **Knowledge**: Both with and without

### Cost-Optimized
- **Model**: Tiered (Micro → Lite → Pro based on difficulty)
- **Samples**: Full dataset
- **Temperature**: 0.3
- **Knowledge**: Only for hard samples

---

## Version History

- **v1.0** (2024): Initial release with Nova, Claude, Mistral, Llama support
- Models and parameters subject to updates as AWS Bedrock evolves

---

## Additional Resources

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Anthropic Claude Documentation](https://docs.anthropic.com/claude/reference/bedrock)
- [Model Pricing Calculator](https://aws.amazon.com/bedrock/pricing/)
- MedHallu Paper: arXiv:2502.14302
