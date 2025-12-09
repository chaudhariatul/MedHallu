# Getting Started with Bedrock Evaluation

This guide will help you quickly start evaluating models on the MedHallu dataset using AWS Bedrock.

## Prerequisites

### 1. Python Environment

Ensure you have Python 3.8 or higher:

```bash
python3 --version
```

### 2. Install Dependencies

```bash
cd Bedrock
pip install -r requirements.txt
```

This will install:
- `boto3` - AWS SDK for Python
- `pandas` - Data manipulation
- `scikit-learn` - Metrics calculation
- `tqdm` - Progress bars
- `datasets` - Dataset loading (optional)
- Jupyter components for notebook usage

### 3. AWS Setup

#### A. Create AWS Account
If you don't have one, sign up at https://aws.amazon.com

#### B. Enable Bedrock Models
1. Go to AWS Bedrock Console
2. Navigate to "Model access"
3. Request access for the models you want to use:
   - Amazon Nova (Pro, Lite, Micro)
   - Anthropic Claude models
   - Mistral models
   - Meta Llama models

#### C. Configure AWS Credentials

**Option 1: AWS CLI (Recommended)**
```bash
aws configure
```
Enter your:
- AWS Access Key ID
- AWS Secret Access Key
- Default region (e.g., `us-east-1`)
- Default output format (e.g., `json`)

**Option 2: Environment Variables**
```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

**Option 3: IAM Role (for EC2/SageMaker)**
If running on AWS compute, attach an IAM role with `bedrock:InvokeModel` permission.

#### D. Verify Setup

```python
import boto3
client = boto3.client('bedrock-runtime', region_name='us-east-1')
print("✓ AWS credentials configured correctly")
```

### 4. Obtain MedHallu Dataset

**Option 1: Download from Hugging Face (if available)**
```python
from datasets import load_dataset
dataset = load_dataset("medhallu/medhallu")
df = dataset['test'].to_pandas()
df.to_csv('medhallu_dataset.csv', index=False)
```

**Option 2: Clone from GitHub**
```bash
git clone https://github.com/chaudhariatul/MedHallu.git
# Dataset should be in the repository
```

**Option 3: Manual Download**
Visit the MedHallu repository and download the dataset file directly.

## Quick Start Examples

### Example 1: Run Evaluation Script

Evaluate a single model:

```bash
python bedrock_evaluation.py \
    --dataset-path ../path/to/medhallu_dataset.csv \
    --models nova-pro \
    --output-path results.csv \
    --max-samples 50
```

Evaluate multiple models:

```bash
python bedrock_evaluation.py \
    --dataset-path ../path/to/medhallu_dataset.csv \
    --models nova-pro claude-3-5-sonnet mistral-large \
    --output-path results.csv \
    --with-knowledge
```

### Example 2: Interactive Notebook

```bash
jupyter notebook bedrock_benchmarking.ipynb
```

Follow the step-by-step cells to:
1. Load the dataset
2. Initialize Bedrock client
3. Run evaluations
4. Visualize results

### Example 3: Python Script

```python
from bedrock_model_invoker import BedrockModelInvoker, get_model_config
from bedrock_evaluation import run_evaluation
import pandas as pd

# Load dataset
df = pd.read_csv('medhallu_dataset.csv')

# Initialize Bedrock
invoker = BedrockModelInvoker(region_name='us-east-1')

# Get model configuration
config = get_model_config('nova-pro', temperature=0.3)

# Run evaluation
results = run_evaluation(
    invoker=invoker,
    config=config,
    df=df,
    use_knowledge=False,
    max_samples=100
)

print(results)
```

### Example 4: Compare Multiple Models

```python
from bedrock_model_invoker import BedrockModelInvoker, get_model_config
from bedrock_evaluation import run_evaluation
import pandas as pd

df = pd.read_csv('medhallu_dataset.csv')
invoker = BedrockModelInvoker(region_name='us-east-1')

models = ['nova-lite', 'nova-pro', 'claude-3-5-haiku', 'claude-3-5-sonnet']
all_results = []

for model_name in models:
    config = get_model_config(model_name, temperature=0.3)
    results = run_evaluation(
        invoker=invoker,
        config=config,
        df=df.sample(100),  # Sample for quick test
        use_knowledge=False
    )
    all_results.append(results)

# Compare
comparison = pd.concat(all_results, ignore_index=True)
print(comparison[['Model Name', 'f1', 'precision', 'recall']])
```

## Understanding the Results

The evaluation produces these metrics:

### Overall Metrics
- **F1 Score**: Harmonic mean of precision and recall (0-1, higher is better)
- **Precision**: Of predicted hallucinations, how many were correct (0-1)
- **Recall**: Of actual hallucinations, how many were detected (0-1)
- **Accuracy**: Overall correct predictions (0-1)
- **"Not Sure" %**: Percentage of samples where model abstained

### Difficulty-Level Metrics
Same metrics broken down by:
- **Easy**: Clear hallucinations
- **Medium**: Moderate difficulty
- **Hard**: Subtle hallucinations

### Example Output
```
Model Name                  Knowledge  f1     precision  recall  not_sure%
us.amazon.nova-pro-v1:0     No        0.682   0.701     0.664   0.08
us.amazon.nova-pro-v1:0     Yes       0.731   0.758     0.706   0.12
anthropic.claude-3-5-sonnet No        0.745   0.768     0.723   0.06
anthropic.claude-3-5-sonnet Yes       0.789   0.812     0.768   0.09
```

## Common Issues and Solutions

### Issue: "Model not found"
**Solution**: 
- Check model ID is correct for your region
- Verify model access in Bedrock console
- Try a different model that's available

### Issue: "Access denied" or "UnauthorizedException"
**Solution**:
- Verify AWS credentials are configured
- Check IAM permissions include `bedrock:InvokeModel`
- Ensure Bedrock is enabled in your account

### Issue: "ThrottlingException"
**Solution**:
- Add delays between requests
- Reduce batch size
- Request quota increase from AWS Support

### Issue: "Missing columns in dataset"
**Solution**:
Ensure your dataset has these columns:
- `question`
- `ground_truth`
- `least_similar_answer`
- `final_difficulty_level`
- `knowledge` (optional, for knowledge-augmented evaluation)

### Issue: Slow performance
**Solution**:
- Use smaller models (Nova Micro/Lite, Claude Haiku)
- Start with `--max-samples 50` for testing
- Consider running on AWS compute (lower latency)

## Next Steps

1. **Read the Documentation**
   - `README.md` - Full system overview
   - `MODEL_REFERENCE.md` - Detailed model information
   - `examples.py` - Usage examples

2. **Run Tests**
   ```bash
   python test_basic.py
   ```

3. **Explore Examples**
   ```bash
   python examples.py
   ```

4. **Start Experimenting**
   - Try different models
   - Adjust temperature settings
   - Compare with/without knowledge
   - Analyze results by difficulty level

## Best Practices

1. **Start Small**: Test with 50-100 samples before full evaluation
2. **Use Lower Temperature**: 0.1-0.3 for classification tasks
3. **Monitor Costs**: Check AWS Bedrock pricing for your models
4. **Save Incrementally**: Results are saved after each model
5. **Version Control**: Track your configurations and results
6. **Compare Fairly**: Use same random seed for reproducibility

## Getting Help

- **Documentation**: Check the Bedrock/ directory READMEs
- **Examples**: Run `python examples.py` for usage patterns
- **AWS Support**: For AWS-specific issues
- **GitHub Issues**: For bugs in the evaluation system

## What's Next?

- Scale up to full dataset evaluation
- Experiment with reasoning models
- Analyze failure cases
- Compare across model families
- Try custom model configurations

Happy evaluating! 🚀
