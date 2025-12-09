# Bedrock Evaluation System - File Index

Quick reference to all files in the Bedrock evaluation system.

## 📚 Documentation Files

### Getting Started
- **[GETTING_STARTED.md](GETTING_STARTED.md)** - Step-by-step setup guide for new users
  - AWS credential setup
  - Dataset download instructions
  - Quick start examples
  - Common issues and solutions

### Core Documentation
- **[README.md](README.md)** - Main documentation
  - System overview
  - Installation instructions
  - Usage examples (CLI and programmatic)
  - Configuration reference
  - Best practices

### Model Reference
- **[MODEL_REFERENCE.md](MODEL_REFERENCE.md)** - Comprehensive model documentation
  - All supported model families (Nova, Claude, Mistral, Llama, etc.)
  - Parameter explanations
  - Reasoning vs standard models
  - Performance and cost considerations
  - Regional availability

## 🐍 Python Modules

### Core Modules
- **[bedrock_model_invoker.py](bedrock_model_invoker.py)** - Main invocation module
  - `BedrockModelInvoker` class for API calls
  - `BedrockModelConfig` for model configuration
  - Support for all Bedrock model families
  - Request building and response parsing
  - 13 predefined model configurations

- **[bedrock_evaluation.py](bedrock_evaluation.py)** - Evaluation script
  - MedHallu benchmark evaluation logic
  - Metrics calculation (F1, precision, recall)
  - Command-line interface
  - Batch processing support
  - Results saving and logging

- **[__init__.py](__init__.py)** - Package initialization
  - Exports main classes and functions
  - Version information

### Supporting Files
- **[examples.py](examples.py)** - Usage examples
  - 8 detailed examples demonstrating:
    - Simple invocation
    - System prompts
    - Custom parameters
    - Model comparison
    - Reasoning models
    - Batch evaluation
    - Error handling
    - Cost optimization

- **[test_basic.py](test_basic.py)** - Validation tests
  - Module structure validation
  - Configuration testing
  - No AWS credentials required
  - Quick verification tool

## 📓 Interactive Notebook

- **[bedrock_benchmarking.ipynb](bedrock_benchmarking.ipynb)** - Jupyter notebook
  - Complete workflow demonstration
  - Dataset download guidance
  - Model evaluation examples
  - Result visualization
  - 12 comprehensive sections

## 📦 Configuration Files

- **[requirements.txt](requirements.txt)** - Python dependencies
  - boto3 (AWS SDK)
  - pandas (data processing)
  - scikit-learn (metrics)
  - tqdm (progress bars)
  - datasets (optional)
  - matplotlib/seaborn (visualization)
  - Jupyter components

## 🗺️ Navigation Guide

### For First-Time Users
1. Read [GETTING_STARTED.md](GETTING_STARTED.md)
2. Install dependencies: `pip install -r requirements.txt`
3. Configure AWS credentials (see Getting Started)
4. Try interactive notebook: `jupyter notebook bedrock_benchmarking.ipynb`

### For Quick Evaluation
1. Read [README.md](README.md) Quick Start section
2. Run: `python bedrock_evaluation.py --help`
3. Execute evaluation with your dataset

### For Developers
1. Review [bedrock_model_invoker.py](bedrock_model_invoker.py) source
2. Check [examples.py](examples.py) for patterns
3. Read [MODEL_REFERENCE.md](MODEL_REFERENCE.md) for model details
4. Run tests: `python test_basic.py`

### For Researchers
1. Use [bedrock_benchmarking.ipynb](bedrock_benchmarking.ipynb) for experiments
2. Refer to [MODEL_REFERENCE.md](MODEL_REFERENCE.md) for parameter tuning
3. Review [README.md](README.md) for evaluation metrics

### For System Integration
1. Import from [bedrock_model_invoker.py](bedrock_model_invoker.py)
2. Follow patterns in [examples.py](examples.py)
3. Adapt [bedrock_evaluation.py](bedrock_evaluation.py) logic

## 🎯 Use Case Matrix

| Use Case | Primary Files | Support Files |
|----------|--------------|---------------|
| **Quick Test** | GETTING_STARTED.md, bedrock_evaluation.py | requirements.txt |
| **Interactive Exploration** | bedrock_benchmarking.ipynb | README.md |
| **Production Evaluation** | bedrock_evaluation.py, bedrock_model_invoker.py | MODEL_REFERENCE.md |
| **Custom Integration** | bedrock_model_invoker.py, examples.py | README.md |
| **Research Analysis** | bedrock_benchmarking.ipynb, bedrock_evaluation.py | MODEL_REFERENCE.md |
| **Development** | All Python modules, test_basic.py | All docs |

## 📊 File Sizes and Contents

```
Documentation (~32 KB):
├── GETTING_STARTED.md    (~7 KB)  - Setup and quick start
├── README.md            (~11 KB)  - Main documentation
└── MODEL_REFERENCE.md   (~14 KB)  - Detailed model reference

Python Code (~51 KB):
├── bedrock_model_invoker.py  (~22 KB)  - Core invocation logic
├── bedrock_evaluation.py     (~17 KB)  - Evaluation script
├── examples.py               (~12 KB)  - Usage examples
├── test_basic.py            (~9.5 KB)  - Validation tests
└── __init__.py              (<1 KB)   - Package init

Notebooks (~22 KB):
└── bedrock_benchmarking.ipynb (~22 KB)  - Interactive tutorial

Configuration (<1 KB):
└── requirements.txt          (<1 KB)   - Dependencies
```

## 🔍 Quick Find

### Need to...
- **Set up AWS?** → [GETTING_STARTED.md](GETTING_STARTED.md) § AWS Setup
- **Run an evaluation?** → [README.md](README.md) § Quick Start
- **Compare models?** → [bedrock_benchmarking.ipynb](bedrock_benchmarking.ipynb)
- **Understand parameters?** → [MODEL_REFERENCE.md](MODEL_REFERENCE.md) § Parameter Comparison
- **See code examples?** → [examples.py](examples.py)
- **Integrate into my code?** → [bedrock_model_invoker.py](bedrock_model_invoker.py)
- **Debug issues?** → [GETTING_STARTED.md](GETTING_STARTED.md) § Common Issues
- **Optimize costs?** → [MODEL_REFERENCE.md](MODEL_REFERENCE.md) § Cost Considerations
- **Use reasoning models?** → [MODEL_REFERENCE.md](MODEL_REFERENCE.md) § Reasoning vs Standard
- **Test installation?** → [test_basic.py](test_basic.py)

## 📝 Version Information

- **Version**: 1.0.0
- **Last Updated**: December 2024
- **Compatibility**: Python 3.8+, AWS Bedrock (current model versions)

## 🤝 Contributing

To contribute or report issues:
1. Test with [test_basic.py](test_basic.py)
2. Follow patterns in [examples.py](examples.py)
3. Document in [README.md](README.md)
4. Update [MODEL_REFERENCE.md](MODEL_REFERENCE.md) for new models

---

**Quick Links:**
[Getting Started](GETTING_STARTED.md) | 
[README](README.md) | 
[Model Reference](MODEL_REFERENCE.md) | 
[Examples](examples.py) | 
[Notebook](bedrock_benchmarking.ipynb)
