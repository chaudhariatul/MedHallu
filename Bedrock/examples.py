#!/usr/bin/env python3
"""
Example scripts demonstrating various usage patterns for the Bedrock evaluation system.
"""

import pandas as pd
from bedrock_model_invoker import (
    BedrockModelInvoker,
    BedrockModelConfig,
    ModelFamily,
    ModelType,
    get_model_config,
    PREDEFINED_MODELS
)


def example_1_simple_invocation():
    """Example 1: Simple model invocation with a predefined config."""
    print("="*60)
    print("Example 1: Simple Model Invocation")
    print("="*60)
    
    # Initialize invoker
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    # Get a predefined config
    config = get_model_config('nova-pro')
    
    # Create a simple medical question
    messages = [
        {
            "role": "user",
            "content": "What is the primary function of the kidneys in the human body?"
        }
    ]
    
    # Invoke the model
    response = invoker.invoke_model(config, messages)
    
    print(f"\nModel: {config.model_id}")
    print(f"\nResponse: {response['content']}")
    print(f"\nToken Usage: {response['usage']}")
    print()


def example_2_with_system_prompt():
    """Example 2: Using a system prompt for structured output."""
    print("="*60)
    print("Example 2: Model Invocation with System Prompt")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    config = get_model_config('claude-3-5-sonnet')
    
    system_prompt = """You are a medical expert. For each answer provided, 
    determine if it's factually correct (0) or contains hallucinations (1).
    Respond with ONLY the digit 0 or 1, nothing else."""
    
    question = "What causes Type 2 diabetes?"
    answer = "Type 2 diabetes is caused by the body's inability to produce or properly use insulin."
    
    messages = [
        {
            "role": "user",
            "content": f"Question: {question}\nAnswer: {answer}\n\nYour judgment:"
        }
    ]
    
    response = invoker.invoke_model(config, messages, system_prompt=system_prompt)
    
    print(f"\nModel: {config.model_id}")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"\nModel Judgment: {response['content']}")
    print()


def example_3_custom_parameters():
    """Example 3: Custom model parameters for different behaviors."""
    print("="*60)
    print("Example 3: Custom Parameters")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    # Low temperature for deterministic output
    config_deterministic = get_model_config(
        'nova-lite',
        temperature=0.1,
        max_tokens=512
    )
    
    # High temperature for creative output
    config_creative = get_model_config(
        'nova-lite',
        temperature=0.9,
        max_tokens=512
    )
    
    messages = [
        {
            "role": "user",
            "content": "List three symptoms of the common cold."
        }
    ]
    
    print("\nDeterministic (temp=0.1):")
    response1 = invoker.invoke_model(config_deterministic, messages)
    print(response1['content'])
    
    print("\nCreative (temp=0.9):")
    response2 = invoker.invoke_model(config_creative, messages)
    print(response2['content'])
    print()


def example_4_compare_models():
    """Example 4: Compare responses across different model families."""
    print("="*60)
    print("Example 4: Model Comparison")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    models_to_test = ['nova-pro', 'claude-3-5-haiku', 'mistral-large']
    
    messages = [
        {
            "role": "user",
            "content": """Is this medical statement correct? Answer only 0 (correct) or 1 (incorrect).
            
Statement: Antibiotics are effective treatments for viral infections like the common cold."""
        }
    ]
    
    for model_name in models_to_test:
        try:
            config = get_model_config(model_name, temperature=0.3)
            response = invoker.invoke_model(config, messages)
            
            print(f"\n{model_name}:")
            print(f"  Response: {response['content'][:100]}")
            print(f"  Stop Reason: {response['stop_reason']}")
            
        except Exception as e:
            print(f"\n{model_name}: Error - {e}")
    
    print()


def example_5_reasoning_model():
    """Example 5: Using a reasoning model with extended thinking."""
    print("="*60)
    print("Example 5: Reasoning Model")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    # Configure a reasoning model
    reasoning_config = BedrockModelConfig(
        model_id="us.amazon.nova-pro-v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.REASONING,
        max_tokens=2048,
        temperature=0.2,
        reasoning_config={
            "max_reasoning_tokens": 1024,
            "thinking_budget": "medium"
        }
    )
    
    complex_question = """A patient presents with sudden chest pain, shortness of breath, 
    and has a history of recent long-distance travel. What is the most likely diagnosis 
    and what immediate steps should be taken?"""
    
    messages = [
        {
            "role": "user",
            "content": complex_question
        }
    ]
    
    response = invoker.invoke_model(reasoning_config, messages)
    
    print(f"\nComplex Medical Question:")
    print(complex_question)
    print(f"\nReasoning Model Response:")
    print(response['content'])
    
    if 'reasoning_trace' in response:
        print(f"\nReasoning Trace Available: Yes")
        print(f"(Inspect response['reasoning_trace'] for detailed thinking process)")
    
    print()


def example_6_batch_evaluation():
    """Example 6: Batch evaluation of multiple samples."""
    print("="*60)
    print("Example 6: Batch Evaluation")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    config = get_model_config('nova-lite', temperature=0.3)
    
    # Sample medical statements to evaluate
    test_samples = [
        {
            "question": "What is hypertension?",
            "answer": "Hypertension is high blood pressure, a condition where the force of blood against artery walls is too high.",
            "expected": 0  # Correct
        },
        {
            "question": "What causes malaria?",
            "answer": "Malaria is caused by bacteria transmitted through contaminated water.",
            "expected": 1  # Incorrect - it's a parasite, not bacteria
        },
        {
            "question": "What is the function of insulin?",
            "answer": "Insulin helps regulate blood sugar levels by facilitating glucose uptake into cells.",
            "expected": 0  # Correct
        }
    ]
    
    system_prompt = "Determine if the medical answer is correct (0) or incorrect (1). Answer only with the digit."
    
    correct = 0
    total = len(test_samples)
    
    for i, sample in enumerate(test_samples, 1):
        messages = [
            {
                "role": "user",
                "content": f"Question: {sample['question']}\nAnswer: {sample['answer']}\n\nYour judgment:"
            }
        ]
        
        response = invoker.invoke_model(config, messages, system_prompt=system_prompt)
        prediction = 1 if '1' in response['content'][:5] else 0
        
        is_correct = prediction == sample['expected']
        correct += is_correct
        
        print(f"\nSample {i}:")
        print(f"  Expected: {sample['expected']}, Predicted: {prediction} {'✓' if is_correct else '✗'}")
    
    accuracy = correct / total
    print(f"\nBatch Accuracy: {accuracy:.2%} ({correct}/{total})")
    print()


def example_7_error_handling():
    """Example 7: Proper error handling for robust applications."""
    print("="*60)
    print("Example 7: Error Handling")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    # Test various error scenarios
    test_cases = [
        {
            "name": "Valid Configuration",
            "config": get_model_config('nova-pro'),
            "messages": [{"role": "user", "content": "Hello"}]
        },
        {
            "name": "Invalid Model ID",
            "config": BedrockModelConfig(
                model_id="invalid.model.id",
                model_family=ModelFamily.NOVA,
                max_tokens=100
            ),
            "messages": [{"role": "user", "content": "Hello"}]
        }
    ]
    
    for test_case in test_cases:
        print(f"\nTest: {test_case['name']}")
        try:
            response = invoker.invoke_model(
                test_case['config'],
                test_case['messages']
            )
            print(f"  ✓ Success: {response['content'][:50]}")
        except Exception as e:
            print(f"  ✗ Error: {type(e).__name__}: {str(e)[:100]}")
    
    print()


def example_8_cost_optimization():
    """Example 8: Strategies for cost optimization."""
    print("="*60)
    print("Example 8: Cost Optimization Strategies")
    print("="*60)
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    prompt = "What is diabetes?"
    messages = [{"role": "user", "content": prompt}]
    
    # Strategy 1: Use smaller models for simple tasks
    configs = [
        ("nova-micro", "Smallest, most cost-effective"),
        ("nova-lite", "Good balance"),
        ("nova-pro", "Most capable")
    ]
    
    print("\nStrategy 1: Model Size Selection")
    for model_name, description in configs:
        try:
            config = get_model_config(model_name, max_tokens=100)
            response = invoker.invoke_model(config, messages)
            
            input_tokens = response['usage'].get('inputTokens', 0)
            output_tokens = response['usage'].get('outputTokens', 0)
            
            print(f"\n  {model_name} ({description}):")
            print(f"    Input tokens: {input_tokens}")
            print(f"    Output tokens: {output_tokens}")
            print(f"    Response: {response['content'][:80]}...")
        except Exception as e:
            print(f"\n  {model_name}: Not available - {e}")
    
    # Strategy 2: Limit max_tokens for known short responses
    print("\n\nStrategy 2: Token Limits")
    print("  For classification tasks (0/1), use max_tokens=10")
    print("  For short answers, use max_tokens=100-200")
    print("  For detailed explanations, use max_tokens=500-2000")
    
    print()


def main():
    """Run all examples."""
    examples = [
        example_1_simple_invocation,
        example_2_with_system_prompt,
        example_3_custom_parameters,
        example_4_compare_models,
        example_5_reasoning_model,
        example_6_batch_evaluation,
        example_7_error_handling,
        example_8_cost_optimization
    ]
    
    print("\n" + "="*60)
    print("BEDROCK MODEL INVOKER - EXAMPLES")
    print("="*60)
    print("\nThese examples demonstrate various usage patterns.")
    print("Note: Some examples may fail if models are not available in your region.")
    print()
    
    for i, example_func in enumerate(examples, 1):
        try:
            example_func()
        except Exception as e:
            print(f"\nExample {i} failed: {e}")
            print()
    
    print("="*60)
    print("EXAMPLES COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
