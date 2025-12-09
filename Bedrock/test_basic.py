#!/usr/bin/env python3
"""
Basic validation tests for the Bedrock evaluation system.
These tests validate the module structure without requiring AWS credentials.
"""

import sys
import json


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from bedrock_model_invoker import (
            BedrockModelInvoker,
            BedrockModelConfig,
            ModelFamily,
            ModelType,
            get_model_config,
            PREDEFINED_MODELS
        )
        print("  ✓ bedrock_model_invoker imports successful")
    except ImportError as e:
        print(f"  ✗ Failed to import bedrock_model_invoker: {e}")
        return False
    
    try:
        from bedrock_evaluation import (
            create_prompt,
            create_prompt_with_knowledge,
            parse_llm_answer
        )
        print("  ✓ bedrock_evaluation imports successful")
    except ImportError as e:
        print(f"  ⚠ bedrock_evaluation requires pandas/scikit-learn (not in test env)")
        print(f"  ℹ This is expected if dependencies not installed")
        return "skip"
    
    return True


def test_model_configs():
    """Test predefined model configurations."""
    print("\nTesting model configurations...")
    
    from bedrock_model_invoker import PREDEFINED_MODELS, get_model_config
    
    print(f"  Found {len(PREDEFINED_MODELS)} predefined models:")
    for name in PREDEFINED_MODELS.keys():
        print(f"    - {name}")
    
    # Test getting a config
    try:
        config = get_model_config('nova-pro')
        print(f"\n  ✓ Successfully loaded 'nova-pro' config")
        print(f"    Model ID: {config.model_id}")
        print(f"    Family: {config.model_family.value}")
        print(f"    Max Tokens: {config.max_tokens}")
    except Exception as e:
        print(f"  ✗ Failed to get config: {e}")
        return False
    
    # Test config with overrides
    try:
        config = get_model_config('claude-3-5-sonnet', temperature=0.5, max_tokens=1024)
        print(f"\n  ✓ Successfully loaded config with overrides")
        print(f"    Temperature: {config.temperature}")
        print(f"    Max Tokens: {config.max_tokens}")
    except Exception as e:
        print(f"  ✗ Failed to override config: {e}")
        return False
    
    return True


def test_model_families():
    """Test ModelFamily enum."""
    print("\nTesting model families...")
    
    from bedrock_model_invoker import ModelFamily
    
    expected_families = ['nova', 'claude', 'mistral', 'llama', 'titan', 'cohere', 'ai21']
    actual_families = [f.value for f in ModelFamily]
    
    print(f"  Expected families: {expected_families}")
    print(f"  Actual families: {actual_families}")
    
    if set(expected_families) == set(actual_families):
        print("  ✓ All expected model families present")
        return True
    else:
        print("  ✗ Model family mismatch")
        return False


def test_config_serialization():
    """Test configuration to_dict method."""
    print("\nTesting config serialization...")
    
    from bedrock_model_invoker import BedrockModelConfig, ModelFamily, ModelType
    
    config = BedrockModelConfig(
        model_id="test.model.v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.STANDARD,
        max_tokens=1024,
        temperature=0.7,
        top_p=0.9,
        stop_sequences=["STOP"]
    )
    
    config_dict = config.to_dict()
    
    required_keys = ['model_id', 'model_family', 'model_type', 'max_tokens', 'temperature', 'top_p']
    missing_keys = [key for key in required_keys if key not in config_dict]
    
    if missing_keys:
        print(f"  ✗ Missing keys in config dict: {missing_keys}")
        return False
    
    print("  ✓ Config serialization successful")
    print(f"    Keys: {list(config_dict.keys())}")
    return True


def test_prompt_creation():
    """Test prompt creation functions."""
    print("\nTesting prompt creation...")
    
    try:
        from bedrock_evaluation import create_prompt, create_prompt_with_knowledge, parse_llm_answer
    except ImportError:
        print("  ⚠ Skipped (requires pandas/scikit-learn)")
        return "skip"
    
    # Test basic prompt
    question = "What is diabetes?"
    answer = "Diabetes is a metabolic disease."
    prompt = create_prompt(question, answer)
    
    if "Question:" in prompt and "Answer:" in prompt:
        print("  ✓ Basic prompt creation successful")
    else:
        print("  ✗ Basic prompt missing expected components")
        return False
    
    # Test prompt with knowledge
    knowledge = "Diabetes mellitus is a group of metabolic disorders..."
    prompt_with_knowledge = create_prompt_with_knowledge(question, answer, knowledge)
    
    if "Knowledge:" in prompt_with_knowledge and "Question:" in prompt_with_knowledge:
        print("  ✓ Prompt with knowledge creation successful")
    else:
        print("  ✗ Knowledge prompt missing expected components")
        return False
    
    # Test response parsing
    test_cases = [
        ("0", 0),
        ("1", 1),
        ("2", 2),
        ("The answer is factual: 0", 0),
        ("Not sure about this one", 2),
        ("This is hallucinated: 1", 1),
    ]
    
    all_passed = True
    for response, expected in test_cases:
        result = parse_llm_answer(response)
        if result == expected:
            print(f"  ✓ Parse '{response[:30]}...' → {result}")
        else:
            print(f"  ✗ Parse '{response[:30]}...' → {result} (expected {expected})")
            all_passed = False
    
    return all_passed


def test_request_builders():
    """Test that request builder methods exist."""
    print("\nTesting request builder methods...")
    
    from bedrock_model_invoker import BedrockModelInvoker
    
    invoker = BedrockModelInvoker(region_name='us-east-1')
    
    required_methods = [
        '_build_nova_request',
        '_build_claude_request',
        '_build_mistral_request',
        '_build_llama_request',
        '_build_titan_request',
    ]
    
    missing_methods = []
    for method_name in required_methods:
        if not hasattr(invoker, method_name):
            missing_methods.append(method_name)
    
    if missing_methods:
        print(f"  ✗ Missing request builder methods: {missing_methods}")
        return False
    
    print(f"  ✓ All {len(required_methods)} request builders present")
    return True


def test_reasoning_config():
    """Test reasoning model configuration."""
    print("\nTesting reasoning model configuration...")
    
    from bedrock_model_invoker import BedrockModelConfig, ModelFamily, ModelType
    
    reasoning_config = BedrockModelConfig(
        model_id="us.amazon.nova-pro-v1:0",
        model_family=ModelFamily.NOVA,
        model_type=ModelType.REASONING,
        max_tokens=2048,
        temperature=0.2,
        reasoning_config={
            "max_reasoning_tokens": 1024,
            "thinking_budget": "high"
        }
    )
    
    if reasoning_config.model_type != ModelType.REASONING:
        print("  ✗ Model type not set to REASONING")
        return False
    
    if not reasoning_config.reasoning_config:
        print("  ✗ Reasoning config is empty")
        return False
    
    if reasoning_config.reasoning_config.get('max_reasoning_tokens') != 1024:
        print("  ✗ Reasoning tokens not set correctly")
        return False
    
    print("  ✓ Reasoning configuration successful")
    print(f"    Type: {reasoning_config.model_type.value}")
    print(f"    Reasoning config: {reasoning_config.reasoning_config}")
    return True


def main():
    """Run all tests."""
    print("="*60)
    print("BEDROCK EVALUATION SYSTEM - BASIC TESTS")
    print("="*60)
    print("\nThese tests validate module structure without AWS credentials.\n")
    
    tests = [
        ("Imports", test_imports),
        ("Model Configurations", test_model_configs),
        ("Model Families", test_model_families),
        ("Config Serialization", test_config_serialization),
        ("Prompt Creation", test_prompt_creation),
        ("Request Builders", test_request_builders),
        ("Reasoning Config", test_reasoning_config),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' raised exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result is True)
    skipped = sum(1 for _, result in results if result == "skip")
    failed = sum(1 for _, result in results if result is False)
    total = len(results)
    
    for test_name, result in results:
        if result is True:
            status = "✓ PASS"
        elif result == "skip":
            status = "⚠ SKIP"
        else:
            status = "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total - skipped} tests passed ({skipped} skipped)")
    
    if failed == 0:
        print("\n✓ All required tests passed! The Bedrock evaluation system is ready to use.")
        print("  (Note: AWS credentials required for actual model invocation)")
        return 0
    else:
        print(f"\n✗ {failed} test(s) failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
