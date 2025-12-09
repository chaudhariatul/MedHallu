#!/usr/bin/env python3
"""
Quick verification script to check if the Bedrock evaluation system is properly installed.
"""

def check_files():
    """Check that all required files exist."""
    import os
    
    required_files = [
        'bedrock_model_invoker.py',
        'bedrock_evaluation.py',
        'bedrock_benchmarking.ipynb',
        'examples.py',
        'requirements.txt',
        'README.md',
        'GETTING_STARTED.md',
        'MODEL_REFERENCE.md',
        '__init__.py'
    ]
    
    print("Checking files...")
    all_found = True
    for filename in required_files:
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} - MISSING!")
            all_found = False
    
    return all_found


def check_imports():
    """Check that core modules can be imported."""
    print("\nChecking imports...")
    
    try:
        from bedrock_model_invoker import (
            BedrockModelInvoker,
            BedrockModelConfig,
            ModelFamily,
            ModelType,
            get_model_config,
            PREDEFINED_MODELS
        )
        print("  ✓ bedrock_model_invoker")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False


def check_dependencies():
    """Check if required dependencies are available."""
    print("\nChecking dependencies...")
    
    dependencies = [
        ('boto3', 'AWS SDK'),
        ('pandas', 'Data processing'),
        ('sklearn', 'Metrics'),
        ('tqdm', 'Progress bars'),
    ]
    
    missing = []
    for module_name, description in dependencies:
        try:
            __import__(module_name)
            print(f"  ✓ {module_name} ({description})")
        except ImportError:
            print(f"  ✗ {module_name} ({description}) - Install with: pip install {module_name}")
            missing.append(module_name)
    
    return len(missing) == 0


def check_model_configs():
    """Check predefined model configurations."""
    print("\nChecking model configurations...")
    
    try:
        from bedrock_model_invoker import PREDEFINED_MODELS
        print(f"  ✓ Found {len(PREDEFINED_MODELS)} predefined models:")
        
        families = {}
        for name, config in PREDEFINED_MODELS.items():
            family = config.model_family.value
            if family not in families:
                families[family] = []
            families[family].append(name)
        
        for family, models in sorted(families.items()):
            print(f"    {family.upper()}: {', '.join(models)}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def check_aws_credentials():
    """Check if AWS credentials are configured (optional)."""
    print("\nChecking AWS credentials (optional)...")
    
    try:
        import boto3
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials:
            print("  ✓ AWS credentials configured")
            print(f"  ✓ Region: {session.region_name or 'default'}")
            return True
        else:
            print("  ⚠ AWS credentials not configured")
            print("    This is OK for testing. Configure before running evaluations.")
            return "optional"
    except ImportError:
        print("  ⚠ boto3 not installed")
        return "optional"
    except Exception as e:
        print(f"  ⚠ Could not check credentials: {e}")
        return "optional"


def main():
    """Run all verification checks."""
    print("="*60)
    print("BEDROCK EVALUATION SYSTEM - INSTALLATION VERIFICATION")
    print("="*60)
    print()
    
    checks = [
        ("Files", check_files),
        ("Imports", check_imports),
        ("Dependencies", check_dependencies),
        ("Model Configs", check_model_configs),
        ("AWS Credentials", check_aws_credentials),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Check '{name}' failed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result is True)
    optional = sum(1 for _, result in results if result == "optional")
    failed = sum(1 for _, result in results if result is False)
    
    for name, result in results:
        if result is True:
            print(f"✓ {name}: PASS")
        elif result == "optional":
            print(f"⚠ {name}: OPTIONAL (not required for basic testing)")
        else:
            print(f"✗ {name}: FAIL")
    
    print()
    
    if failed == 0:
        print("✓ INSTALLATION VERIFIED!")
        print()
        print("Next steps:")
        print("  1. Read GETTING_STARTED.md for setup instructions")
        print("  2. Configure AWS credentials for Bedrock access")
        print("  3. Download the MedHallu dataset")
        print("  4. Run: python examples.py (to see usage patterns)")
        print("  5. Run: jupyter notebook bedrock_benchmarking.ipynb")
        print()
        return 0
    else:
        print(f"✗ INSTALLATION INCOMPLETE ({failed} checks failed)")
        print()
        print("Please:")
        print("  1. Install missing dependencies: pip install -r requirements.txt")
        print("  2. Check that all files are present")
        print("  3. Re-run this verification script")
        print()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
