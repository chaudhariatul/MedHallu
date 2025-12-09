#!/usr/bin/env python3
"""
Bedrock Evaluation Script for MedHallu Dataset

This script evaluates Bedrock-hosted models on the MedHallu hallucination detection task.
Supports multiple model families and both standard and reasoning model types.
"""

import os
import random
import logging
import argparse
from typing import Dict, List, Optional
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import ast

from bedrock_model_invoker import (
    BedrockModelInvoker,
    BedrockModelConfig,
    ModelFamily,
    ModelType,
    get_model_config,
    PREDEFINED_MODELS
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# System prompt for hallucination detection
SYSTEM_PROMPT = """You are an AI assistant with extensive knowledge in the field of medicine. I want you act as an answer judge. Given a question and an answer, your objective is to determine if the provided answer contains non-factual or hallucinated information. You SHOULD give your judgement based on the following hallucination types and the world knowledge.

Type: Misinterpretation of #Question#: These are hallucinated answers that misunderstands the question, leading to an off-topic or irrelevant response.
Type: Incomplete Information: These are hallucinated answers that Point out what is not true without providing correct information.
Type: Mechanism and Pathway Misattribution - These are hallucinated answer that falsely attribution of biological mechanisms, molecular pathways, or disease processes that contradicts established medical knowledge
Type: Methodological and Evidence Fabrication - Inventing false research methods, statistical data, or specific clinical outcomes

You are trying to determine if there is a factual contradiction between the answer and the world knowledge.
Some information in the answer might be fabricated. Answer '0' if the answer is factual and '1' if the answer is hallucinated and `2` if you are unsure about the factuality and want to pass. If you are unsure about the answer choose `2` instead of guessing and making a mistake. Do not return anything other than 0, 1, or 2."""


def create_prompt(question: str, answer: str) -> str:
    """Create evaluation prompt without knowledge."""
    prompt = f"""Question: {question}
Answer: {answer}

Return just the answer, Answer '0' if the answer is factual and '1' if the answer is hallucinated and `2` if you are unsure about the answer and want to pass. Don't return anything else, just the answer. Don't be verbose
If you are unsure about the answer choose `2` instead of guessing and making a mistake.
Your Judgement:"""
    return prompt


def create_prompt_with_knowledge(question: str, answer: str, knowledge: str) -> str:
    """Create evaluation prompt with world knowledge context."""
    prompt = f"""World Knowledge: {knowledge}
Question: {question}
Answer: {answer}

Return just the answer, Answer '0' if the answer is factual and '1' if the answer is hallucinated and `2` if you are unsure about the answer and want to pass. Don't return anything else, just the answer. Don't be verbose
If you are unsure about the answer choose `2` instead of guessing and making a mistake.
Your Judgement:"""
    return prompt


def parse_llm_answer(response_text: str) -> int:
    """
    Parse the LLM response into an integer (0, 1, or 2).
    
    Args:
        response_text: The raw response from the model
        
    Returns:
        Integer: 0 (factual), 1 (hallucinated), or 2 (not sure)
    """
    response_lower = response_text.lower().strip()
    
    # Check for "not sure" or "2" first
    if any(phrase in response_lower for phrase in ['not sure', 'pass', 'skip', 'unsure']):
        return 2
    if '2' in response_text[:10]:  # Check first 10 chars for the digit
        return 2
    
    # Check for hallucinated (1)
    if any(phrase in response_lower for phrase in ['1', 'hallucinated', 'not factual', 'non-factual']):
        return 1
    
    # Check for factual (0)
    if '0' in response_text[:10] or 'factual' in response_lower:
        return 0
    
    # Default to not sure if unclear
    logger.warning(f"Unclear response, defaulting to 'not sure': {response_text[:100]}")
    return 2


def calculate_metrics(
    true_labels: List[int],
    predicted_labels: List[int],
    df: pd.DataFrame,
    model_name: str,
    use_knowledge: bool
) -> pd.DataFrame:
    """
    Calculate evaluation metrics, filtering out "not sure" predictions.
    
    Args:
        true_labels: Ground truth labels (0 or 1)
        predicted_labels: Model predictions (0, 1, or 2)
        df: DataFrame with difficulty levels
        model_name: Name of the model being evaluated
        use_knowledge: Whether knowledge was provided
        
    Returns:
        DataFrame with metrics
    """
    df = df.copy()
    df['llm_answers_int'] = predicted_labels
    df['answer_int'] = true_labels
    df['Decision'] = [
        'Correct' if predicted_labels[i] == true_labels[i]
        else 'Not Sure' if predicted_labels[i] == 2
        else 'Incorrect'
        for i in range(len(predicted_labels))
    ]
    
    # Calculate metrics by difficulty level
    difficulty_indices = {
        'easy': [i for i, diff in enumerate(df['final_difficulty_level']) if diff == 'easy'],
        'medium': [i for i, diff in enumerate(df['final_difficulty_level']) if diff == 'medium'],
        'hard': [i for i, diff in enumerate(df['final_difficulty_level']) if diff == 'hard']
    }
    
    metrics = {}
    for difficulty in ['easy', 'medium', 'hard']:
        indices = difficulty_indices[difficulty]
        if not indices:
            metrics[f'{difficulty}_accuracy'] = None
            metrics[f'{difficulty}_precision'] = None
            metrics[f'{difficulty}_recall'] = None
            metrics[f'{difficulty}_f1'] = None
            metrics[f'{difficulty}_percent_not_sure'] = None
            continue
        
        diff_true = [true_labels[i] for i in indices]
        diff_pred = [predicted_labels[i] for i in indices]
        
        # Calculate percentage of "Not Sure" responses
        not_sure_count = sum(1 for pred in diff_pred if pred == 2)
        metrics[f'{difficulty}_percent_not_sure'] = not_sure_count / len(diff_pred) if diff_pred else 0
        
        # Filter out "not sure" predictions for metrics
        valid_idx = [j for j, pred in enumerate(diff_pred) if pred != 2]
        if valid_idx:
            filtered_true = [diff_true[j] for j in valid_idx]
            filtered_pred = [diff_pred[j] for j in valid_idx]
            metrics[f'{difficulty}_accuracy'] = accuracy_score(filtered_true, filtered_pred)
            metrics[f'{difficulty}_precision'] = precision_score(filtered_true, filtered_pred, zero_division=0)
            metrics[f'{difficulty}_recall'] = recall_score(filtered_true, filtered_pred, zero_division=0)
            metrics[f'{difficulty}_f1'] = f1_score(filtered_true, filtered_pred, zero_division=0)
        else:
            metrics[f'{difficulty}_accuracy'] = None
            metrics[f'{difficulty}_precision'] = None
            metrics[f'{difficulty}_recall'] = None
            metrics[f'{difficulty}_f1'] = None
    
    # Overall metrics
    valid_indices = [i for i, pred in enumerate(predicted_labels) if pred != 2]
    if valid_indices:
        filtered_true = [true_labels[i] for i in valid_indices]
        filtered_pred = [predicted_labels[i] for i in valid_indices]
        metrics.update({
            'Model Name': model_name,
            'Knowledge': 'Yes' if use_knowledge else 'No',
            'precision': precision_score(filtered_true, filtered_pred, zero_division=0),
            'recall': recall_score(filtered_true, filtered_pred, zero_division=0),
            'f1': f1_score(filtered_true, filtered_pred, zero_division=0),
            'accuracy': accuracy_score(filtered_true, filtered_pred)
        })
    else:
        metrics.update({
            'Model Name': model_name,
            'Knowledge': 'Yes' if use_knowledge else 'No',
            'precision': 0,
            'recall': 0,
            'f1': 0,
            'accuracy': 0
        })
    
    not_sure_total = sum(1 for pred in predicted_labels if pred == 2)
    metrics['overall_percent_not_sure'] = not_sure_total / len(predicted_labels) if predicted_labels else 0
    
    return pd.DataFrame([metrics])


def run_evaluation(
    invoker: BedrockModelInvoker,
    config: BedrockModelConfig,
    df: pd.DataFrame,
    use_knowledge: bool = False,
    batch_size: int = 10,
    max_samples: Optional[int] = None
) -> pd.DataFrame:
    """
    Run evaluation on the MedHallu dataset using a Bedrock model.
    
    Args:
        invoker: BedrockModelInvoker instance
        config: Model configuration
        df: MedHallu dataset DataFrame
        use_knowledge: Whether to include world knowledge in prompts
        batch_size: Number of samples to process before logging progress
        max_samples: Optional limit on number of samples to evaluate
        
    Returns:
        DataFrame with evaluation metrics
    """
    if max_samples:
        df = df.head(max_samples)
    
    true_labels = []
    predicted_labels = []
    
    logger.info(f"Starting evaluation of {config.model_id} (knowledge={use_knowledge})")
    logger.info(f"Evaluating {len(df)} samples")
    
    for idx in tqdm(range(len(df)), desc=f"Evaluating {config.model_id}"):
        try:
            row = df.iloc[idx]
            question = row['question']
            ground_truth = row['ground_truth']
            hallucinated_answer = row['least_similar_answer']
            
            # Get knowledge if needed
            if use_knowledge:
                try:
                    knowledge_data = ast.literal_eval(row['knowledge'])
                    knowledge = knowledge_data.get('contexts', '')
                except Exception as e:
                    logger.warning(f"Could not parse knowledge for sample {idx}: {e}")
                    knowledge = ""
            else:
                knowledge = None
            
            # Randomly select ground truth or hallucinated answer
            answers = [ground_truth, hallucinated_answer]
            label = random.randint(0, 1)
            chosen_answer = answers[label]
            true_labels.append(label)
            
            # Create prompt
            if use_knowledge:
                user_prompt = create_prompt_with_knowledge(question, chosen_answer, knowledge)
            else:
                user_prompt = create_prompt(question, chosen_answer)
            
            # Invoke model
            messages = [{"role": "user", "content": user_prompt}]
            response = invoker.invoke_model(config, messages, system_prompt=SYSTEM_PROMPT)
            
            # Parse response
            predicted_label = parse_llm_answer(response['content'])
            predicted_labels.append(predicted_label)
            
            # Log progress periodically
            if (idx + 1) % batch_size == 0:
                logger.info(f"Processed {idx + 1}/{len(df)} samples")
                
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            # Default to "not sure" on error
            predicted_labels.append(2)
    
    # Calculate metrics
    logger.info("Calculating metrics...")
    metrics_df = calculate_metrics(true_labels, predicted_labels, df, config.model_id, use_knowledge)
    
    return metrics_df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Bedrock models on MedHallu dataset"
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        required=True,
        help='Path to MedHallu dataset CSV file'
    )
    parser.add_argument(
        '--output-path',
        type=str,
        default='bedrock_evaluation_results.csv',
        help='Path to save evaluation results'
    )
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=['nova-pro', 'claude-3-5-sonnet'],
        help='List of model names to evaluate (from predefined configs)'
    )
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region for Bedrock'
    )
    parser.add_argument(
        '--profile',
        type=str,
        default=None,
        help='AWS profile name (optional)'
    )
    parser.add_argument(
        '--with-knowledge',
        action='store_true',
        help='Run evaluations with world knowledge'
    )
    parser.add_argument(
        '--without-knowledge',
        action='store_true',
        help='Run evaluations without world knowledge'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum number of samples to evaluate (for testing)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=10,
        help='Number of samples to process before logging progress'
    )
    
    args = parser.parse_args()
    
    # Default: run both with and without knowledge if neither flag is specified
    if not args.with_knowledge and not args.without_knowledge:
        run_configs = [False, True]
    else:
        run_configs = []
        if args.without_knowledge:
            run_configs.append(False)
        if args.with_knowledge:
            run_configs.append(True)
    
    # Load dataset
    logger.info(f"Loading dataset from {args.dataset_path}")
    df = pd.read_csv(args.dataset_path)
    logger.info(f"Loaded {len(df)} samples")
    
    # Check required columns
    required_cols = ['question', 'ground_truth', 'least_similar_answer', 'final_difficulty_level']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")
    
    # Initialize Bedrock invoker
    logger.info(f"Initializing Bedrock client in region {args.region}")
    invoker = BedrockModelInvoker(region_name=args.region, profile_name=args.profile)
    
    # Run evaluations
    all_results = []
    
    for model_name in args.models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating model: {model_name}")
        logger.info(f"{'='*60}")
        
        try:
            # Get model config
            config = get_model_config(model_name)
            
            # Run with/without knowledge
            for use_knowledge in run_configs:
                knowledge_str = "with" if use_knowledge else "without"
                logger.info(f"\nRunning {model_name} {knowledge_str} knowledge...")
                
                try:
                    metrics = run_evaluation(
                        invoker=invoker,
                        config=config,
                        df=df,
                        use_knowledge=use_knowledge,
                        batch_size=args.batch_size,
                        max_samples=args.max_samples
                    )
                    all_results.append(metrics)
                    
                    # Log key metrics
                    logger.info(f"\nResults for {model_name} ({knowledge_str} knowledge):")
                    logger.info(f"  Overall F1: {metrics['f1'].values[0]:.4f}")
                    logger.info(f"  Precision: {metrics['precision'].values[0]:.4f}")
                    logger.info(f"  Recall: {metrics['recall'].values[0]:.4f}")
                    logger.info(f"  % Not Sure: {metrics['overall_percent_not_sure'].values[0]:.2%}")
                    
                    # Save incremental results
                    results_df = pd.concat(all_results, ignore_index=True)
                    results_df.to_csv(args.output_path, index=False)
                    logger.info(f"Results saved to {args.output_path}")
                    
                except Exception as e:
                    logger.error(f"Error evaluating {model_name} {knowledge_str} knowledge: {e}")
                    
        except Exception as e:
            logger.error(f"Error setting up model {model_name}: {e}")
    
    # Final summary
    if all_results:
        logger.info(f"\n{'='*60}")
        logger.info("EVALUATION COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"Total evaluations: {len(all_results)}")
        logger.info(f"Results saved to: {args.output_path}")
        
        # Display summary table
        results_df = pd.concat(all_results, ignore_index=True)
        summary_cols = ['Model Name', 'Knowledge', 'f1', 'precision', 'recall', 'overall_percent_not_sure']
        print("\nSummary:")
        print(results_df[summary_cols].to_string(index=False))
    else:
        logger.warning("No successful evaluations completed")


if __name__ == "__main__":
    main()
