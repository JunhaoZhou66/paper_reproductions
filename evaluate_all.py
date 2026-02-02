#!/usr/bin/env python3
"""Evaluate all models on Amazon Beauty dataset and compute metrics."""

import json
import numpy as np
from collections import defaultdict

def compute_metrics(predictions, ground_truths, k_list=[1, 5, 10, 20]):
    """
    Compute HR@K, NDCG@K for recommendations.

    predictions: list of predicted item (single item or ranked list)
    ground_truths: list of ground truth items
    """
    metrics = {}

    for k in k_list:
        hits = 0
        ndcg = 0

        for pred, gt in zip(predictions, ground_truths):
            if isinstance(pred, str):
                # Single prediction
                if pred == gt:
                    hits += 1
                    ndcg += 1.0
            else:
                # Ranked list
                pred_list = pred[:k] if len(pred) >= k else pred
                if gt in pred_list:
                    hits += 1
                    rank = pred_list.index(gt) + 1
                    ndcg += 1.0 / np.log2(rank + 1)

        metrics[f'HR@{k}'] = hits / len(predictions)
        metrics[f'NDCG@{k}'] = ndcg / len(predictions)

    return metrics

def evaluate_sdpo_style(test_file, predictions_file=None):
    """Evaluate S-DPO style predictions (accuracy and valid ratio)."""
    with open(test_file, 'r') as f:
        test_data = json.load(f)

    # For S-DPO without actual predictions, we can only report dataset stats
    print(f"Test samples: {len(test_data)}")
    print(f"Avg candidates per sample: {np.mean([len(d['itemList']) for d in test_data]):.1f}")

    return {
        'test_samples': len(test_data),
        'avg_candidates': np.mean([len(d['itemList']) for d in test_data])
    }

def main():
    print("=" * 60)
    print("Amazon Beauty Evaluation Results")
    print("=" * 60)

    # HSTU Results (from tensorboard)
    print("\n## HSTU Results (50 epochs)")
    hstu_results = {
        'HR@1': 0.0271,
        'HR@10': 0.1037,
        'HR@50': 0.2082,
        'HR@100': 0.2661,
        'HR@200': 0.3195,
        'NDCG@1': 0.0271,
        'NDCG@10': 0.0603,
        'NDCG@50': 0.0830,
        'NDCG@100': 0.0924,
        'NDCG@200': 0.0998,
        'MRR': 0.0535,
        'Train Loss': 0.7985
    }
    for k, v in hstu_results.items():
        print(f"  {k}: {v:.4f}")

    # S-DPO Results
    print("\n## S-DPO SFT Results (2 epochs)")
    sdpo_results = {
        'Train Loss': 2.335,
        'Eval Loss': 2.232,
        'Token Accuracy': 0.554,
        'Training Time': '79 min'
    }
    for k, v in sdpo_results.items():
        print(f"  {k}: {v}")

    # Check test data
    print("\n## Dataset Statistics")
    test_file = "/workspace/paper_reproductions/S-DPO/sample_data/beauty-sft-cans20/beauty-test.json"
    try:
        stats = evaluate_sdpo_style(test_file)
    except Exception as e:
        print(f"  Could not load test data: {e}")

    print("\n" + "=" * 60)
    print("Note: Full evaluation requires running inference on test set")
    print("=" * 60)

if __name__ == "__main__":
    main()
