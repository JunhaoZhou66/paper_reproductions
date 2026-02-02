#!/usr/bin/env python3
"""Convert Amazon Beauty data to formats required by all models."""

import json
import os
import random
import pandas as pd
from collections import defaultdict

def load_unified_data():
    """Load the parsed unified data."""
    with open("amazon_beauty_processed/unified_data.json", 'r') as f:
        return json.load(f)

def convert_for_hstu(data, output_dir):
    """Convert data to HSTU CSV format."""
    print("\n=== Converting for HSTU ===")
    os.makedirs(output_dir, exist_ok=True)

    # Combine train and test, use sequences
    all_users = data['train_users']

    rows = []
    for user in all_users:
        if len(user['sequence']) >= 5:  # HSTU requires at least 5 items
            rows.append({
                'user_id': user['user_id'],
                'sequence_item_ids': ','.join(str(x) for x in user['sequence']),
                'sequence_ratings': ','.join(['5.0'] * len(user['sequence'])),  # Default rating
                'sequence_timestamps': ','.join(str(i) for i in range(len(user['sequence'])))
            })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    output_path = f"{output_dir}/sasrec_format.csv"
    df.to_csv(output_path, index=False)
    print(f"  Saved {len(df)} users to {output_path}")
    return len(df)

def convert_for_bigrec(data, output_dir):
    """Convert data to BIGRec JSON format."""
    print("\n=== Converting for BIGRec ===")
    os.makedirs(output_dir, exist_ok=True)

    item_names = {int(k): v for k, v in data['item_names'].items()}

    train_data = []
    val_data = []
    test_data = []

    all_users = data['train_users']
    random.shuffle(all_users)

    # Split: 80% train, 10% val, 10% test
    n = len(all_users)
    train_users = all_users[:int(n * 0.8)]
    val_users = all_users[int(n * 0.8):int(n * 0.9)]
    test_users = all_users[int(n * 0.9):]

    def create_sample(user, item_names):
        seq = user['sequence']
        if len(seq) < 3:
            return None

        # Use last item as target, rest as history
        history = seq[:-1]
        target = seq[-1]

        # Get item names
        history_names = [item_names.get(i, f"item_{i}") for i in history[-10:]]  # Last 10 items
        target_name = item_names.get(target, f"item_{target}")

        # Create instruction
        history_str = ", ".join(history_names)
        instruction = f"Based on the user's purchase history: {history_str}\nWhat beauty product would they likely buy next?"

        return {
            "instruction": instruction,
            "input": "",
            "output": target_name,
            "history": history_names,
            "target": target_name,
            "target_id": target
        }

    for user in train_users:
        sample = create_sample(user, item_names)
        if sample:
            train_data.append(sample)

    for user in val_users:
        sample = create_sample(user, item_names)
        if sample:
            val_data.append(sample)

    for user in test_users:
        sample = create_sample(user, item_names)
        if sample:
            test_data.append(sample)

    # Save
    with open(f"{output_dir}/train.json", 'w') as f:
        json.dump(train_data, f, indent=2)
    with open(f"{output_dir}/valid.json", 'w') as f:
        json.dump(val_data, f, indent=2)
    with open(f"{output_dir}/test.json", 'w') as f:
        json.dump(test_data, f, indent=2)

    # Create smaller test set for quick evaluation
    with open(f"{output_dir}/test_1000.json", 'w') as f:
        json.dump(test_data[:1000], f, indent=2)

    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    return len(train_data), len(val_data), len(test_data)

def convert_for_sdpo(data, output_dir):
    """Convert data to S-DPO JSON format."""
    print("\n=== Converting for S-DPO ===")
    os.makedirs(output_dir, exist_ok=True)

    item_names = {int(k): v for k, v in data['item_names'].items()}
    all_item_ids = list(item_names.keys())

    train_data = []
    val_data = []
    test_data = []

    all_users = data['train_users']
    random.shuffle(all_users)

    # Split
    n = len(all_users)
    train_users = all_users[:int(n * 0.8)]
    val_users = all_users[int(n * 0.8):int(n * 0.9)]
    test_users = all_users[int(n * 0.9):]

    def create_sample(user, item_names, all_item_ids, num_candidates=20):
        seq = user['sequence']
        if len(seq) < 3:
            return None

        history = seq[:-1]
        target = seq[-1]

        # Get item names for history
        history_names = [item_names.get(i, f"item_{i}") for i in history[-10:]]
        target_name = item_names.get(target, f"item_{target}")

        # Create candidate list with target and random negatives
        candidates = [target_name]
        neg_ids = [i for i in all_item_ids if i != target and i not in history]
        random.shuffle(neg_ids)

        for neg_id in neg_ids[:num_candidates - 1]:
            candidates.append(item_names.get(neg_id, f"item_{neg_id}"))

        random.shuffle(candidates)

        return {
            "historyList": "::".join(history_names),
            "itemList": candidates,
            "trueSelection": target_name
        }

    for user in train_users:
        sample = create_sample(user, item_names, all_item_ids)
        if sample:
            train_data.append(sample)

    for user in val_users:
        sample = create_sample(user, item_names, all_item_ids)
        if sample:
            val_data.append(sample)

    for user in test_users:
        sample = create_sample(user, item_names, all_item_ids)
        if sample:
            test_data.append(sample)

    # Save
    with open(f"{output_dir}/beauty-train.json", 'w') as f:
        json.dump(train_data, f, indent=2)
    with open(f"{output_dir}/beauty-val.json", 'w') as f:
        json.dump(val_data, f, indent=2)
    with open(f"{output_dir}/beauty-test.json", 'w') as f:
        json.dump(test_data, f, indent=2)

    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    return len(train_data), len(val_data), len(test_data)

def convert_for_lcrec(data, output_dir):
    """Convert data to LC-Rec format (similar to their processed format)."""
    print("\n=== Converting for LCRec ===")
    os.makedirs(output_dir, exist_ok=True)

    item_names = {int(k): v for k, v in data['item_names'].items()}

    # Create item index mapping
    item_to_idx = {item_id: idx for idx, item_id in enumerate(item_names.keys())}

    train_data = []
    test_data = []

    all_users = data['train_users']

    for user in all_users:
        seq = user['sequence']
        if len(seq) < 3:
            continue

        # Use last item as test, second to last as validation target
        history = seq[:-1]
        target = seq[-1]

        history_names = [item_names.get(i, f"item_{i}") for i in history[-10:]]
        target_name = item_names.get(target, f"item_{target}")
        target_idx = item_to_idx.get(target, 0)

        sample = {
            "user_id": user['user_id'],
            "history": history_names,
            "history_ids": [item_to_idx.get(i, 0) for i in history[-10:]],
            "target": target_name,
            "target_id": target_idx
        }

        if random.random() < 0.1:
            test_data.append(sample)
        else:
            train_data.append(sample)

    # Save
    with open(f"{output_dir}/train.json", 'w') as f:
        json.dump(train_data, f, indent=2)
    with open(f"{output_dir}/test.json", 'w') as f:
        json.dump(test_data, f, indent=2)

    # Save item mapping
    with open(f"{output_dir}/item_mapping.json", 'w') as f:
        json.dump({
            "item_to_idx": {str(k): v for k, v in item_to_idx.items()},
            "idx_to_name": {str(v): item_names[k] for k, v in item_to_idx.items()}
        }, f, indent=2)

    print(f"  Train: {len(train_data)}, Test: {len(test_data)}")
    print(f"  Total items: {len(item_names)}")
    return len(train_data), len(test_data)

def main():
    print("Loading unified data...")
    data = load_unified_data()
    print(f"  Train users: {len(data['train_users'])}")
    print(f"  Test users: {len(data['test_users'])}")
    print(f"  Items: {len(data['item_names'])}")

    # Convert for each model
    convert_for_hstu(data, "HSTU/tmp/amzn_beauty")
    convert_for_bigrec(data, "BIGRec/data/beauty")
    convert_for_sdpo(data, "S-DPO/sample_data/beauty-sft-cans20")
    convert_for_lcrec(data, "LCRec/data/Beauty")

    print("\n=== Conversion Complete ===")
    print("Data prepared for all models!")

if __name__ == "__main__":
    random.seed(42)
    main()
