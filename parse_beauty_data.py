#!/usr/bin/env python3
"""Parse Amazon Beauty tfrecord data into unified format for all models."""

import gzip
import json
import os
import random
from collections import defaultdict
from glob import glob
import tensorflow as tf

def parse_tfrecord_file(filepath):
    """Parse a single tfrecord.gz file."""
    records = []

    with gzip.open(filepath, 'rb') as f:
        raw_data = f.read()

    # Write to temp file
    temp_path = '/tmp/temp_parse.tfrecord'
    with open(temp_path, 'wb') as f:
        f.write(raw_data)

    dataset = tf.data.TFRecordDataset(temp_path)
    for raw_record in dataset:
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())

        record = {}
        for key, value in example.features.feature.items():
            if value.HasField('int64_list'):
                record[key] = list(value.int64_list.value)
            elif value.HasField('float_list'):
                record[key] = list(value.float_list.value)
            elif value.HasField('bytes_list'):
                record[key] = [v.decode('utf-8', errors='ignore') for v in value.bytes_list.value]
        records.append(record)

    os.remove(temp_path)
    return records

def parse_item_text(text):
    """Parse item text to extract title and other info."""
    # Format: "Title: XXX; Brand: YYY; Categories: [...]; Price: ZZZ; "
    info = {}
    parts = text.split('; ')
    for part in parts:
        if part.startswith('Title:'):
            info['title'] = part[7:].strip()
        elif part.startswith('Brand:'):
            info['brand'] = part[7:].strip()
        elif part.startswith('Categories:'):
            try:
                cats = part[12:].strip()
                info['categories'] = eval(cats) if cats.startswith('[') else [cats]
            except:
                info['categories'] = []
        elif part.startswith('Price:'):
            try:
                info['price'] = float(part[7:].strip())
            except:
                info['price'] = 0.0
    return info

def main():
    base_path = "/workspace/paper_reproductions/amazon_data/beauty"
    output_path = "/workspace/paper_reproductions/amazon_beauty_processed"
    os.makedirs(output_path, exist_ok=True)

    # Parse item catalog from items folder
    print("Parsing item catalog...")
    item_files = sorted(glob(f"{base_path}/items/*.tfrecord.gz"))
    all_items = {}
    item_id = 0

    for item_file in item_files:
        print(f"  Processing {os.path.basename(item_file)}...")
        records = parse_tfrecord_file(item_file)
        for record in records:
            if 'text' in record and len(record['text']) > 0:
                for text in record['text']:
                    info = parse_item_text(text)
                    if 'title' in info:
                        all_items[item_id] = info
                        item_id += 1

    print(f"Total items in catalog: {len(all_items)}")

    # Parse training data
    print("\nParsing training data...")
    train_files = sorted(glob(f"{base_path}/training/*.tfrecord.gz"))
    train_users = []

    for i, train_file in enumerate(train_files):
        if i % 20 == 0:
            print(f"  Processing training file {i+1}/{len(train_files)}...")
        records = parse_tfrecord_file(train_file)
        for record in records:
            user_data = {
                'user_id': record.get('user_id', [0])[0],
                'sequence': record.get('sequence_data', []),
                'texts': record.get('text', [])
            }
            if len(user_data['sequence']) >= 3:  # Need at least 3 items
                train_users.append(user_data)

    print(f"Total training users: {len(train_users)}")

    # Parse test data
    print("\nParsing test data...")
    test_files = sorted(glob(f"{base_path}/testing/*.tfrecord.gz"))
    test_users = []

    for i, test_file in enumerate(test_files):
        if i % 20 == 0:
            print(f"  Processing test file {i+1}/{len(test_files)}...")
        records = parse_tfrecord_file(test_file)
        for record in records:
            user_data = {
                'user_id': record.get('user_id', [0])[0],
                'sequence': record.get('sequence_data', []),
                'texts': record.get('text', [])
            }
            if len(user_data['sequence']) >= 3:
                test_users.append(user_data)

    print(f"Total test users: {len(test_users)}")

    # Build item name mapping from user sequences
    print("\nBuilding item name mapping...")
    item_names = {}
    for user in train_users + test_users:
        for idx, item_id in enumerate(user['sequence']):
            if item_id not in item_names and idx < len(user['texts']):
                info = parse_item_text(user['texts'][idx])
                if 'title' in info:
                    item_names[item_id] = info['title']

    print(f"Total unique items with names: {len(item_names)}")

    # Save unified data
    unified_data = {
        'item_names': item_names,
        'train_users': train_users,
        'test_users': test_users
    }

    with open(f"{output_path}/unified_data.json", 'w') as f:
        json.dump(unified_data, f)

    # Save item names separately for easy access
    with open(f"{output_path}/item_names.json", 'w') as f:
        json.dump(item_names, f, indent=2)

    print(f"\nData saved to {output_path}/")
    print(f"  - unified_data.json")
    print(f"  - item_names.json")

    # Print statistics
    train_seq_lens = [len(u['sequence']) for u in train_users]
    test_seq_lens = [len(u['sequence']) for u in test_users]
    print(f"\nStatistics:")
    print(f"  Train users: {len(train_users)}")
    print(f"  Test users: {len(test_users)}")
    print(f"  Train avg seq length: {sum(train_seq_lens)/len(train_seq_lens):.1f}")
    print(f"  Test avg seq length: {sum(test_seq_lens)/len(test_seq_lens):.1f}")
    print(f"  Unique items: {len(item_names)}")

if __name__ == "__main__":
    main()
