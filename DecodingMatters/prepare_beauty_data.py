#!/usr/bin/env python3
"""
Prepare Amazon Beauty data for DecodingMatters training.
Converts BIGRec format to DecodingMatters format.
"""

import json
import csv
import os
from collections import defaultdict

def main():
    # Load BIGRec data
    print("Loading BIGRec data...")
    with open('/workspace/paper_reproductions/BIGRec/data/beauty/train.json') as f:
        train_data = json.load(f)
    with open('/workspace/paper_reproductions/BIGRec/data/beauty/valid.json') as f:
        valid_data = json.load(f)
    with open('/workspace/paper_reproductions/BIGRec/data/beauty/test.json') as f:
        test_data = json.load(f)

    # Build item name to ID mapping
    print("Building item mapping...")
    all_items = set()
    for data in [train_data, valid_data, test_data]:
        for sample in data:
            for item in sample['history']:
                all_items.add(item)
            all_items.add(sample['target'])

    all_items = sorted(list(all_items))
    item_to_id = {item: idx for idx, item in enumerate(all_items)}

    print(f"Total unique items: {len(all_items)}")

    # Create output directories
    os.makedirs('./data/Amazon/train', exist_ok=True)
    os.makedirs('./data/Amazon/valid', exist_ok=True)
    os.makedirs('./data/Amazon/test', exist_ok=True)
    os.makedirs('./data/Amazon/info', exist_ok=True)

    # Write info file (item names and IDs)
    info_file = './data/Amazon/info/Beauty_5_2017-10-2018-11.txt'
    print(f"Writing info file: {info_file}")
    with open(info_file, 'w') as f:
        for item in all_items:
            item_id = item_to_id[item]
            f.write(f"{item}\t{item_id}\n")

    # Convert data to DecodingMatters format
    def convert_data(data, output_file):
        print(f"Converting to: {output_file}")
        rows = []
        for idx, sample in enumerate(data):
            history_items = sample['history']
            target_item = sample['target']

            # Use dummy user_id (idx), asin, timestamps, ratings
            user_id = f"user_{idx}"
            history_item_ids = [item_to_id[item] for item in history_items]
            target_item_id = item_to_id[target_item]

            # Dummy asins (use item names)
            history_asins = history_items
            target_asin = target_item

            # Dummy ratings (all 5.0) and timestamps
            history_ratings = [5.0] * len(history_items)
            target_rating = 5.0
            history_timestamps = list(range(len(history_items)))
            target_timestamp = len(history_items)

            rows.append([
                user_id,
                str(history_asins),
                target_asin,
                str(history_item_ids),
                target_item_id,
                str(history_items),
                target_item,
                str(history_ratings),
                target_rating,
                str(history_timestamps),
                target_timestamp
            ])

        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['user_id', 'item_asins', 'item_asin', 'history_item_id', 'item_id',
                           'history_item_title', 'item_title', 'history_rating', 'rating',
                           'history_timestamp', 'timestamp'])
            writer.writerows(rows)

        print(f"  Written {len(rows)} samples")
        return len(rows)

    # Convert all splits
    convert_data(train_data, './data/Amazon/train/Beauty_5_2017-10-2018-11.csv')
    convert_data(valid_data, './data/Amazon/valid/Beauty_5_2017-10-2018-11.csv')
    convert_data(test_data, './data/Amazon/test/Beauty_5_2017-10-2018-11.csv')

    print("\nData preparation complete!")
    print(f"Train file: ./data/Amazon/train/Beauty_5_2017-10-2018-11.csv")
    print(f"Valid file: ./data/Amazon/valid/Beauty_5_2017-10-2018-11.csv")
    print(f"Test file: ./data/Amazon/test/Beauty_5_2017-10-2018-11.csv")
    print(f"Info file: {info_file}")

if __name__ == '__main__':
    main()
