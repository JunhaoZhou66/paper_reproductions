#!/usr/bin/env python3
"""
Evaluate DecodingMatters model on Amazon Beauty dataset.
Simplified evaluation script that computes HR@K and NDCG@K.
"""

import os
import json
import math
import torch
import pandas as pd
from tqdm import tqdm
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

device = "cuda" if torch.cuda.is_available() else "cpu"


class Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = self.tokenizer.eos_token_id

    def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
        assert type(s) is str
        t = self.tokenizer.encode(s)
        while t and t[0] == self.bos_id:
            t = t[1:]
        while t and t[-1] == self.eos_id:
            t = t[:-1]
        if bos and self.bos_id is not None:
            t = [self.bos_id] + t
        if eos and self.eos_id is not None:
            t = t + [self.eos_id]
        return t


def get_hash(x):
    x = [str(_) for _ in x]
    return '-'.join(x)


def main(
    model_path: str = "./output_dir/Beauty",
    test_file: str = "./data/Amazon/test/Beauty_5_2017-10-2018-11.csv",
    info_file: str = "./data/Amazon/info/Beauty_5_2017-10-2018-11.txt",
    output_file: str = "./output_dir/Beauty/results.json",
    num_samples: int = 500,
    num_beams: int = 10,
    category: str = "beauty products",
):
    print(f"Evaluating model: {model_path}")
    print(f"Test file: {test_file}")
    print(f"Num samples: {num_samples}")

    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "left"
    model.to(device)
    model.eval()

    # Load item info
    print("Loading item info...")
    with open(info_file, 'r') as f:
        info = f.readlines()
        item_names = [line.split('\t')[0].strip() for line in info]

    # Build prefix trie for constrained decoding
    info_prefixes = ["\"" + name + "\"\n" for name in item_names]
    info_with_response = [f"### Response:\n{p}" for p in info_prefixes]

    prefixID = [tokenizer(p).input_ids for p in info_with_response]

    hash_dict = dict()
    for index, ID in enumerate(prefixID):
        ID.append(tokenizer.eos_token_id)
        for i in range(4, len(ID)):
            if i == 4:
                hash_number = get_hash(ID[:i])
            else:
                hash_number = get_hash(ID[4:i])
            if hash_number not in hash_dict:
                hash_dict[hash_number] = set()
            hash_dict[hash_number].add(ID[i])
        hash_number = get_hash(ID[4:])

    for key in hash_dict.keys():
        hash_dict[key] = list(hash_dict[key])

    def prefix_allowed_tokens_fn(batch_id, input_ids):
        hash_number = get_hash(input_ids.tolist())
        if hash_number in hash_dict:
            return hash_dict[hash_number]
        return []

    # Load test data
    print("Loading test data...")
    test_data = pd.read_csv(test_file)
    if num_samples > 0 and num_samples < len(test_data):
        test_data = test_data.head(num_samples)

    tok = Tokenizer(tokenizer)

    instruction = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Given a list of {category} the user recently enjoy, please write a new {category} that the user may bought
"""

    # Prepare test samples
    results = []
    correct_1, correct_5, correct_10 = 0, 0, 0
    ndcg_5, ndcg_10 = 0.0, 0.0

    print(f"Evaluating {len(test_data)} samples...")
    for idx in tqdm(range(len(test_data))):
        row = test_data.iloc[idx].copy()
        row['history_item_title'] = eval(row['history_item_title'])

        history = ""
        for i, item in enumerate(row['history_item_title']):
            if i == 0:
                history += "\"" + item + "\""
            else:
                history += ", \"" + item + "\""

        target_item = str(row['item_title'])

        prompt = instruction + f"""### User Input:
The user has played the following {category}s before: {history}

### Response:
"""
        tokens = tok.encode(prompt, bos=True, eos=False)

        # Generate
        generation_config = GenerationConfig(
            num_beams=num_beams,
            num_return_sequences=num_beams,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=64,
        )

        with torch.no_grad():
            input_ids = torch.tensor([tokens]).to(device)
            generation_output = model.generate(
                input_ids,
                generation_config=generation_config,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            )

        # Decode predictions
        predictions = []
        for seq in generation_output:
            output_text = tokenizer.decode(seq[len(tokens):], skip_special_tokens=True)
            pred = output_text.split("Response:")[-1].strip().strip('"').strip()
            predictions.append(pred)

        # Calculate metrics
        rank = -1
        for i, pred in enumerate(predictions[:10]):
            if pred == target_item:
                rank = i
                break

        if rank == 0:
            correct_1 += 1
        if rank >= 0 and rank < 5:
            correct_5 += 1
            ndcg_5 += 1.0 / math.log2(rank + 2)
        if rank >= 0 and rank < 10:
            correct_10 += 1
            ndcg_10 += 1.0 / math.log2(rank + 2)

        results.append({
            "input": history,
            "target": target_item,
            "predictions": predictions[:10],
            "rank": rank if rank >= 0 else -1
        })

    # Calculate final metrics
    n = len(test_data)
    hr_1 = correct_1 / n
    hr_5 = correct_5 / n
    hr_10 = correct_10 / n
    ndcg_5_norm = ndcg_5 / n
    ndcg_10_norm = ndcg_10 / n

    print("\n" + "=" * 50)
    print("Evaluation Results:")
    print("=" * 50)
    print(f"HR@1:   {hr_1:.4f} ({hr_1*100:.2f}%)")
    print(f"HR@5:   {hr_5:.4f} ({hr_5*100:.2f}%)")
    print(f"HR@10:  {hr_10:.4f} ({hr_10*100:.2f}%)")
    print(f"NDCG@5: {ndcg_5_norm:.4f} ({ndcg_5_norm*100:.2f}%)")
    print(f"NDCG@10:{ndcg_10_norm:.4f} ({ndcg_10_norm*100:.2f}%)")
    print("=" * 50)

    # Save results
    final_results = {
        "metrics": {
            "HR@1": hr_1,
            "HR@5": hr_5,
            "HR@10": hr_10,
            "NDCG@5": ndcg_5_norm,
            "NDCG@10": ndcg_10_norm,
        },
        "num_samples": n,
        "model_path": model_path,
        "samples": results[:50]  # Save first 50 for inspection
    }

    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\nResults saved to: {output_file}")

    return final_results


if __name__ == "__main__":
    import fire
    fire.Fire(main)
