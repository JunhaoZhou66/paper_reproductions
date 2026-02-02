#!/usr/bin/env python3
"""
Train DecodingMatters model on Amazon Beauty dataset.
Based on the original train.py but adapted for standalone execution.
"""

import os
import sys
import math
import torch
import transformers
from dataclasses import dataclass
from functools import partial
from typing import List
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback
from torch.optim.lr_scheduler import LambdaLR

# Tokenizer wrapper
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

    def decode(self, t: List[int]) -> str:
        return self.tokenizer.decode(t)


class D3Dataset(Dataset):
    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", K=4):
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = Tokenizer(tokenizer)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.K = K
        self.instructs = [
            f"Given a list of {category} the user recently enjoy, please write a new {category} that the user may bought",
        ]
        self.get_inputs()

    def __len__(self):
        return len(self.data)

    def generate_prompt(self, data_point):
        return f"""### User Input:
{data_point["input"]}

### Response:
{data_point["output"]}"""

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title'])
        history = ""
        for i in range(L):
            if i == 0:
                history += "\"" + row['history_item_title'][i] + "\""
            else:
                history += ", \"" + row['history_item_title'][i] + "\""
        target_item = str(row['item_title'])
        target_item = "\"" + target_item + "\""
        return {
            "input": f"The user has played the following {self.category}s before: {history}",
            "output": target_item + '\n'
        }

    def pre(self, idx):
        instruction = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{self.instructs[0]}
"""
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''

        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)

        attention_mask = [1] * len(tokens)

        if self.test:
            return {
                "input_ids": tokens,
                "attention_mask": attention_mask,
            }

        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]

        return {
            "input_ids": tokens[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }

    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data)), desc="Processing data"):
            inputs.append(self.pre(i))
        self.inputs = inputs

    def __getitem__(self, idx):
        return self.inputs[idx]


def train(
    base_model: str = "Qwen/Qwen2-0.5B",
    train_file: str = "./data/Amazon/train/Beauty_5_2017-10-2018-11.csv",
    eval_file: str = "./data/Amazon/valid/Beauty_5_2017-10-2018-11.csv",
    output_dir: str = "./output_dir/Beauty",
    batch_size: int = 64,
    micro_batch_size: int = 4,
    num_epochs: int = 3,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    category: str = "beauty products",
    local_rank: int = -1,
):
    print(f"Training DecodingMatters on Beauty dataset")
    print(f"Base model: {base_model}")
    print(f"Output dir: {output_dir}")

    gradient_accumulation_steps = batch_size // micro_batch_size

    os.environ["WANDB_DISABLED"] = "true"

    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load data
    print("Loading training data...")
    train_data = D3Dataset(
        train_file=train_file,
        tokenizer=tokenizer,
        max_len=cutoff_len,
        category=category,
    )
    print("Loading validation data...")
    val_data = D3Dataset(
        train_file=eval_file,
        tokenizer=tokenizer,
        max_len=cutoff_len,
        category=category,
    )

    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")

    # Convert to HF dataset format
    from datasets import Dataset as HFDataset
    hf_train_dataset = HFDataset.from_dict({
        k: [v[k] for v in train_data.inputs] for k in train_data.inputs[0].keys()
    })
    hf_val_dataset = HFDataset.from_dict({
        k: [v[k] for v in val_data.inputs] for k in val_data.inputs[0].keys()
    })

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Setup trainer
    trainer = transformers.Trainer(
        model=model,
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=10,
            optim="adamw_torch",
            eval_strategy="epoch",
            save_strategy="epoch",
            output_dir=output_dir,
            save_total_limit=1,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False,
            report_to=None,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )

    model.config.use_cache = False

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Training complete! Model saved to {output_dir}")


if __name__ == "__main__":
    import fire
    fire.Fire(train)
