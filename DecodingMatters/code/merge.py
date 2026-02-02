import fire
import pandas as pd
import json
from tqdm import tqdm

def merge(input_path, output_path, num_splits=2):
    data = []
    num_splits = int(num_splits)
    for i in tqdm(range(num_splits)):
        with open(f'{input_path}/{i}.json', 'r') as f:
            data.extend(json.load(f))
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == '__main__':
    fire.Fire(merge)
