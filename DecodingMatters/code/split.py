import fire
import os
import pandas as pd

def split(input_path, output_path, num_splits=2):
    df = pd.read_csv(input_path)
    # df = df.sample(frac=1).reset_index(drop=True)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    df_len = len(df)
    num_splits = int(num_splits)
    for i in range(num_splits):
        start = i * df_len // num_splits
        end = (i+1) * df_len // num_splits
        df[start:end].to_csv(f'{output_path}/{i}.csv', index=True)

if __name__ == '__main__':
    fire.Fire(split)
