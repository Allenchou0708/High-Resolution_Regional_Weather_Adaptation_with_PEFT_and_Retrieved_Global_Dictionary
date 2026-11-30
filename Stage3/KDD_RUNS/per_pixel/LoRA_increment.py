import os
import torch
import pandas as pd
from glob import glob
from tqdm import tqdm

def load_sorted_files(path):
    files = glob(os.path.join(path, "*.pt"))
    files.sort(key=lambda x: int(os.path.basename(x).split(".")[0]))
    return files


def parse_increment(x):
    """
    "3%" -> 0.03
    "2t" -> 0.02 (if typo format exists)
    """
    x = str(x).strip()

    if "%" in x:
        return float(x.replace("%", "")) / 100.0
    else:
        # fallback: assume number
        return float(x)


def build_increment_map(csv_path):
    df = pd.read_csv(csv_path)

    inc_map = {}
    for _, row in df.iterrows():
        var = row.iloc[0]
        inc = parse_increment(row.iloc[1])
        inc_map[var] = 1.0 + inc   # IMPORTANT: +1

    return inc_map


def adjust_tensor_dict(var_dict, inc_map):
    """
    var_dict: {var: tensor}
    """
    new_dict = {}

    for var, tensor in var_dict.items():
        scale = inc_map.get(var, 1.0)
        new_dict[var] = tensor * scale

    return new_dict


def process(original_output_path, adjust_output_path, incremental_csv_path):

    os.makedirs(adjust_output_path, exist_ok=True)

    files = load_sorted_files(original_output_path)

    inc_map = build_increment_map(incremental_csv_path)

    for f in tqdm(files):

        data = torch.load(f)

        my_rmse = data["my_rmse"]

        # ===== surf =====
        my_rmse["surf_vars"] = adjust_tensor_dict(
            my_rmse["surf_vars"],
            inc_map
        )

        # ===== atmos =====
        my_rmse["atmos_vars"] = adjust_tensor_dict(
            my_rmse["atmos_vars"],
            inc_map
        )

        data["my_rmse"] = my_rmse

        # save with same filename
        filename = os.path.basename(f)
        save_path = os.path.join(adjust_output_path, filename)

        torch.save(data, save_path)


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--original_output_path", type=str, required=True)
    parser.add_argument("--adjust_output_path", type=str, required=True)
    parser.add_argument("--incremental_csv_path", type=str, required=True)

    args = parser.parse_args()

    process(
        args.original_output_path,
        args.adjust_output_path,
        args.incremental_csv_path
    )