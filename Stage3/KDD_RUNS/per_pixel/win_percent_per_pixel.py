import os
import torch
import pandas as pd
from glob import glob
from datetime import datetime, timedelta
from tqdm import tqdm

pressure_levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

def load_sorted_pt_files(path):
    files = glob(os.path.join(path, "*.pt"))
    files.sort(key=lambda x: int(os.path.basename(x).split(".")[0]))
    return files

# binary those who win (have smaller RMSE)
def compute_win_mask(exp, base):
    # exp, base: (h, w)
    return (exp < base).float()  # 1 = win


def compare_per_pixel(exp_name, exp_path, base_path, test_batch_size):
    
    # load and sort all the pt files name that have per pixel RMSE output
    exp_files = load_sorted_pt_files(exp_path)
    base_files = load_sorted_pt_files(base_path)
    assert len(exp_files) == len(base_files)

    start_time = datetime(2024, 1, 1, 0, 0)
    records = []
    win_sum_per_pixel = {}  # {var: tensor(h,w)}
    win_sum_per_variable = {}  # {var: tensor(h,w)}
    total_samples = 0


    for file_idx, (ef, bf) in tqdm(enumerate(zip(exp_files, base_files)), total=len(exp_files), bar_format="{l_bar}{bar:30}{r_bar}"):
        

        exp_data = torch.load(ef)
        base_data = torch.load(bf)

        exp_rmse = exp_data["my_rmse"]
        base_rmse = base_data["my_rmse"]

        b = exp_data["my_rmse"]["surf_vars"]["2t"].shape[0]
        total_samples += b


        # ===== surf_vars =====
        for var in exp_rmse["surf_vars"]:
            exp_tensor = exp_rmse["surf_vars"][var]  # (b,h,w)
            base_tensor = base_rmse["surf_vars"][var]

            b = exp_tensor.shape[0]

            for i in range(b):
                exp_map = exp_tensor[i]
                base_map = base_tensor[i]

                win_mask = compute_win_mask(exp_map, base_map)

                percent = win_mask.mean().item()

                

                # this sample time
                hour_offset = file_idx * test_batch_size + i
                date = start_time + timedelta(hours=hour_offset)

                # print(f"date = {date}")
                # print(f"var = {var}")
                # print(f"percent = {percent}")

                records.append({
                    "date": date,
                    "variable": var,
                    "percent": percent
                })

                # accumulate per pixel
                if var not in win_sum_per_pixel:
                    win_sum_per_pixel[var] = torch.zeros_like(win_mask)

                win_sum_per_pixel[var] += win_mask # h, w

                # accumulate per pixel
                if var not in win_sum_per_variable:
                    win_sum_per_variable[var] = 0

                win_sum_per_variable[var] += percent
            

        # ===== atmos_vars =====
        for var in exp_rmse["atmos_vars"]:
            exp_tensor = exp_rmse["atmos_vars"][var]  # (b,c,h,w)
            base_tensor = base_rmse["atmos_vars"][var]


            b, c = exp_tensor.shape[:2]
            # print(f"b, c = {b}, {c}")

            for i in range(b):
                for ch in range(c):
                    exp_map = exp_tensor[i, ch]
                    base_map = base_tensor[i, ch]

                    win_mask = compute_win_mask(exp_map, base_map)
                    percent = win_mask.mean().item()

                    hour_offset = file_idx * test_batch_size + i
                    date = start_time + timedelta(hours=hour_offset)

                    # print(f"date = {date}")
                    # print(f"{var}_{pressure_levels[ch]}")
                    # print(f"percent = {percent}")


                    records.append({
                        "date": date,
                        "variable": f"{var}_{pressure_levels[ch]}",
                        "percent": percent
                    })

                    key = f"{var}_{pressure_levels[ch]}"

                    if key not in win_sum_per_pixel:
                        win_sum_per_pixel[key] = torch.zeros_like(win_mask)

                    win_sum_per_pixel[key] += win_mask


                    # accumulate per pixel
                    if var not in win_sum_per_variable:
                        win_sum_per_variable[var] = 0

                    win_sum_per_variable[var] += percent



    print(f"total_samples = {total_samples}")

    # ===== per-pixel average =====
    win_percent_per_pixel = {
        k: (v / total_samples) for k, v in win_sum_per_pixel.items()
    }


    # ===== per-pixel average =====
    win_percent_per_variable = {
        k: (v / total_samples) for k, v in win_sum_per_variable.items()
    }



    # ===== save per date and per variable excel =====
    df = pd.DataFrame(records)
    df.to_excel(f"{exp_name}_per_pixel_date_variable.xlsx", index=False)


    # pixel summary
    pixel_summary = []
    for k, v in win_percent_per_pixel.items():

        print(f"v.shape = {v.shape}")

        pixel_summary.append({
            "exp_name": exp_name,
            "variable": k,
            "win_percent_mean": v.mean().item()
        })

        # average and %

    df2 = pd.DataFrame(pixel_summary)
    df2.to_excel(f"{exp_name}_per_pixel.xlsx", index=False)

    # pixel summary
    variable_summary = []
    for k, v in win_percent_per_variable.items():

        variable_summary.append({
            "exp_name": exp_name,
            "variable": k,
            "win_percent_mean": v
        })

        # % and average

    df3 = pd.DataFrame(variable_summary)
    df3.to_excel(f"{exp_name}_per_variable.xlsx", index=False)


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--exp_model_output_path", type=str, required=True)
    parser.add_argument("--baseline_model_output_path", type=str, required=True)
    parser.add_argument("--test_batch_size", type=int, required=True)

    args = parser.parse_args()

    compare_per_pixel(
        args.exp_name,
        args.exp_model_output_path,
        args.baseline_model_output_path,
        args.test_batch_size
    )