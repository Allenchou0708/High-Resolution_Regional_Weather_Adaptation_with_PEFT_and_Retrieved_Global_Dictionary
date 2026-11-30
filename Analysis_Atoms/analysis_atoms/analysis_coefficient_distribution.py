import os
import torch
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm

# ===== Parameter =====
parser = argparse.ArgumentParser()
parser.add_argument("--atoms_amount", type=int, required=True)
parser.add_argument("--top_k_atoms", type=int, required=True)
parser.add_argument("--coefficient_data_path", type=str, required=True)
parser.add_argument("--save_path", type=str, required=True)
args = parser.parse_args()
atoms_amount = args.atoms_amount
coefficient_data_path = args.coefficient_data_path
topk = args.top_k_atoms


# Initialization
sum_distribution = torch.zeros(atoms_amount)
total_count = 0


# ===== read coefficient_distribution files =====
file_list = sorted(os.listdir(coefficient_data_path))

for fname in tqdm(file_list):
    if not fname.endswith(".pt"):
        continue

    path = os.path.join(coefficient_data_path, fname)

    probs = torch.load(path, map_location="cpu")  # shape: (b, h, w, 4096)

    # assert correct condition
    assert probs.shape[-1] == atoms_amount, f"file # of atoms = {probs.shape[-1]}, you indicate # of atoms = {atoms_amount}"

    probs = probs.reshape(-1, atoms_amount)  # (N_i, 4096)

    sum_distribution += probs.sum(dim=0)
    total_count += probs.shape[0]

    # print(f"{fname}: +{probs.shape[0]} samples")

# ===== Average =====
mean_distribution = sum_distribution / total_count

# print("Total samples:", total_count)
print("Sum of mean_distribution:", mean_distribution.sum().item())

# ===== Draw =====
top_values = mean_distribution[:topk]

top_values = top_values.clamp(min=1e-12)

plt.figure()
plt.bar(range(topk), top_values.numpy())
plt.xlabel("Rank Atoms (sorted)")
plt.ylabel("Probability")
plt.yscale("log")  # 🔥 關鍵
plt.title("Top-50 Mean Distribution")

entropy_setting = coefficient_data_path.split("/")[-2]

save_dir = f"{args.save_path}/analysis_atoms_log/atoms_distribution/{entropy_setting}"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(f"{save_dir}/top50_mean_distribution.png", dpi=300, bbox_inches="tight")
plt.show()