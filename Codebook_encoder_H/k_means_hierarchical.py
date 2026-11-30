import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime, timedelta
import gc
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
import pickle
import random
from pathlib import Path
import dataclasses
from aurora import rollout
from aurora.model.aurora import Aurora, AuroraSmall
from aurora.batch import Batch, Metadata
from dataset import Raw_ERA5, Global_ERA5, Global_ERA5_month
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Import AuroraVQ model
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    from aurora.hierarchical_softvq_adapter import HierarchicalSoftVQAdapter
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    HierarchicalSoftVQAdapter = None
    VQ_AVAILABLE = False

gc.collect()
torch.cuda.empty_cache()

def _set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def main():
    _set_seed()

    if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
        raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")

    root_dir = "/scratch3/13level_global"
    leadtime = 6
    rollout_step = 1
    t_reg = "2021-12month"

    dir_name = f"kmeans_hierarchical_{t_reg}"
    print(f"Output directory: {dir_name}")
    if not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)

    train_dataset = Global_ERA5(split='train', root=root_dir, leadtime=leadtime, step=rollout_step)

    # Dataloader
    num_workers = 8
    try:
        import torch.utils.data as tud
        torch.multiprocessing.set_start_method('forkserver', force=True)
        tud.set_sharing_strategy('file_system')
    except Exception:
        pass
    cpu_cnt = os.cpu_count() or 4
    optim_workers = max(0, min(num_workers, max(1, cpu_cnt - 2)))
    use_persistent = bool(optim_workers > 0)
    prefetch = 1 if optim_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        pin_memory=True,
        num_workers=optim_workers,
        worker_init_fn=worker_init_fn,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
        drop_last=True,
        multiprocessing_context='forkserver' if optim_workers > 0 else None,
    )

    vars = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    k = 4096
    batch_size = 4096

    print(f"\n=== Processing hierarchical k-means for k={k} ===")

    model = AuroraSmallWithVQ(
        codebook_size=k,
        vq_sigma=0.25,
        use_lora=False,
        autocast=True,
    )
    model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False)
    model = model.to(device)
    model.eval()

    e_dim = model.encoder.embed_dim
    hierarchical_adapter = HierarchicalSoftVQAdapter(
        n_e=k,
        e_dim=e_dim,
        tau=0.25,
        l2_norm=True,
        show_usage=False,
        chunk_size_tokens=1024,
    ).to(device)
    hierarchical_adapter.eval()

    # 14 levels
    level_names = ['surface', '1000', '925', '850', '700', '600', '500',
                   '400', '300', '250', '200', '150', '100', '50']

    # MiniBatchKMeans
    mb_kmeans_dict = {}
    prev_centroids_dict = {}
    converged_dict = {}
    # 累積 tokens 的緩衝區（用於處理樣本數不足的情況）
    tokens_buffer = {level_name: [] for level_name in level_names}

    for level_name in level_names:
        mb_kmeans_dict[level_name] = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            max_iter=10000,
            n_init=5,
            random_state=42,
            verbose=1
        )
        prev_centroids_dict[level_name] = None
        converged_dict[level_name] = False

    passes = 20
    tolerance = 1e-3

    for epoch in range(passes):
        print(f"\n=== Training epoch {epoch+1}/{passes} ===")

        all_converged = all(converged_dict.values())
        if all_converged:
            print("Done")
            break

        for train_input, train_labels in tqdm(train_loader, desc=f"Extracting encoder output (epoch {epoch+1})", leave=False, ncols=100):
            current_times = [datetime.strptime(t, '%Y%m%d%H') for t in train_input["time"]]
            static_vars = {k: train_input["static_vars"][k][0] for k in vars["static_vars"]}
            lat = train_input["lat"][0]
            lon = train_input["lon"][0]
            atmos_levels = tuple(int(level) for level in train_input["atmos_levels"][0])

            input_batch = Batch(
                surf_vars=train_input["surf_vars"],
                static_vars=static_vars,
                atmos_vars=train_input["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=current_times,
                    atmos_levels=atmos_levels,
                )
            ).to(device)

            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float32):
                batch = input_batch.type(torch.float32)
                batch = batch.normalise(surf_stats=model.surf_stats)
                batch = batch.crop(patch_size=model.patch_size)
                batch = batch.to(device)
                B, T = next(iter(batch.surf_vars.values())).shape[:2]
                batch = dataclasses.replace(
                    batch,
                    static_vars={k: v[None, None].repeat(B, T, 1, 1) for k, v in batch.static_vars.items()},
                )

                lead_time_td = timedelta(hours=leadtime)

                # Extract encoder output
                latent_feat = model.encoder(batch, lead_time=lead_time_td)

                # 經過 pre_ln + pre_proj 投影（與訓練時一致）
                z_proj = hierarchical_adapter.pre_ln(latent_feat)
                z_proj = hierarchical_adapter.pre_proj(z_proj)

                # 如果使用 L2 normalization，需要對 z_proj 進行 normalize
                # 這樣 k-means 的結果會更接近實際量化時使用的空間
                if hierarchical_adapter.l2_norm:
                    z_proj = F.normalize(z_proj, p=2, dim=-1)

                # 分離 tokens by level
                separated_tokens, token_indices = hierarchical_adapter._separate_tokens_by_level(
                    z_proj, batch.metadata
                )

            # 為每個 level 的 tokens 進行 k-means
            for level_name, tokens in separated_tokens.items():
                if level_name not in mb_kmeans_dict or converged_dict[level_name]:
                    continue

                # Flatten tokens: (B, L_level, D) -> (B*L_level, D)
                tokens_flat = tokens.view(-1, tokens.shape[-1]).to('cpu').numpy()

                if len(tokens_flat) == 0:
                    continue

                # 累積 tokens 到緩衝區
                tokens_buffer[level_name].append(tokens_flat)

                # 計算累積的總 tokens 數
                total_tokens = sum(len(buf) for buf in tokens_buffer[level_name])

                # 只有當累積的 tokens >= k 時才進行 partial_fit
                # MiniBatchKMeans.partial_fit 要求 n_samples >= n_clusters
                if total_tokens >= k:
                    # 合併所有累積的 tokens
                    all_tokens = np.vstack(tokens_buffer[level_name])
                    tokens_buffer[level_name] = []  # 清空緩衝區

                    # Shuffle
                    perm = np.random.permutation(len(all_tokens))
                    tokens_shuffled = all_tokens[perm]

                    # Partial fit（確保每個 batch 至少有樣本）
                    for i in range(0, len(tokens_shuffled), batch_size):
                        batch_tokens = tokens_shuffled[i:i+batch_size]
                        if len(batch_tokens) > 0:
                            mb_kmeans_dict[level_name].partial_fit(batch_tokens)

                    # Check convergence（只有在進行了 partial_fit 後才檢查）
                    # cluster_centers_ 只有在第一次 partial_fit 後才會存在
                    if hasattr(mb_kmeans_dict[level_name], 'cluster_centers_'):
                        if prev_centroids_dict[level_name] is not None:
                            movement = np.linalg.norm(
                                (mb_kmeans_dict[level_name].cluster_centers_ - prev_centroids_dict[level_name]),
                                axis=1
                            ).mean()
                            if movement < tolerance:
                                converged_dict[level_name] = True
                                print(f"Level {level_name} converged (movement={movement:.6f})")

                        # 更新 prev_centroids（只有在 cluster_centers_ 存在時）
                        prev_centroids_dict[level_name] = mb_kmeans_dict[level_name].cluster_centers_.copy()

            del latent_feat, z_proj, separated_tokens, input_batch
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n=== Saved k-means codebook ===")
    for level_name in level_names:
        if level_name not in mb_kmeans_dict:
            continue

        # 處理剩餘的 tokens（如果還有未處理的）
        if len(tokens_buffer[level_name]) > 0:
            total_remaining = sum(len(buf) for buf in tokens_buffer[level_name])
            if total_remaining >= k:
                all_remaining_tokens = np.vstack(tokens_buffer[level_name])
                perm = np.random.permutation(len(all_remaining_tokens))
                tokens_shuffled = all_remaining_tokens[perm]
                for i in range(0, len(tokens_shuffled), batch_size):
                    batch_tokens = tokens_shuffled[i:i+batch_size]
                    if len(batch_tokens) > 0:
                        mb_kmeans_dict[level_name].partial_fit(batch_tokens)
                print(f"Level {level_name}: Processed {total_remaining} remaining tokens")
            else:
                print(f"Warning: Level {level_name} has insufficient tokens ({total_remaining} < {k}). Using current centroids.")

        # 檢查 cluster_centers_ 是否存在（只有在進行過 partial_fit 後才存在）
        if not hasattr(mb_kmeans_dict[level_name], 'cluster_centers_'):
            print(f"Error: Level {level_name} has no cluster_centers_ (never performed partial_fit). Skipping this level.")
            continue

        dictionary = mb_kmeans_dict[level_name].cluster_centers_

        # 如果使用 L2 normalization，需要對 codebook 進行 normalize
        # 這樣保存的 codebook 會與實際使用時一致
        if hierarchical_adapter.l2_norm:
            # L2 normalize codebook vectors
            norms = np.linalg.norm(dictionary, axis=1, keepdims=True)
            dictionary = dictionary / (norms + 1e-8)
            print(f"Level {level_name}: Applied L2 normalization to codebook")
        else:
            # Scale to target range: [-1/k, 1/k] (only if not using L2 norm)
            target_range = 2.0 / k
            current_range = dictionary.max() - dictionary.min()
            if current_range > 0:
                scale_factor = target_range / current_range
                dictionary = dictionary * scale_factor

        # Save
        np.save(f'{dir_name}/encoder_output_{k}_{level_name}_{t_reg}.npy', dictionary)
        with open(f'{dir_name}/encoder_output_{k}_{level_name}_{t_reg}.pkl', 'wb') as f:
            pickle.dump(mb_kmeans_dict[level_name], f)

        print(f"Saved codebook for level {level_name}: shape={dictionary.shape}")

    for level_name in level_names:
        codebook_path = f'{dir_name}/encoder_output_{k}_{level_name}_{t_reg}.npy'
        if os.path.exists(codebook_path):
            codebook = np.load(codebook_path)
            print(f"Level {level_name}: shape={codebook.shape}, "
                  f"mean={codebook.mean():.2f}, std={codebook.std():.2f}, "
                  f"range=[{codebook.min():.2f}, {codebook.max():.2f}]")

if __name__ == "__main__":
    main()

