import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime, timedelta
import gc
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
import pickle
import random
from pathlib import Path
import argparse
from einops import rearrange
import dataclasses
from aurora import rollout
from aurora.model.aurora import Aurora, AuroraSmall
from aurora.batch import Batch, Metadata
from dataset import Raw_ERA5, Global_ERA5, Global_ERA5_month
import matplotlib.pyplot as plt

# Import AuroraVQ model
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ, AuroraWithVQ
    from aurora.softvq_adapter import SoftVQAdapter
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    AuroraWithVQ = None
    SoftVQAdapter = None
    VQ_AVAILABLE = False

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import torch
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
    parser = argparse.ArgumentParser(description="Backboneout k-means codebook initialization (aligned with trainer feature space).")
    parser.add_argument('--Aurorabig', action='store_true', help='Use Aurora 13B (512-dim) model instead of AuroraSmall (256-dim). Default: False.')
    args = parser.parse_args()

    _set_seed()

    if not VQ_AVAILABLE or AuroraSmallWithVQ is None or AuroraWithVQ is None:
        raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")

    root_dir = "/work/peiheng0329/era5_13level_global"
    leadtime = 6
    rollout_step = 1
    t_reg = "2021-1month"

    size_tag = "big" if args.Aurorabig else "small"
    dir_name = f"kmeans_{t_reg}_{size_tag}"
    print(f"Output directory: {dir_name}")
    if not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)

    train_dataset = Global_ERA5_month(split='train', root=root_dir, leadtime=leadtime, step=rollout_step)
    # train_dataset = Global_ERA5(split='train', root=root_dir, leadtime=leadtime, step=rollout_step)

    # Dataloader dynamic optimization
    num_workers = 12
    try:
        import torch.utils.data as tud
        torch.multiprocessing.set_start_method('forkserver', force=True)
        tud.set_sharing_strategy('file_system')
    except Exception:
        pass
    cpu_cnt = os.cpu_count() or 4
    optim_workers = max(0, min(num_workers, max(1, cpu_cnt - 2)))
    use_persistent = bool(optim_workers > 2)
    prefetch = 1 if optim_workers > 0 else None

    train_loader  = DataLoader(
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

    k_list = [4096, 8192]  # codebook size
    # batch_size for MiniBatchKMeans: should be large enough for stable updates
    # Recommended: 10-20x the number of tokens per sample (4050 tokens/sample)
    # For k=8192: use batch_size around 40K-80K tokens (10-20 samples worth)
    # Memory consideration: larger batch_size = faster convergence but more memory
    batch_list = [4096*10, 8192*10]

    for idx in range(len(k_list)):
        k = k_list[idx]
        batch_size = batch_list[idx]

        print(f"\n=== Processing k={k} with batch_size={batch_size} ===")

        ModelClass = AuroraWithVQ if args.Aurorabig else AuroraSmallWithVQ
        model = ModelClass(
            codebook_size=k,
            vq_sigma=0.25,
            use_lora=False,
            autocast=True,
        )
        # Select checkpoint by model size
        ckpt_name = "aurora-0.25-pretrained.ckpt" if args.Aurorabig else "aurora-0.25-small-pretrained.ckpt"
        model.load_checkpoint("microsoft/aurora", ckpt_name, strict=False)
        model = model.to(device)
        model.eval()

        # 建立 SoftVQAdapter 以取得 pre_ln + pre_proj（會自動用 identity-like 初始化）
        e_dim = model.encoder.embed_dim
        softvq_adapter = SoftVQAdapter(
            n_e=k,
            e_dim=e_dim,
            tau=0.25,
            num_codebooks=1,
            l2_norm=True,
            show_usage=False,
            chunk_size_tokens=1024
        ).to(device)
        softvq_adapter.eval()
        # 確保 pre_proj is identity-like
        with torch.no_grad():
            softvq_adapter.pre_proj.weight.copy_(torch.eye(e_dim, device=device) * 0.95)
            if softvq_adapter.pre_proj.bias is not None:
                softvq_adapter.pre_proj.bias.zero_()

        # Extract backbone decoder last layer feature (before concat) - matching VQ training position
        with torch.inference_mode():
            print(f"Starting k-means clustering on PRE-PROJECTED backbone decoder last layer feature (before concat) for k={k}...")
            print("Note: K-means is performed in pre_ln+pre_proj space (identity-like initialized), matching actual VQ training position.")
            print("Feature extraction: encoder → backbone (encoder_layers + decoder_layers) → decoder last layer (before concat) → pre_ln+pre_proj → k-means")

            passes = 20
            estimated_sequence_length = 180 * 360 // (model.patch_size ** 2)  # patch_size=4
            max_iter = passes * (estimated_sequence_length * len(train_loader) // batch_size + 1)

            # MiniBatchKMeans
            mb_kmeans = MiniBatchKMeans(
                n_clusters=k,
                batch_size=batch_size,
                max_iter=max_iter,
                n_init=5,
                random_state=42,
                verbose=1
            )

            prev_centroids = None
            tolerance = 1e-3
            converged = False

            for epoch in range(passes):
                print(f"Training epoch {epoch+1}/{passes}")
                if not converged:
                    for train_input, train_labels in tqdm(train_loader, desc=f"Extracting backbone decoder last layer feature (k={k})", leave=False, ncols=100):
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

                        with torch.autocast(device_type="cuda", dtype=torch.float32):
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

                            # 1. Extract encoder output
                            latent_feat = model.encoder(batch, lead_time=lead_time_td)

                            # 2. Run Swin3D backbone encoder_layers and decoder_layers to reach decoder last layer
                            #    Extract feature BEFORE concat (dimension: embed_dim, same as encoder output)
                            from aurora.model.swin3d import lead_time_expansion

                            H, W = batch.spatial_shape
                            patch_res = (
                                model.encoder.latent_levels,
                                H // model.encoder.patch_size,
                                W // model.encoder.patch_size,
                            )

                            _msg = "Input shape does not match patch size."
                            assert latent_feat.shape[1] == patch_res[0] * patch_res[1] * patch_res[2], _msg

                            all_enc_res, padded_outs = model.backbone.get_encoder_specs(patch_res)

                            lead_hours = lead_time_td / timedelta(hours=1)
                            lead_times = lead_hours * torch.ones(latent_feat.shape[0], dtype=torch.float32, device=latent_feat.device)
                            c = model.backbone.time_mlp(lead_time_expansion(lead_times, model.backbone.embed_dim).to(dtype=latent_feat.dtype))

                            skips = []
                            x = latent_feat
                            # Process encoder_layers
                            for i, layer in enumerate(model.backbone.encoder_layers):
                                x, x_unscaled = layer(x, c, all_enc_res[i], rollout_step=batch.metadata.rollout_step)
                                skips.append(x_unscaled)

                            # Process decoder_layers until the last one
                            for i, layer in enumerate(model.backbone.decoder_layers):
                                index = model.backbone.num_decoder_layers - i - 1
                                x, _ = layer(
                                    x,
                                    c,
                                    all_enc_res[index],
                                    padded_outs[index - 1],
                                    rollout_step=batch.metadata.rollout_step,
                                )

                                if 0 < i < model.backbone.num_decoder_layers - 1:
                                    # For the intermediate stages, we use additive skip connections.
                                    x = x + skips[index - 1]
                                elif i == model.backbone.num_decoder_layers - 1:
                                    # For the last stage, extract feature BEFORE concat (dimension: embed_dim, same as encoder output)
                                    # This matches Stage2 architecture where VQ operates on backbone decoder last layer before concat
                                    backbone_feat_before_concat = x  # Shape: (B, L, D) - same as encoder output
                                    break

                            # 3. 經過 pre_ln + pre_proj（identity-like initialized）投影到量化友善空間
                            #    這才是實際量化時使用的空間
                            z_proj = softvq_adapter.pre_ln(backbone_feat_before_concat)
                            z_proj = softvq_adapter.pre_proj(z_proj)

                            # 如果使用 L2 normalization，需要對 z_proj 進行 normalize
                            # 這樣 k-means 的結果會更接近實際量化時使用的空間
                            if getattr(softvq_adapter.softvq, 'l2_norm', False):
                                z_proj = torch.nn.functional.normalize(z_proj, p=2, dim=-1)

                        # Get features from PRE-PROJECTED space (matching actual VQ training position)
                        # z_proj shape: (B, L, D) -> flatten to (B*L, D)
                        Z_g = z_proj.view(-1, z_proj.shape[-1]).to('cpu')
                        del latent_feat, backbone_feat_before_concat, z_proj, x, skips

                        perm = torch.randperm(Z_g.size(0))
                        Z_g_shuffled = Z_g[perm]
                        del Z_g

                        # k-means
                        for i in range(0, len(Z_g_shuffled), batch_size):
                            mb_kmeans.partial_fit(Z_g_shuffled[i:i+batch_size])

                        if prev_centroids is not None:
                            movement = np.linalg.norm((mb_kmeans.cluster_centers_ - prev_centroids), axis=1).mean()
                            print(f"k = {k}, epoch = {epoch+1}, mean center movement = {movement:.6f}")
                            if movement < tolerance:
                                print("Converged.")
                                converged = True
                                del train_input, train_labels, input_batch, Z_g_shuffled
                                break

                        prev_centroids = mb_kmeans.cluster_centers_.copy()

                        del train_input, train_labels, input_batch, Z_g_shuffled
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    # get k-means
                    dictionary = mb_kmeans.cluster_centers_

                    # 如果使用 L2 normalization，需要對 codebook 進行 normalize
                    # 這樣保存的 codebook 會與實際使用時一致
                    if getattr(softvq_adapter.softvq, 'l2_norm', False):
                        # L2 normalize codebook vectors
                        norms = np.linalg.norm(dictionary, axis=1, keepdims=True)
                        dictionary = dictionary / (norms + 1e-8)
                        print(f"Applied L2 normalization to codebook")
                    else:
                        # random initialize range：[-1/codebook_size, 1/codebook_size]
                        # codebook_size=k：[-1/k, 1/k]
                        target_range = 2.0 / k
                        current_range = dictionary.max() - dictionary.min()
                        if current_range > 0:
                            scale_factor = target_range / current_range
                            dictionary = dictionary * scale_factor
                            print(f"Scaled k-means codebook by factor: {scale_factor:.6f}")
                            print(f"New range: [{dictionary.min():.6f}, {dictionary.max():.6f}]")
                            print(f"Target range: [-{1.0/k:.6f}, {1.0/k:.6f}]")

                    # save
                    np.save(f'{dir_name}/backbone_decoder_last_{k}_{t_reg}_{size_tag}.npy', dictionary)
                    with open(f'{dir_name}/backbone_decoder_last_{k}_{t_reg}_{size_tag}.pkl', 'wb') as f:
                        pickle.dump(mb_kmeans, f)

                    print(f"Saved backbone decoder last layer codebook for k={k}")
                    gc.collect()
                    torch.cuda.empty_cache()
                    break

        # Cleanup
        del model, softvq_adapter
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\nAll backbone decoder last layer codebooks saved to {dir_name}/")
    print("\n=== Codebook Statistics ===")
    for k in k_list:
        codebook_path = f'{dir_name}/backbone_decoder_last_{k}_{t_reg}_{size_tag}.npy'
        if os.path.exists(codebook_path):
            codebook = np.load(codebook_path)
            print(f"k={k}: shape={codebook.shape}, mean={codebook.mean():.6f}, std={codebook.std():.6f}, range=[{codebook.min():.6f}, {codebook.max():.6f}]")
            print(f"  Target range: [-{1.0/k:.6f}, {1.0/k:.6f}]")

if __name__ == "__main__":
    main()
