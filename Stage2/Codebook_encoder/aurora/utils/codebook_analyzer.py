"""
Codebook Analysis and Training Monitor Module
Provides CodebookAnalyzer and TrainingMonitor for VQ-VAE training analysis and monitoring.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import time
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

from aurora.batch import Batch, Metadata


class CodebookAnalyzer:
    """Codebook analysis tool for VQ-VAE training"""

    def __init__(self, output_dir="./codebook_analysis"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _extract_codebook_from_model(self, model):
        """Extract codebook weight matrix from model (CPU numpy, 2D)."""
        vq_layer = None
        if hasattr(model, 'vq_layer') and model.vq_layer is not None:
            vq_layer = model.vq_layer
        elif hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'vq_layer'):
            vq_layer = model.aurora_vq.vq_layer
        elif hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'embedding'):
            vq_layer = model.aurora_vq
        else:
            return None

        if hasattr(vq_layer, 'softvq') and hasattr(vq_layer.softvq, 'embedding'):
            softvq_emb = vq_layer.softvq.embedding.data.cpu()
            if hasattr(vq_layer.softvq, 'l2_norm') and vq_layer.softvq.l2_norm:
                import torch.nn.functional as F
                softvq_emb = F.normalize(softvq_emb, p=2, dim=-1)
            softvq_emb = softvq_emb.numpy()
            if softvq_emb.ndim == 3:
                codebook = softvq_emb.reshape(-1, softvq_emb.shape[-1])
            else:
                codebook = softvq_emb
        elif hasattr(vq_layer, 'embedding'):
            codebook = vq_layer.embedding.weight.data.cpu().numpy()
        else:
            codebook = vq_layer.weight.data.cpu().numpy()
        return codebook

    def plot_distribution_snapshot(self, model, step, usage_counts=None):
        """Lightweight distribution PNG only (no dataloader / t-SNE / PCA)."""
        try:
            codebook = self._extract_codebook_from_model(model)
            if codebook is None:
                print("No VQ layer found in model")
                return None
            step = int(step)
            stats = self._calculate_basic_stats(codebook)
            out_path = self._plot_codebook_distribution(
                codebook, step, stats=stats, label_kind='step'
            )
            print(
                f"[Codebook Distribution] step={step} "
                f"mean={stats['mean']:.4f} std={stats['std']:.4f} -> {out_path}"
            )
            return {'step': step, 'basic_stats': stats, 'path': str(out_path)}
        except Exception as e:
            print(f"Error in distribution snapshot at step {step}: {e}")
            return None

    def analyze_codebook(self, model, epoch=0, save_plots=True, data_loader=None, leadtime=None, l2_normalize=True, usage_counts=None):
        """Comprehensive codebook analysis"""
        try:
            # Human-friendly epoch index (1-based for outputs/filenames)
            display_epoch = int(epoch) + 1

            codebook = self._extract_codebook_from_model(model)
            if codebook is None:
                print("❌ No VQ layer found in model")
                return None

            print(f"=== Analyzing Codebook at Epoch {display_epoch} ===")
            print(f"Codebook stats: mean={codebook.mean():.4f}, std={codebook.std():.4f}, min={codebook.min():.4f}, max={codebook.max():.4f}")

            # Basic statistics
            stats = self._calculate_basic_stats(codebook)

            # Similarity analysis
            similarity_stats = self._analyze_similarity(codebook)

            # Usage analysis (if available)
            # Priority: usage_counts parameter > model attribute > fallback
            if usage_counts is not None:
                usage_stats = self._analyze_usage_from_counts(usage_counts)
            else:
                usage_stats = self._analyze_usage(model, display_epoch)

            # Extract data embeddings if data_loader is provided
            data_embeddings = None
            if data_loader is not None:
                data_embeddings = self._extract_data_embeddings(model, data_loader, leadtime=leadtime)

                if data_embeddings is not None:
                    print(f"[Space Check] Data embeddings shape: {data_embeddings.shape}")
                    print(f"[Space Check] Codebook shape: {codebook.shape}")
                    if data_embeddings.shape[1] != codebook.shape[1]:
                        print(f"WARNING: Dimension mismatch! Data: {data_embeddings.shape[1]}, Codebook: {codebook.shape[1]}")
                    else:
                        print(f"Space consistency verified: Both have dimension {data_embeddings.shape[1]}")

            # Combine all statistics
            analysis_result = {
                'epoch': display_epoch,
                'basic_stats': stats,
                'similarity_stats': similarity_stats,
                'usage_stats': usage_stats,
                'codebook_shape': codebook.shape,
                'data_embeddings': data_embeddings
            }

            # Save analysis
            self._save_analysis_csv(analysis_result, display_epoch)

            if save_plots:
                self._create_visualizations(codebook, display_epoch, stats, similarity_stats, data_embeddings, l2_normalize)

            return analysis_result

        except Exception as e:
            print(f"Error in codebook analysis: {e}")
            return None

    def _extract_data_embeddings(self, model, data_loader, max_batches=50, leadtime=None):
        """Extract encoder embeddings from all data samples"""
        try:
            model.eval()
            all_embeddings = []
            device = next(model.parameters()).device

            with torch.no_grad():
                for batch_idx, (train_input, train_label) in enumerate(data_loader):
                    if batch_idx >= max_batches:
                        break

                    try:
                        # Prepare input batch
                        current_times = []
                        for current_time in train_input["time"]:
                            current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))

                        static_vars = {k: train_input["static_vars"][k][0] for k in ["z", "slt", "lsm"]}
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

                        # forward pass get middle latent features
                        with torch.autocast(device_type="cuda", dtype=torch.float32):
                            try:
                                encoder_outputs = []

                                def encoder_hook(module, input, output):
                                    encoder_outputs.append(output.clone())

                                hook = model.encoder.register_forward_hook(encoder_hook)
                                # forward pass
                                with torch.no_grad():
                                    _ = model.forward(input_batch, leadtime=leadtime)

                                # 移除hook
                                hook.remove()

                                if encoder_outputs:
                                    latent_feat = encoder_outputs[0]

                                    # Apply pre_ln + pre_proj projection to match k-means and codebook space
                                    # This is critical: k-means was performed in z_proj space (pre_ln+pre_proj),
                                    # so data embeddings must also be in the same space for visualization
                                    if hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'pre_ln') and hasattr(model.aurora_vq, 'pre_proj'):
                                        # Apply the same projection as used in k-means and training
                                        z_proj = model.aurora_vq.pre_ln(latent_feat)
                                        z_proj = model.aurora_vq.pre_proj(z_proj)

                                        # Apply L2 normalization if SoftVQ uses it (matching k-means.py behavior)
                                        if hasattr(model.aurora_vq, 'softvq') and getattr(model.aurora_vq.softvq, 'l2_norm', False):
                                            import torch.nn.functional as F
                                            z_proj = F.normalize(z_proj, p=2, dim=-1)

                                        # Use projected features (z_proj) instead of raw encoder output
                                        if hasattr(z_proj, 'shape'):
                                            embeddings_flat = z_proj.reshape(-1, z_proj.shape[-1])
                                            all_embeddings.append(embeddings_flat.cpu().numpy())
                                    else:
                                        # Fallback: use pure encoder features if pre_ln/pre_proj not available
                                        if hasattr(latent_feat, 'shape'):
                                            embeddings_flat = latent_feat.reshape(-1, latent_feat.shape[-1])
                                            all_embeddings.append(embeddings_flat.cpu().numpy())

                            except Exception as e:
                                import traceback
                                traceback.print_exc()
                                continue

                    except Exception as e:
                        continue

            if all_embeddings:
                # Concatenate all embeddings
                combined_embeddings = np.vstack(all_embeddings)
                return combined_embeddings
            else:
                return None

        except Exception as e:
            import traceback
            traceback.print_exc()
            return None

    def _calculate_basic_stats(self, codebook):
        """Calculate basic statistics of codebook"""
        return {
            'mean': float(np.mean(codebook)),
            'std': float(np.std(codebook)),
            'min': float(np.min(codebook)),
            'max': float(np.max(codebook)),
            'norm_mean': float(np.mean(np.linalg.norm(codebook, axis=1))),
            'norm_std': float(np.std(np.linalg.norm(codebook, axis=1))),
            'sparsity': float(np.mean(np.abs(codebook) < 1e-6))
        }

    def _analyze_similarity(self, codebook):
        """Analyze codebook similarity"""
        # Calculate pairwise cosine similarity
        similarity_matrix = cosine_similarity(codebook)

        # Remove diagonal (self-similarity
        mask = ~np.eye(similarity_matrix.shape[0], dtype=bool)
        similarities = similarity_matrix[mask]

        return {
            'mean_similarity': float(np.mean(similarities)),
            'max_similarity': float(np.max(similarities)),
            'min_similarity': float(np.min(similarities)),
            'std_similarity': float(np.std(similarities)),
            'high_similarity_count': int(np.sum(similarities > 0.9)),
            'low_similarity_count': int(np.sum(similarities < 0.1))
        }

    def _analyze_usage(self, model, epoch):
        """Analyze codebook usage patterns"""
        try:
            # Try different possible VQ layer locations
            vq_layer = None
            if hasattr(model, 'vq_layer') and model.vq_layer is not None:
                vq_layer = model.vq_layer
            elif hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'vq_layer'):
                vq_layer = model.aurora_vq.vq_layer
            elif hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'embedding'):
                vq_layer = model.aurora_vq
            else:
                print("No VQ layer found for usage analysis")
                return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

            # Check for usage_count attribute (SoftVQ可能沒有usage_count)
            if hasattr(vq_layer, 'usage_count'):
                usage_count = vq_layer.usage_count.cpu().numpy()
                total_usage = np.sum(usage_count)
            elif hasattr(vq_layer, 'softvq') and hasattr(vq_layer.softvq, 'usage_count'):
                usage_count = vq_layer.softvq.usage_count.cpu().numpy()
                total_usage = np.sum(usage_count)

                if total_usage > 0:
                    usage_freq = usage_count / total_usage
                    return {
                        'total_usage': int(total_usage),
                        'active_codes': int(np.sum(usage_count > 0)),
                        'usage_entropy': float(-np.sum(usage_freq * np.log(usage_freq + 1e-10))),
                        'max_usage': int(np.max(usage_count)),
                        'min_usage': int(np.min(usage_count)),
                        'usage_std': float(np.std(usage_count))
                    }
            else:
                print(f"VQ layer found but no usage_count attribute: {type(vq_layer)}")
                print(f"Available attributes: {[attr for attr in dir(vq_layer) if not attr.startswith('_')]}")

            # Fallback: use internally aggregated counts if direct usage_count is unavailable
            if getattr(self, '_code_usage_counts', None) is not None:
                try:
                    counts = self._code_usage_counts.cpu().numpy()
                    total_usage = int(counts.sum())
                    if total_usage > 0:
                        usage_freq = counts / max(total_usage, 1)
                        return {
                            'total_usage': total_usage,
                            'active_codes': int((counts > 0).sum()),
                            'usage_entropy': float(-np.sum(usage_freq * np.log(usage_freq + 1e-10))),
                            'max_usage': int(counts.max()),
                            'min_usage': int(counts.min()),
                            'usage_std': float(counts.std()),
                        }
                except Exception as e:
                    print(f"Fallback usage analysis failed: {e}")

        except Exception as e:
            print(f"Error in usage analysis: {e}")

        return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

    def _analyze_usage_from_counts(self, usage_counts):
        """Analyze codebook usage from provided usage counts tensor/array"""
        try:
            # Convert to numpy if tensor
            if hasattr(usage_counts, 'cpu'):
                counts = usage_counts.cpu().numpy()
            elif hasattr(usage_counts, 'numpy'):
                counts = usage_counts.numpy()
            else:
                counts = np.array(usage_counts)

            total_usage = int(counts.sum())
            if total_usage > 0:
                usage_freq = counts / max(total_usage, 1)
                return {
                    'total_usage': total_usage,
                    'active_codes': int((counts > 0).sum()),
                    'usage_entropy': float(-np.sum(usage_freq * np.log(usage_freq + 1e-10))),
                    'max_usage': int(counts.max()),
                    'min_usage': int(counts.min()) if np.any(counts > 0) else 0,
                    'usage_std': float(counts.std()),
                }
            else:
                return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}
        except Exception as e:
            print(f"Error in usage analysis from counts: {e}")
            return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

    def _save_analysis_csv(self, analysis_result, epoch):
        """Save analysis results to unified CSV (append mode)"""
        csv_path = self.output_dir / 'codebook_analysis_history.csv'

        # Flatten the nested dictionary
        flat_data = {'epoch': epoch}
        flat_data.update(analysis_result['basic_stats'])
        flat_data.update(analysis_result['similarity_stats'])
        flat_data.update(analysis_result['usage_stats'])
        file_exists = csv_path.exists()

        df = pd.DataFrame([flat_data])
        df.to_csv(csv_path, mode='a', header=not file_exists, index=False)
        print(f"Codebook analysis appended to: {csv_path}")

    def _create_visualizations(self, codebook, epoch, stats, similarity_stats, data_embeddings=None, l2_normalize=True):
        try:
            if epoch % 1 == 0:
                # 1. Codebook distribution
                self._plot_codebook_distribution(codebook, epoch, stats, label_kind='epoch')

                # 2. Similarity heatmap
                self._plot_similarity_heatmap(codebook, epoch)

            if epoch >= 0:
                self._plot_pca_visualization(codebook, epoch, data_embeddings, l2_normalize)
                self._plot_tsne_visualization(codebook, epoch, data_embeddings, l2_normalize)

        except Exception as e:
            print(f"Error creating visualizations: {e}")

    def _plot_codebook_distribution(self, codebook, label, stats=None, label_kind='epoch'):
        """Plot codebook distribution; label_kind is 'epoch' or 'step'."""
        label = int(label)
        label_title = f"Step {label}" if label_kind == 'step' else f"Epoch {label}"
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'Codebook Distribution Analysis - {label_title}', fontsize=14)

        # Value distribution
        axes[0, 0].hist(codebook.flatten(), bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Codebook Value Distribution')
        axes[0, 0].set_xlabel('Value')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)

        # Norm distribution
        norms = np.linalg.norm(codebook, axis=1)
        axes[0, 1].hist(norms, bins=30, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].set_title('Codebook Vector Norms')
        axes[0, 1].set_xlabel('Norm')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)

        # 2D projection (first two dimensions)
        if codebook.shape[1] >= 2:
            axes[1, 0].scatter(codebook[:, 0], codebook[:, 1], alpha=0.6, s=20)
            axes[1, 0].set_title('2D Projection (First 2 Dimensions)')
            axes[1, 0].set_xlabel('Dimension 1')
            axes[1, 0].set_ylabel('Dimension 2')
            axes[1, 0].grid(True, alpha=0.3)

        # Statistics summary
        axes[1, 1].axis('off')
        if stats is not None:
            stats_text = f"""Statistics Summary:
                        Mean: {stats['mean']:.4f}
                        Std: {stats['std']:.4f}
                        Min: {stats['min']:.4f}
                        Max: {stats['max']:.4f}
                        Norm Mean: {stats['norm_mean']:.4f}
                        Sparsity: {stats['sparsity']:.4f}"""
        else:
            # Calculate basic stats if not provided
            mean_val = np.mean(codebook)
            std_val = np.std(codebook)
            min_val = np.min(codebook)
            max_val = np.max(codebook)
            norm_mean = np.mean(norms)
            sparsity = np.mean(np.abs(codebook) < 1e-6)

            stats_text = f"""Statistics Summary:
                        Mean: {mean_val:.4f}
                        Std: {std_val:.4f}
                        Min: {min_val:.4f}
                        Max: {max_val:.4f}
                        Norm Mean: {norm_mean:.4f}
                        Sparsity: {sparsity:.4f}"""

        axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace')

        plt.tight_layout()
        out_path = self.output_dir / f'codebook_distribution_{label_kind}_{label}.png'
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        return out_path

    def _plot_similarity_heatmap(self, codebook, epoch):
        """Plot similarity heatmap"""
        try:
            # Calculate similarity matrix
            similarity_matrix = cosine_similarity(codebook)

            # Create heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(similarity_matrix, cmap='viridis', square=True,
                      cbar_kws={'label': 'Cosine Similarity'})
            plt.title(f'Codebook Similarity Heatmap - Epoch {epoch}')
            plt.xlabel('Code Index')
            plt.ylabel('Code Index')

            plt.tight_layout()
            plt.savefig(self.output_dir / f'codebook_similarity_epoch_{epoch}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Error creating similarity heatmap: {e}")

    def _plot_pca_visualization(self, codebook, epoch, data_embeddings=None, l2_normalize=True):
        """Plot PCA visualization with data embeddings and codebook centers"""
        try:
            if codebook.shape[0] > 1 and codebook.shape[1] > 1:
                if data_embeddings is not None and data_embeddings.shape[0] > 0:
                    if codebook.shape[1] != data_embeddings.shape[1]:
                        print(f"Dim didn't match: codebook {codebook.shape[1]} vs data {data_embeddings.shape[1]}")
                        return

                    # Sample data embeddings if too many (for computational efficiency)
                    if data_embeddings.shape[0] > 10000:
                        indices = np.random.choice(data_embeddings.shape[0], 10000, replace=False)
                        sampled_data = data_embeddings[indices]
                    else:
                        sampled_data = data_embeddings

                    # Apply L2 normalization if requested
                    if l2_normalize:
                        import torch
                        import torch.nn.functional as F
                        # Convert to torch tensors for normalization
                        sampled_data_tensor = torch.from_numpy(sampled_data).float()
                        codebook_tensor = torch.from_numpy(codebook).float()

                        # Apply L2 normalization
                        sampled_data_norm = F.normalize(sampled_data_tensor, p=2, dim=-1).numpy()
                        codebook_norm = F.normalize(codebook_tensor, p=2, dim=-1).numpy()

                        # Combine normalized embeddings and codebook
                        combined_data = np.vstack([sampled_data_norm, codebook_norm])
                    else:
                        # Combine embeddings and codebook without normalization
                        combined_data = np.vstack([sampled_data, codebook])
                else:
                    if l2_normalize:
                        import torch
                        import torch.nn.functional as F
                        codebook_tensor = torch.from_numpy(codebook).float()
                        codebook_norm = F.normalize(codebook_tensor, p=2, dim=-1).numpy()
                        combined_data = codebook_norm
                    else:
                        combined_data = codebook
                    sampled_data = None

                # PCA for dimensionality reduction
                pca = PCA(n_components=2)
                combined_2d = pca.fit_transform(combined_data)

                # Split back into data and codebook
                if data_embeddings is not None and data_embeddings.shape[0] > 0:
                    data_2d = combined_2d[:len(sampled_data)]
                    codebook_2d = combined_2d[len(sampled_data):]
                else:
                    data_2d = None
                    codebook_2d = combined_2d

                plt.figure(figsize=(12, 10))

                # Plot data embeddings as background (larger, darker, lower alpha)
                if data_2d is not None:
                    plt.scatter(data_2d[:, 0], data_2d[:, 1],
                              c='lightblue', alpha=0.5, s=200, label=f'Data Embeddings ({len(data_2d)})')

                scatter = plt.scatter(codebook_2d[:, 0], codebook_2d[:, 1],
                                    c='red',
                                    alpha=0.5, s=100,
                                    label=f'Codebook Centers ({len(codebook_2d)})')

                plt.title(f'Codebook vs Data Embeddings PCA - Epoch {epoch}')
                plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
                plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
                plt.grid(True, alpha=0.3)
                plt.legend()

                plt.tight_layout()
                plt.savefig(self.output_dir / f'codebook_pca_epoch_{epoch}.png',
                           dpi=300, bbox_inches='tight')
                plt.close()

        except Exception as e:
            print(f"Error creating PCA visualization: {e}")
            import traceback
            traceback.print_exc()

    def _plot_tsne_visualization(self, codebook, epoch, data_embeddings=None, l2_normalize=True):
        """Plot t-SNE visualization with data embeddings and codebook centers"""
        try:
            n_samples = int(codebook.shape[0])
            n_features = int(codebook.shape[1]) if codebook.ndim == 2 else 0
            if n_samples < 2 or n_features < 2:
                return

            if data_embeddings is not None and data_embeddings.shape[0] > 0:
                if codebook.shape[1] != data_embeddings.shape[1]:
                    print(f"Dim didn't match: codebook {codebook.shape[1]} vs data {data_embeddings.shape[1]}")
                    return

                # Sample data embeddings if too many (for computational efficiency)
                if data_embeddings.shape[0] > 5000:
                    indices = np.random.choice(data_embeddings.shape[0], 5000, replace=False)
                    sampled_data = data_embeddings[indices]
                else:
                    sampled_data = data_embeddings

                # Apply L2 normalization if requested
                if l2_normalize:
                    import torch
                    import torch.nn.functional as F
                    # Convert to torch tensors for normalization
                    sampled_data_tensor = torch.from_numpy(sampled_data).float()
                    codebook_tensor = torch.from_numpy(codebook).float()

                    # Apply L2 normalization
                    sampled_data_norm = F.normalize(sampled_data_tensor, p=2, dim=-1).numpy()
                    codebook_norm = F.normalize(codebook_tensor, p=2, dim=-1).numpy()

                    # Combine normalized embeddings and codebook
                    combined_data = np.vstack([sampled_data_norm, codebook_norm])
                else:
                    # Combine embeddings and codebook without normalization
                    combined_data = np.vstack([sampled_data, codebook])
            else:
                if l2_normalize:
                    import torch
                    import torch.nn.functional as F
                    codebook_tensor = torch.from_numpy(codebook).float()
                    codebook_norm = F.normalize(codebook_tensor, p=2, dim=-1).numpy()
                    combined_data = codebook_norm
                else:
                    combined_data = codebook
                sampled_data = None

            # Calculate appropriate perplexity
            total_samples = combined_data.shape[0]
            perplexity = max(2, min(30, min(total_samples - 1, 50)))

            tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate='auto',
                       init='pca', n_iter=1000, verbose=0, random_state=42)
            combined_2d = tsne.fit_transform(combined_data)

            # Split back into data and codebook
            if data_embeddings is not None and data_embeddings.shape[0] > 0:
                data_2d = combined_2d[:len(sampled_data)]
                codebook_2d = combined_2d[len(sampled_data):]
            else:
                data_2d = None
                codebook_2d = combined_2d

            plt.figure(figsize=(12, 10))

            # Plot data embeddings as background (larger, darker, lower alpha)
            if data_2d is not None:
                plt.scatter(data_2d[:, 0], data_2d[:, 1],
                          c='lightblue', alpha=0.5, s=200, label=f'Data Embeddings ({len(data_2d)})')

            scatter = plt.scatter(codebook_2d[:, 0], codebook_2d[:, 1],
                                c='red',
                                alpha=0.5, s=100,
                                label=f'Codebook Centers ({len(codebook_2d)})')

            plt.title(f'Codebook vs Data Embeddings t-SNE - Epoch {epoch}')
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.grid(True, alpha=0.3)
            plt.legend()

            plt.tight_layout()
            plt.savefig(self.output_dir / f'codebook_tsne_epoch_{epoch}.png',
                        dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error creating t-SNE visualization: {e}")
            import traceback
            traceback.print_exc()


class TrainingMonitor:
    """Training process monitor for VQ-VAE"""

    def __init__(self, output_dir="./training_monitor", log_interval=100):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_history = defaultdict(list)
        self.codebook_stats_history = defaultdict(list)
        self.usage_frequency_history = defaultdict(list)
        self.similarity_history = defaultdict(list)

        self.log_interval = log_interval
        self.start_time = time.time()

        # Setup plots
        self.setup_plots()

    def setup_plots(self):
        """Setup monitoring plots"""
        plt.style.use('seaborn-v0_8')
        self.fig, self.axes = plt.subplots(2, 3, figsize=(18, 12))
        self.fig.suptitle('VQ-VAE Training Monitor Dashboard', fontsize=16, fontweight='bold')

        # Initialize subplots
        self.axes[0, 0].set_title('Loss Functions')
        self.axes[0, 0].set_xlabel('Epoch')
        self.axes[0, 0].set_ylabel('Loss')
        self.axes[0, 0].grid(True, alpha=0.3)

        self.axes[0, 1].set_title('Codebook Usage Rate')
        self.axes[0, 1].set_xlabel('Epoch')
        self.axes[0, 1].set_ylabel('Coverage %')
        self.axes[0, 1].grid(True, alpha=0.3)

        self.axes[0, 2].set_title('VQ Metrics')
        self.axes[0, 2].set_xlabel('Epoch')
        self.axes[0, 2].set_ylabel('Value')
        self.axes[0, 2].grid(True, alpha=0.3)

        self.axes[1, 0].set_title('Codebook Statistics')
        self.axes[1, 0].set_xlabel('Epoch')
        self.axes[1, 0].set_ylabel('Value')
        self.axes[1, 0].grid(True, alpha=0.3)

        self.axes[1, 1].set_title('Similarity Analysis')
        self.axes[1, 1].set_xlabel('Epoch')
        self.axes[1, 1].set_ylabel('Similarity')
        self.axes[1, 1].grid(True, alpha=0.3)

        self.axes[1, 2].set_title('Learning Rate')
        self.axes[1, 2].set_xlabel('Epoch')
        self.axes[1, 2].set_ylabel('Learning Rate')
        self.axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()

    def log_metrics(self, epoch, metrics_dict):
        """Log training metrics"""
        current_time = time.time()

        for metric_name, value in metrics_dict.items():
            # Ensure value is a scalar, not a tensor
            if hasattr(value, 'item'):
                value = value.item()
            elif hasattr(value, 'cpu'):
                value = value.cpu().item()
            else:
                value = float(value)
            self.metrics_history[metric_name].append((epoch, current_time, value))

    def log_codebook_stats(self, epoch, stats_dict):
        """Log codebook statistics"""
        current_time = time.time()

        for stat_name, value in stats_dict.items():
            # Ensure value is a scalar, not a tensor
            if hasattr(value, 'item'):
                value = value.item()
            elif hasattr(value, 'cpu'):
                value = value.cpu().item()
            else:
                value = float(value)
            self.codebook_stats_history[stat_name].append((epoch, current_time, value))

    def log_usage_frequency(self, epoch, usage_dict):
        """Log codebook usage frequency"""
        current_time = time.time()

        for usage_name, value in usage_dict.items():
            # Ensure value is a scalar, not a tensor
            if hasattr(value, 'item'):
                value = value.item()
            elif hasattr(value, 'cpu'):
                value = value.cpu().item()
            else:
                value = float(value)
            self.usage_frequency_history[usage_name].append((epoch, current_time, value))

    def log_similarity_analysis(self, epoch, similarity_dict):
        """Log similarity analysis"""
        current_time = time.time()

        for sim_name, value in similarity_dict.items():
            # Ensure value is a scalar, not a tensor
            if hasattr(value, 'item'):
                value = value.item()
            elif hasattr(value, 'cpu'):
                value = value.cpu().item()
            else:
                value = float(value)
            self.similarity_history[sim_name].append((epoch, current_time, value))

    def update_plots(self):
        """Update monitoring plots"""
        try:
            # Clear all axes
            for ax in self.axes.flat:
                ax.clear()

            # Re-setup titles and labels
            self.setup_plots()

            # Plot loss functions
            if 'total_loss' in self.metrics_history:
                epochs, times, losses = zip(*self.metrics_history['total_loss'])
                self.axes[0, 0].plot(epochs, losses, 'b-', label='Total Loss', linewidth=2)

            if 'reco_loss' in self.metrics_history:
                epochs, times, losses = zip(*self.metrics_history['reco_loss'])
                self.axes[0, 0].plot(epochs, losses, 'r-', label='Reconstruction Loss', linewidth=2)

            if 'vq_loss' in self.metrics_history:
                epochs, times, losses = zip(*self.metrics_history['vq_loss'])
                self.axes[0, 0].plot(epochs, losses, 'g-', label='VQ Loss', linewidth=2)

            self.axes[0, 0].legend()
            self.axes[0, 0].grid(True, alpha=0.3)

            # Plot codebook usage
            if 'coverage' in self.usage_frequency_history:
                epochs, times, coverage = zip(*self.usage_frequency_history['coverage'])
                self.axes[0, 1].plot(epochs, coverage, 'purple', linewidth=2, label='Coverage %')
                self.axes[0, 1].legend()
                self.axes[0, 1].grid(True, alpha=0.3)

            # Plot VQ metrics
            if 'perplexity' in self.metrics_history:
                epochs, times, perplexity = zip(*self.metrics_history['perplexity'])
                self.axes[0, 2].plot(epochs, perplexity, 'orange', linewidth=2, label='Perplexity')
                self.axes[0, 2].legend()
                self.axes[0, 2].grid(True, alpha=0.3)

            # Plot codebook statistics
            if 'codebook_mean' in self.codebook_stats_history:
                epochs, times, means = zip(*self.codebook_stats_history['codebook_mean'])
                self.axes[1, 0].plot(epochs, means, 'brown', linewidth=2, label='Mean')
                self.axes[1, 0].legend()
                self.axes[1, 0].grid(True, alpha=0.3)

            # Plot similarity analysis
            if 'mean_similarity' in self.similarity_history:
                epochs, times, similarities = zip(*self.similarity_history['mean_similarity'])
                self.axes[1, 1].plot(epochs, similarities, 'pink', linewidth=2, label='Mean Similarity')
                self.axes[1, 1].legend()
                self.axes[1, 1].grid(True, alpha=0.3)

            # Plot learning rate
            if 'learning_rate' in self.metrics_history:
                epochs, times, lrs = zip(*self.metrics_history['learning_rate'])
                self.axes[1, 2].plot(epochs, lrs, 'cyan', linewidth=2, label='Learning Rate')
                self.axes[1, 2].legend()
                self.axes[1, 2].grid(True, alpha=0.3)

            plt.tight_layout()
            # Removed: training_monitor.png generation (no longer needed)
            plt.close()

        except Exception as e:
            print(f"Error updating plots: {e}")

    def save_metrics_csv(self):
        """Save all metrics to a single comprehensive CSV file"""
        try:
            all_data = []
            all_histories = [
                self.metrics_history,
                self.codebook_stats_history,
                self.usage_frequency_history,
                self.similarity_history
            ]

            max_length = 0
            for history in all_histories:
                if history:
                    max_length = max(max_length, max(len(values) for values in history.values()))

            if max_length == 0:
                return

            for i in range(max_length):
                row = {}

                # metrics
                for metric_name, values in self.metrics_history.items():
                    if i < len(values):
                        epoch, time, value = values[i]
                        row[f'metrics_{metric_name}'] = value
                        if i == 0:
                            row['epoch'] = epoch
                            row['timestamp'] = time
                    else:
                        row[f'metrics_{metric_name}'] = None

                for stat_name, values in self.codebook_stats_history.items():
                    if i < len(values):
                        epoch, time, value = values[i]
                        row[f'codebook_{stat_name}'] = value
                    else:
                        row[f'codebook_{stat_name}'] = None

                for usage_name, values in self.usage_frequency_history.items():
                    if i < len(values):
                        epoch, time, value = values[i]
                        row[f'usage_{usage_name}'] = value
                    else:
                        row[f'usage_{usage_name}'] = None

                for sim_name, values in self.similarity_history.items():
                    if i < len(values):
                        epoch, time, value = values[i]
                        row[f'similarity_{sim_name}'] = value
                    else:
                        row[f'similarity_{sim_name}'] = None

                all_data.append(row)

            # Removed: comprehensive_training_data.csv generation (no longer needed)
            # if all_data:
            #     df = pd.DataFrame(all_data)
            #     cols = ['epoch', 'timestamp'] + [col for col in df.columns if col not in ['epoch', 'timestamp']]
            #     df = df[cols]
            #     csv_path = self.output_dir / 'comprehensive_training_data.csv'
            #     df.to_csv(csv_path, index=False)
            #     print(f"Saved: {csv_path}")

        except Exception as e:
            print(f"Error saving unified CSV: {e}")

    def generate_training_report(self):
        """Generate training report"""
        report_path = self.output_dir / 'training_report.txt'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("VQ-VAE Training Monitor Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Monitoring data points: {len(self.metrics_history.get('total_loss', []))}\n\n")

            # Basic statistics
            if 'total_loss' in self.metrics_history:
                losses = [value for _, _, value in self.metrics_history['total_loss']]
                f.write(f"Total Loss Statistics:\n")
                f.write(f"  Final: {losses[-1]:.6f}\n")
                f.write(f"  Min: {min(losses):.6f}\n")
                f.write(f"  Max: {max(losses):.6f}\n")
                f.write(f"  Mean: {np.mean(losses):.6f}\n\n")

            # Codebook statistics
            if self.codebook_stats_history:
                f.write("Codebook Statistics:\n")
                for stat_name, values in self.codebook_stats_history.items():
                    if values:
                        final_value = values[-1][2]
                        f.write(f"  {stat_name}: {final_value:.6f}\n")
                f.write("\n")

            # Usage statistics
            if self.usage_frequency_history:
                f.write("Usage Statistics:\n")
                for usage_name, values in self.usage_frequency_history.items():
                    if values:
                        final_value = values[-1][2]
                        f.write(f"  {usage_name}: {final_value:.6f}\n")
                f.write("\n")

        print(f"Training report saved: {report_path}")

    def create_dashboard(self):
        print("=== Creating Simplified Monitoring Dashboard ===")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('VQ-VAE Training Monitor Dashboard', fontsize=16, fontweight='bold')

        # 1. Loss function trends (合併所有損失)
        if 'total_loss' in self.metrics_history:
            epochs, times, losses = zip(*self.metrics_history['total_loss'])
            axes[0, 0].plot(epochs, losses, 'b-', label='Total Loss', linewidth=2)

        if 'reco_loss' in self.metrics_history:
            epochs, times, losses = zip(*self.metrics_history['reco_loss'])
            axes[0, 0].plot(epochs, losses, 'r-', label='Reconstruction Loss', linewidth=2)

        if 'vq_loss' in self.metrics_history:
            epochs, times, losses = zip(*self.metrics_history['vq_loss'])
            axes[0, 0].plot(epochs, losses, 'g-', label='VQ Loss', linewidth=2)

        axes[0, 0].set_title('Loss Function Trends')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. VQ metrics (合併 perplexity 和 learning rate)
        if 'perplexity' in self.metrics_history:
            epochs, times, perplexity = zip(*self.metrics_history['perplexity'])
            axes[0, 1].plot(epochs, perplexity, 'orange', linewidth=2, label='Perplexity')
            axes[0, 1].legend()

        axes[0, 1].set_title('VQ Metrics')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Codebook usage (合併使用統計)
        if 'total_usage' in self.usage_frequency_history:
            epochs, times, usage = zip(*self.usage_frequency_history['total_usage'])
            axes[1, 0].plot(epochs, usage, 'purple', linewidth=2, label='Total Usage')
            axes[1, 0].legend()

        if 'active_codes' in self.usage_frequency_history:
            epochs, times, active = zip(*self.usage_frequency_history['active_codes'])
            axes[1, 0].plot(epochs, active, 'red', linewidth=2, label='Active Codes')
            axes[1, 0].legend()

        axes[1, 0].set_title('Codebook Usage')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Codebook statistics (合併統計數據)
        if 'codebook_mean' in self.codebook_stats_history:
            epochs, times, means = zip(*self.codebook_stats_history['codebook_mean'])
            axes[1, 1].plot(epochs, means, 'brown', linewidth=2, label='Mean')
            axes[1, 1].legend()

        if 'codebook_std' in self.codebook_stats_history:
            steps, times, stds = zip(*self.codebook_stats_history['codebook_std'])
            axes[1, 1].plot(steps, stds, 'green', linewidth=2, label='Std')
            axes[1, 1].legend()

        axes[1, 1].set_title('Codebook Statistics')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Simplified dashboard saved: {self.output_dir / 'training_dashboard.png'}")