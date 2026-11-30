import torch
import torch.nn as nn
from aurora.batch import Batch
import ipdb

__all__ = ["WeightedL1Loss", "MAE", "SmoothL1Loss", "AuroraVQLoss", "compute_aurora_vq_loss"]

class SmoothL1Loss(nn.Module):
    def __init__(self, beta=1.0):
        super(SmoothL1Loss, self).__init__()
        self.beta = beta
        return
    def forward(self, pred: Batch, y: Batch):
        var_nums=len(pred.surf_vars.keys())+len(pred.atmos_vars.keys())
        # surf_vars
        surf_loss = 0.0
        atmos_loss = 0.0
        # mean loss of each var in a mini batch
        for key in pred.surf_vars.keys(): # ["2t", "10u", "10v", "msl"]
            diff = pred.surf_vars[key] - y.surf_vars[key]
            # Apply Smooth L1 Loss
            abs_diff = torch.abs(diff)
            smooth_l1 = torch.where(abs_diff < self.beta,
                                 0.5 * abs_diff ** 2 / self.beta,
                                 abs_diff - 0.5 * self.beta)
            surf_loss += torch.mean(torch.mean(smooth_l1, dim = (-2,-1)))
            # print("surf_loss", surf_loss)
        for key in pred.atmos_vars.keys(): # ["t", "u", "v", "q", "z"]
            diff = pred.atmos_vars[key] - y.atmos_vars[key]
            # Apply Smooth L1 Loss
            abs_diff = torch.abs(diff)
            smooth_l1 = torch.where(abs_diff < self.beta,
                                 0.5 * abs_diff ** 2 / self.beta,
                                 abs_diff - 0.5 * self.beta)
            atmos_loss += torch.mean(torch.mean(smooth_l1, dim = (-3,-2,-1)))
            # print("atmos_loss", atmos_loss)

        # average loss of all the vars
        loss = (surf_loss+atmos_loss)/var_nums

        return loss

class MAE(nn.Module):
    def __init__(self):
        super(MAE, self).__init__()
        return
    def forward(self, pred: Batch, y: Batch):
        var_nums=len(pred.surf_vars.keys())+len(pred.atmos_vars.keys())
        # surf_vars
        surf_loss = 0.0
        atmos_loss = 0.0
        # mean loss of each var in a mini batch
        for key in pred.surf_vars.keys(): # ["2t", "10u", "10v", "msl"]
            surf_loss += torch.mean(torch.mean(abs(pred.surf_vars[key]-y.surf_vars[key]), dim = (-2,-1)))
            # print("surf_loss", surf_loss)
        for key in pred.atmos_vars.keys(): # ["t", "u", "v", "q", "z"]
            atmos_loss += torch.mean(torch.mean(abs(pred.atmos_vars[key]-y.atmos_vars[key]), dim = (-3,-2,-1)))
            # print("atmos_loss", atmos_loss)

        # average loss of all the vars
        loss = (surf_loss+atmos_loss)/var_nums

        return loss

class WeightedL1Loss(nn.Module):
    def __init__(self, beta=1.0):
        super(WeightedL1Loss, self).__init__()
        self.beta = beta
        return

    def forward(self, prediction: Batch, target: Batch):
        VS = len(target.surf_vars.keys())
        VA = len(target.atmos_vars.keys())
        total_vars = VS + VA

        loss_weights = {
            "a" : 0.25,
            "b" : 1.0,
        }
        surf_weights = {
            "msl": 1.5,
            "10u": 0.77,
            "10v": 0.66,
            "2t": 3.0,
        }
        atmos_weights = {
            "z": 2.8,
            "q": 0.78,
            "t": 1.7,
            "u": 0.87,
            "v": 0.6,
        }

        surf_mean = 0.0
        for key in target.surf_vars:
            # Smooth L1 Loss
            diff = prediction.surf_vars[key] - target.surf_vars[key]
            abs_diff = torch.abs(diff)
            smooth_l1 = torch.where(abs_diff < self.beta,
                                 0.5 * abs_diff ** 2 / self.beta,
                                 abs_diff - 0.5 * self.beta)
            surf_mean += surf_weights[key] * torch.mean(torch.mean(smooth_l1, dim=(-2,-1)))

        atoms_mean = 0.0
        for key in target.atmos_vars:
            # Smooth L1 Loss
            diff = prediction.atmos_vars[key] - target.atmos_vars[key]
            abs_diff = torch.abs(diff)
            smooth_l1 = torch.where(abs_diff < self.beta,
                                 0.5 * abs_diff ** 2 / self.beta,
                                 abs_diff - 0.5 * self.beta)
            atoms_mean += atmos_weights[key] * torch.mean(torch.mean(smooth_l1, dim=(-3,-2,-1)))

        # 添加總體變數數量正規化項 1/(VS + VA)
        loss = (1.0 / total_vars) * (loss_weights["a"]*surf_mean + loss_weights["b"]*atoms_mean)

        # Check for numerical instability
        if torch.isnan(loss) or torch.isinf(loss):
            # Return a small constant loss instead of NaN/Inf
            return torch.tensor(0.1, device=loss.device, requires_grad=True)

        return loss

class AuroraVQLoss(nn.Module):
    """Aurora VQ Loss combining reconstruction loss, quantization loss, and optional alignment/commitment losses.

    This loss function is specifically designed for Aurora model with Vector Quantization,
    combining the standard Aurora reconstruction loss with VQ-specific losses.
    """
    def __init__(self, reco_weight=1.0, vq_weight=1.0, align_weight=0.0, beta=1.0, commit_weight=0.5):
        super(AuroraVQLoss, self).__init__()
        self.reco_weight = reco_weight      # Weight for reconstruction loss
        self.vq_weight = vq_weight          # Weight for VQ loss (entropy or similar)
        self.align_weight = align_weight    # Weight for L_align loss (semantic alignment)
        self.beta = beta                    # Beta for Smooth L1 Loss
        self.commit_weight = commit_weight  # Weight for commitment loss between z_proj and z_q

        # Initialize the base loss functions
        self.mae_loss = MAE()
        self.smooth_l1_loss = SmoothL1Loss(beta=beta)

    def forward(self, pred: Batch, target: Batch, vq_loss: torch.Tensor, vq_stats: dict = None):
        """Forward pass to compute combined loss.

        Args:
            pred: Predicted batch from Aurora model
            target: Ground truth batch
            vq_loss: Vector quantization loss from AuroraVQ (e.g., entropy loss)
            vq_stats: VQ statistics (optional, for logging). May contain:
                - 'align_loss' for L_align
                - 'z_proj' and 'z_q' for commitment loss
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary containing individual loss components
        """
        # Reconstruction loss using Aurora's standard SmoothL1
        reco_loss = self.smooth_l1_loss(pred, target)

        align_loss = None
        commit_loss = None

        # Extract align_loss from vq_stats if available
        if vq_stats is not None and 'align_loss' in vq_stats:
            align_loss = vq_stats['align_loss']
            if isinstance(align_loss, torch.Tensor):
                # Ensure it's a scalar tensor
                if align_loss.dim() > 0:
                    align_loss = align_loss.mean()

            # Convert negative cosine similarity to non-negative loss
            # align_loss = -cosine_sim, so we convert to (1 - cosine_sim) for non-negative loss
            # Range: cosine_sim ∈ [-1, 1] -> align_loss ∈ [-1, 1] -> converted_loss ∈ [0, 2]
            # Formula: 1 - cosine_sim = 1 + align_loss (since align_loss = -cosine_sim)
            if isinstance(align_loss, torch.Tensor):
                align_loss = 1.0 + align_loss  # Convert from [-1, 1] to [0, 2]
            else:
                align_loss = 1.0 + align_loss  # Convert from [-1, 1] to [0, 2]

        # Commitment loss between projected latent (z_proj) and quantized latent (z_q)
        if (self.commit_weight > 0.0 and vq_stats is not None and
                ('z_proj' in vq_stats) and ('z_q' in vq_stats)):
            z_proj = vq_stats['z_proj']
            z_q = vq_stats['z_q']
            if isinstance(z_proj, torch.Tensor) and isinstance(z_q, torch.Tensor):
                # L2 commitment: encourage z_q ≈ z_proj
                commit_loss = (z_q - z_proj).pow(2).mean()

        # Combine losses: reconstruction + VQ + alignment + commitment
        total_loss = self.reco_weight * reco_loss + self.vq_weight * vq_loss
        if align_loss is not None and self.align_weight > 0:
            total_loss = total_loss + self.align_weight * align_loss
        if commit_loss is not None and self.commit_weight > 0:
            total_loss = total_loss + self.commit_weight * commit_loss

        # Prepare loss dictionary for logging
        loss_dict = {
            'total_loss': total_loss,
            'reco_loss': reco_loss,
            'vq_loss': vq_loss,
        }

        # Add align_loss to loss_dict if computed
        if align_loss is not None:
            loss_dict['align_loss'] = align_loss

        # Add commitment loss if computed
        if commit_loss is not None:
            loss_dict['commit_loss'] = commit_loss

        # Add VQ statistics if available
        if vq_stats is not None:
            if 'perplexity' in vq_stats:
                loss_dict['vq_perplexity'] = vq_stats['perplexity']
            if 'mean_distance' in vq_stats:
                loss_dict['vq_mean_distance'] = vq_stats['mean_distance']

        return total_loss, loss_dict

def compute_aurora_vq_loss(pred: Batch, target: Batch, vq_loss: torch.Tensor,
                          loss_type: str = 'weighted', reco_weight: float = 1.0,
                          vq_weight: float = 1.0, beta: float = 1.0,
                          vq_stats: dict = None):
    """
    Convenience function to compute Aurora VQ loss.

    Args:
        pred: Predicted batch from Aurora model
        target: Ground truth batch
        vq_loss: Vector quantization loss from AuroraVQ
        loss_type: Type of reconstruction loss ('mae', 'weighted', 'smooth_l1')
        reco_weight: Weight for reconstruction loss
        vq_weight: Weight for VQ loss
        beta: Beta for Smooth L1 Loss
        vq_stats: VQ statistics (optional, for logging)
    Returns:
        total_loss: Combined loss
        loss_dict: Dictionary containing individual loss components
    """
    if loss_type == 'mae':
        reco_loss = MAE()(pred, target)
    elif loss_type == 'weighted':
        reco_loss = WeightedL1Loss(beta=beta)(pred, target)
    elif loss_type == 'smooth_l1':
        reco_loss = SmoothL1Loss(beta=beta)(pred, target)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Total loss combining reconstruction and VQ loss
    total_loss = reco_weight * reco_loss + vq_weight * vq_loss

    # Prepare loss dictionary for logging
    loss_dict = {
        'total_loss': total_loss,
        'reco_loss': reco_loss,
        'vq_loss': vq_loss,
    }

    # Add VQ statistics if available
    if vq_stats is not None:
        if 'perplexity' in vq_stats:
            loss_dict['vq_perplexity'] = vq_stats['perplexity']
        if 'mean_distance' in vq_stats:
            loss_dict['vq_mean_distance'] = vq_stats['mean_distance']

    return total_loss, loss_dict
