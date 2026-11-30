import torch
import torch.nn as nn
from aurora.batch import Batch
import ipdb

__all__ = ["WeightedL1Loss", "MAE", "SmoothL1Loss"]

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