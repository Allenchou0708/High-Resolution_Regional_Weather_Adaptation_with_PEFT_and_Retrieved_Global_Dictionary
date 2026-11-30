import torch
import torch.nn as nn
from aurora.batch import Batch
import ipdb

__all__ = ["WeightedL1Loss", "MAE"]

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
    
# not used
class WeightedL1Loss(nn.Module):
    def __init__(self): 
        super(WeightedL1Loss, self).__init__()
               
        return
    def forward(self, prediction: Batch, target: Batch):
        #print("WeightedL1Loss")
        #print("need to check the weights defined for different dataset")
        loss_weights = { 
            "a" : 0.25,
            "b" : 1.0,
            "r" : 2.0,                       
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
            #ipdb.set_trace()
            surf_mean += surf_weights[key]*(torch.mean(abs(prediction.surf_vars[key] - target.surf_vars[key])))
        atoms_mean = 0.0          
        for key in target.atmos_vars:
            atoms_mean += atmos_weights[key]*(torch.mean(abs(prediction.atmos_vars[key] - target.atmos_vars[key])))

        loss = loss_weights["r"]*torch.mean(loss_weights["a"]*surf_mean+loss_weights["b"]*atoms_mean)

        return loss