import ipdb #
import sys
import random
import logging
import os
import gc #
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import csv
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler #
from torch.optim.lr_scheduler import CosineAnnealingLR
from skimage.transform import resize

from peft import LoraConfig, get_peft_model #
from aurora.model.aurora import Aurora, AuroraSmall
from aurora import rollout
from aurora.batch import Batch, Metadata
from aurora.utils.loss import MAE, MAE_smooth # Smooth L1 loss
from aurora.utils.metrics import my_mae_val, my_rmse_val, my_smooth_rmse_val

# 1-step dataset
#from dataloader_cwa import CWA
#from dataloader_hrrr import HRRR
from dataset_ph import Raw_ERA5, Global_ERA5_month
import argparse

import torch.nn.functional as F

class Aurora_trainer:
    def __init__(self, train_loader, val_loader, test_loader, lr, epochs, log_file, model_name, steps=1, leadtime=6):
        self.logger = self._setup_logger(log_file)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.load_model_peft() # load model
        # print(self.model)
        self.epochs = epochs
        self.epoch = 0
        self.lr = lr
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.criterion = MAE_smooth() # opt: MAE_smooth()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
         
        
        # The selected variable?
        self.vars = {
            "surf_vars": ["2t", "10u", "10v", "msl"],
            "atmos_vars": ["t", "u", "v", "q", "z"],
            "static_vars": ["z", "slt", "lsm"],
        }
        
        self.mean_training_losses = []
        self.mean_validating_losses = []
        self.lrs = []
        self.scaler = GradScaler()

        self.metric_per_var_dict = {}
        self.model_name = model_name
        self.steps = steps
        self.leadtime = leadtime
    def _setup_logger(self, log_file):
        if not os.path.exists(log_file):
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            with open(log_file, 'w'):
                pass

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
            logging.FileHandler(log_file), 
            logging.StreamHandler()
            ]
        )
        return logging.getLogger()

    def _set_seed(self, seed=42):
        sys.setrecursionlimit(100000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def load_model_peft(self):
        # create model by huggingface peft https://huggingface.co/docs/peft/index
        self.logger.info("load_model_peft")
        
        self.model = AuroraSmall(
            use_lora=False,  # Model was not fine-tuned.
            autocast=True
        )
        # self.model = Aurora(
        #     use_lora=True,
        #     autocast=True
        # )
        
        self.logger.info("loading checkpoint model")
        self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")
        # self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-pretrained.ckpt")
        # self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-finetuned.ckpt")
            
        # peft_config = LoraConfig(
        #     target_modules=["proj", "qkv"],
        #     inference_mode=False, 
        #     r=64, 
        #     lora_alpha=32, # originally set as 8, 128 is a empirical values
        #     lora_dropout=0.0,
        # )

        # Config following Pei-Heng's TAAI best model
        peft_config = LoraConfig(
            target_modules=["proj", "qkv"],
            inference_mode=False, 
            r=128,
            lora_alpha=256,
            lora_dropout=0.1,
        )

        # peft_config = LoraConfig(
        #     target_modules=["proj", "qkv"],
        #     inference_mode=False, 
        #     r=128,
        #     lora_alpha=32,
        #     lora_dropout=0.05,
        # )

        self.model = get_peft_model(self.model, peft_config)
        self._count_params()  # Verify correct trainable parameters
        self.logger.info("LoRA model updated from r=256 → r=64. Ready for fine-tuning on new data!")

        # self.model.print_trainable_parameters()
        self.model.to(self.device)
        self.model.configure_activation_checkpointing()
        
        # print(self.model)

    def _count_params(self):
        total_param = 0
        trainable_param = 0
        nontrainable_param = 0
        for _, param in self.model.named_parameters():
            total_param += param.numel()
            if param.requires_grad:
                trainable_param += param.numel()
            else: 
                nontrainable_param += param.numel()

        self.logger.info(f"total_param: {str(total_param)}")
        self.logger.info(f"trainable_param: {str(trainable_param)}")
        self.logger.info(f"nontrainable_param: {str(nontrainable_param)}")
        
    def main_process(self):

        self._set_seed()

        for epoch in range(self.epochs):
            self.epoch = epoch
            self.train_epoch()
            #self.valid_epoch()
            if(epoch % 5 == 0):
                self.test_epoch()
        self.test_epoch() 

    def train_epoch(self):
        self.logger.info(f"Training Epoch {self.epoch+1} start")
        train_loss = 0.0 
        self.model.float().to(self.device)

        for train_input, train_label in tqdm(self.train_loader, dynamic_ncols=True):
            current_times = []
            predict_times = []
            for current_time in train_input["time"]:
                current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
            # temp modified for 1 step, also in valid_epoch and test_epoch
            # for predict_time in train_label["time"]:
            for i in range(self.steps):
                for predict_time in train_label[i]["time"]:
                    predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))   

            static_vars = {k: train_input["static_vars"][k][0] for k in self.vars["static_vars"]}
            lat = train_input["lat"][0]
            lon = train_input["lon"][0]
            atmos_levels = tuple(int(level) for level in train_input["atmos_levels"][0])

            input = Batch(
                surf_vars=train_input["surf_vars"],
                static_vars=static_vars,
                atmos_vars=train_input["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=current_times,
                    atmos_levels=atmos_levels,
                )
            ).to(self.device)
            label = Batch(
                surf_vars=train_label[0]["surf_vars"],
                static_vars=static_vars,
                atmos_vars=train_label[0]["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=predict_times,
                    atmos_levels=atmos_levels,
                )
            ).to(self.device)

            #####TODO#####
            # Superes: downsample label for intermediate supervision
            # label_low = self.downsample_label(label, scale=0.5) # downsample label for intermediate supervision
            # label_low = label_low.to(self.device)
            #####TODO#####

            self.model.train()
            self.optimizer.zero_grad()
            
            
            #####TODO#####
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                pred = self.model.forward(input)
                loss = self.criterion(pred, label)
                #print(f"loss: {loss.item()}")
                # loss_low = 0.2 * self.criterion(pred_low, label_low) # intermediate supervision
                # #print(f"loss_low: {loss_low.item()}")
                # loss = loss + loss_low
            #####TODO#####

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            train_loss+=loss.item()
            #print(f"train_loss: {train_loss/len(self.train_loader)}")
            del train_input,train_label,input,label,pred,loss
            gc.collect()
        
        self.logger.info(f"Training Epoch {self.epoch+1} finished")
        self.mean_training_losses.append(train_loss/len(train_loader))
        self.logger.info(f"train losses: {self.mean_training_losses}")

        # save model, changing maching must revise  
        root = "/home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora" # NTU Server

        save_model_dir = f"{root}/weights_era5_us/{self.model_name}/"
        if not os.path.exists(save_model_dir):
            os.makedirs(save_model_dir, exist_ok=True)
        torch.save(self.model.state_dict(), f"{root}/weights_era5_us/{self.model_name}/checkpoint_{self.epoch}.pth")

    #####TODO#####
    def downsample_label(self, label: Batch, scale: float = 0.5) -> Batch: # scale 看要縮多小
        def resize_tensor(t: torch.Tensor, scale: float):
            """
            Resize tensor with anti-aliasing. Supports 3D, 4D, 5D tensors.
            Args:
                t: (B, H, W) or (B, C, H, W) or (B, 1, D, H, W)
                scale: scaling factor
            Returns:
                torch.Tensor resized, same device as input
            """
            t_np = t.cpu().numpy()
            shape = t_np.shape

            if t_np.ndim == 4:  # (B, T, H, W)
                B, C, H, W = shape
                new_H, new_W = int(H * scale), int(W * scale)
                t_resized = np.stack([
                    np.stack([resize(t_np[b, c], (new_H, new_W), anti_aliasing=True) for c in range(C)], axis=0)
                    for b in range(B)
                ])
            elif t_np.ndim == 5: # (B, T, C, H, W)
                B, C, D, H, W = shape
                new_H, new_W = int(H * scale), int(W * scale)
                t_resized = np.stack([
                    np.stack([
                        resize(t_np[b, c, d], (new_H, new_W), anti_aliasing=True)
                        for d in range(D)
                    ], axis=0)
                    for b in range(B) for c in range(C)
                ])
                t_resized = t_resized.reshape(B, C, D, new_H, new_W)
            else:
                raise ValueError(f"Unexpected tensor shape {shape}")

            return torch.from_numpy(t_resized).to(t.device).float()

        # Downsample surface vars
        surf_vars_low = {k: resize_tensor(v, scale) for k, v in label.surf_vars.items()}
        # Downsample atmospheric vars
        atmos_vars_low = {k: resize_tensor(v, scale) for k, v in label.atmos_vars.items()}

        # MAE only calculates over surf and atmos vars, so others are kept the same for now
        return Batch(
            surf_vars=surf_vars_low,
            static_vars=label.static_vars,
            atmos_vars=atmos_vars_low,
            metadata=label.metadata,
        )
    #####TODO#####

    def valid_epoch(self):
        self.logger.info(f"Validating Epoch {self.epoch+1} start")
        val_loss = 0.0
        self.model.float().to(self.device).eval()
        with torch.inference_mode():
            # add_metric_dict = {}
            for val_input, val_label in tqdm(self.val_loader, dynamic_ncols=True):
                current_times = []
                predict_times = []
                for current_time in val_input["time"]:
                    current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
                for i in range(self.steps):
                    for predict_time in val_label[i]["time"]: 
                        predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))   

                static_vars = {k: val_input["static_vars"][k][0] for k in self.vars["static_vars"]}
                lat = val_input["lat"][0]
                lon = val_input["lon"][0]
                atmos_levels = tuple(int(level) for level in val_input["atmos_levels"][0])

                input = Batch(
                    surf_vars=val_input["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=val_input["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=current_times,
                        atmos_levels=atmos_levels,
                    )
                ).to(self.device)
                label = Batch(
                    surf_vars=val_label[0]["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=val_label[0]["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=predict_times,
                        atmos_levels=atmos_levels,
                    )
                ).to(self.device)
                p_pred = self.model.forward(input)
                loss = self.criterion(p_pred, label)
                val_loss+=loss.item()
                del val_input, val_label, input, label, p_pred
                gc.collect()
                torch.cuda.empty_cache()

        self.logger.info(f"Validating Epoch {self.epoch+1} finished")
        self.mean_validating_losses.append(val_loss/len(val_loader))
        self.logger.info(f"val losses: {self.mean_validating_losses}")                

    def test_epoch(self):
        self.logger.info("start testing")
        self.model = self.model.float().to(self.device)
        self.model.eval()
        with torch.inference_mode():
            add_metric_dict = {}
            for test_input, test_label in tqdm(self.test_loader, dynamic_ncols=True):
                current_times = []
                predict_times = []
                for current_time in test_input["time"]:
                    current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
                for i in range(self.steps):
                    for predict_time in test_label[i]["time"]: 
                        predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))   

                static_vars = {k: test_input["static_vars"][k][0] for k in self.vars["static_vars"]}
                lat = test_input["lat"][0]
                lon = test_input["lon"][0]
                atmos_levels = tuple(int(level) for level in test_input["atmos_levels"][0])

                input = Batch(
                    surf_vars=test_input["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=test_input["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=current_times,
                        atmos_levels=atmos_levels,
                    )
                ).to(self.device)
                label = Batch(
                    surf_vars=test_label[0]["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=test_label[0]["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=predict_times,
                        atmos_levels=atmos_levels,
                    )
                ).to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.float32): # Superes: add autocast for bug fix
                    p_pred = self.model.forward(input)
                metric_dict = {}
                metric_dict.update(my_mae_val(p_pred, label, self.vars, 0))

                # Original RMSE
                metric_dict.update(my_rmse_val(p_pred, label, self.vars, 0))
                # Smooth RMSE, eps is a small constant (ϵ) added inside square root or division operations
                # metric_dict.update(my_smooth_rmse_val(p_pred, label, self.vars, 0, eps=1e-6))

                def check_batch_for_nan_inf(batch, name="batch"):
                    for key in batch.__dict__:
                        value = getattr(batch, key)
                        if isinstance(value, torch.Tensor):
                            if torch.isnan(value).any():
                                print(f"{name}.{key} contains NaN")
                            if torch.isinf(value).any():
                                print(f"{name}.{key} contains Inf")
                        elif hasattr(value, '__dict__'):  # For nested Metadata
                            check_batch_for_nan_inf(value, name=f"{name}.{key}")
                        else:
                            pass  # Skip non-tensors

                check_batch_for_nan_inf(input, name="input")
                check_batch_for_nan_inf(p_pred, name="pred")
                check_batch_for_nan_inf(label, name="label")
                                
                # Original code
                for metric in metric_dict.keys(): # ['my_mae', 'my_rmse']
                    if not add_metric_dict:
                        add_metric_dict.update(metric_dict)
                    else: # add metric
                        # surf_vars
                        for k in self.vars['surf_vars']:
                            add_metric_dict[metric]['surf_vars'][k]+=metric_dict[metric]['surf_vars'][k] 
                        # atmos_vars
                        for k in self.vars['atmos_vars']:
                            add_metric_dict[metric]['atmos_vars'][k] += metric_dict[metric]['atmos_vars'][k]
                
                del test_input, test_label, input, label, p_pred
                gc.collect()
                torch.cuda.empty_cache()

            # calculate average metric
            # self.logger.info("===calculate metrics===")
            total_samples = len(self.test_loader.dataset)
            for key in add_metric_dict.keys(): #['my_mae', 'my_rmse']
                self.metric_per_var_dict[key]={}
                # surf_vars
                for k in self.vars['surf_vars']:
                    add_metric_dict[key]['surf_vars'][k] = add_metric_dict[key]['surf_vars'][k]/total_samples
                self.metric_per_var_dict[key].update(add_metric_dict[key]['surf_vars'])
                # atmos_vars
                for k in self.vars['atmos_vars']: # average each var in 'atmos_vars'
                    add_metric_dict[key]['atmos_vars'][k] = add_metric_dict[key]['atmos_vars'][k]/total_samples
                self.metric_per_var_dict[key].update(add_metric_dict[key]['atmos_vars'])
            
            self.logger.info("testing compelete")
            self.logger.info(f"train losses: {self.mean_training_losses}")
            self.logger.info(f"val losses: {self.mean_validating_losses}")
            self.save_metrics()

    def save_metrics(self):
        # root = "/home/oopd1011/aurora"
        # self.logger.info("metric_per_var_dict")
        # self.logger.info(self.metric_per_var_dict)

        # metric_file_dir = f"{root}/evaluation_metrics/"
        # if not os.path.exists(metric_file_dir):
        #     os.makedirs(metric_file_dir, exist_ok=True)

        # # save metric per var as 'metric_per_var.pickle'
        # file_path = os.path.join(metric_file_dir, f'Test_r256_LR1e-3_5epoch_LoRA_AuroraSmall_checkpoint_{self.epoch}_metric_per_var.pickle')
        # with open(file_path, 'wb') as f:
        #     pickle.dump(self.metric_per_var_dict, f)

        t2m = self.metric_per_var_dict["my_rmse_1"]["2t"].item()
        u10 = self.metric_per_var_dict["my_rmse_1"]["10u"].item()
        t = self.metric_per_var_dict["my_rmse_1"]["t"].tolist()
        z = self.metric_per_var_dict["my_rmse_1"]["z"].tolist()
        
        #atmos_levels = [1000, 925, 850, 700, 500, 300, 150, 50]
        atmos_levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50] # Full 13 levels
        num_levels = len(atmos_levels)

        for i in range(self.steps): # modified
            t2m = self.metric_per_var_dict[f"my_rmse_{i+1}"]["2t"].item()
            u10 = self.metric_per_var_dict[f"my_rmse_{i+1}"]["10u"].item()
            v10 = self.metric_per_var_dict[f"my_rmse_{i+1}"]["10v"].item()
            msl = self.metric_per_var_dict[f"my_rmse_{i+1}"]["msl"].item()
            u = self.metric_per_var_dict[f"my_rmse_{i+1}"]["u"].tolist()
            v = self.metric_per_var_dict[f"my_rmse_{i+1}"]["v"].tolist()
            t = self.metric_per_var_dict[f"my_rmse_{i+1}"]["t"].tolist()
            q = self.metric_per_var_dict[f"my_rmse_{i+1}"]["q"].tolist()
            z = self.metric_per_var_dict[f"my_rmse_{i+1}"]["z"].tolist()
        self.logger.info("my_rmse results")
        self.logger.info(f"t2m: {t2m}")
        self.logger.info(f"u10: {u10}")
        self.logger.info(f"t850: {t[2]}")
        self.logger.info(f"z500: {z[5]}")

        # Build CSV output path
        csv_dir = os.path.join(root, "csv_outputs", self.model_name)
        os.makedirs(csv_dir, exist_ok=True)

        csv_file_path = os.path.join(csv_dir, f"checkpoint_{self.epoch}.csv")
        with open(csv_file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Variable', 'Value'])
            writer.writerow(['t2m', t2m])
            writer.writerow(['u10', u10])
            writer.writerow(['v10', v10])
            writer.writerow(['msl', msl])
            for j in range(num_levels):
                writer.writerow([f'u{atmos_levels[num_levels-1-j]}', u[num_levels-1-j]])
            for j in range(num_levels):
                writer.writerow([f'v{atmos_levels[num_levels-1-j]}', v[num_levels-1-j]])
            for j in range(num_levels):
                writer.writerow([f't{atmos_levels[num_levels-1-j]}', t[num_levels-1-j]])
            for j in range(num_levels):
                writer.writerow([f'q{atmos_levels[num_levels-1-j]}', q[num_levels-1-j]])
            for j in range(num_levels):
                writer.writerow([f'z{atmos_levels[num_levels-1-j]}', z[num_levels-1-j]])
        
        print(f"Results saved to {csv_file_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Aurora Trainer')
    parser.add_argument('--model_name', type=str, required=True, help='Name of the model')
    parser.add_argument('--dev', action='store_true', help='Use dev dataset')
    args = parser.parse_args()

    
    root = "/home/aimlab/13level_local"  # NTU Server
    batch_size = 24
    train_dataset = Raw_ERA5(split='train', root=root, leadtime=6, step=1, dev=args.dev)
    
    aaa = train_dataset[0]

    print("end")