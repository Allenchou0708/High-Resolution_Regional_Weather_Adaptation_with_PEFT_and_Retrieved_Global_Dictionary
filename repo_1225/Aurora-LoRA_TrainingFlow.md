# Aurora LoRA 微調流程詳解

## 📋 目錄
1. [概述](#概述)
2. [LoRA 數學原理](#lora-數學原理)
3. [訓練流程架構圖](#訓練流程架構圖)
4. [關鍵代碼位置與流程](#關鍵代碼位置與流程)
5. [參數更新機制](#參數更新機制)
6. [Checkpoint 保存與載入](#checkpoint-保存與載入)

---

## 概述

本訓練腳本實現了針對 Aurora 模型的 **LoRA (Low-Rank Adaptation)** 微調機制。LoRA 是一種參數高效的微調方法，只訓練少量新增的低秩矩陣，而不修改原始模型權重。

### 核心概念
- **基礎模型 (Base Model)**: AuroraSmall，權重凍結
- **LoRA 層 (LoRA Layers)**: 新增的低秩適配層，僅訓練這些參數
- **目標模組**: `["proj", "qkv"]` - 在這些線性層上添加 LoRA

---

## LoRA 數學原理

### 標準線性層前向傳播

對於一個標準的線性層：

```
y = W₀ · x + b
```

其中：
- `W₀ ∈ ℝ^(d×k)`: 原始權重矩陣（凍結）
- `x ∈ ℝ^k`: 輸入向量
- `y ∈ ℝ^d`: 輸出向量
- `b ∈ ℝ^d`: 偏置項

### LoRA 修改後的前向傳播

LoRA 在原始權重矩陣上添加低秩分解：

```
y = (W₀ + ΔW) · x + b
  = (W₀ + B · A) · x + b
  = W₀ · x + B · A · x + b
```

其中：
- `ΔW = B · A`: LoRA 適配矩陣
- `B ∈ ℝ^(d×r)`: 下投影矩陣（可訓練）
- `A ∈ ℝ^(r×k)`: 上投影矩陣（可訓練）
- `r`: 秩（rank），通常 `r << min(d, k)`

### 參數效率

原始參數數量：`d × k`

LoRA 參數數量：`r × (d + k)`

參數減少比例：
```
參數減少 = 1 - (r × (d + k)) / (d × k)
        = 1 - r × (1/d + 1/k)
```

當 `r << min(d, k)` 時，參數減少非常顯著。

### 縮放因子 (Scaling)

在實際實現中，LoRA 輸出會乘以縮放因子 `α/r`：

```
y = W₀ · x + (α/r) · B · A · x + b
```

其中：
- `α`: `lora_alpha` 參數
- `r`: `r` 參數（rank）

這使得 LoRA 的影響可以通過調整 `α` 來控制，而不需要改變 `r`。

---

## 訓練流程架構圖

```
┌─────────────────────────────────────────────────────────────────┐
│                     初始化階段 (__init__)                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 1. 檢查 peft_config                                       │  │
│  │    self.use_full_finetune = (peft_config is None)       │  │
│  │                                                           │  │
│  │    如果 peft_config ≠ None → 使用 LoRA 微調               │  │
│  │    如果 peft_config = None → 使用完整微調                 │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   模型載入階段 (main_process)                     │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 2. load_model_peft()                                     │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 2.1 創建 AuroraSmall 模型 (use_lora=False)      │ │  │
│  │    │     self.model = AuroraSmall(...)                 │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 2.2 載入基礎權重                                │ │  │
│  │    │     - 從 checkpoint_path (如果存在)             │ │  │
│  │    │     - 或從官方預訓練權重                        │ │  │
│  │    │     self.model.load_state_dict(...)             │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 2.3 添加 LoRA 層                                 │ │  │
│  │    │     self.model = get_peft_model(                 │ │  │
│  │    │         self.model,                              │ │  │
│  │    │         self.peft_config                         │ │  │
│  │    │     )                                             │ │  │
│  │    │                                                   │ │  │
│  │    │     peft_config 包含：                            │ │  │
│  │    │     - target_modules: ["proj", "qkv"]           │ │  │
│  │    │     - r: rank (低秩矩陣的秩)                     │ │  │
│  │    │     - lora_alpha: 縮放因子                       │ │  │
│  │    │     - lora_dropout: Dropout 率                   │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 2.4 配置 Activation Checkpointing                │ │  │
│  │    │     self.model.configure_activation_checkpointing()│ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   優化器設置階段                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 3. optimizer                               │  │
│  │    self.optimizer = torch.optim.AdamW(                   │  │
│  │        self.model.parameters(),  # 只包含可訓練參數      │  │
│  │        lr=1e-4,                                          │  │
│  │        weight_decay=self.weight_decay                    │  │
│  │    )                                                      │  │
│  │                                                           │  │
│  │    注意：只有 LoRA 參數 (B, A) 是可訓練的                │  │
│  │          基礎模型權重 W₀ 被凍結 (requires_grad=False)   │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   訓練循環 (train_epoch)                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 4. 對每個 batch:                                          │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 4.1 前向傳播                                      │ │  │
│  │    │     pred = self.model.forward(input, leadtime)   │ │  │
│  │    │                                                   │ │  │
│  │    │     內部計算：                                    │ │  │
│  │    │     y = W₀ · x + (α/r) · B · A · x + b          │ │  │
│  │    │     ↑      ↑         ↑                          │ │  │
│  │    │     凍結   凍結      可訓練                      │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 4.2 計算損失                                     │ │  │
│  │    │     loss = SmoothL1Loss(pred, label_norm)      │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 4.3 反向傳播                                     │ │  │
│  │    │     loss.backward()                              │ │  │
│  │    │                                                   │ │  │
│  │    │     梯度計算：                                    │ │  │
│  │    │     ∂L/∂B, ∂L/∂A  ← 計算梯度                    │ │  │
│  │    │     ∂L/∂W₀ = 0    ← 基礎權重無梯度（凍結）      │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 4.4 梯度裁剪                                     │ │  │
│  │    │     torch.nn.utils.clip_grad_norm_(              │ │  │
│  │    │         self.model.parameters(),                 │ │  │
│  │    │         max_norm=1.0                             │ │  │
│  │    │     )                                             │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  │    ┌──────────────────────────────────────────────────┐ │  │
│  │    │ 4.5 參數更新                                      │ │  │
│  │    │     optimizer.step()                              │ │  │
│  │    │                                                   │ │  │
│  │    │     只更新 LoRA 參數：                           │ │  │
│  │    │     B ← B - lr · ∂L/∂B                          │ │  │
│  │    │     A ← A - lr · ∂L/∂A                          │ │  │
│  │    │     W₀ 保持不變                                   │ │  │
│  │    └──────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   檢查點保存 (save_model_checkpoint)               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 5. 保存模型狀態                                           │  │
│  │    checkpoint = {                                        │  │
│  │        'model_state_dict': self.model.state_dict(),     │  │
│  │        # 包含：                                          │  │
│  │        # - 基礎權重 W₀ (凍結，但保存以備用)             │  │
│  │        # - LoRA 權重 B, A (已訓練)                     │  │
│  │        'optimizer_state_dict': ...,                     │  │
│  │        'epoch': ...,                                    │  │
│  │        'peft_config': self.peft_config                 │  │
│  │    }                                                      │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 參數更新機制

### 數學表達

#### 損失函數
```
L = SmoothL1Loss(pred, label)
```

#### 前向傳播（對於目標層）
```
y = W₀ · x + (α/r) · B · A · x + b
```

其中：
- `W₀`: 基礎權重（凍結，`requires_grad=False`）
- `B ∈ ℝ^(d×r)`: LoRA 下投影矩陣（可訓練）
- `A ∈ ℝ^(r×k)`: LoRA 上投影矩陣（可訓練）
- `α`: `lora_alpha` 參數
- `r`: `r` 參數（rank）

#### 梯度計算

只有 LoRA 參數會產生梯度：

```
∂L/∂B = (α/r) · (∂L/∂y) · (A · x)ᵀ
∂L/∂A = (α/r) · Bᵀ · (∂L/∂y) · xᵀ
∂L/∂W₀ = 0  (因為 requires_grad=False)
```

#### 參數更新（AdamW）

```
B_{t+1} = B_t - lr · m̂_B / (√v̂_B + ε) - lr · λ · B_t
A_{t+1} = A_t - lr · m̂_A / (√v̂_A + ε) - lr · λ · A_t
W₀ 保持不變
```

其中：
- `m̂_B`, `m̂_A`: Adam 動量項
- `v̂_B`, `v̂_A`: Adam 方差項
- `λ`: `weight_decay` 參數
- `lr`: 學習率（`1e-4`）

---

## Checkpoint 保存與載入

### 保存流程

```
訓練中 → save_model_checkpoint() → checkpoint.pth
```

**保存的鍵**:
- `model_state_dict`:
  - 基礎權重鍵：`backbone.*.weight`, `encoder.*.weight`, ...
  - LoRA 權重鍵：`base_model.model.*.lora_A.default.weight`, `base_model.model.*.lora_B.default.weight`
- `peft_config`: LoRA 配置資訊

### 載入流程（推理模式）

```307:328:byron/repo_1022/Aurora_trainer.py
            # Always use command line parameters to create LoRA layer for inference
            if self.mode == "only_test" and not self.use_full_finetune:
                if log_flag: self.logger.info(f"Creating LoRA layer with command line parameters: r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
                self.model = get_peft_model(self.model, self.peft_config)
                if log_flag: self.logger.info("LoRA layer created successfully")

            # Now load the weights AFTER applying LoRA layer
            if self.mode == "only_test":
                if log_flag: self.logger.info("Loading checkpoint weights with strict=False")
                missing_keys, unexpected_keys = self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                if log_flag: self.logger.info(f"Missing keys: {len(missing_keys)}, Unexpected keys: {len(unexpected_keys)}")
                if missing_keys and log_flag: self.logger.warning(f"Missing keys: {missing_keys[:5]}...")  # Show first 5
                if unexpected_keys and log_flag: self.logger.warning(f"Unexpected keys: {unexpected_keys[:5]}...")  # Show first 5

                # Check if weight loading was successful
                if len(missing_keys) > 100:  # If too many missing keys, weight loading likely failed
                    if log_flag: self.logger.error(f"Too many missing keys ({len(missing_keys)}), weight loading may have failed!")
                    if log_flag: self.logger.error("This may indicate LoRA layer mismatch or corrupted checkpoint")
            elif self.use_full_finetune:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
```

**載入步驟**:
1. 先創建 LoRA 層結構（使用命令行參數）
2. 然後載入權重（包括基礎權重和 LoRA 權重）
3. 使用 `strict=False` 以容忍可能的鍵不匹配

---

## 參數統計

### 參數計數方法 (第 363-377 行)

```363:377:byron/repo_1022/Aurora_trainer.py
    def _count_params(self, log_flag):
        total_param = 0
        trainable_param = 0
        nontrainable_param = 0
        for _, param in self.model.named_parameters():
            total_param += param.numel()
            if param.requires_grad:
                trainable_param += param.numel()
            else:
                nontrainable_param += param.numel()
        percent = round(trainable_param*100/total_param, 4)

        if log_flag: self.logger.info(f"total_param: {str(total_param)}")
        if log_flag: self.logger.info(f"trainable_param(%): {str(percent)}")
```

**輸出範例**:
- `total_param`: 總參數數量（基礎 + LoRA）
- `trainable_param(%)`: 可訓練參數百分比（通常 < 1%，只有 LoRA 參數）

---

## LoRA 配置範例

### 命令行參數 (第 1144-1164 行)

```1144:1164:byron/repo_1022/Aurora_trainer.py
    if args.peft_method is not None and args.r is not None and args.lora_alpha is not None:
        # PEFT
        if args.peft_method == 'lora':
            peft_config = LoraConfig(
                target_modules=["proj", "qkv"],
                inference_mode=False,
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.1,
                use_rslora=True,
            )
        elif args.peft_method == 'dora':
            peft_config = LoraConfig(
                use_dora=True,
                target_modules=["proj", "qkv"],
                inference_mode=False,
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.1,
                use_rslora=False,
            )
        else:
            raise ValueError(f"Unsupported PEFT method: {args.peft_method}")
```

**配置參數說明**:
- `target_modules`: `["proj", "qkv"]` - 在這些模組上添加 LoRA
- `r`: 低秩矩陣的秩（例如：8, 16, 32）
- `lora_alpha`: 縮放因子（通常設為 `2*r` 或 `r`）
- `lora_dropout`: Dropout 率（0.1）
- `use_rslora`: 是否使用 RS-LoRA（LoRA 的變體）

---

## 總結

### LoRA 微調的優勢

1. **參數效率**: 只訓練少量參數（通常 < 1%）
2. **記憶體效率**: 不需要存儲所有參數的梯度
3. **模組化**: 可以輕鬆切換不同的 LoRA 適配
4. **快速訓練**: 訓練速度更快，因為參數更少

### 關鍵要點

1. **基礎權重凍結**: `W₀` 始終保持不變
2. **只訓練 LoRA**: 只有 `B` 和 `A` 矩陣被更新
3. **前向傳播組合**: `y = W₀·x + (α/r)·B·A·x + b`
4. **Checkpoint 包含兩者**: 保存基礎權重和 LoRA 權重

### 代碼流程總結

```
初始化 → 載入基礎模型 → 添加 LoRA 層 → 設置優化器 →
訓練循環（只更新 LoRA） → 保存 Checkpoint（包含基礎+LoRA）
```

---

## 參考資料

- LoRA 原始論文: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- PEFT 庫文檔: [Hugging Face PEFT](https://huggingface.co/docs/peft)

