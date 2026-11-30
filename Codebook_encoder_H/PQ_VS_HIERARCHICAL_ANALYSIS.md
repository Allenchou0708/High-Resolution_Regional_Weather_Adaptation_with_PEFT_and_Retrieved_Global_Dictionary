# Product Quantization (PQ) vs 階層式 Codebook 設計分析

## 一、你的提議：單一 Codebook + PQ 14 子空間

### 1.1 設計概念

**提議架構**：
```
單一 Codebook (256 維)
  ↓
Product Quantization 分解為 14 個子空間
  ↓
14 個子 Codebook（每個 ~18 維，256/14 ≈ 18.3）
  ↓
所有 tokens（無論哪個 pressure level）都使用這 14 個子 codebook 的組合
```

**關鍵特點**：
- **1 個 codebook**，但內部用 PQ 分解
- **14 個子 codebook**，每個量化部分維度（~18 維）
- **所有數據**（地表、1000hPa、...、50hPa）都使用**相同的**14 個子 codebook 組合

### 1.2 與當前設計的對比

| 特性 | 當前設計（階層式） | 提議設計（PQ） |
|------|------------------|---------------|
| **Codebook 數量** | 14 個獨立 codebook | 1 個 codebook（內部 14 個子 codebook） |
| **Codebook 維度** | 每個 256 維（完整） | 每個 ~18 維（部分） |
| **數據分離** | 根據 pressure level 分離 | 不分離，所有數據相同處理 |
| **Codebook 選擇** | 根據 pressure level 選擇對應 codebook | 所有 tokens 使用相同的 14 個子 codebook |
| **針對性** | 每個 level 有專門的 codebook | 所有 level 共享相同的子 codebook |

---

## 二、深度分析：PQ 設計是否適合你的場景？

### 2.1 ❌ **不推薦：原因分析**

#### **原因 1: 違反 PQ 的基本假設**

**PQ 的基本假設**：
- 所有數據來自**相同的分佈**
- 子空間之間**相對獨立**
- 適用於：**同一個向量**的不同維度可以獨立量化

**你的場景**：
- 不同 pressure level 的數據**分佈差異很大**：
  - 地表變數（2t, 10u, 10v, msl）：統計特性與高空完全不同
  - 低層（1000-700 hPa）：對流層下部，溫度較高
  - 高層（300-50 hPa）：平流層，溫度低，風速大
- **數據分佈不同** → 需要不同的 codebook 來適應

**問題**：
- 如果所有 pressure level 都用相同的 14 個子 codebook，模型無法針對不同 level 的特性進行優化
- 地表和高空的數據差異很大，強制使用相同的子 codebook 會導致量化誤差大

#### **原因 2: 子空間維度太小**

**計算**：
- 256 維 ÷ 14 個子空間 ≈ **18.3 維/子空間**

**問題**：
- **18 維太小**，表達能力有限
- 主流 PQ 實踐中，子空間通常至少 **32-64 維**
- 例如：256 維 → 4 個 64 維子空間，或 8 個 32 維子空間
- 14 個子空間意味著每個子空間只有 18 維，可能無法有效表達複雜的氣象模式

**對比**：
- 當前設計：每個 codebook 256 維（完整表達能力）
- PQ 設計：每個子 codebook 18 維（表達能力受限）

#### **原因 3: 失去針對性優勢**

**當前設計的優勢**：
- 每個 pressure level 有**專門的 codebook**
- 可以學習該 level 特有的特徵
- 例如：地表 codebook 可以專門學習地表變數的模式

**PQ 設計的問題**：
- 所有 level 共享相同的子 codebook
- 無法針對不同 level 的特性進行優化
- 可能導致某些 level 的量化誤差大

#### **原因 4: 與數據結構不匹配**

**你的數據結構**：
```
Encoder 輸出: (B, L_total, 256)
  ├─ Surface tokens (L tokens)
  ├─ Level 1000 tokens (5*L tokens, 5 個變數)
  ├─ Level 925 tokens (5*L tokens)
  ├─ ...
  └─ Level 50 tokens (5*L tokens)
```

**當前設計**：
- 根據 pressure level **分離 tokens**
- 每個 level 使用**對應的 codebook**
- ✅ **匹配數據結構**

**PQ 設計**：
- 所有 tokens 使用**相同的**14 個子 codebook
- ❌ **不匹配數據結構**（忽略了 pressure level 的差異）

---

## 三、正確的 PQ 應用方式

### 3.1 ✅ **推薦：階層式 Codebook + 每個內部 PQ**

**正確的架構**：
```
14 個階層式 Codebook（針對不同 pressure level）
  ↓
每個 Codebook 內部使用 Product Quantization
  ↓
例如：
  - Surface Codebook: 256 維 → 2 個 128 維子空間
  - Level 1000 Codebook: 256 維 → 2 個 128 維子空間
  - Level 50 Codebook: 256 維 → 8 個 32 維子空間（高層更複雜）
```

**優點**：
1. **保持針對性**：每個 pressure level 仍有專門的 codebook
2. **降低計算成本**：大 codebook（如 16384）可以用 PQ 降低複雜度
3. **提升使用率**：PQ 可以提升 codebook 使用率（解決你當前的問題）
4. **靈活調整**：不同 level 可以使用不同數量的子空間

**實現示例**：
```python
class HierarchicalPQVQAdapter(nn.Module):
    def __init__(self, e_dim=256):
        self.codebooks = nn.ModuleDict({
            'surface': ProductQuantizationCodebook(
                n_e=2048, e_dim=256, num_subspaces=2  # 2 個 128 維子空間
            ),
            '1000': ProductQuantizationCodebook(
                n_e=2048, e_dim=256, num_subspaces=2
            ),
            # ...
            '50': ProductQuantizationCodebook(
                n_e=16384, e_dim=256, num_subspaces=8  # 8 個 32 維子空間
            ),
        })

    def forward(self, latent_feat, metadata):
        # 1. 根據 pressure level 分離 tokens（保持階層式）
        separated_tokens = self._separate_tokens_by_level(latent_feat, metadata)

        # 2. 每個 level 使用對應的 PQ codebook
        for level_name, tokens in separated_tokens.items():
            codebook = self.codebooks[level_name]
            quantized, loss, stats = codebook(tokens)  # 內部使用 PQ
```

### 3.2 ❌ **不推薦：單一 Codebook + PQ 14 子空間**

**為什麼不推薦**：
1. **違反數據分佈假設**：不同 pressure level 的數據分佈不同
2. **子空間太小**：18 維表達能力有限
3. **失去針對性**：無法針對不同 level 優化
4. **與數據結構不匹配**：忽略了 pressure level 的差異

---

## 四、兩種設計的對比總結

### 4.1 設計 A：當前階層式 Codebook（推薦保持）

**架構**：
- 14 個獨立的完整 codebook（每個 256 維）
- 根據 pressure level 選擇對應 codebook

**優點**：
- ✅ 針對性強：每個 level 有專門的 codebook
- ✅ 實現簡單：結構清晰
- ✅ 符合數據結構：匹配 pressure level 分層
- ✅ 表達能力強：256 維完整表達

**缺點**：
- ⚠️ 計算成本：大 codebook（如 16384）計算成本高
- ⚠️ 使用率問題：當前 Perplexity 低（但這是超參數問題，不是架構問題）

### 4.2 設計 B：單一 Codebook + PQ 14 子空間（不推薦）

**架構**：
- 1 個 codebook，內部用 PQ 分解為 14 個子空間
- 所有 tokens 使用相同的 14 個子 codebook

**優點**：
- ✅ 計算成本低：子 codebook 小（18 維）
- ✅ 實現簡單：不需要分離 tokens

**缺點**：
- ❌ 違反數據分佈假設：不同 level 數據分佈不同
- ❌ 子空間太小：18 維表達能力有限
- ❌ 失去針對性：無法針對不同 level 優化
- ❌ 與數據結構不匹配：忽略 pressure level 差異

### 4.3 設計 C：階層式 Codebook + 每個內部 PQ（進階優化）

**架構**：
- 14 個階層式 codebook
- 每個 codebook 內部使用 Product Quantization

**優點**：
- ✅ 保持針對性：每個 level 有專門的 codebook
- ✅ 降低計算成本：大 codebook 可以用 PQ
- ✅ 提升使用率：PQ 可以提升 codebook 使用率
- ✅ 靈活調整：不同 level 可以使用不同子空間數

**缺點**：
- ⚠️ 實現複雜度較高
- ⚠️ 需要調整子空間劃分

---

## 五、建議與結論

### 5.1 當前問題的根本原因

**你的問題**：
- RMSE 改善緩慢
- Perplexity 低（130 vs 目標 500+）
- Dead codes 多（25%）

**根本原因**：
- ❌ **不是架構問題**（階層式設計是正確的）
- ✅ **是超參數問題**：
  - `entropy_weight` 太低（已調整為 4.0）
  - `lr_codebook` 太低（已調整為 5e-4）
  - Loss 權重不平衡

### 5.2 建議

#### **短期（立即）**：
1. ✅ **保持當前階層式設計**
2. ✅ **使用調整後的超參數重新訓練**
3. ✅ **監控 Perplexity 是否提升至 400-600**

#### **中期（1-2 週）**：
1. **實現分層 Perplexity 監控**
   - 追蹤每個 pressure level 的 Perplexity
   - 識別哪些層的 codebook 使用率低

2. **分層 Codebook Size 調整**
   - 根據監控結果，調整不同層的 codebook size
   - 例如：高層使用更大的 codebook（8192-16384）

#### **長期（1-2 個月）**：
1. **考慮階層式 + PQ 組合**
   - 如果分層 size 調整後效果仍不理想
   - 在高層 codebook 中使用 Product Quantization
   - 例如：Level 50 codebook（16384 大小）→ PQ 8 個子空間

### 5.3 結論

**❌ 不推薦：單一 Codebook + PQ 14 子空間**

**理由**：
1. 違反 PQ 的基本假設（數據分佈不同）
2. 子空間太小（18 維）
3. 失去針對性優勢
4. 與數據結構不匹配

**✅ 推薦：保持階層式設計，優化超參數**

**理由**：
1. 架構正確，符合主流實踐
2. 當前問題是超參數，不是架構
3. 先解決超參數問題，再考慮進階優化

**✅ 未來可考慮：階層式 + PQ 組合**

**理由**：
1. 保持針對性
2. 降低計算成本
3. 提升 codebook 使用率

---

## 六、實驗建議

如果你想驗證 PQ 的效果，建議做以下對比實驗：

### 實驗 1：當前設計 vs 調整超參數後
- **A組**：當前階層式設計 + 原超參數（entropy_weight=2.0, lr=1e-4）
- **B組**：當前階層式設計 + 新超參數（entropy_weight=4.0, lr=5e-4）

**目標**：驗證問題是超參數還是架構

### 實驗 2：階層式 vs 階層式+PQ（進階）
- **A組**：純階層式（14 個完整 codebook）
- **B組**：階層式 + PQ（每個 codebook 內部使用 PQ）

**目標**：驗證 PQ 是否能提升 codebook 使用率

### 實驗 3：單一 Codebook + PQ（不推薦，但可驗證）
- **A組**：當前階層式設計
- **B組**：單一 codebook + PQ 14 子空間

**目標**：驗證 PQ 設計是否真的不適合（預期效果較差）

---

**生成時間**：2026-01-16
**分析基於**：當前階層式設計、Product Quantization 理論、主流實踐

