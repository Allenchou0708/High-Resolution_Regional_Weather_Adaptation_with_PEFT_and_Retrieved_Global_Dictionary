# 階層式 Codebook 架構說明

## 當前實現：按 Pressure Level 分層

### 架構概述
當前實現是按照 **壓力層（Pressure Level）** 進行分層訓練的。

### Codebook 結構
- **14 個獨立的 codebook**：
  - 1 個 `surface` codebook：處理地表變數（2t, 10u, 10v, msl）
  - 13 個壓力層 codebook：每個處理對應壓力層的所有大氣變數
    - `1000`, `925`, `850`, `700`, `600`, `500`, `400`, `300`, `250`, `200`, `150`, `100`, `50`

### Token 分離邏輯
在 `_separate_tokens_by_level` 方法中：
```python
# 對於每個壓力層（例如 1000hPa）
for level_idx, level_pressure in enumerate(atmos_levels):
    # 收集該層所有 5 個大氣變數的 tokens
    for var_idx in range(num_atmos_vars):  # 5 個變數：t, u, v, q, z
        # 收集該變數在該層的 tokens
        level_tokens_list.append(latent_feat[:, token_start:token_end, :])

    # 將所有變數的 tokens 合併，用同一個 codebook 量化
    separated_tokens[level_name] = torch.cat(level_tokens_list, dim=1)  # (B, 5*L, D)
```

### 優點
1. **物理意義明確**：每個壓力層代表不同的高度，具有相似的物理特性
2. **變數共享**：同一層的所有變數（t, u, v, q, z）共享同一個 codebook，可以學習層級特徵
3. **結構簡單**：14 個 codebook，易於管理和追蹤

### 適用場景
- 當地表變數和高空變數的表現差異主要來自於**高度/壓力層**的差異時
- 當同一壓力層的不同變數具有相似的統計特性時

---

## 替代方案：按變數（Variable）分層

### 架構概述
如果按照 **不同變數** 進行分層，需要完全不同的架構設計。

### 可能的 Codebook 結構方案

#### 方案 1：按變數類型分組（推薦）
- **6 個 codebook**：
  - `surface_vars`：地表變數（2t, 10u, 10v, msl）
  - `temperature`：溫度變數（t）在所有壓力層
  - `u_wind`：u 風速變數在所有壓力層
  - `v_wind`：v 風速變數在所有壓力層
  - `humidity`：濕度變數（q）在所有壓力層
  - `geopotential`：位勢高度（z）在所有壓力層

#### 方案 2：完全獨立（最細粒度）
- **9 個 codebook**：
  - `surface_2t`：2m 溫度
  - `surface_10u`：10m u 風速
  - `surface_10v`：10m v 風速
  - `surface_msl`：海平面氣壓
  - `atmos_t`：溫度（t）在所有壓力層
  - `atmos_u`：u 風速在所有壓力層
  - `atmos_v`：v 風速在所有壓力層
  - `atmos_q`：濕度（q）在所有壓力層
  - `atmos_z`：位勢高度（z）在所有壓力層

#### 方案 3：混合分層（最靈活）
- **地表變數**：按變數分層（4 個 codebook）
- **大氣變數**：按變數分層，但每個變數內部可以再按壓力層分組
  - 例如：`t_surface`, `t_low` (1000-700), `t_mid` (600-400), `t_high` (300-50)

### Token 分離邏輯（需要重新實現）
```python
def _separate_tokens_by_variable(self, latent_feat, metadata):
    """
    按變數分離 tokens

    Encoder output structure:
    - (B, L', D) where L' = (1 + C_A * N_L) * L
    - 1: surface
    - C_A: number of atmos vars (5)
    - N_L: number of pressure levels (13)
    """
    separated_tokens = {}

    # 1. Surface variables (first L tokens)
    separated_tokens['surface_vars'] = latent_feat[:, :L, :]

    # 2. For each atmos variable, collect all pressure levels
    for var_idx, var_name in enumerate(['t', 'u', 'v', 'q', 'z']):
        var_tokens_list = []
        for level_idx in range(num_atmos_levels):
            token_start = L + var_idx * (num_atmos_levels * L) + level_idx * L
            token_end = token_start + L
            var_tokens_list.append(latent_feat[:, token_start:token_end, :])

        # Concatenate all levels for this variable
        separated_tokens[var_name] = torch.cat(var_tokens_list, dim=1)  # (B, 13*L, D)

    return separated_tokens
```

### 優點
1. **變數特異性**：每個變數有獨立的 codebook，可以更好地捕捉變數特定的特徵
2. **解決變數差異**：如果地表變數和高空變數的差異主要來自於**變數類型**而非高度，這種方式更合適
3. **靈活性**：可以為不同變數設置不同的 codebook 大小

### 適用場景
- 當不同變數（如溫度 vs 風速）的統計特性差異很大時
- 當地表變數和高空變數的差異主要來自於**變數類型**而非高度時
- 當需要對特定變數進行精細化控制時

---

## 兩種架構的對比

| 特性 | 按 Pressure Level 分層（當前） | 按 Variable 分層 |
|------|-------------------------------|------------------|
| **Codebook 數量** | 14 個（1 surface + 13 levels） | 6-9 個（取決於方案） |
| **分層依據** | 物理高度/壓力 | 變數類型 |
| **Token 組織** | 同一層的所有變數共享 codebook | 同一變數的所有層共享 codebook |
| **物理意義** | 強調垂直結構（高度） | 強調變數特性 |
| **適用問題** | 高度相關的量化差異 | 變數相關的量化差異 |
| **實現複雜度** | 中等 | 中等（需要重新實現分離邏輯） |

---

## 如何選擇？

### 選擇按 Pressure Level 分層（當前）如果：
- ✅ 觀察到地表變數和高空變數的差異主要來自於**高度**
- ✅ 同一壓力層的不同變數具有相似的統計特性
- ✅ 希望利用物理結構（垂直分層）來指導量化

### 選擇按 Variable 分層如果：
- ✅ 觀察到不同變數類型（如溫度 vs 風速）的量化表現差異很大
- ✅ 地表變數和高空變數的差異主要來自於**變數類型**而非高度
- ✅ 需要對特定變數進行精細化控制

---

## 實現按變數分層的步驟

如果需要實現按變數分層，需要修改以下部分：

1. **修改 `HierarchicalSoftVQAdapter`**：
   - 更改 `codebook_configs` 的鍵名（從 pressure levels 改為 variable names）
   - 重新實現 `_separate_tokens_by_level` → `_separate_tokens_by_variable`
   - 更新 `level_names` 為 `variable_names`

2. **修改訓練腳本**：
   - 更新 `_load_model` 中的 codebook 配置
   - 更新 `_load_hierarchical_codebook` 以支持按變數加載 K-means
   - 更新所有追蹤方法以使用變數名稱而非壓力層名稱

3. **更新 K-means 初始化**：
   - K-means 文件命名從 `encoder_output_{codebook_size}_{level_name}_{t_reg}.npy`
   - 改為 `encoder_output_{codebook_size}_{var_name}_{t_reg}.npy`

---

## 總結

**當前實現確實是按照 Pressure Level 分層的**。如果按照不同變數分層，確實需要不同的架構和實現方式。選擇哪種方式取決於您的具體問題和觀察到的量化表現差異。

