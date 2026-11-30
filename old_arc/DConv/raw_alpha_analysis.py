#!/usr/bin/env python3
import torch
import torch.nn.functional as F
import os
import sys
import argparse
from datetime import timedelta

sys.path.append('/scratch1/byron/DConv_1024')

try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    from aurora.model.swin3d_vq import Swin3DTransformerBackboneWithVQ
    print("Dependencies loaded successfully.")
except ImportError as e:
    print(f"Error importing model components: {e}")
    sys.exit(1)

def load_model_and_extract_alpha(checkpoint_path: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    print(f"\n--- Modol Initialization ---")

    model = AuroraSmallWithVQ(
        codebook_size=16384,
        vq_sigma=0.25,
        use_lora=False,
        autocast=False,
        use_vq_dconv=True,
        vq_dconv_atoms=16384,
    ).to('cpu')

    print(f"VQDConv Activated.")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    try:
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

    except Exception as e:
        print(f"{e}")

    # --- get raw_alpha ---

    raw_alpha_tensor = None
    raw_alpha_path = None
    if 'model_state_dict' in checkpoint:
        for key in checkpoint['model_state_dict'].keys():
            if 'raw_alpha' in key:
                raw_alpha_tensor = checkpoint['model_state_dict'][key]
                raw_alpha_path = key
                break

    if raw_alpha_tensor is not None:
        print(f"raw_alpha: {raw_alpha_tensor}")
        print(f"tensor shape: {raw_alpha_tensor.shape}")
        print(f"tensor dtype: {raw_alpha_tensor.dtype}")

    elif hasattr(model, 'backbone') and hasattr(model.backbone, 'raw_alpha'):
        raw_alpha_tensor = model.backbone.raw_alpha.data
        print(f"raw_alpha: {raw_alpha_tensor}")
        print(f"tensor shape: {raw_alpha_tensor.shape}")
        print(f"tensor dtype:  {raw_alpha_tensor.dtype}")
        print(f"need grad or not: {raw_alpha_tensor.requires_grad}")
    else:
        print("Check:")
        print("1. VQDConv (use_vq_dconv=True)")
        print("2. Contain VQDConv param or not")
        print("3. Architecture should be Swin3DTransformerBackboneWithVQ")

        print(f"\nUsable params:")
        for name, param in model.named_parameters():
            if 'alpha' in name.lower() or 'vq' in name.lower() or 'dconv' in name.lower():
                print(f"  - {name}: {param.shape}")
        return

    if raw_alpha_tensor is None:
        return

    weights = F.softmax(raw_alpha_tensor, dim=0)

    # 根據 Swin3DTransformerBackboneWithVQ 的實現：
    # alphas = F.softmax(self.raw_alpha, dim=0)
    # x_reshaped = sum(a * f for a, f in zip(alphas, (x_reshaped, prior)))
    # 所以索引 0 是原始特徵 (X)，索引 1 是碼本先驗 (P)
    alpha_X = weights[0].item()  # 原始 feature 權重
    alpha_P = weights[1].item()  # 碼本 prior 權重

    print("\n" + "="*60)
    print("raw_alpha analysis result:")
    print(f"Original raw_alpha (r1, r2): [{raw_alpha_tensor[0].item():.6f}, {raw_alpha_tensor[1].item():.6f}]")
    print(f"Softmax weights:")
    print(f"  α₁ (Original feature X): {alpha_X:.6f} ({alpha_X*100:.2f}%)")
    print(f"  α₂ (Codebook prior P): {alpha_P:.6f} ({alpha_P*100:.2f}%)")
    print("="*60)

    ratio = alpha_X / alpha_P if alpha_P > 0 else float('inf')

    if alpha_X > alpha_P * 1.1:  # 如果 X 的權重大於 P 超過 10%
        print("Result: 模型明顯傾向於使用原始特徵 (X)")
        print(f"   原始特徵權重是碼本權重的 {ratio:.2f} 倍")
        print("   - 碼本知識品質不佳，模型學會忽略它")
        print("   - VQDConv 提供的先驗知識對預測無益")
        print("   - 需要檢查第一階段碼本訓練品質")
    elif alpha_P > alpha_X * 1.1:
        print("Result: 模型明顯依賴碼本知識 (P)")
        print(f"   碼本權重是原始特徵權重的 {1/ratio:.2f} 倍")
        print("   - 模型成功學習了碼本知識的價值")
        print("   - VQDConv 提供的先驗知識對預測有益")
        if ratio < 0.5:  # 如果碼本權重遠大於原始特徵
            print("   - 模型可能過度依賴碼本，需要檢查是否過擬合")
    else:
        print("Reslut: 模型採用近似平均的融合策略")
        print(f"   權重比例: {ratio:.2f} (接近 1.0)")
        print("   - 模型認為原始特徵和碼本知識同等重要")
        print("   - 融合策略較為平衡")

    print(f"\n--- Statistic ---")
    print(f"Weight Diff: {abs(alpha_X - alpha_P):.6f}")
    print(f"Weight Total: {alpha_X + alpha_P:.6f} (should equal to 1.0)")
    print()

    initial_weights = F.softmax(torch.zeros(2), dim=0)
    initial_alpha_X = initial_weights[0].item()
    initial_alpha_P = initial_weights[1].item()

    raw_alpha_magnitude = torch.norm(raw_alpha_tensor).item()
    initial_magnitude = torch.norm(torch.zeros(2)).item()

def main():
    parser = argparse.ArgumentParser(description="Analysis DConv Checkpoints raw_alpha Param")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        load_model_and_extract_alpha(args.ckpt_path)

        if args.verbose:
            print(f"\n--- Model Architure ---")
            for name, module in model.named_modules():
                if 'backbone' in name or 'vq' in name.lower() or 'alpha' in name.lower():
                    print(f"  {name}: {type(module).__name__}")

    except FileNotFoundError as e:
        print(f"{e}")
        sys.exit(1)
    except Exception as e:
        print(f"{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
