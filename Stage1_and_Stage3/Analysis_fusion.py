#!/usr/bin/env python3
import torch
import torch.nn.functional as F
import os
import sys
import argparse
from datetime import timedelta

sys.path.append('/scratch2/Backbone_Out')

try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    from aurora.model.swin3d_vq import Swin3DTransformerBackboneWithVQ
    print("Dependencies loaded successfully.")
except ImportError as e:
    print(f"Error importing model components: {e}")
    sys.exit(1)

def _find_first_tensor_key(d, substrings):
    """Depth-first search dict to find first tensor whose key contains all substrings."""
    stack = [(d, '')]
    while stack:
        node, prefix = stack.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                full_k = f"{prefix}{k}"
                if isinstance(v, dict):
                    stack.append((v, full_k + '.'))
                elif isinstance(v, torch.Tensor):
                    key_lower = full_k.lower()
                    if all(s in key_lower for s in substrings):
                        return full_k, v
    return None, None


def _extract_rd_weights_from_state_dict(state_dict: dict):
    """Try to extract RD fusion weights from a state_dict.

    Returns tuple: (mode, info)
      - mode == 'raw_alpha': info = (alpha_X, alpha_P, raw_alpha_tensor, 'checkpoint_key')
      - mode == 'lambda_rd': info = (scale_x, 1.0-scale_x, lambda_rd_tensor, 'checkpoint_key')
      - mode == None: info = None
    """
    # 1) Prefer raw_alpha (2-dim) if available
    if state_dict is not None:
        # direct scan for keys that contain 'raw_alpha'
        for k, t in state_dict.items():
            if isinstance(t, torch.Tensor) and 'raw_alpha' in k and t.numel() == 2:
                weights = torch.softmax(t.flatten().to(torch.float32), dim=0)
                alpha_X = weights[0].item()
                alpha_P = weights[1].item()
                return 'raw_alpha', (alpha_X, alpha_P, t, k)

        # 2) Try lambda_rd (scalar)
        # common patterns to probe
        probe_keys = [
            'lambda_rd',
            'backbone.lambda_rd',
            'model.backbone.lambda_rd',
            'swin.backbone.lambda_rd',
        ]
        for pk in probe_keys:
            if pk in state_dict and isinstance(state_dict[pk], torch.Tensor):
                v = state_dict[pk]
                if v.numel() == 1:
                    scale_x = float(torch.sigmoid(v.reshape(())).item())
                    return 'lambda_rd', (scale_x, 1.0 - scale_x, v, pk)

        # 3) Heuristic: search any key that ends with 'lambda_rd'
        k_found, t_found = _find_first_tensor_key(state_dict, ['lambda_rd'])
        if t_found is not None and t_found.numel() == 1:
            scale_x = float(torch.sigmoid(t_found.reshape(())).item())
            return 'lambda_rd', (scale_x, 1.0 - scale_x, t_found, k_found)

    return None, None


def _print_rd_analysis(mode, info, source_hint: str = None):
    if mode == 'raw_alpha':
        alpha_X, alpha_P, raw_alpha_tensor, key_name = info
        ratio = alpha_X / alpha_P if alpha_P > 0 else float('inf')
        print("\n" + "="*60)
        print("RD fusion analysis (raw_alpha-based):")
        if source_hint:
            print(f"  [source] {source_hint} | key: {key_name}")
        print(f"  Softmax weights -> α_X (original feature X): {alpha_X:.6f} ({alpha_X*100:.2f}%)")
        print(f"                     α_P (codebook prior  P): {alpha_P:.6f} ({alpha_P*100:.2f}%)")
        print(f"  raw_alpha tensor shape: {tuple(raw_alpha_tensor.shape)}  dtype: {raw_alpha_tensor.dtype}")
        if alpha_X > alpha_P * 1.1:
            print("  Result: biased towards X (original features). Model relies less on prior P.")
        elif alpha_P > alpha_X * 1.1:
            print("  Result: biased towards P (codebook prior). Model relies more on prior knowledge.")
        else:
            print("  Result: approximately balanced fusion between X and P.")
        print(f"  Weight diff: {abs(alpha_X - alpha_P):.6f} | ratio X/P: {ratio:.2f}")
        print("="*60)
    elif mode == 'lambda_rd':
        scale_x, scale_p, lambda_rd_tensor, key_name = info
        print("\n" + "="*60)
        print("RD fusion analysis (lambda_rd-based):")
        if source_hint:
            print(f"  [source] {source_hint} | key: {key_name}")
        print(f"  F = sigmoid(lambda_rd)·X + (1 - sigmoid(lambda_rd))·Z_VQ")
        print(f"  scale_x (X weight): {scale_x:.6f} ({scale_x*100:.2f}%)")
        print(f"  1-scale_x (Z_VQ):   {scale_p:.6f} ({scale_p*100:.2f}%)")
        print(f"  lambda_rd tensor shape: {tuple(lambda_rd_tensor.shape)}  dtype: {lambda_rd_tensor.dtype}")
        # sanity checks
        if not (0.0 - 1e-3 <= scale_x <= 1.0 + 1e-3):
            print("  [Warn] scale_x is not in [0, 1]. If lambda_rd is not passed through sigmoid/clip, please check implementation.")
        if abs(scale_x - 0.5) > 0.05:
            print("  Result: strongly imbalanced fusion (|scale_x - 0.5| > 0.05).")
        else:
            print("  Result: roughly balanced fusion between X and Z_VQ.")
        print("="*60)
    else:
        print("\n[Info] Could not find RD fusion weights (raw_alpha / lambda_rd) in checkpoint or model.")

def load_model_and_extract_alpha(checkpoint_path: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    print(f"\n--- Model Initialization ---")

    model = AuroraSmallWithVQ(
        codebook_size=4096,
        vq_sigma=0.25,
        use_lora=False,
        autocast=False,
        use_vq_dconv=True,
        vq_dconv_atoms=4096,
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

    # First check for lambda_rd_stats in checkpoint (for dynamic lambda_generator)
    if isinstance(checkpoint, dict) and 'lambda_rd_stats' in checkpoint:
        lambda_rd_stats = checkpoint['lambda_rd_stats']
        enable_lambda_generator = checkpoint.get('enable_lambda_generator', False)

        print("\n" + "="*60)
        print("RD fusion analysis (lambda_rd statistics from training):")
        print(f"  [source] checkpoint['lambda_rd_stats']")
        print(f"  Lambda generator mode: {'Dynamic' if enable_lambda_generator else 'Fixed'}")

        if 'train' in lambda_rd_stats:
            train_stats = lambda_rd_stats['train']
            print(f"\n  Training set statistics:")
            print(f"    mean: {train_stats['mean']:.6f} ({train_stats['mean']*100:.2f}% weight on X)")
            print(f"    std:  {train_stats['std']:.6f}")
            print(f"    min:  {train_stats['min']:.6f} ({train_stats['min']*100:.2f}% weight on X)")
            print(f"    max:  {train_stats['max']:.6f} ({train_stats['max']*100:.2f}% weight on X)")
            print(f"    samples: {train_stats['count']}")

            scale_x_mean = train_stats['mean']
            scale_z_mean = 1.0 - scale_x_mean
            print(f"\n  Average fusion: F = {scale_x_mean:.4f}·X + {scale_z_mean:.4f}·Z_VQ")

            if scale_x_mean < 0.5:
                print("  Interpretation: Model relies MORE on codebook (Z_VQ) than baseline (X)")
                print("  → Codebook quality appears GOOD (model prefers dictionary knowledge)")
            elif scale_x_mean > 0.7:
                print("  Interpretation: Model relies MORE on baseline (X) than codebook (Z_VQ)")
                print("  → Codebook quality may need improvement (model prefers original features)")
            else:
                print("  Interpretation: Balanced fusion between baseline and codebook")

        if 'val' in lambda_rd_stats:
            val_stats = lambda_rd_stats['val']
            print(f"\n  Validation set statistics:")
            print(f"    mean: {val_stats['mean']:.6f} ({val_stats['mean']*100:.2f}% weight on X)")
            print(f"    std:  {val_stats['std']:.6f}")
            print(f"    min:  {val_stats['min']:.6f} ({val_stats['min']*100:.2f}% weight on X)")
            print(f"    max:  {val_stats['max']:.6f} ({val_stats['max']*100:.2f}% weight on X)")
            print(f"    samples: {val_stats['count']}")

        if 'fixed' in lambda_rd_stats:
            fixed_value = lambda_rd_stats['fixed']['value']
            print(f"\n  Fixed lambda_rd value: {fixed_value:.6f} ({fixed_value*100:.2f}% weight on X)")
            print(f"  Fusion: F = {fixed_value:.4f}·X + {1.0-fixed_value:.4f}·Z_VQ")

        print("="*60)
        return

    # Fallback: Try to extract RD weights from checkpoint state_dict (for fixed lambda_rd)
    state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else None
    mode, info = _extract_rd_weights_from_state_dict(state_dict if isinstance(state_dict, dict) else None)
    if mode is None:
        model_state = dict(model.named_parameters())
        mode, info = _extract_rd_weights_from_state_dict(model_state)
        source = 'model(named_parameters)' if mode is not None else None
    else:
        source = 'checkpoint(state_dict)'

    _print_rd_analysis(mode, info, source_hint=source)
    if mode is None:
        # Check if lambda_generator exists (dynamic mode)
        has_lambda_generator = any('lambda_generator' in name for name, _ in model.named_parameters())
        if has_lambda_generator:
            print("\n" + "="*60)
            print("RD fusion analysis (dynamic lambda_generator detected):")
            print("  [Info] Model uses dynamic lambda_generator (lambda_rd is generated per-batch)")
            print("  [Info] Cannot extract fixed lambda_rd value from checkpoint")
            print("  [Hint] Check training logs or use checkpoint['lambda_rd_stats'] if available")
            print("  [Hint] To analyze dynamic lambda_rd, run model inference and collect lambda_rd values")
            print("="*60)

        print(f"\nUsable params (filter alpha/vq/dconv/lambda):")
        for name, param in model.named_parameters():
            lname = name.lower()
            if ('alpha' in lname) or ('vq' in lname) or ('dconv' in lname) or ('lambda' in lname):
                try:
                    shape = tuple(param.shape)
                except Exception:
                    shape = '<unknown>'
                print(f"  - {name}: {shape}")
        print("\nHints:")
        print("  - Fixed lambda_rd: Look for 'lambda_rd' in state_dict")
        print("  - Dynamic lambda_generator: Look for 'lambda_generator' in state_dict")
        print("  - Statistics: Check checkpoint['lambda_rd_stats'] for training statistics")

def main():
    parser = argparse.ArgumentParser(description="Analysis DConv Checkpoints raw_alpha Param")
    parser.add_argument("--ck", type=str, required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    try:
        load_model_and_extract_alpha(args.ck)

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
