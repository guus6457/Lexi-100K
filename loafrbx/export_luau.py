"""Quantize LoafRBX tensors to int8 and emit a Roblox ModuleScript payload."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch


def quantize(tensor: torch.Tensor) -> tuple[np.ndarray, float]:
    values = tensor.detach().cpu().float().numpy()
    scale = max(float(np.abs(values).max()) / 127.0, 1e-12)
    return np.clip(np.rint(values / scale), -127, 127).astype(np.int8), scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/loafrbx/model.pt"))
    parser.add_argument("--output", type=Path, default=Path("roblox/src/server/LoafAI/ModelWeights.lua"))
    args = parser.parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    tensors, errors = {}, {}
    for name, tensor in checkpoint["state_dict"].items():
        quantized, scale = quantize(tensor)
        restored = quantized.astype(np.float32) * scale
        tensors[name] = {"shape": list(tensor.shape), "scale": scale,
            "data": base64.b64encode(quantized.tobytes()).decode("ascii")}
        errors[name] = float(np.abs(restored - tensor.numpy()).max())
    payload = {"format": "LoafRBX-int8-v1", "config": checkpoint["config"],
        "tokens": checkpoint["tokens"], "tensors": tensors,
        "special": {"pad": 0, "bos": 1, "eos": 2, "user": 3, "assistant": 4, "unk": 5}}
    # ASCII-only output is safe to split into chunks when syncing large ModuleScripts to Studio.
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("-- Generated file; do not hand-edit.\nreturn [==[" + encoded + "]==]\n",
        encoding="utf-8")
    report = {"format": payload["format"],
        "parameters": sum(tensor.numel() for tensor in checkpoint["state_dict"].values()),
        "payload_bytes": args.output.stat().st_size, "max_tensor_error": max(errors.values()),
        "tensor_error": errors}
    (args.model.parent / "quantization.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
