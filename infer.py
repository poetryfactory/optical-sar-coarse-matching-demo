"""Optional CPU entry point for a pair of already-cropped 8-bit images."""
import argparse
import json
from pathlib import Path

import torch
from coarse import Geometry, Net


def read_image(path):
    import cv2
    import numpy as np

    # imdecode supports non-ASCII paths on Windows via byte input.
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    crop = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if crop is None or crop.shape != (512, 512) or crop.dtype != np.uint8:
        raise ValueError(f"Expected a 512x512 8-bit grayscale image: {path}")
    return torch.from_numpy(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA))


@torch.inference_mode()
def register(optical, sar, checkpoint):
    model = Net().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    imgs = torch.stack([read_image(optical), read_image(sar)])[None]
    pose, valid = Geometry("cpu").search(model(imgs))
    return dict(zip(("angle_deg", "scale", "tx_px", "ty_px"), pose.tolist())) | {"valid": valid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optical", required=True)
    parser.add_argument("--sar", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(register(args.optical, args.sar, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
