"""A deterministic synthetic example, not a real-image benchmark."""
import torch
from coarse import SIDE, Geometry


def fixture():
    """Correct matches translate one feature cell right and one up."""
    g = Geometry("cpu")
    n = SIDE**2
    row = torch.arange(n)
    y, x = row // SIDE, row % SIDE
    valid = (x < SIDE - 1) & (y > 0)
    true_ids = (y - 1) * SIDE + x + 1
    logits = torch.zeros(1, n, n)
    logits[0, row[valid], true_ids[valid]] = 6
    # Each local scoring point has a stronger distractor, but their
    # distractor offsets disagree with one another.
    decoy_rows = g.i16[valid[g.i16]]
    offsets = 17 + (decoy_rows % 9) * 3
    distractors = (true_ids[decoy_rows] + offsets) % n
    logits[0, decoy_rows, distractors] = 7
    return g, logits, valid, true_ids, decoy_rows


def main():
    torch.set_num_threads(2)
    g, logits, valid, true_ids, decoy_rows = fixture()
    chosen, ok = g.search(logits)
    peaks = logits[0].argmax(dim=-1)
    misses = int((peaks[decoy_rows] != true_ids[decoy_rows]).sum())
    v = g.prepared(logits, g.i16)
    compare = torch.tensor([[[0., 1., 0., 0.], [0., 1., 16., -16.]]])
    scores, _ = g.score(v, compare, g.i16)
    print(f"Wrong independent peaks on challenged points: {misses}/{len(decoy_rows)}")
    print(f"Local score for identity: {float(scores[0,0]):.4f}")
    print(f"Local score for true pose: {float(scores[0,1]):.4f}")
    print(f"Geometry search [angle, scale, tx, ty]: {chosen.tolist()}, valid={ok}")
    print(f"Geometrically visible source points: {int(valid.sum())}/{len(valid)}")
    if not ok or not torch.allclose(chosen, compare[0, 1], atol=1e-5, rtol=0):
        raise SystemExit("The known synthetic transform was not recovered.")


if __name__ == "__main__":
    main()
