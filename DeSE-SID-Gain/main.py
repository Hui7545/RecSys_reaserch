"""Improvement 4. Weight the structural information gain of complete SID prefixes."""

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "DeSE-SID"))

from dese import structural_entropy
from experiment import experiment_parser, run_experiment


def prefix_gains(
    assignments: list[torch.Tensor], masses: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Compute each depth's expected structural gain without materializing all soft paths."""
    # At the root there is a single path with volume 1 and agreement probability 1.
    parent_volume = assignments[0].new_ones(1)
    parent_agreement = parent_volume
    root_link = assignments[-1].new_ones((assignments[-1].size(1), 1))
    gains = []
    for (volume, internal), link in zip(reversed(masses), [root_link, *assignments[:0:-1]], strict=True):
        # Both endpoints must follow the same path. The ancestor's path probability
        # cancels in the volume ratio, leaving v(parent) / (s(child,parent) v(child)).
        child_mass = volume[:, None] * link
        log_ratio = parent_volume.clamp_min(1e-30).log2() - child_mass.clamp_min(1e-30).log2()
        agreement = link.square() * parent_agreement
        gains.append(internal @ (agreement * log_ratio).sum(dim=1))
        parent_agreement = agreement.sum(dim=1)
        parent_volume = volume
    return torch.stack(gains)


def make_objective(args, graph, directed, sequences, active, device):
    if not math.isfinite(args.gain_weight) or args.gain_weight < 0:
        raise ValueError("The gain coefficient must be finite and nonnegative")
    if any(not math.isfinite(w) or w < 0 for w in args.depth_weights):
        raise ValueError("Depth weights must be finite and nonnegative")

    def objective(enhanced, assignments):
        masses = []
        se = structural_entropy(enhanced, assignments, cluster_masses=masses)
        gains = prefix_gains(assignments, masses)
        extra = -args.gain_weight * (gains @ gains.new_tensor(args.depth_weights))
        return se, extra, {"prefix_gain_bits": gains.tolist(), "gain_loss": extra.item()}

    return objective, {
        "gain_weight": args.gain_weight, "depth_weights": list(args.depth_weights),
        "depth_order": "coarse_to_fine", "gain_graph": "enhanced_leaf",
    }


if __name__ == "__main__":
    parser = experiment_parser(__doc__, ROOT)
    parser.add_argument("--gain-weight", type=float, default=0.05, help="Coefficient of the prefix reward")
    parser.add_argument("--depth-weights", type=float, nargs=4, default=(1.0, 0.75, 0.5, 0.25),
                        help="Gain multipliers in coarse-to-fine order")
    run_experiment(parser.parse_args(), "weighted_prefix_gain", make_objective)
