"""Simulator-independent VD22 exercise geometry."""
import math

import torch


def episode_modes(draw, probabilities):
    """Half-open probability bins for hold, move, seam (in that order)."""
    hold, move, _ = probabilities
    return (draw >= hold).long() + (draw >= hold + move).long()


def exercise_positions_b_xy(mode, time_s, amplitude_m, period_s, trailing_distance_m):
    """Position behind the base, expressed along horizontal heading/left axes."""
    lateral = amplitude_m * torch.sin(2. * math.pi * time_s / period_s)
    return torch.stack((torch.full_like(lateral, -trailing_distance_m),
                        torch.where(mode == 1, lateral, 0.), torch.zeros_like(lateral)), dim=-1)
