"""process_cam1 returns true RGB for the SBGGR16 cam1 quad.

A BGGR mosaic of a scene that is red on the left half of every slice and blue
on the right half must come back with red in channel 0 and blue in channel 2.
Needs the built extension (colcon build), so it is skipped without it.
"""

import numpy as np
import pytest

spectral_correct = pytest.importorskip("stream_processor.spectral_correct")

H, SLICE_W, SLICES = 16, 32, 4


def bggr_mosaic(rgb):
    """(H, W, 3) RGB scene -> (H, W) BGGR Bayer image: B at (0,0), R at (1,1)."""
    m = np.empty(rgb.shape[:2], dtype=rgb.dtype)
    m[0::2, 0::2] = rgb[0::2, 0::2, 2]
    m[0::2, 1::2] = rgb[0::2, 1::2, 1]
    m[1::2, 0::2] = rgb[1::2, 0::2, 1]
    m[1::2, 1::2] = rgb[1::2, 1::2, 0]
    return m


def test_red_and_blue_land_in_channels_0_and_2():
    scene = np.zeros((H, SLICE_W * SLICES, 3), dtype=np.uint16)
    for s in range(SLICES):
        left = slice(s * SLICE_W, s * SLICE_W + SLICE_W // 2)
        right = slice(s * SLICE_W + SLICE_W // 2, (s + 1) * SLICE_W)
        scene[:, left, 0] = 50000  # red
        scene[:, right, 2] = 50000  # blue
    gains = [np.ones((H, SLICE_W), dtype=np.float32) for _ in range(SLICES)]

    slices = spectral_correct.process_cam1(bggr_mosaic(scene), gains)

    assert len(slices) == SLICES
    for rgb in slices:
        # interior pixels, away from the red/blue boundary and the borders
        red = rgb[4:-4, 4:SLICE_W // 2 - 4].reshape(-1, 3).mean(axis=0)
        blue = rgb[4:-4, SLICE_W // 2 + 4:-4].reshape(-1, 3).mean(axis=0)
        assert red[0] > 40000 and red[2] < 1000
        assert blue[2] > 40000 and blue[0] < 1000
