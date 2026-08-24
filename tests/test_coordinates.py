import pytest

from polyact import CoordinateSpace, FixedGrid, Screen, from_pixels, to_pixels
from polyact.coordinates import FARA_GRID


SCREEN = Screen(1920, 1080)


def test_pixel_space_passes_through():
    assert to_pixels((412, 233), CoordinateSpace.PIXEL, SCREEN) == (412, 233)


def test_normalized_midpoint():
    assert to_pixels((500, 500), CoordinateSpace.NORMALIZED_1000, SCREEN) == (960, 540)


def test_normalized_far_edge_stays_inside_the_screen():
    # The off-by-one that matters: 1000/1000 of a 1920px axis is 1920, which is
    # one pixel outside a 0-indexed viewport. A click driver handed 1920 either
    # throws or silently misses.
    assert to_pixels((1000, 1000), CoordinateSpace.NORMALIZED_1000, SCREEN) == (1919, 1079)


def test_normalized_origin():
    assert to_pixels((0, 0), CoordinateSpace.NORMALIZED_1000, SCREEN) == (0, 0)


def test_out_of_range_values_are_clamped_not_trusted():
    assert to_pixels((1400, -20), CoordinateSpace.NORMALIZED_1000, SCREEN) == (1919, 0)


def test_fixed_grid_scales_from_the_model_canvas():
    # Fara answers in 1428x896 whatever you actually sent it.
    assert to_pixels((714, 448), CoordinateSpace.FIXED_GRID, SCREEN, FARA_GRID) == (960, 540)


def test_fixed_grid_requires_a_grid():
    with pytest.raises(ValueError):
        to_pixels((10, 10), CoordinateSpace.FIXED_GRID, SCREEN)


def test_fara_grid_is_patch_aligned():
    assert FARA_GRID.patches == (51, 32)


def test_unaligned_grid_is_rejected_at_construction():
    with pytest.raises(ValueError, match="patch-aligned"):
        FixedGrid(width=1000, height=800, patch=28)


@pytest.mark.parametrize("point", [(0, 0), (960, 540), (1919, 1079), (7, 1002)])
@pytest.mark.parametrize(
    "space,grid",
    [
        (CoordinateSpace.PIXEL, None),
        (CoordinateSpace.NORMALIZED_1000, None),
        (CoordinateSpace.FIXED_GRID, FARA_GRID),
    ],
)
def test_round_trip_is_stable_within_one_pixel(point, space, grid):
    # Round tripping cannot be exact, because normalising to 1000 steps on a
    # 1920px axis discards information. One pixel is the honest tolerance and
    # asserting it stops anyone "fixing" the conversion into something worse.
    back = to_pixels(from_pixels(point, space, SCREEN, grid), space, SCREEN, grid)
    assert abs(back[0] - point[0]) <= 1
    assert abs(back[1] - point[1]) <= 1


def test_screen_must_be_positive():
    with pytest.raises(ValueError):
        Screen(0, 100)
