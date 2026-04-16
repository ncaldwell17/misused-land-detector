#!/usr/bin/env python3
"""Shared post-processing for SAM2 mask predictions.

Used by both inference (detect) and visualization (visualize_predictions).
"""

import os

import cv2
import numpy as np
from scipy import ndimage

# At zoom 18 / ~41.8 N, each pixel ~0.6m x 0.6m ~ 4 sq ft.
SQ_FT_PER_PX = 4.0


def _get_min_area_sqft() -> float:
    return float(os.getenv("SAM_MIN_AREA_SQFT", "500"))


def _get_confidence_threshold() -> float:
    return float(os.getenv("SAM_CONFIDENCE_THRESHOLD", "0.7"))


def _get_merge_distance_px() -> int:
    """Max pixel gap between components to merge them into one detection."""
    return int(os.getenv("SAM_MERGE_DISTANCE_PX", "20"))


def threshold_mask(probs: np.ndarray) -> np.ndarray:
    """Apply confidence threshold to probability map, returning a binary mask."""
    return (probs >= _get_confidence_threshold()).astype(np.uint8)


def postprocess_mask(raw_mask: np.ndarray) -> np.ndarray:
    """Morphological close, fill holes, merge nearby components, remove small ones.

    Returns a cleaned binary mask (not rectangled — that happens in mask_to_polygons).
    """
    struct = ndimage.generate_binary_structure(2, 2)
    closed = ndimage.binary_closing(raw_mask, structure=struct, iterations=3).astype(np.uint8)
    filled = ndimage.binary_fill_holes(closed).astype(np.uint8)

    # Dilate to merge nearby components, then re-erode to restore original sizes.
    merge_dist = _get_merge_distance_px()
    if merge_dist > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_dist, merge_dist))
        filled = cv2.dilate(filled, kernel, iterations=1)
        filled = cv2.erode(filled, kernel, iterations=1)

    # Remove small connected components.
    min_area_px = int(_get_min_area_sqft() / SQ_FT_PER_PX)
    labeled, num_features = ndimage.label(filled)
    result = np.zeros_like(filled)
    for comp_id in range(1, num_features + 1):
        component = (labeled == comp_id).astype(np.uint8)
        if component.sum() < min_area_px:
            continue
        result = np.bitwise_or(result, component)
    return result


def mask_to_polygons(mask: np.ndarray) -> list[list[list[float]]]:
    """Extract one min-area rotated rectangle per connected component.

    Returns a list of polygons, each polygon being 4 [x, y] corner points.
    """
    min_area_px = int(_get_min_area_sqft() / SQ_FT_PER_PX)
    labeled, num_features = ndimage.label(mask)
    polygons: list[list[list[float]]] = []

    for comp_id in range(1, num_features + 1):
        component = (labeled == comp_id).astype(np.uint8)
        if component.sum() < min_area_px:
            continue
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        # Merge all contour points for this component into one minAreaRect.
        all_points = np.concatenate(contours)
        rect = cv2.minAreaRect(all_points)
        box = cv2.boxPoints(rect)
        polygons.append([[float(pt[0]), float(pt[1])] for pt in box])

    return polygons
