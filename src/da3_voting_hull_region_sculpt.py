"""
Sculpt coherent DA3 depth regions into an immutable voting-hull envelope.

This script does not fit a point cloud and does not treat depth pixels as
independent forces.  For every matched camera angle it:

    1. renders the original voting hull into a depth image,
    2. aligns the DA3 depth baseline to that render,
    3. extracts connected regions where DA3 is coherently behind the hull,
    4. samples each residual region directly onto visible hull vertices, and
    5. combines all views into one continuous elastic displacement field.

The original voting hull remains immutable.  A duplicate shell moves only
inward, and an SDF containment pass guarantees the exported vertices do not
cross the original hull.

Example:
    conda activate orbit
    python scripts/instantmesh/da3_voting_hull_region_sculpt.py --view
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

from da3_voting_hull_tendency_sculpt import (
    DEFAULT_DA3_DIR,
    DEFAULT_FRAMES,
    DEFAULT_HULL,
    DEFAULT_RESULTS,
    align_depth_to_hull,
    as_w2c_4x4,
    choose_views,
    clamp_vertices_inside_hull,
    combine_view_votes,
    export_meshes,
    fail,
    load_hull,
    load_object_mask,
    load_open3d,
    local_depth_structure,
    make_scene,
    mask_aware_gaussian,
    sample_grid,
    world_rays,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "output_da3_voting_hull_region_sculpt"
DEFAULT_ALL_VISIBLE_OUTPUT = (
    SCRIPT_DIR / "output_da3_voting_hull_region_sculpt_all_visible"
)
DEFAULT_ALL_VISIBLE_REGISTERED_OUTPUT = (
    SCRIPT_DIR / "output_da3_voting_hull_region_sculpt_all_visible_registered"
)


@dataclass
class RegionViewDiagnostic:
    view: int
    scale: float
    shift: float
    object_hull_iou: float
    valid_pixels: int
    region_count: int
    region_pixels: int
    constrained_vertices: int
    region_threshold: float
    residual_median: float


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    result = np.full(len(x), np.nan, dtype=np.float32)
    valid = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    if not valid.any():
        return result
    xv = x[valid]
    yv = y[valid]
    x0 = np.floor(xv).astype(np.int32)
    y0 = np.floor(yv).astype(np.int32)
    dx = (xv - x0).astype(np.float32)
    dy = (yv - y0).astype(np.float32)
    a = image[y0, x0].astype(np.float32)
    b = image[y0, x0 + 1].astype(np.float32)
    c = image[y0 + 1, x0].astype(np.float32)
    d = image[y0 + 1, x0 + 1].astype(np.float32)
    finite_neighbors = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    with np.errstate(invalid="ignore"):
        interpolated = (
            a * (1.0 - dx) * (1.0 - dy)
            + b * dx * (1.0 - dy)
            + c * (1.0 - dx) * dy
            + d * dx * dy
        )
    interpolated[~finite_neighbors] = np.nan
    result[valid] = interpolated
    return result


def mask_geometry(
    mask: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    quantile: float,
):
    x = cols[mask].astype(np.float64)
    y = rows[mask].astype(np.float64)
    if len(x) < 20:
        return None
    low = float(np.clip(quantile, 0.0, 20.0))
    high = 100.0 - low
    x_low, x_mid, x_high = np.percentile(x, [low, 50.0, high])
    y_low, y_mid, y_high = np.percentile(y, [low, 50.0, high])
    return {
        "center_x": float(x_mid),
        "center_y": float(y_mid),
        "width": float(max(x_high - x_low, 1.0)),
        "height": float(max(y_high - y_low, 1.0)),
    }


def estimate_silhouette_registration(
    scene,
    o3d,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    frame_paths: list[Path],
    selected_views: list[int],
    height: int,
    width: int,
    args,
):
    registered = intrinsics.copy()
    identity = {
        "enabled": False,
        "scale": 1.0,
        "shift_x_px": 0.0,
        "shift_y_px": 0.0,
        "sampled_views": [],
        "mean_iou_before": 0.0,
        "mean_iou_after_estimate": 0.0,
    }
    if not args.silhouette_registration:
        return registered, identity
    if not frame_paths:
        print("[registration] no frame masks available; using original intrinsics")
        return registered, identity

    count = min(max(1, args.registration_views), len(selected_views))
    slots = np.linspace(0, len(selected_views) - 1, count, endpoint=True)
    registration_views = sorted(
        set(selected_views[int(round(slot))] for slot in slots)
    )
    stride = max(1, args.registration_stride)
    rows, cols = sample_grid(height, width, stride)
    records = []
    mask_pairs = []
    ious = []
    for view in registration_views:
        rays = world_rays(intrinsics[view], extrinsics[view], rows, cols)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        hull_mask = np.isfinite(hit.reshape(rows.shape))
        object_full = load_object_mask(
            frame_paths, view, width, height, args.white_bg_threshold
        )
        object_mask = object_full[rows, cols]
        hull_geometry = mask_geometry(
            hull_mask, rows, cols, args.registration_quantile
        )
        object_geometry = mask_geometry(
            object_mask, rows, cols, args.registration_quantile
        )
        if hull_geometry is None or object_geometry is None:
            continue
        records.append((hull_geometry, object_geometry))
        mask_pairs.append(
            (hull_mask.astype(np.float32), object_mask.astype(np.float32))
        )
        overlap = hull_mask & object_mask
        union = hull_mask | object_mask
        ious.append(float(overlap.sum() / max(union.sum(), 1)))

    if not records:
        print("[registration] could not measure silhouettes; using original intrinsics")
        return registered, identity

    if args.registration_scale > 0:
        scale = float(args.registration_scale)
    else:
        scale_candidates = []
        for hull_geometry, object_geometry in records:
            scale_candidates.extend(
                [
                    object_geometry["width"] / hull_geometry["width"],
                    object_geometry["height"] / hull_geometry["height"],
                ]
            )
        scale = float(np.median(scale_candidates))
    scale = float(
        np.clip(scale, args.registration_scale_min, args.registration_scale_max)
    )

    center_x = float(np.median(intrinsics[:, 0, 2]))
    center_y = float(np.median(intrinsics[:, 1, 2]))
    shift_x_candidates = []
    shift_y_candidates = []
    for hull_geometry, object_geometry in records:
        scaled_x = center_x + scale * (hull_geometry["center_x"] - center_x)
        scaled_y = center_y + scale * (hull_geometry["center_y"] - center_y)
        shift_x_candidates.append(object_geometry["center_x"] - scaled_x)
        shift_y_candidates.append(object_geometry["center_y"] - scaled_y)
    shift_x = float(np.median(shift_x_candidates))
    shift_y = float(np.median(shift_y_candidates))
    if args.registration_shift_x_px is not None:
        shift_x = float(args.registration_shift_x_px)
    if args.registration_shift_y_px is not None:
        shift_y = float(args.registration_shift_y_px)

    auto_parameters = []
    initial_parameters = []
    bounds = []
    if args.registration_scale <= 0:
        auto_parameters.append("scale")
        initial_parameters.append(scale)
        bounds.append((args.registration_scale_min, args.registration_scale_max))
    if args.registration_shift_x_px is None:
        auto_parameters.append("shift_x")
        initial_parameters.append(shift_x)
        bounds.append((-0.10 * width, 0.10 * width))
    if args.registration_shift_y_px is None:
        auto_parameters.append("shift_y")
        initial_parameters.append(shift_y)
        bounds.append((-0.10 * height, 0.10 * height))

    grid_height, grid_width = mask_pairs[0][0].shape
    center_x_grid = center_x / stride
    center_y_grid = center_y / stride

    def unpack_registration(values):
        candidate = {
            "scale": scale,
            "shift_x": shift_x,
            "shift_y": shift_y,
        }
        candidate.update(
            {name: float(value) for name, value in zip(auto_parameters, values)}
        )
        return candidate

    def registration_score(values):
        candidate = unpack_registration(values)
        candidate_scale = candidate["scale"]
        transform = np.array(
            [
                [
                    candidate_scale,
                    0.0,
                    (1.0 - candidate_scale) * center_x_grid
                    + candidate["shift_x"] / stride,
                ],
                [
                    0.0,
                    candidate_scale,
                    (1.0 - candidate_scale) * center_y_grid
                    + candidate["shift_y"] / stride,
                ],
            ],
            dtype=np.float32,
        )
        scores = []
        for hull_mask, object_mask in mask_pairs:
            warped = cv2.warpAffine(
                hull_mask,
                transform,
                (grid_width, grid_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            intersection = float(np.minimum(warped, object_mask).sum())
            union = float(np.maximum(warped, object_mask).sum())
            scores.append(intersection / max(union, 1.0))
        return -float(np.mean(scores))

    if auto_parameters:
        optimized = minimize(
            registration_score,
            np.asarray(initial_parameters, dtype=np.float64),
            method="Powell",
            bounds=bounds,
            options={"xtol": 0.03, "ftol": 1e-5, "maxiter": 60},
        )
        solution = unpack_registration(optimized.x)
        scale = solution["scale"]
        shift_x = solution["shift_x"]
        shift_y = solution["shift_y"]
        mean_iou_after = -float(optimized.fun)
    else:
        mean_iou_after = -registration_score([])

    registered[:, 0, 0] *= scale
    registered[:, 1, 1] *= scale
    registered[:, 0, 2] += shift_x
    registered[:, 1, 2] += shift_y
    diagnostics = {
        "enabled": True,
        "scale": scale,
        "shift_x_px": shift_x,
        "shift_y_px": shift_y,
        "sampled_views": registration_views,
        "mean_iou_before": float(np.mean(ious)) if ious else 0.0,
        "mean_iou_after_estimate": mean_iou_after,
    }
    print(
        f"[registration] views={len(records)} scale={scale:.4f} "
        f"shift=({shift_x:+.2f}, {shift_y:+.2f}) px "
        f"mean IoU={diagnostics['mean_iou_before']:.3f} -> {mean_iou_after:.3f}"
    )
    return registered, diagnostics


def odd_kernel(source_pixels: float, stride: int) -> int:
    radius = max(1, int(round(source_pixels / max(stride, 1))))
    size = 2 * radius + 1
    return max(3, size)


def extract_coherent_regions(
    residual: np.ndarray,
    valid: np.ndarray,
    reliability: np.ndarray,
    bbox_diag: float,
    stride: int,
    args,
):
    filtered = np.where(valid, residual, 0.0).astype(np.float32)
    if args.median_kernel > 1:
        filtered = cv2.medianBlur(filtered, args.median_kernel)
    filtered = mask_aware_gaussian(
        filtered, valid, args.region_smooth_sigma_px / stride
    )

    positive = filtered[valid & (filtered > 0)]
    if len(positive) == 0:
        empty = np.zeros_like(filtered, dtype=np.float32)
        return empty, empty, 0, 0, 0.0
    if args.all_visible_depth:
        threshold = 0.0
    else:
        absolute_floor = args.residual_floor_frac * bbox_diag
        percentile_floor = float(np.percentile(positive, args.region_percentile))
        threshold = max(absolute_floor, percentile_floor)
    field = np.maximum(filtered - threshold, 0.0)
    candidate = valid & (field > 0)

    if args.region_morph_px > 0:
        kernel_size = odd_kernel(args.region_morph_px, stride)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        candidate_u8 = candidate.astype(np.uint8)
        candidate_u8 = cv2.morphologyEx(candidate_u8, cv2.MORPH_OPEN, kernel)
        candidate_u8 = cv2.morphologyEx(candidate_u8, cv2.MORPH_CLOSE, kernel)
        candidate = candidate_u8 > 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    if args.all_visible_depth:
        keep = candidate
        kept_regions = count - 1
    else:
        minimum_area = max(
            1, int(round(args.minimum_region_area_px / (stride * stride)))
        )
        keep = np.zeros_like(candidate, dtype=bool)
        kept_regions = 0
        for label in range(1, count):
            if int(stats[label, cv2.CC_STAT_AREA]) < minimum_area:
                continue
            keep |= labels == label
            kept_regions += 1

    if not keep.any():
        empty = np.zeros_like(filtered, dtype=np.float32)
        return empty, empty, 0, 0, threshold

    if args.region_feather_px > 0:
        distance = cv2.distanceTransform(keep.astype(np.uint8), cv2.DIST_L2, 5)
        feather_radius = args.region_feather_px / stride
        feather = np.clip(distance / max(feather_radius, 1e-6), 0.0, 1.0)
    else:
        feather = keep.astype(np.float32)

    region_field = np.where(keep, field * feather, 0.0).astype(np.float32)
    region_weight = np.where(keep, reliability * feather, 0.0).astype(np.float32)
    return region_field, region_weight, kept_regions, int(keep.sum()), threshold


def project_vertices(
    vertices: np.ndarray,
    normals: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
):
    w2c = as_w2c_4x4(extrinsic)
    camera = (w2c[:3, :3] @ vertices.T).T + w2c[:3, 3]
    z = camera[:, 2]
    u = intrinsic[0, 0] * camera[:, 0] / np.maximum(z, 1e-8) + intrinsic[0, 2]
    v = intrinsic[1, 1] * camera[:, 1] / np.maximum(z, 1e-8) + intrinsic[1, 2]

    c2w = np.linalg.inv(w2c)
    direction = vertices - c2w[:3, 3]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    front_facing = -np.sum(normals * direction, axis=1)
    return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32), front_facing


def expand_mesh_mask(mask: np.ndarray, edges: np.ndarray, rings: int) -> np.ndarray:
    expanded = mask.copy()
    edge_a = edges[:, 0]
    edge_b = edges[:, 1]
    for _ in range(max(0, rings)):
        next_mask = expanded.copy()
        crossing = expanded[edge_a] | expanded[edge_b]
        next_mask[edge_a[crossing]] = True
        next_mask[edge_b[crossing]] = True
        expanded = next_mask
    return expanded


def solve_elastic_displacement(
    target: np.ndarray,
    data_weight: np.ndarray,
    hull_weight: float,
    edges: np.ndarray,
    data_active: np.ndarray,
    stiffness: float,
    iterations: int,
    spread_rings: int,
):
    """Solve depth target, zero-displacement hull prior, and membrane smoothness."""
    domain = expand_mesh_mask(data_active, edges, spread_rings)
    initial_share = data_weight / np.maximum(data_weight + hull_weight, 1e-8)
    current = np.where(data_active, initial_share * target, 0.0).astype(np.float32)
    edge_a = edges[:, 0]
    edge_b = edges[:, 1]
    degree = np.zeros(len(current), dtype=np.float32)
    np.add.at(degree, edge_a, 1.0)
    np.add.at(degree, edge_b, 1.0)
    degree = np.maximum(degree, 1.0)

    for _ in range(max(0, iterations)):
        neighbor_sum = np.zeros(len(current), dtype=np.float32)
        np.add.at(neighbor_sum, edge_a, current[edge_b])
        np.add.at(neighbor_sum, edge_b, current[edge_a])
        neighbor_mean = neighbor_sum / degree
        # The hull prior has target displacement zero, so it contributes only
        # to the denominator. A larger hull weight continuously pulls the
        # working shell back toward the immutable voting hull.
        denominator = data_weight + hull_weight + stiffness
        updated = (
            data_weight * target + stiffness * neighbor_mean
        ) / np.maximum(denominator, 1e-8)
        current[domain] = updated[domain]
        current[~domain] = 0.0
        current = np.maximum(current, 0.0)
    return current, domain


def solve_for_balance(
    target: np.ndarray,
    base_data_weight: np.ndarray,
    balance: float,
    edges: np.ndarray,
    data_active: np.ndarray,
    args,
):
    """Return an exact elastic solution for a global Depth/Hull balance."""
    balance = float(np.clip(balance, 0.0, 1.0))
    depth_scale = 2.0 * balance
    hull_weight = 2.0 * (1.0 - balance)
    effective_data_weight = depth_scale * base_data_weight
    elastic, domain = solve_elastic_displacement(
        target,
        effective_data_weight,
        hull_weight,
        edges,
        data_active,
        args.surface_stiffness,
        args.solver_iters,
        args.spread_rings,
    )
    depth_share = effective_data_weight / np.maximum(
        effective_data_weight + hull_weight, 1e-8
    )
    depth_share[~data_active] = 0.0
    return elastic, domain, depth_share


def amplify_characteristics(
    values: np.ndarray,
    active: np.ndarray,
    amount: float,
) -> np.ndarray:
    """Deepen coherent valleys while suppressing shallow surface variation.

    The curve is identity at amount=0. Increasing the amount raises the
    normalized displacement exponent, gates weak variation toward zero, and
    boosts the strongest valleys. Values above the robust reference continue
    linearly instead of clipping into a plateau.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    source = np.maximum(values, 0.0).astype(np.float32)
    if amount <= 0.0:
        return source.copy()
    valid = active & np.isfinite(source) & (source > 0)
    if not valid.any():
        return np.zeros_like(source)

    reference = float(np.percentile(source[valid], 95))
    if reference <= 1e-8:
        return source.copy()
    normalized = source / reference
    flat_gate = 0.08 * amount
    normalized = np.maximum(
        (normalized - flat_gate) / max(1.0 - flat_gate, 1e-8), 0.0
    )
    exponent = 1.0 + 2.0 * amount
    shaped = np.where(
        normalized <= 1.0,
        np.power(normalized, exponent),
        1.0 + exponent * (normalized - 1.0),
    )
    valley_boost = 1.0 + 0.75 * amount
    amplified = (reference * valley_boost * shaped).astype(np.float32)
    amplified[~active] = 0.0
    return amplified


def launch_weighted_viewer(
    mesh: trimesh.Trimesh,
    normals: np.ndarray,
    target: np.ndarray,
    base_data_weight: np.ndarray,
    edges: np.ndarray,
    data_active: np.ndarray,
    bbox_diag: float,
    args,
    output_dir: Path,
):
    try:
        import pyvista as pv
    except ImportError:
        print("[warn] pyvista is not installed; skipping --view")
        return

    # Precompute exact elastic solutions so the weight slider remains instant.
    anchors = sorted(set([0.0, 0.25, 0.5, float(args.depth_hull_balance), 0.75, 1.0]))
    elastic_fields = []
    print(f"[viewer] precomputing {len(anchors)} Depth/Hull weight solutions")
    for balance in anchors:
        field, _, _ = solve_for_balance(
            target, base_data_weight, balance, edges, data_active, args
        )
        elastic_fields.append(field.astype(np.float32))
        print(f"[viewer] balance={balance:.2f} ready")
    elastic_fields = np.stack(elastic_fields, axis=0)
    anchors_array = np.asarray(anchors, dtype=np.float32)

    base_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces_pv = np.column_stack(
        [np.full(len(mesh.faces), 3, dtype=np.int64), np.asarray(mesh.faces, dtype=np.int64)]
    ).ravel()

    # Limit every slider result to less than half the inward distance to the
    # opposite hull wall. This keeps interactive edits inside the cage too.
    scene = make_scene(mesh)
    o3d = load_open3d()
    epsilon = 1e-4 * bbox_diag
    inward_origins = base_vertices - normals * epsilon
    inward_rays = np.concatenate([inward_origins, -normals], axis=1).astype(np.float32)
    opposite_hit = scene.cast_rays(o3d.core.Tensor(inward_rays))["t_hit"].numpy()
    safe_inward_limit = np.where(
        np.isfinite(opposite_hit),
        0.45 * (opposite_hit + epsilon),
        args.max_inward_frac * bbox_diag,
    ).astype(np.float32)
    safe_inward_limit = np.clip(safe_inward_limit, 0.0, 0.15 * bbox_diag)

    state = {
        "balance": float(args.depth_hull_balance),
        "characteristics": float(args.characteristics_amplifier),
        "pressure": float(args.depth_strength),
        "detail": float(args.detail_strength),
        "max_frac": float(args.max_inward_frac),
    }

    def interpolate_elastic(balance: float):
        if balance <= anchors_array[0]:
            return elastic_fields[0]
        if balance >= anchors_array[-1]:
            return elastic_fields[-1]
        upper = int(np.searchsorted(anchors_array, balance, side="right"))
        lower = upper - 1
        span = float(anchors_array[upper] - anchors_array[lower])
        alpha = (balance - float(anchors_array[lower])) / max(span, 1e-8)
        return (1.0 - alpha) * elastic_fields[lower] + alpha * elastic_fields[upper]

    def current_result():
        elastic = interpolate_elastic(state["balance"])
        detail = target - elastic
        signal = (
            args.coarse_strength * elastic
            + state["balance"] * state["detail"] * detail
        )
        signal = amplify_characteristics(
            signal, signal > 0, state["characteristics"]
        )
        maximum = state["max_frac"] * bbox_diag
        displacement = np.clip(state["pressure"] * signal, 0.0, maximum)
        displacement = np.minimum(displacement, safe_inward_limit)
        points = base_vertices - normals * displacement[:, None]
        return points, displacement, maximum

    original_poly = pv.PolyData(base_vertices, faces_pv)
    points, displacement, maximum = current_result()
    sculpt_poly = pv.PolyData(points, faces_pv)
    sculpt_poly["inward"] = displacement

    plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 860))
    plotter.subplot(0, 0)
    plotter.add_text("Immutable voting hull", font_size=12)
    plotter.add_mesh(original_poly, color="#b8bdc3", smooth_shading=True)
    plotter.subplot(0, 1)
    plotter.add_text("Weighted region sculpt  |  S: save", font_size=12)
    actor = plotter.add_mesh(
        sculpt_poly,
        scalars="inward",
        cmap="turbo",
        clim=(0.0, max(maximum, 1e-6)),
        smooth_shading=True,
    )

    def update():
        points_now, displacement_now, maximum_now = current_result()
        sculpt_poly.points = points_now
        sculpt_poly["inward"] = displacement_now
        actor.mapper.scalar_range = (0.0, max(maximum_now, 1e-6))
        plotter.render()

    def set_balance(value):
        state["balance"] = float(value)
        update()

    def set_pressure(value):
        state["pressure"] = float(value)
        update()

    def set_characteristics(value):
        state["characteristics"] = float(value)
        update()

    def set_detail(value):
        state["detail"] = float(value)
        update()

    def set_maximum(value):
        state["max_frac"] = float(value)
        update()

    def save_current():
        points_now, displacement_now, maximum_now = current_result()
        path, _ = export_meshes(
            mesh,
            points_now,
            displacement_now,
            maximum_now,
            output_dir,
            "voting_hull_da3_region_weighted_interactive",
        )
        print(
            f"[viewer] saved balance={state['balance']:.3f} "
            f"characteristics={state['characteristics']:.3f}: {path}"
        )

    plotter.subplot(0, 1)
    plotter.add_slider_widget(
        set_balance,
        (0.0, 1.0),
        value=state["balance"],
        title="Depth / Hull balance",
        pointa=(0.03, 0.14),
        pointb=(0.29, 0.14),
    )
    plotter.add_slider_widget(
        set_characteristics,
        (0.0, 1.0),
        value=state["characteristics"],
        title="Characteristics",
        pointa=(0.37, 0.14),
        pointb=(0.63, 0.14),
    )
    plotter.add_slider_widget(
        set_pressure,
        (0.0, 1.5),
        value=state["pressure"],
        title="Pressure",
        pointa=(0.71, 0.14),
        pointb=(0.97, 0.14),
    )
    plotter.add_slider_widget(
        set_detail,
        (0.0, 1.0),
        value=state["detail"],
        title="Detail",
        pointa=(0.18, 0.06),
        pointb=(0.44, 0.06),
    )
    plotter.add_slider_widget(
        set_maximum,
        (0.005, 0.10),
        value=state["max_frac"],
        title="Max carve",
        pointa=(0.56, 0.06),
        pointb=(0.82, 0.06),
    )
    plotter.add_key_event("s", save_current)
    plotter.link_views()
    plotter.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare matched hull/depth renders and sculpt coherent sunken regions."
    )
    parser.add_argument("--hull", type=Path, default=DEFAULT_HULL)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--view-step", type=int, default=1)
    parser.add_argument("--max-views", type=int, default=0)
    parser.add_argument("--ray-stride", type=int, default=2)
    parser.add_argument(
        "--all-visible-depth",
        action="store_true",
        help=(
            "Use every finite foreground depth sample at full resolution; disables "
            "confidence, flatness, percentile, component-size, and support rejection."
        ),
    )

    parser.add_argument("--alignment", choices=("none", "shift", "affine"), default="shift")
    parser.add_argument("--envelope-percentile", type=float, default=5.0)
    parser.add_argument("--affine-scale-min", type=float, default=0.65)
    parser.add_argument("--affine-scale-max", type=float, default=1.35)
    parser.add_argument("--confidence-percentile", type=float, default=40.0)
    parser.add_argument("--white-bg-threshold", type=int, default=245)
    parser.add_argument("--disable-color-mask", action="store_true")
    parser.add_argument(
        "--silhouette-registration",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Globally align hull projection scale/center to source silhouettes.",
    )
    parser.add_argument("--registration-views", type=int, default=24)
    parser.add_argument("--registration-stride", type=int, default=2)
    parser.add_argument("--registration-quantile", type=float, default=1.0)
    parser.add_argument(
        "--registration-scale",
        type=float,
        default=0.0,
        help="Projection scale override; 0 estimates it from silhouettes.",
    )
    parser.add_argument("--registration-scale-min", type=float, default=0.75)
    parser.add_argument("--registration-scale-max", type=float, default=1.50)
    parser.add_argument("--registration-shift-x-px", type=float, default=None)
    parser.add_argument("--registration-shift-y-px", type=float, default=None)
    parser.add_argument("--flat-threshold-frac", type=float, default=0.004)
    parser.add_argument("--structure-radius-px", type=float, default=5.0)
    parser.add_argument("--grazing-cutoff", type=float, default=0.18)
    parser.add_argument("--visibility-tolerance-frac", type=float, default=0.012)

    parser.add_argument("--median-kernel", type=int, choices=(1, 3, 5), default=5)
    parser.add_argument("--region-smooth-sigma-px", type=float, default=5.0)
    parser.add_argument("--region-percentile", type=float, default=35.0)
    parser.add_argument("--residual-floor-frac", type=float, default=0.004)
    parser.add_argument("--residual-clip-frac", type=float, default=0.14)
    parser.add_argument("--region-morph-px", type=float, default=2.0)
    parser.add_argument("--minimum-region-area-px", type=int, default=96)
    parser.add_argument("--region-feather-px", type=float, default=8.0)
    parser.add_argument("--minimum-region-weight", type=float, default=0.04)

    parser.add_argument("--minimum-support-views", type=int, default=3)
    parser.add_argument("--consistency-frac", type=float, default=0.025)
    parser.add_argument(
        "--agreement-strength",
        type=float,
        default=1.0,
        help="Attenuate depth where matched camera views disagree; 0 disables.",
    )
    parser.add_argument(
        "--depth-hull-balance",
        type=float,
        default=0.55,
        help="0 trusts the original hull, 1 trusts accepted inward depth regions.",
    )
    parser.add_argument(
        "--characteristics-amplifier",
        type=float,
        default=0.0,
        help="0 preserves the weighted field; 1 flattens weak variation and deepens strong valleys.",
    )
    parser.add_argument("--surface-stiffness", type=float, default=8.0)
    parser.add_argument("--solver-iters", type=int, default=80)
    parser.add_argument("--spread-rings", type=int, default=2)
    parser.add_argument("--detail-strength", type=float, default=0.05)
    parser.add_argument("--coarse-strength", type=float, default=1.0)
    parser.add_argument("--depth-strength", type=float, default=0.30)
    parser.add_argument("--max-inward-frac", type=float, default=0.025)
    parser.add_argument("--sdf-clamp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-view-regions", action="store_true")
    parser.add_argument("--view", action="store_true")
    return parser.parse_args()


def configure_all_visible_depth(args):
    if not args.all_visible_depth:
        return
    if args.output == DEFAULT_OUTPUT:
        args.output = (
            DEFAULT_ALL_VISIBLE_REGISTERED_OUTPUT
            if args.silhouette_registration
            else DEFAULT_ALL_VISIBLE_OUTPUT
        )
    args.ray_stride = 1
    args.confidence_percentile = 0.0
    args.flat_threshold_frac = 0.0
    args.grazing_cutoff = 0.0
    args.region_percentile = 0.0
    args.residual_floor_frac = 0.0
    args.residual_clip_frac = 1.0
    args.region_morph_px = 0.0
    args.minimum_region_area_px = 1
    args.region_feather_px = 0.0
    args.minimum_region_weight = 0.0
    args.minimum_support_views = 1
    print(
        "[coverage] all-visible depth enabled: full-resolution finite foreground "
        "depth, no confidence/flatness/region/support rejection"
    )


def main():
    args = parse_args()
    configure_all_visible_depth(args)
    if args.ray_stride < 1 or args.view_step < 1:
        fail("--ray-stride and --view-step must be at least 1")
    if not 0.0 <= args.depth_hull_balance <= 1.0:
        fail("--depth-hull-balance must be between 0 and 1")
    if not 0.0 <= args.characteristics_amplifier <= 1.0:
        fail("--characteristics-amplifier must be between 0 and 1")
    if args.agreement_strength < 0:
        fail("--agreement-strength must be non-negative")
    if args.registration_stride < 1 or args.registration_views < 1:
        fail("--registration-stride and --registration-views must be at least 1")
    if args.registration_scale_min <= 0:
        fail("--registration-scale-min must be positive")
    if args.registration_scale_max < args.registration_scale_min:
        fail("--registration-scale-max must be >= --registration-scale-min")
    if not args.hull.exists():
        fail(f"Hull mesh not found: {args.hull}")
    if not args.results.exists():
        fail(f"DA3 results not found: {args.results}")

    args.output.mkdir(parents=True, exist_ok=True)
    mesh = load_hull(args.hull)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    bbox_diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    maximum_inward = args.max_inward_frac * bbox_diag
    print(
        f"[hull] vertices={len(vertices):,} faces={len(faces):,} "
        f"diag={bbox_diag:.5f} max_inward={maximum_inward:.5f}"
    )

    archive = np.load(args.results)
    required = {"depth", "conf", "extrinsics", "intrinsics"}
    missing = required.difference(archive.files)
    if missing:
        fail(f"DA3 results is missing keys: {sorted(missing)}")
    depth_all = np.asarray(archive["depth"], dtype=np.float32)
    confidence_all = np.asarray(archive["conf"], dtype=np.float32)
    extrinsics = np.asarray(archive["extrinsics"], dtype=np.float32)
    intrinsics = np.asarray(archive["intrinsics"], dtype=np.float32)
    view_count, height, width = depth_all.shape

    frame_paths = sorted(args.frames_dir.glob("view_*.png"))
    if args.disable_color_mask:
        frame_paths = []
    elif len(frame_paths) != view_count:
        fail(f"Expected {view_count} frame images, found {len(frame_paths)}")

    selected_views = choose_views(view_count, args.view_step, args.max_views)
    rows, cols = sample_grid(height, width, args.ray_stride)
    grid_shape = rows.shape
    scene = make_scene(mesh)
    o3d = load_open3d()
    registered_intrinsics, registration = estimate_silhouette_registration(
        scene,
        o3d,
        intrinsics,
        extrinsics,
        frame_paths,
        selected_views,
        height,
        width,
        args,
    )
    region_votes = np.full(
        (len(selected_views), len(vertices)), np.nan, dtype=np.float32
    )
    diagnostics: list[RegionViewDiagnostic] = []
    print(
        f"[da3] views={view_count} selected={len(selected_views)} "
        f"map={width}x{height} compare_stride={args.ray_stride}"
    )

    for slot, view in enumerate(selected_views):
        rays = world_rays(
            registered_intrinsics[view], extrinsics[view], rows, cols
        )
        ray_result = scene.cast_rays(o3d.core.Tensor(rays))
        hull_depth = ray_result["t_hit"].numpy().reshape(grid_shape)
        primitive_ids = ray_result["primitive_ids"].numpy().reshape(grid_shape)

        depth = depth_all[view][rows, cols]
        confidence = confidence_all[view][rows, cols]
        object_full = load_object_mask(
            frame_paths, view, width, height, args.white_bg_threshold
        )
        object_mask = object_full[rows, cols]
        hull_mask = np.isfinite(hull_depth) & (primitive_ids < len(faces))
        overlap = object_mask & hull_mask
        union = object_mask | hull_mask
        iou = float(overlap.sum() / max(union.sum(), 1))

        if args.all_visible_depth:
            confidence_pool = confidence[np.isfinite(confidence)]
            confidence_threshold = 0.0
            valid = overlap & np.isfinite(depth) & (depth > 0)
        else:
            confidence_pool = confidence[object_mask & np.isfinite(confidence)]
            if len(confidence_pool) == 0:
                confidence_pool = confidence[np.isfinite(confidence)]
            confidence_threshold = float(
                np.percentile(confidence_pool, args.confidence_percentile)
            )
            valid = (
                overlap
                & np.isfinite(depth)
                & (depth > 0)
                & np.isfinite(confidence)
                & (confidence >= confidence_threshold)
            )
        if valid.sum() < 20:
            print(f"[warn] view {view:04d}: insufficient matched pixels")
            continue

        scale, shift = align_depth_to_hull(
            depth[valid],
            hull_depth[valid],
            args.alignment,
            args.envelope_percentile,
            args.affine_scale_min,
            args.affine_scale_max,
        )
        aligned_depth = scale * depth + shift
        if args.all_visible_depth:
            residual = np.maximum(aligned_depth - hull_depth, 0.0)
            structure_weight = np.ones(grid_shape, dtype=np.float32)
            confidence_weight = np.ones(grid_shape, dtype=np.float32)
        else:
            residual = np.clip(
                aligned_depth - hull_depth,
                0.0,
                args.residual_clip_frac * bbox_diag,
            )
            structure = local_depth_structure(
                aligned_depth, valid, args.structure_radius_px / args.ray_stride
            )
            foreground_depth = aligned_depth[valid]
            depth_range = float(
                np.percentile(foreground_depth, 95)
                - np.percentile(foreground_depth, 5)
            )
            flat_floor = args.flat_threshold_frac * max(depth_range, 1e-6)
            if flat_floor > 0:
                structure_weight = np.clip(
                    (structure - flat_floor) / max(2.0 * flat_floor, 1e-8),
                    0.0,
                    1.0,
                )
            else:
                structure_weight = np.ones(grid_shape, dtype=np.float32)
            valid &= structure_weight > 0.02

            confidence_high = float(np.percentile(confidence_pool, 95))
            confidence_weight = np.clip(
                (confidence - confidence_threshold)
                / max(confidence_high - confidence_threshold, 1e-6),
                0.0,
                1.0,
            )
            confidence_weight = 0.15 + 0.85 * confidence_weight
        reliability = confidence_weight * structure_weight

        region_field, region_weight, region_count, region_pixels, threshold = (
            extract_coherent_regions(
                residual,
                valid,
                reliability,
                bbox_diag,
                args.ray_stride,
                args,
            )
        )
        if region_count == 0:
            print(f"[warn] view {view:04d}: no coherent sunken region")
            continue

        u, v, vertex_depth, front_facing = project_vertices(
            vertices, normals, registered_intrinsics[view], extrinsics[view]
        )
        grid_x = u / args.ray_stride
        grid_y = v / args.ray_stride
        rendered_at_vertex = bilinear_sample(hull_depth, grid_x, grid_y)
        sampled_region = bilinear_sample(region_field, grid_x, grid_y)
        sampled_weight = bilinear_sample(region_weight, grid_x, grid_y)
        visible = (
            (vertex_depth > 0)
            & np.isfinite(rendered_at_vertex)
            & (
                np.abs(vertex_depth - rendered_at_vertex)
                <= args.visibility_tolerance_frac * bbox_diag
            )
            & (front_facing >= args.grazing_cutoff)
            & np.isfinite(sampled_region)
            & (sampled_region > 0)
            & np.isfinite(sampled_weight)
            & (sampled_weight >= args.minimum_region_weight)
        )
        region_votes[slot, visible] = sampled_region[visible]
        constrained = int(visible.sum())
        diagnostics.append(
            RegionViewDiagnostic(
                view=view,
                scale=float(scale),
                shift=float(shift),
                object_hull_iou=iou,
                valid_pixels=int(valid.sum()),
                region_count=region_count,
                region_pixels=region_pixels,
                constrained_vertices=constrained,
                region_threshold=float(threshold),
                residual_median=float(np.median(region_field[region_field > 0])),
            )
        )
        print(
            f"[view {slot + 1:03d}/{len(selected_views):03d}] id={view:04d} "
            f"iou={iou:.3f} regions={region_count:2d} pixels={region_pixels:5d} "
            f"verts={constrained:6d} threshold={threshold:.4f}"
        )

    target, support, inlier_support, agreement, mad, data_active = combine_view_votes(
        region_votes,
        args.minimum_support_views,
        args.consistency_frac * bbox_diag,
        agreement_strength=args.agreement_strength,
    )
    inlier_fraction = inlier_support.astype(np.float32) / np.maximum(
        support.astype(np.float32), 1.0
    )
    base_data_weight = agreement * inlier_fraction * np.clip(
        inlier_support.astype(np.float32)
        / max(args.minimum_support_views, 1),
        0.0,
        4.0,
    )
    base_data_weight[~data_active] = 0.0
    print(
        f"[fusion] constrained vertices={int(data_active.sum()):,}/{len(vertices):,} "
        f"median support={float(np.median(support[data_active])) if data_active.any() else 0:.1f}"
    )

    elastic, solve_domain, depth_share = solve_for_balance(
        target,
        base_data_weight,
        args.depth_hull_balance,
        edges,
        data_active,
        args,
    )
    median_depth_share = (
        float(np.median(depth_share[data_active])) if data_active.any() else 0.0
    )
    print(
        f"[weight] Depth/Hull balance={args.depth_hull_balance:.3f} "
        f"median effective depth share={median_depth_share:.3f}"
    )
    detail = target - elastic
    sculpt_signal_raw = (
        args.coarse_strength * elastic
        + args.depth_hull_balance * args.detail_strength * detail
    )
    sculpt_signal = amplify_characteristics(
        sculpt_signal_raw,
        sculpt_signal_raw > 0,
        args.characteristics_amplifier,
    )
    print(
        f"[characteristics] amplifier={args.characteristics_amplifier:.3f} "
        f"active valleys={int((sculpt_signal > 0).sum()):,}"
    )
    displacement = np.clip(
        args.depth_strength * sculpt_signal, 0.0, maximum_inward
    )
    displacement[~solve_domain] = 0.0
    sculpted_vertices = vertices - normals * displacement[:, None]

    containment_adjusted = 0
    containment_unresolved = 0
    if args.sdf_clamp:
        sculpted_vertices, displacement, containment_adjusted, containment_unresolved = (
            clamp_vertices_inside_hull(
                scene,
                vertices,
                normals,
                displacement,
                tolerance=1e-5 * bbox_diag,
            )
        )
        print(
            f"[containment] adjusted={containment_adjusted:,} "
            f"unresolved={containment_unresolved:,}"
        )

    obj_path, ply_path = export_meshes(
        mesh,
        sculpted_vertices,
        displacement,
        maximum_inward,
        args.output,
        "voting_hull_da3_region_sculpted",
    )
    np.savez_compressed(
        args.output / "region_sculpt_fields.npz",
        target=target.astype(np.float32),
        elastic=elastic.astype(np.float32),
        detail=detail.astype(np.float32),
        sculpt_signal_raw=sculpt_signal_raw.astype(np.float32),
        sculpt_signal_amplified=sculpt_signal.astype(np.float32),
        displacement=displacement.astype(np.float32),
        support=support,
        inlier_support=inlier_support,
        agreement=agreement.astype(np.float32),
        depth_share=depth_share.astype(np.float32),
        mad=mad.astype(np.float32),
        data_active=data_active,
        solve_domain=solve_domain,
    )
    if args.save_view_regions:
        np.save(args.output / "per_view_region_constraints.npy", region_votes)

    manifest = {
        "method": "matched-angle coherent residual regions plus constrained elastic shell",
        "immutable_hull": str(args.hull.resolve()),
        "da3_results": str(args.results.resolve()),
        "output_mesh": str(obj_path.resolve()),
        "output_colored_ply": str(ply_path.resolve()),
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "selected_views": selected_views,
        "constrained_vertices": int(data_active.sum()),
        "solve_domain_vertices": int(solve_domain.sum()),
        "depth_hull_balance": float(args.depth_hull_balance),
        "median_effective_depth_share": median_depth_share,
        "silhouette_registration": registration,
        "mean_registered_iou": float(
            np.mean([item.object_hull_iou for item in diagnostics])
        )
        if diagnostics
        else 0.0,
        "deformed_vertices": int((displacement > 0).sum()),
        "maximum_displacement": float(displacement.max(initial=0.0)),
        "containment_adjusted": containment_adjusted,
        "containment_unresolved": containment_unresolved,
        "view_diagnostics": [asdict(item) for item in diagnostics],
    }
    with (args.output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"[done] mesh: {obj_path}")
    print(f"[done] displacement preview: {ply_path}")
    if args.view:
        launch_weighted_viewer(
            mesh,
            normals,
            target,
            base_data_weight,
            edges,
            data_active,
            bbox_diag,
            args,
            args.output,
        )


if __name__ == "__main__":
    main()
