"""Build the initial dual mesh from a sampled signed distance field."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Crossing:
    start: tuple[int, int, int]
    axis: int
    point: np.ndarray
    normal: np.ndarray
    cells: tuple[tuple[int, int, int], ...]
    inside_at_start: bool


@dataclass
class Initialization:
    vertices: np.ndarray
    quads: np.ndarray
    cells: tuple[tuple[int, int, int], ...]  # Same order as vertices.
    crossings: list[Crossing]


def trilinear_gradient(corners, local):
    """Gradient in cell coordinates, with local coordinates in [0, 1]."""
    weights = np.stack((1 - local, local), axis=1)
    gradient = np.empty(3)
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        differences = corners.take(1, axis=axis) - corners.take(0, axis=axis)
        if u > v:
            differences = differences.T
        gradient[axis] = weights[u] @ differences @ weights[v]
    return gradient


def initialize_dual(samples, origin, spacing):
    """Return the initial mesh and estimated Hermite data for a padded grid.

    Grid axes are x, y, z. Negative samples are inside, and the whole grid
    boundary must be strictly outside. Spacing is uniform in world units.
    """
    samples = np.asarray(samples, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if samples.ndim != 3 or min(samples.shape) < 3 or not np.isfinite(samples).all():
        raise ValueError("Expected a finite 3D sample grid with at least three nodes per axis.")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite three-coordinate origin.")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Expected positive, finite grid spacing.")
    for axis in range(3):
        if np.any(samples.take((0, -1), axis=axis) <= 0):
            raise ValueError("The grid boundary must have strictly positive samples.")

    inside = samples < 0
    cell_points = {}
    crossings = []

    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        lower = [slice(None)] * 3
        upper = lower.copy()
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        for start in np.argwhere(inside[tuple(lower)] != inside[tuple(upper)]):
            end = start.copy()
            end[axis] += 1
            s0, s1 = samples[tuple(start)], samples[tuple(end)]
            t = s0 / (s0 - s1)
            offset = np.zeros(3)
            offset[axis] = t
            point = origin + spacing * (start + offset)
            gradient = np.zeros(3)
            incident = []

            # Cyclic cell order gives a quad normal along the positive grid axis.
            for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                cell = start.copy()
                cell[u] += du
                cell[v] += dv
                key = tuple(int(i) for i in cell)
                corners = samples[tuple(slice(i, i + 2) for i in key)]
                gradient += trilinear_gradient(corners, start - cell + offset)
                cell_points.setdefault(key, []).append(point)
                incident.append(key)

            normal = gradient / np.linalg.norm(gradient)
            crossings.append(Crossing(
                tuple(int(i) for i in start), axis, point, normal,
                tuple(incident), bool(inside[tuple(start)]),
            ))

    cells = tuple(cell_points)
    vertex_ids = {cell: i for i, cell in enumerate(cells)}
    vertices = [np.mean(cell_points[cell], axis=0) for cell in cells]
    quads = []
    for crossing in crossings:
        quad = [vertex_ids[cell] for cell in crossing.cells]
        quads.append(quad if crossing.inside_at_start else quad[::-1])
    return Initialization(
        np.asarray(vertices, dtype=float).reshape(-1, 3),
        np.asarray(quads, dtype=int).reshape(-1, 4),
        cells,
        crossings,
    )


def dual_contouring_vertices(dual, svd_threshold=0.1):
    """Place each cell vertex at its QEF minimizer, as in Ju et al. [2002].

    Uses the estimated Hermite data from initialize_dual. The initial vertex
    is the mass point, and singular values below svd_threshold times the
    largest are truncated so flat and edge cells stay near it.
    """
    crossings_by_cell = {cell: [] for cell in dual.cells}
    for crossing in dual.crossings:
        for cell in crossing.cells:
            crossings_by_cell[cell].append(crossing)

    vertices = np.empty_like(dual.vertices)
    for i, (cell, mass_point) in enumerate(zip(dual.cells, dual.vertices)):
        normals = np.array([c.normal for c in crossings_by_cell[cell]])
        points = np.array([c.point for c in crossings_by_cell[cell]])
        offsets = np.einsum("ij,ij->i", normals, points - mass_point)
        u, s, vt = np.linalg.svd(normals, full_matrices=False)
        kept = s > svd_threshold * s[0]
        inverse = np.divide(1, s, out=np.zeros_like(s), where=kept)
        vertices[i] = mass_point + vt.T @ (inverse * (u.T @ offsets))
    return vertices


def triangulate(quads):
    return np.concatenate((quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]))


def analytic_sdf(points, shape):
    if shape == "sphere":
        return np.linalg.norm(points, axis=-1) - 0.7

    angle = np.deg2rad(28)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    distances = np.abs(points @ rotation) - (0.62, 0.46, 0.52)
    return np.linalg.norm(np.maximum(distances, 0), axis=-1) + np.minimum(
        np.max(distances, axis=-1), 0
    )


def write_obj(path, vertices, triangles):
    with path.open("w", encoding="utf-8") as mesh:
        for x, y, z in vertices:
            mesh.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")
        for a, b, c in triangles + 1:
            mesh.write(f"f {a} {b} {c}\n")


def report_mesh(path, vertices, triangles, shape):
    write_obj(path, vertices, triangles)
    centroids = vertices[triangles].mean(axis=1)
    error = np.abs(analytic_sdf(centroids, shape))
    edges = np.concatenate((triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)]))
    _, incidence = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    print(f"{path}: {len(vertices)} vertices, {len(triangles)} triangles")
    print(f"  Triangle-centroid mean |SDF|: {error.mean():.6g}; max: {error.max():.6g}")
    print(f"  Boundary edges: {np.count_nonzero(incidence == 1)}; "
          f"non-manifold edges (>2 faces): {np.count_nonzero(incidence > 2)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=("sphere", "box"), default="sphere")
    parser.add_argument("--resolution", type=int, default=32, help="grid cells per axis")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--compare", action="store_true",
                        help="also export classic Dual Contouring and Marching Cubes")
    args = parser.parse_args()
    if args.resolution < 4:
        parser.error("--resolution must be at least 4")
    if args.compare:
        from skimage.measure import marching_cubes

    grid_axis = np.linspace(-1, 1, args.resolution + 1)
    origin = np.full(3, grid_axis[0])
    spacing = 2.0 / args.resolution
    points = np.stack(np.meshgrid(grid_axis, grid_axis, grid_axis, indexing="ij"), axis=-1)
    samples = analytic_sdf(points, args.shape)
    dual = initialize_dual(samples, origin, spacing)
    triangles = triangulate(dual.quads)
    args.output.mkdir(parents=True, exist_ok=True)
    report_mesh(args.output / f"{args.shape}-dual-initial.obj", dual.vertices, triangles, args.shape)

    if args.compare:
        report_mesh(args.output / f"{args.shape}-dual-contouring.obj",
                    dual_contouring_vertices(dual), triangles, args.shape)
        vertices, faces, _, _ = marching_cubes(
            samples, level=0, spacing=(spacing,) * 3,
            gradient_direction="descent", allow_degenerate=False,
        )
        report_mesh(args.output / f"{args.shape}-marching-cubes.obj", vertices + origin,
                    faces, args.shape)


if __name__ == "__main__":
    main()
