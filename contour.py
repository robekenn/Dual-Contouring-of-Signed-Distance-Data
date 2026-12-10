"""Build and optionally refine a dual mesh from a sampled signed distance field."""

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


def closest_points_on_triangles(points, a, b, c):
    """Return closest points on triangles abc and their barycentric weights.

    Arguments broadcast over leading axes. The weights multiply a, b, c in that
    order. Degenerate triangles fall back to their edges.
    """
    points, a, b, c = np.broadcast_arrays(points, a, b, c)
    ab, ac, ap = b - a, c - a, points - a
    d00 = np.einsum("...i,...i", ab, ab)
    d01 = np.einsum("...i,...i", ab, ac)
    d11 = np.einsum("...i,...i", ac, ac)
    d20 = np.einsum("...i,...i", ap, ab)
    d21 = np.einsum("...i,...i", ap, ac)
    area = d00 * d11 - d01 * d01  # Squared parallelogram area.
    valid = area > 1e-12 * d00 * d11
    v = np.divide(d11 * d20 - d01 * d21, area, out=np.full_like(area, -1), where=valid)
    w = np.divide(d00 * d21 - d01 * d20, area, out=np.full_like(area, -1), where=valid)
    weights = np.stack((1 - v - w, v, w), axis=-1)
    inside = np.all(weights >= 0, axis=-1)

    # Outside the face, the closest point is on one of the three edges.
    corners = np.stack((a, b, c), axis=-2)
    best_distance = np.full(area.shape, np.inf)
    for start in range(3):
        end = (start + 1) % 3
        p, q = corners[..., start, :], corners[..., end, :]
        pq = q - p
        length = np.einsum("...i,...i", pq, pq)
        t = np.divide(np.einsum("...i,...i", points - p, pq), length,
                      out=np.zeros_like(length), where=length > 0)
        t = np.clip(t, 0, 1)
        distance = np.linalg.norm(p + t[..., None] * pq - points, axis=-1)
        closer = ~inside & (distance < best_distance)
        best_distance = np.where(closer, distance, best_distance)
        edge_weights = np.zeros_like(weights)
        edge_weights[..., start] = 1 - t
        edge_weights[..., end] = t
        weights = np.where(closer[..., None], edge_weights, weights)

    closest = np.einsum("...i,...ij", weights, corners)
    return closest, weights


def closest_points_on_mesh(points, vertices, triangles):
    """Return closest points, triangle indices, and barycentric weights.

    The nearest mesh vertex bounds each point's distance to the mesh, so only
    triangles whose bounding spheres reach within that bound are tested.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    corners = vertices[triangles]
    centers = corners.mean(axis=1)
    radius = np.linalg.norm(corners - centers[:, None], axis=-1).max()
    bound, _ = cKDTree(vertices).query(points)
    candidates = cKDTree(centers).query_ball_point(points, bound + radius * (1 + 1e-9))
    point_ids = np.repeat(np.arange(len(points)), [len(c) for c in candidates])
    triangle_ids = np.concatenate(candidates).astype(int)

    closest, weights = closest_points_on_triangles(
        points[point_ids], *corners[triangle_ids].transpose(1, 0, 2))
    distances = np.linalg.norm(closest - points[point_ids], axis=-1)
    order = np.lexsort((distances, point_ids))
    _, first = np.unique(point_ids[order], return_index=True)
    best = order[first]
    return closest[best], triangle_ids[best], weights[best]


def face_intersections(dual, vertices):
    """Return where each quad side crosses the face its two cells share.

    Entry [i, j] belongs to the side from quads[i, j] to quads[i, j + 1]. Each
    side is solved from its lower vertex index, so quads sharing a side get the
    same point. Sides that miss their face are clamped to the nearer endpoint.
    """
    quads = dual.quads
    cells = np.array(dual.cells)[quads]
    axes = np.argmax(np.abs(np.roll(cells, -1, axis=1) - cells), axis=-1)[..., None]
    # Each initial edge point lies on its grid edge, which all four faces contain.
    edge_points = np.array([crossing.point for crossing in dual.crossings])
    planes = np.take_along_axis(edge_points[:, None], axes, axis=2)[..., 0]

    neighbors = np.roll(quads, -1, axis=1)
    start = vertices[np.minimum(quads, neighbors)]
    end = vertices[np.maximum(quads, neighbors)]
    start_axis = np.take_along_axis(start, axes, axis=2)[..., 0]
    span = np.take_along_axis(end, axes, axis=2)[..., 0] - start_axis
    s = np.divide(planes - start_axis, span, out=np.full_like(span, 0.5), where=span != 0)
    return start + np.clip(s, 0, 1)[..., None] * (end - start)


def local_meshes(dual, vertices, hermite_points):
    """Return each cell's local triangle fan (Section 3.2, Figure 8).

    Item i lists the fixed corners of cell i's triangles, shape (n, 2, 3). Each
    triangle is (vertices[i], corner 0, corner 1), so only the cell vertex moves.
    Each quad gives its four cells one quarter: x_j, p_j, h, p_(j-1).
    """
    p = face_intersections(dual, vertices)
    h = np.broadcast_to(np.asarray(hermite_points)[:, None], p.shape)
    triangles = np.stack((np.stack((p, h), axis=2),
                          np.stack((h, np.roll(p, 1, axis=1)), axis=2)), axis=2)
    owners = np.repeat(dual.quads.ravel(), 2)
    order = np.argsort(owners, kind="stable")
    counts = np.bincount(owners, minlength=len(vertices))
    return np.split(triangles.reshape(-1, 2, 3)[order], np.cumsum(counts)[:-1])


def assign_samples(dual, vertices, points, values, origin, spacing):
    """Return the vertex index of the cell each sample is assigned to (Section 3.2).

    A sample goes to the grid cell containing its closest point on the global
    mesh. It is skipped, with index -1, when that cell has no vertex or the
    closest point is farther than the cell diagonal plus the sample's |s|.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    closest, _, _ = closest_points_on_mesh(points, vertices, triangulate(dual.quads))
    vertex_ids = {cell: i for i, cell in enumerate(dual.cells)}
    cells = np.floor((closest - origin) / spacing).astype(int)
    owners = np.array([vertex_ids.get(tuple(cell), -1) for cell in cells.tolist()], dtype=int)
    far = np.linalg.norm(closest - points, axis=-1) > np.sqrt(3) * spacing + np.abs(values)
    owners[far] = -1
    return owners


def distance_rows(vertex, corners, points, values):
    """Return one cell's linearized distance energy as rows and offsets (Eq. 9).

    Corners are the cell's local mesh from local_meshes. Each sample u gives
    the row alpha d and offset (q - beta corner 0 - gamma corner 1) . d, where
    t is u's closest point on the mesh with weights (alpha, beta, gamma), q is
    the closest point to t on the sphere of radius |s| around u, and d points
    from u toward t. When alpha is 0, the row uses (1, 0, 0) so the vertex can
    still move toward the sphere (Appendix C). Samples on the mesh have no d
    and give zero rows.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    closest, weights = closest_points_on_triangles(
        points[:, None], vertex, corners[None, :, 0], corners[None, :, 1])
    distances = np.linalg.norm(closest - points[:, None], axis=-1)
    samples = np.arange(len(points))
    nearest = np.argmin(distances, axis=1)
    t, weights = closest[samples, nearest], weights[samples, nearest]
    distance = distances[samples, nearest][:, None]

    d = np.divide(t - points, distance, out=np.zeros_like(t), where=distance > 0)
    q = points + np.abs(values)[:, None] * d
    weights[weights[:, 0] == 0] = (1, 0, 0)
    fixed = np.einsum("ik,ikj->ij", weights[:, 1:], corners[nearest])
    return weights[:, :1] * d, np.einsum("ij,ij->i", q - fixed, d)


def solve_vertex(previous, rows, offsets, hermite_points, hermite_normals,
                 hermite_weight=0.02, mu=0.1, svd_threshold=0.01):
    """Return the minimizer of one cell's quadratic objective (Eq. 12, Appendix C).

    Stacks the Hermite planes scaled by hermite_weight, the distance rows, and
    sqrt(mu) times the step from previous. As in Ju et al. [2002], the solve is
    taken relative to previous, and singular values below svd_threshold are
    dropped so unconstrained directions keep the previous position.
    """
    normals = np.asarray(hermite_normals, dtype=float)
    matrix = np.vstack((hermite_weight * normals, rows, np.sqrt(mu) * np.eye(3)))
    target = np.concatenate((
        hermite_weight * np.einsum("ij,ij->i", normals, hermite_points),
        offsets, np.sqrt(mu) * previous))
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    inverse = np.divide(1, s, out=np.zeros_like(s), where=s > svd_threshold)
    return previous + vt.T @ (inverse * (u.T @ (target - matrix @ previous)))


def fit_cell(vertex, corners, hermite_points, hermite_normals, points, values,
             hermite_weight=0.02, mu=0.1, svd_threshold=0.01,
             max_iterations=100, tolerance=1e-6):
    """Run the inner loop for one cell (Section 3.3, Algorithm 1 lines 17-23).

    Relinearizes the distance energy at each new vertex and solves again until
    a step is at most tolerance or max_iterations is reached. The fan's fixed
    corners stay put, and the vertex is not clamped to its cell. Returns the
    vertex and the number of solves.
    """
    for iteration in range(1, max_iterations + 1):
        rows, offsets = distance_rows(vertex, corners, points, values)
        previous, vertex = vertex, solve_vertex(
            vertex, rows, offsets, hermite_points, hermite_normals,
            hermite_weight, mu, svd_threshold)
        if np.linalg.norm(vertex - previous) <= tolerance:
            break
    return vertex, iteration


def group_by(owners, count):
    """Split item indices into one ascending list per owner; owners of -1 are dropped."""
    order = np.argsort(owners, kind="stable")
    order = order[owners[order] >= 0]
    return np.split(order, np.cumsum(np.bincount(owners[order], minlength=count))[:-1])


def fit_vertices(dual, vertices, hermite_points, hermite_normals, points, values, origin,
                 spacing, hermite_weight=0.02, mu=0.1, svd_threshold=0.01,
                 max_iterations=100, tolerance=1e-6):
    """Fit every cell vertex for one outer iteration (Algorithm 1 lines 9-23).

    Hermite points and normals are per quad, in quad order. Samples are
    assigned on the current global mesh, and each cell then runs fit_cell on
    its local mesh, its edges' Hermite data, and its assigned samples. Returns
    the new vertices and each cell's number of inner iterations.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    values = np.asarray(values, dtype=float).ravel()
    hermite_points = np.asarray(hermite_points, dtype=float)
    hermite_normals = np.asarray(hermite_normals, dtype=float)
    samples = group_by(assign_samples(dual, vertices, points, values, origin, spacing),
                       len(vertices))
    edges = group_by(dual.quads.ravel(), len(vertices))
    fans = local_meshes(dual, vertices, hermite_points)

    fitted = np.empty_like(vertices)
    iterations = np.empty(len(vertices), dtype=int)
    for i, vertex in enumerate(vertices):
        quads = edges[i] // 4
        fitted[i], iterations[i] = fit_cell(
            vertex, fans[i], hermite_points[quads], hermite_normals[quads],
            points[samples[i]], values[samples[i]], hermite_weight, mu, svd_threshold,
            max_iterations, tolerance)
    return fitted, iterations


def update_hermite(dual, vertices, points, normals, origin, spacing, weight):
    """Update each crossing from the PCA plane of its four incident vertices."""
    quads = vertices[dual.quads]
    centers = quads.mean(axis=1)
    _, singular_values, basis = np.linalg.svd(quads - centers[:, None], full_matrices=False)
    fitted = basis[:, -1]
    axes = np.array([edge.axis for edge in dual.crossings])
    rows = np.arange(len(axes))
    outward = np.array([1 if edge.inside_at_start else -1 for edge in dual.crossings])
    # Orient the PCA normal from the negative sample toward the positive sample.
    orientation = fitted[rows, axes] * outward
    fallback = np.einsum("ij,ij->i", fitted, normals)
    fitted[np.where(orientation == 0, fallback, orientation) < 0] *= -1

    # Tied smallest singular values do not define a unique plane.
    valid = singular_values[:, 1] - singular_values[:, 2] > 1e-10 * singular_values[:, 0]
    fitted[~valid] = normals[~valid]
    grid_start = np.array([edge.start[edge.axis] for edge in dual.crossings])
    start = origin[axes] + spacing * grid_start
    projection = np.einsum("ij,ij->i", fitted, centers - points)
    slope = fitted[rows, axes]
    intersects = valid & (np.abs(slope) > 1e-6)
    offset = np.divide(projection, slope, out=np.zeros_like(slope), where=intersects)
    coordinate = points[rows, axes]
    target = coordinate + offset
    intersects &= (start <= target) & (target <= start + spacing)
    updated_points = points.copy()
    updated_points[rows, axes] += weight * np.where(intersects, offset, 0)
    blended = (1 - weight) * normals + weight * fitted
    return updated_points, blended / np.linalg.norm(blended, axis=1, keepdims=True)


def triangle_area_vectors(vertices, triangles):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def limit_vertex_steps(previous, fitted, triangles, initial_areas):
    """Dampen moves where a triangle folds or nearly collapses."""
    minimum_area = 0.1 * np.einsum("ij,ij->i", initial_areas, initial_areas)
    # A degenerate initial face gives us no reference orientation.
    active = minimum_area > 0
    updated = fitted.copy()
    for _ in range(12):
        areas = triangle_area_vectors(updated, triangles)
        projection = np.einsum("ij,ij->i", areas, initial_areas)
        bad = active & (projection < minimum_area)
        if not np.any(bad):
            return updated
        affected = np.unique(triangles[bad])
        updated[affected] = 0.5 * (updated[affected] + previous[affected])
    # Keep the last valid mesh if the neighboring moves cannot be reconciled.
    return previous


def refine_dual(dual, samples, origin, spacing, outer_iterations=100, update_weight=0.2):
    """Run the fit-and-update loop while keeping the initializer's connectivity."""
    if not isinstance(outer_iterations, (int, np.integer)) or outer_iterations < 0:
        raise ValueError("Expected a non-negative outer iteration count.")
    if not 0 <= update_weight <= 1:
        raise ValueError("Expected an update weight between 0 and 1.")
    if not dual.crossings or outer_iterations == 0:
        return dual.vertices.copy()

    samples = np.asarray(samples, dtype=float)
    origin = np.asarray(origin, dtype=float)
    axes = [np.linspace(start, start + spacing * (size - 1), size)
            for start, size in zip(origin, samples.shape)]
    grid_points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = np.array([edge.point for edge in dual.crossings])
    normals = np.array([edge.normal for edge in dual.crossings])
    vertices = dual.vertices
    triangles = triangulate(dual.quads)
    initial_areas = triangle_area_vectors(vertices, triangles)
    for iteration in range(outer_iterations):
        fitted, _ = fit_vertices(
            dual, vertices, points, normals, grid_points, samples, origin, spacing,
        )
        vertices = limit_vertex_steps(vertices, fitted, triangles, initial_areas)
        if iteration + 1 < outer_iterations and update_weight > 0:
            points, normals = update_hermite(
                dual, vertices, points, normals, origin, spacing, update_weight,
            )
    return vertices


def count_escaped(dual, vertices, origin, spacing):
    """Count vertices outside their own cell, which refinement allows (Figure 15)."""
    low = origin + spacing * np.array(dual.cells)
    outside = (vertices < low) | (vertices > low + spacing)
    return int(np.count_nonzero(np.any(outside, axis=1)))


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
    parser.add_argument("--refine", type=int, default=0, metavar="PASSES",
                        help="run PASSES outer iterations and export a refined OBJ")
    args = parser.parse_args()
    if args.resolution < 4:
        parser.error("--resolution must be at least 4")
    if args.refine < 0:
        parser.error("--refine must be non-negative")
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

    if args.refine:
        print(f"Refining for {args.refine} outer pass(es)...", flush=True)
        vertices = refine_dual(dual, samples, origin, spacing, outer_iterations=args.refine)
        report_mesh(args.output / f"{args.shape}-dual-refined.obj", vertices, triangles, args.shape)
        print(f"  Vertices outside their original cells: "
              f"{count_escaped(dual, vertices, origin, spacing)}")


if __name__ == "__main__":
    main()
