"""Tests for mesh geometry, local fitting, and outer refinement."""

import unittest

import numpy as np

from contour import (
    Crossing,
    Initialization,
    analytic_sdf,
    assign_samples,
    closest_points_on_mesh,
    closest_points_on_triangles,
    count_escaped,
    distance_rows,
    dual_contouring_vertices,
    face_intersections,
    fit_cell,
    fit_vertices,
    initialize_dual,
    limit_vertex_steps,
    local_meshes,
    refine_dual,
    solve_vertex,
    triangle_area_vectors,
    triangulate,
    update_hermite,
)

A = np.array([0.0, 0.0, 0.0])
B = np.array([1.0, 0.0, 0.0])
C = np.array([0.0, 1.0, 0.0])


def sample_shape(shape, resolution):
    """Sample a demo shape on [-1, 1]^3 and return the grid nodes and initial dual mesh."""
    axis = np.linspace(-1, 1, resolution + 1)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    return points, initialize_dual(analytic_sdf(points, shape), np.full(3, -1.0), 2 / resolution)


class ClosestPointOnTriangleTest(unittest.TestCase):
    def check(self, point, expected_point, expected_weights):
        """Assert the closest point on triangle ABC and its barycentric weights."""
        closest, weights = closest_points_on_triangles(np.array(point, dtype=float), A, B, C)
        np.testing.assert_allclose(closest, expected_point, atol=1e-12)
        np.testing.assert_allclose(weights, expected_weights, atol=1e-12)

    def test_point_above_face_projects_onto_it(self):
        """A point over the face's interior drops straight onto the face."""
        self.check((0.2, 0.3, 5.0), (0.2, 0.3, 0.0), (0.5, 0.2, 0.3))

    def test_points_beyond_corners_snap_to_them(self):
        """Points past each corner return that corner with all weight on it."""
        self.check((-1.0, -1.0, 2.0), A, (1, 0, 0))
        self.check((2.0, -0.5, 1.0), B, (0, 1, 0))
        self.check((-0.5, 2.0, -3.0), C, (0, 0, 1))

    def test_points_beyond_edges_clamp_to_them(self):
        """Points past each edge land on it, with zero weight on the opposite corner."""
        self.check((0.5, -1.0, 1.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0))
        self.check((-1.0, 0.25, 0.0), (0.0, 0.25, 0.0), (0.75, 0, 0.25))
        self.check((1.0, 1.0, -2.0), (0.5, 0.5, 0.0), (0, 0.5, 0.5))

    def test_random_queries_beat_dense_samples_of_the_triangle(self):
        """Random queries return valid weights and are no farther than any sampled point.

        Weights must be non-negative, sum to 1, and rebuild the returned point,
        since milestone 2 builds its linear system from them.
        """
        rng = np.random.default_rng(0)
        points = rng.normal(size=(200, 3))
        a, b, c = rng.normal(size=(3, 200, 3))
        closest, weights = closest_points_on_triangles(points, a, b, c)

        self.assertTrue(np.all(weights >= 0))
        np.testing.assert_allclose(weights.sum(axis=-1), 1)
        np.testing.assert_allclose(
            weights[:, :1] * a + weights[:, 1:2] * b + weights[:, 2:] * c, closest, atol=1e-12)
        u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
        u, v = u[u + v <= 1], v[u + v <= 1]
        samples = a[:, None] + u[:, None] * (b - a)[:, None] + v[:, None] * (c - a)[:, None]
        best_sample = np.linalg.norm(samples - points[:, None], axis=-1).min(axis=1)
        self.assertTrue(np.all(np.linalg.norm(closest - points, axis=-1) <= best_sample + 1e-12))

    def test_degenerate_triangles_use_their_edges(self):
        """Collinear and single-point triangles give finite answers on their edges.

        Refinement can squash local triangles flat, and a NaN here would spread
        through the whole solve.
        """
        segment = np.array([2.0, 0.0, 0.0])
        closest, weights = closest_points_on_triangles(np.array([1.5, 1.0, 0.0]), A, B, segment)
        np.testing.assert_allclose(closest, (1.5, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(weights @ np.stack((A, B, segment)), closest, atol=1e-12)

        closest, weights = closest_points_on_triangles(np.array([0.0, 0.0, 1.0]), A, A, A)
        np.testing.assert_allclose(closest, A)
        self.assertTrue(np.all(np.isfinite(weights)))
        np.testing.assert_allclose(weights.sum(), 1)

    def test_broadcasts_many_points_against_many_triangles(self):
        """Leading axes broadcast, so one call can test every point against every triangle."""
        points = np.zeros((5, 1, 3))
        a = np.tile(A, (1, 4, 1))
        closest, weights = closest_points_on_triangles(points, a, B, C)
        self.assertEqual(closest.shape, (5, 4, 3))
        self.assertEqual(weights.shape, (5, 4, 3))


class ClosestPointOnMeshTest(unittest.TestCase):
    def test_finds_the_nearest_triangle_of_a_unit_square(self):
        """Points above, below, and beside a two-triangle square find the right triangle."""
        vertices = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
        triangles = np.array([(0, 1, 2), (0, 2, 3)])
        points = np.array([(0.9, 0.1, 1.0), (0.1, 0.9, -1.0), (2.0, 0.5, 0.0)])
        closest, ids, weights = closest_points_on_mesh(points, vertices, triangles)
        np.testing.assert_allclose(closest, [(0.9, 0.1, 0), (0.1, 0.9, 0), (1.0, 0.5, 0)], atol=1e-12)
        np.testing.assert_array_equal(ids[:2], (0, 1))
        np.testing.assert_allclose(
            np.einsum("ni,nij->nj", weights, vertices[triangles[ids]]), closest, atol=1e-12)

    def test_matches_exhaustive_search_on_the_initial_sphere_mesh(self):
        """The KD-tree shortcut finds the same distances as testing every triangle.

        Every grid node is queried, including the far corners, where the
        search radius is largest.
        """
        grid, dual = sample_shape("sphere", 8)
        triangles = triangulate(dual.quads)
        points = grid.reshape(-1, 3)
        closest, _, _ = closest_points_on_mesh(points, dual.vertices, triangles)

        corners = dual.vertices[triangles]
        every, _ = closest_points_on_triangles(
            points[:, None], corners[None, :, 0], corners[None, :, 1], corners[None, :, 2])
        expected = np.linalg.norm(every - points[:, None], axis=-1).min(axis=1)
        np.testing.assert_allclose(np.linalg.norm(closest - points, axis=-1), expected, atol=1e-12)


def hermite_points(dual):
    """Return the initial edge crossing points, one per quad, in quad order."""
    return np.array([crossing.point for crossing in dual.crossings])


def side_axes(dual):
    """Axis normal to the face shared by the cells at the ends of each quad side."""
    cells = np.array(dual.cells)[dual.quads]
    return np.argmax(np.abs(np.roll(cells, -1, axis=1) - cells), axis=-1)


class FaceIntersectionTest(unittest.TestCase):
    def test_points_lie_on_the_shared_face_between_the_side_endpoints(self):
        """Each point lies on its face plane and on the segment between the side's vertices."""
        for shape in ("sphere", "box"):
            _, dual = sample_shape(shape, 8)
            points = face_intersections(dual, dual.vertices)
            self.assertEqual(points.shape, (len(dual.quads), 4, 3))
            planes = np.take_along_axis(hermite_points(dual), side_axes(dual), axis=1)
            np.testing.assert_allclose(
                np.take_along_axis(points, side_axes(dual)[..., None], axis=2)[..., 0],
                planes, atol=1e-12)

            start = dual.vertices[dual.quads]
            end = np.roll(start, -1, axis=1)
            lengths = np.linalg.norm(end - start, axis=-1)
            np.testing.assert_allclose(
                np.linalg.norm(points - start, axis=-1) + np.linalg.norm(end - points, axis=-1),
                lengths, atol=1e-12)

    def test_quads_sharing_a_side_get_identical_points(self):
        """Both quads that share a mesh edge compute exactly the same crossing point.

        Uses classic Dual Contouring vertices, whose irregular positions expose
        rounding differences that the regular initial mesh can hide.
        """
        _, dual = sample_shape("box", 8)
        points = face_intersections(dual, dual_contouring_vertices(dual))
        by_side = {}
        for quad, quad_points in zip(dual.quads, points):
            for j in range(4):
                side = tuple(sorted((quad[j], quad[(j + 1) % 4])))
                by_side.setdefault(side, []).append(quad_points[j])
        self.assertTrue(all(len(p) == 2 for p in by_side.values()))
        self.assertTrue(all(np.array_equal(*p) for p in by_side.values()))

    def test_sides_that_miss_their_face_stay_finite_and_on_the_side(self):
        """Sides parallel to or short of their face give a finite point on the side.

        Vertices may leave their cells during refinement, so a side can miss
        the face it should cross.
        """
        _, dual = sample_shape("box", 8)
        vertices = dual_contouring_vertices(dual)
        quad = dual.quads[0]
        axis = side_axes(dual)[0, 0]
        vertices[quad[1], axis] = vertices[quad[0], axis]  # Side 0 parallel to its face.
        points = face_intersections(dual, vertices)

        self.assertTrue(np.all(np.isfinite(points)))
        start = vertices[dual.quads]
        end = np.roll(start, -1, axis=1)
        np.testing.assert_allclose(
            np.linalg.norm(points - start, axis=-1) + np.linalg.norm(end - points, axis=-1),
            np.linalg.norm(end - start, axis=-1), atol=1e-12)


class LocalMeshTest(unittest.TestCase):
    def setUp(self):
        """Build local meshes for the initial sphere mesh at resolution 8."""
        _, self.dual = sample_shape("sphere", 8)
        self.meshes = local_meshes(self.dual, self.dual.vertices, hermite_points(self.dual))

    def test_each_cell_gets_two_triangles_per_incident_quad(self):
        """Each quad gives every cell at its corners a quarter split into two triangles."""
        quads_per_vertex = np.bincount(self.dual.quads.ravel(), minlength=len(self.dual.vertices))
        self.assertEqual(len(self.meshes), len(self.dual.vertices))
        self.assertEqual([len(mesh) for mesh in self.meshes], list(2 * quads_per_vertex))
        self.assertTrue(all(mesh.shape[1:] == (2, 3) for mesh in self.meshes))

    def test_triangles_form_a_closed_fan_around_the_cell_vertex(self):
        """Every fixed corner in a cell's fan is shared by exactly two triangles.

        That means the fan closes around the cell vertex without gaps.
        """
        for mesh in self.meshes:
            _, counts = np.unique(mesh.reshape(-1, 3), axis=0, return_counts=True)
            self.assertTrue(np.all(counts == 2))

    def test_triangles_use_the_given_hermite_points(self):
        """The fans use the edge points passed in, which milestone 3 updates each iteration."""
        shifted = hermite_points(self.dual) + 0.01
        meshes = local_meshes(self.dual, self.dual.vertices, shifted)
        for quad, h in zip(self.dual.quads, shifted):
            for vertex in quad:
                self.assertTrue(np.any(np.all(meshes[vertex] == h, axis=-1)))

    def test_triangles_face_outward_like_the_global_mesh(self):
        """Local triangles keep the global mesh's outward winding on the sphere."""
        for vertex, mesh in zip(self.dual.vertices, self.meshes):
            normals = np.cross(mesh[:, 0] - vertex, mesh[:, 1] - vertex)
            centroids = (vertex + mesh[:, 0] + mesh[:, 1]) / 3
            self.assertTrue(np.all(np.einsum("ij,ij->i", normals, centroids) > 0))

    def test_cell_meshes_tile_the_global_mesh_when_hermite_points_lie_on_it(self):
        """The fans cover the global mesh's area when each edge point is on its quad.

        The real edge points lie off the quads, so the fans tent slightly toward
        them. Centering each edge point on its quad isolates the tiling itself.
        """
        centers = self.dual.vertices[self.dual.quads].mean(axis=1)
        meshes = local_meshes(self.dual, self.dual.vertices, centers)
        local_area = sum(
            np.linalg.norm(np.cross(mesh[:, 0] - x, mesh[:, 1] - x), axis=-1).sum() / 2
            for x, mesh in zip(self.dual.vertices, meshes))
        corners = self.dual.vertices[triangulate(self.dual.quads)]
        global_area = np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1).sum() / 2
        self.assertAlmostEqual(local_area / global_area, 1, delta=0.005)


# A one-triangle local mesh: the cell vertex at the origin and fixed corners B and C.
FAN = np.array([[B, C]])


class DistanceRowsTest(unittest.TestCase):
    def test_row_for_a_point_above_the_face(self):
        """A sample over the face gives row alpha * d and offset q . d (Appendix C).

        The closest point t = (0.2, 0.2, 0) has weight 0.6 on the vertex. The
        sphere of radius 0.5 around u = (0.2, 0.2, 1) touches the plane at
        q = (0.2, 0.2, 0.5), and d points from u toward t.
        """
        rows, offsets = distance_rows(A, FAN, np.array([[0.2, 0.2, 1.0]]), np.array([0.5]))
        np.testing.assert_allclose(rows, [[0, 0, -0.6]], atol=1e-12)
        np.testing.assert_allclose(offsets, [-0.5], atol=1e-12)

    def test_rows_reproduce_the_radial_residual_at_the_current_vertex(self):
        """At the current vertex, row . x - offset equals (t - q) . d (Equation 9).

        Holds for points over faces and edges with weight on the vertex, and for
        either sign of the sampled distance. Points whose closest point has no
        weight on the vertex use the vertex itself instead (tested below).
        """
        rng = np.random.default_rng(1)
        vertex = np.array([0.1, -0.2, 0.3])
        corners = rng.normal(size=(4, 2, 3))
        points = rng.normal(scale=2, size=(200, 3))
        values = rng.uniform(-0.5, 0.5, size=200)
        rows, offsets = distance_rows(vertex, corners, points, values)

        closest, weights = closest_points_on_triangles(
            points[:, None], vertex, corners[None, :, 0], corners[None, :, 1])
        nearest = np.argmin(np.linalg.norm(closest - points[:, None], axis=-1), axis=1)
        t = closest[np.arange(200), nearest]
        moving = weights[np.arange(200), nearest, 0] > 0
        self.assertGreater(np.count_nonzero(moving), 20)
        d = (t - points) / np.linalg.norm(t - points, axis=-1, keepdims=True)
        q = points + np.abs(values)[:, None] * d
        np.testing.assert_allclose((rows @ vertex - offsets)[moving],
                                   np.einsum("ij,ij->i", t - q, d)[moving], atol=1e-12)

    def test_zero_vertex_weight_lets_the_vertex_move_toward_the_sphere(self):
        """When t is on the fixed edge, the row uses alpha = 1 and beta = gamma = 0.

        The sample past edge BC has t = (0.5, 0.5, 0) and d = (1, 1, 0) / sqrt(2).
        The row then measures how far x itself is from the sphere along d.
        """
        rows, offsets = distance_rows(A, FAN, np.array([[1.5, 1.5, 0.0]]), np.array([0.5]))
        d = np.array([-1, -1, 0]) / np.sqrt(2)
        q = np.array([1.5, 1.5, 0]) + 0.5 * d
        np.testing.assert_allclose(rows, [d], atol=1e-12)
        np.testing.assert_allclose(offsets, [q @ d], atol=1e-12)

    def test_sample_on_the_local_mesh_gives_a_zero_row(self):
        """A sample lying on the local mesh has no direction d, so it adds nothing."""
        rows, offsets = distance_rows(A, FAN, np.array([[0.2, 0.2, 0.0]]), np.array([0.1]))
        np.testing.assert_array_equal(rows, np.zeros((1, 3)))
        np.testing.assert_array_equal(offsets, [0])


def local_objective(x, previous, rows, offsets, hermite_points, normals, hermite_weight, mu):
    """Equation 12: weighted Hermite energy, linearized distance energy, and step size."""
    hermite = np.einsum("ij,ij->i", x - hermite_points, normals)
    return (hermite_weight ** 2 * np.sum(hermite ** 2) + np.sum((rows @ x - offsets) ** 2)
            + mu * np.sum((x - previous) ** 2))


class SolveVertexTest(unittest.TestCase):
    def setUp(self):
        """A random linearization with three Hermite planes and 30 distance rows."""
        rng = np.random.default_rng(2)
        self.previous = rng.normal(size=3)
        self.rows, self.offsets = rng.normal(size=(30, 3)), rng.normal(size=30)
        self.hermite_points = rng.normal(size=(3, 3))
        normals = rng.normal(size=(3, 3))
        self.normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

    def objective(self, x, hermite_weight=0.02, mu=0.1):
        return local_objective(x, self.previous, self.rows, self.offsets,
                               self.hermite_points, self.normals, hermite_weight, mu)

    def test_update_minimizes_the_fixed_quadratic_objective(self):
        """The update is the objective's minimizer, so nearby points never do better."""
        x = solve_vertex(self.previous, self.rows, self.offsets, self.hermite_points, self.normals)
        self.assertLess(self.objective(x), self.objective(self.previous))
        rng = np.random.default_rng(3)
        for step in rng.normal(scale=1e-3, size=(20, 3)):
            self.assertLess(self.objective(x), self.objective(x + step))

    def test_weights_change_the_minimizer(self):
        """The Hermite weight and regularizer enter the system with the paper's scaling.

        Different weights give different minimizers, and each is optimal for
        its own objective.
        """
        for hermite_weight, mu in ((0.5, 0.1), (0.02, 2.0)):
            x = solve_vertex(self.previous, self.rows, self.offsets, self.hermite_points,
                             self.normals, hermite_weight=hermite_weight, mu=mu)
            gradient = np.array([
                self.objective(x + e, hermite_weight, mu) - self.objective(x - e, hermite_weight, mu)
                for e in 1e-6 * np.eye(3)]) / 2e-6
            np.testing.assert_allclose(gradient, 0, atol=1e-6)

    def test_hermite_planes_alone_meet_at_their_corner(self):
        """With no samples or regularizer, three axis planes put the vertex at their corner."""
        x = solve_vertex(np.zeros(3), np.zeros((0, 3)), np.zeros(0),
                         np.array([(0.3, 0, 0), (0, 0.4, 0), (0, 0, 0.5)]), np.eye(3), mu=0)
        np.testing.assert_allclose(x, (0.3, 0.4, 0.5), atol=1e-12)

    def test_truncated_directions_keep_the_previous_position(self):
        """Nearly parallel planes leave free directions, which stay at the previous position.

        The planes tilt by 0.01 radians, so they meet about 20 units away.
        Dropping the tiny singular value keeps the vertex near its previous
        position and between the planes, as in Ju et al.'s truncated SVD.
        """
        normals = np.array([(0.0, 0.0, 1.0), (np.sin(0.01), 0.0, np.cos(0.01))])
        x = solve_vertex(np.array([0.3, 0.4, 0.0]), np.zeros((0, 3)), np.zeros(0),
                         np.array([(0, 0, 0.2), (0, 0, 0.4)]), normals, mu=0)
        np.testing.assert_allclose(x, (0.3, 0.4, 0.3), atol=2e-3)


class FitCellTest(unittest.TestCase):
    def setUp(self):
        """A cell cut by the plane z = 0.1, with the vertex starting above it.

        The fan's fixed corners and Hermite points lie on the plane, and the
        samples are the plane's exact signed distances.
        """
        ring = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
        ring = np.column_stack((ring, np.full(8, 0.1)))
        self.corners = np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)
        self.hermite_points = ring[::2]
        self.normals = np.tile((0.0, 0.0, 1.0), (4, 1))
        axis = np.linspace(-1, 1, 5)
        self.points = np.stack(np.meshgrid(axis, axis, (-0.5, 0.5), indexing="ij"), -1).reshape(-1, 3)
        self.values = self.points[:, 2] - 0.1
        self.start = np.array([0.1, -0.05, 0.3])

    def fit(self, **options):
        return fit_cell(self.start, self.corners, self.hermite_points, self.normals,
                        self.points, self.values, **options)

    def test_vertex_settles_onto_the_plane(self):
        """Repeated linearizations bring the vertex down onto the sampled plane."""
        x, iterations = self.fit(tolerance=1e-10)
        self.assertAlmostEqual(x[2], 0.1, delta=1e-8)
        self.assertLess(iterations, 100)

    def test_one_iteration_is_one_linearized_solve(self):
        """With one iteration, the result is a single solve at the starting vertex."""
        x, iterations = self.fit(max_iterations=1)
        rows, offsets = distance_rows(self.start, self.corners, self.points, self.values)
        expected = solve_vertex(self.start, rows, offsets, self.hermite_points, self.normals)
        np.testing.assert_array_equal(x, expected)
        self.assertEqual(iterations, 1)

    def test_stops_once_the_step_is_below_tolerance(self):
        """A looser tolerance stops sooner, and the last step was below it."""
        loose, loose_iterations = self.fit(tolerance=1e-3)
        _, tight_iterations = self.fit(tolerance=1e-10)
        self.assertLess(loose_iterations, tight_iterations)
        previous, _ = self.fit(max_iterations=loose_iterations - 1)
        self.assertLessEqual(np.linalg.norm(loose - previous), 1e-3)


class AssignSamplesTest(unittest.TestCase):
    def setUp(self):
        """All grid nodes of the resolution-8 sphere, with their exact distances."""
        grid, self.dual = sample_shape("sphere", 8)
        self.points = grid.reshape(-1, 3)
        self.values = analytic_sdf(self.points, "sphere")
        self.spacing = 0.25
        self.triangles = triangulate(self.dual.quads)

    def assign(self, vertices, values=None):
        return assign_samples(self.dual, vertices, self.points,
                              self.values if values is None else values,
                              np.full(3, -1.0), self.spacing)

    def assert_owners_contain_closest_points(self, vertices, owners):
        """Each kept sample's closest point on the global mesh is inside its owner's cell."""
        closest, _, _ = closest_points_on_mesh(self.points, vertices, self.triangles)
        kept = owners >= 0
        low = -1 + self.spacing * np.array(self.dual.cells)[owners[kept]]
        self.assertTrue(np.all(closest[kept] >= low - 1e-12))
        self.assertTrue(np.all(closest[kept] <= low + self.spacing + 1e-12))

    def test_samples_go_to_the_cell_holding_their_closest_point(self):
        """With exact distances, every sample is kept and owned by an interesting cell."""
        owners = self.assign(self.dual.vertices)
        self.assertEqual(owners.shape, (len(self.points),))
        self.assertTrue(np.all(owners >= 0))
        self.assert_owners_contain_closest_points(self.dual.vertices, owners)

    def test_samples_far_beyond_their_distance_are_skipped(self):
        """A grid corner claiming to be on the surface is an outlier and is dropped.

        Its closest point is about 1.03 away, more than the cell diagonal
        (0.43) plus its claimed distance of 0.
        """
        values = self.values.copy()
        values[0] = 0.0
        owners = self.assign(self.dual.vertices, values)
        self.assertEqual(owners[0], -1)
        self.assertTrue(np.all(owners[1:] >= 0))

    def test_closest_points_in_cells_without_vertices_are_skipped(self):
        """Escaped vertices can carry the mesh into cells that have no vertex.

        Shifting the mesh by one and a half cells puts many closest points in
        such cells. Those samples are dropped, and the rest still land in their
        owner's cell.
        """
        shifted = self.dual.vertices + (1.5 * self.spacing, 0, 0)
        owners = self.assign(shifted)
        self.assertTrue(np.any(owners == -1))
        self.assertTrue(np.any(owners >= 0))
        self.assert_owners_contain_closest_points(shifted, owners)


def hermite_normals(dual):
    """Return the initial edge normals, one per quad, in quad order."""
    return np.array([crossing.normal for crossing in dual.crossings])


class FitVerticesTest(unittest.TestCase):
    def fit(self, shape, **options):
        """Run one local-fitting pass on all grid nodes of a resolution-8 shape."""
        grid, dual = sample_shape(shape, 8)
        points = grid.reshape(-1, 3)
        vertices, iterations = fit_vertices(
            dual, dual.vertices, hermite_points(dual), hermite_normals(dual),
            points, analytic_sdf(points, shape), np.full(3, -1.0), 0.25, **options)
        return dual, points, vertices, iterations

    def test_each_cell_runs_the_inner_loop_on_its_own_data(self):
        """A cell's result matches fit_cell on its fan, its edges, and its samples."""
        dual, points, vertices, iterations = self.fit("sphere", tolerance=1e-8)
        values = analytic_sdf(points, "sphere")
        owners = assign_samples(dual, dual.vertices, points, values, np.full(3, -1.0), 0.25)
        fans = local_meshes(dual, dual.vertices, hermite_points(dual))
        for cell in (0, len(vertices) // 2):
            edges = np.flatnonzero(np.any(dual.quads == cell, axis=1))
            expected, count = fit_cell(
                dual.vertices[cell], fans[cell], hermite_points(dual)[edges],
                hermite_normals(dual)[edges], points[owners == cell], values[owners == cell],
                tolerance=1e-8)
            np.testing.assert_array_equal(vertices[cell], expected)
            self.assertEqual(iterations[cell], count)

    def test_one_pass_moves_sphere_vertices_toward_the_surface(self):
        """On the sphere, one pass cuts the vertices' mean distance to the surface.

        It drops by about 40% at resolution 8. The box is not checked: there,
        cells beside its edges start well inside, and one pass without the
        outer loop's Hermite updates can make neighboring vertices worse.
        """
        dual, _, vertices, _ = self.fit("sphere")
        before = np.abs(analytic_sdf(dual.vertices, "sphere")).mean()
        after = np.abs(analytic_sdf(vertices, "sphere")).mean()
        self.assertLess(after, 0.75 * before)


class CountEscapedTest(unittest.TestCase):
    def test_counts_vertices_outside_their_cells(self):
        """Initial vertices are inside their cells; moving one a full cell away escapes it.

        Refinement does not clamp vertices, so this count is how milestone 2
        reports how often they leave (Figure 15).
        """
        _, dual = sample_shape("sphere", 8)
        self.assertEqual(count_escaped(dual, dual.vertices, np.full(3, -1.0), 0.25), 0)
        moved = dual.vertices.copy()
        moved[3, 1] += 0.25
        self.assertEqual(count_escaped(dual, moved, np.full(3, -1.0), 0.25), 1)


class HermiteUpdateTest(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([2., 3., 4.])
        self.points = np.array([[3.25, 4., 5.]])
        self.normals = np.array([[1., 0., 0.]])
        self.dual = Initialization(
            np.empty((4, 3)), np.array([[0, 1, 2, 3]]), (),
            [Crossing((1, 1, 1), 0, self.points[0], self.normals[0], (), True)],
        )

    def test_blends_crossing_and_oriented_normal_toward_plane(self):
        vertices = np.array([[3.5, 3.5, 4.5], [4, 4.5, 4.5],
                             [4, 4.5, 5.5], [3.5, 3.5, 5.5]])
        points, normals = update_hermite(
            self.dual, vertices, self.points, self.normals, self.origin, 1, 0.2,
        )
        np.testing.assert_allclose(points, [[3.35, 4, 5]])
        plane_normal = np.array([2., -1., 0.]) / np.sqrt(5)
        blended = 0.8 * self.normals[0] + 0.2 * plane_normal
        np.testing.assert_allclose(normals, [blended / np.linalg.norm(blended)], atol=1e-12)

    def test_crossing_stays_put_when_plane_misses_grid_edge(self):
        vertices = np.array([[5., 3.5, 4.5], [5., 4.5, 4.5],
                             [5., 4.5, 5.5], [5., 3.5, 5.5]])
        points, normals = update_hermite(
            self.dual, vertices, self.points, self.normals, self.origin, 1, 0.2,
        )
        np.testing.assert_array_equal(points, self.points)
        np.testing.assert_array_equal(normals, self.normals)

    def test_collapsed_quad_keeps_hermite_data(self):
        points, normals = update_hermite(
            self.dual, np.zeros((4, 3)), self.points, self.normals, self.origin, 1, 0.2,
        )
        np.testing.assert_array_equal(points, self.points)
        np.testing.assert_array_equal(normals, self.normals)


class VertexStepTest(unittest.TestCase):
    def test_dampens_flipped_triangle_and_keeps_unaffected_moves(self):
        original = np.array([A, B, C, A + 2, B + 2, C + 2])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        areas = triangle_area_vectors(original, faces)
        proposed = original.copy()
        proposed[2, 1] = -1
        proposed[3:, 2] += 1

        result = limit_vertex_steps(original, proposed, faces, areas)
        np.testing.assert_allclose(result[2], [0, 0.5, 0])
        np.testing.assert_array_equal(result[3:], proposed[3:])


class OuterRefinementTest(unittest.TestCase):
    def test_second_pass_uses_updated_crossings_and_normals(self):
        grid, dual = sample_shape("sphere", 4)
        origin, spacing = grid[0, 0, 0], 0.5
        values = analytic_sdf(grid, "sphere")
        before = dual.vertices.copy()
        points, normals = hermite_points(dual), hermite_normals(dual)
        first, _ = fit_vertices(dual, before, points, normals, grid, values, origin, spacing)
        triangles = triangulate(dual.quads)
        areas = triangle_area_vectors(before, triangles)
        first = limit_vertex_steps(before, first, triangles, areas)
        updated_points, updated_normals = update_hermite(
            dual, first, points, normals, origin, spacing, 0.2,
        )
        expected, _ = fit_vertices(
            dual, first, updated_points, updated_normals, grid, values, origin, spacing,
        )
        expected = limit_vertex_steps(first, expected, triangles, areas)
        actual = refine_dual(dual, values, origin, spacing, outer_iterations=2)

        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertFalse(np.allclose(actual, first))
        np.testing.assert_array_equal(dual.vertices, before)
        np.testing.assert_array_equal(hermite_points(dual), points)
        np.testing.assert_array_equal(hermite_normals(dual), normals)


if __name__ == "__main__":
    unittest.main()
