"""Tests for the mesh geometry used by the refinement (milestone 1)."""

import unittest

import numpy as np

from contour import (
    analytic_sdf,
    closest_points_on_mesh,
    closest_points_on_triangles,
    dual_contouring_vertices,
    face_intersections,
    initialize_dual,
    local_meshes,
    triangulate,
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


if __name__ == "__main__":
    unittest.main()
