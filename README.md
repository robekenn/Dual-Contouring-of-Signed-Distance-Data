# Dual Contouring of Signed Distance Data

CS 450 Group 14 project based on Carrera et al., [Dual Contouring of Signed Distance Data](https://doi.org/10.1145/3799902.3811116) (SIGGRAPH 2026). The [authors' project page](https://gatc.cs.columbia.edu/projects/dual-contouring-of-signed-distance-data.html) has an open PDF and the reference implementation.

## Run the starter

Use Python 3.10 or newer. These commands work from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python contour.py --shape sphere --resolution 32 --compare
python contour.py --shape box --resolution 32 --compare
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run the same install and demo commands afterward.

Open the OBJ files in `output/` in Blender or MeshLab. Compare wireframes at the same resolution and view angle. Try 16, 32, and 64 cells per axis. The CLI prints vertex and triangle counts, edge incidence, and mean and maximum absolute analytic SDF at triangle centroids. The centroid residual is a quick surface check and samples each triangle once. For a report comparing different triangulations, add a shared area-weighted sampling protocol.

## What the starter implements

1. Sample the sphere or rotated box on a regular grid. Store one signed distance per grid node.
2. Find grid edges where the inside/outside classification changes. Linearly interpolate a crossing point and estimate its normal from the trilinear gradients of the four incident cells.
3. Place one vertex in each active cell at the mean of its edge crossings. Connect the four cell vertices around each crossing edge into an outward-wound quad and split each quad into two triangles.
4. Run scikit-image's Marching Cubes on the same scalar array when requested.

The dual mesh is the initialization from Section 3.1. `initialize_dual` consumes the sampled values, origin, and uniform spacing. It also returns the per-edge points, normals, incident cells, and cell-to-vertex order needed for refinement. The analytic SDF is used by the demo to generate samples and to score exported meshes.

## Next milestones

| Workstream | Deliverable | First check |
| --- | --- | --- |
| Mesh geometry | Add closest-point-on-triangle queries with barycentric coordinates. Build cell patches using the global mesh's face intersections and the associated Hermite points (Section 3.2). | Recover known closest points on a triangle's face, edges, and vertices. |
| Local fitting | Assign SDF samples to cells by the closest point on the current mesh. Implement the per-cell quadratic update using distance and Hermite terms (Sections 3.2–3.3). | For a fixed linearization, the solved update reduces its quadratic objective. Check that the cell vertex remains in bounds. |
| Outer loop and evaluation | Update the edge points and normals by fitting planes to the four incident cell vertices, then repeat. Compare the initializer, refined mesh, and Marching Cubes. | First compare sphere surface error. Use the rotated box to inspect sharp corners and edges at matched grid resolutions. |

Algorithm 1 in the appendix connects these workstreams. Start with a small grid while implementing the closest-point queries so the team can inspect individual cells and iterations.
