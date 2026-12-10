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
python -m unittest
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run the same install, demo, and test commands afterward.

Open the OBJ files in `output/` in Blender or MeshLab. Compare wireframes at the same resolution and view angle. Try 16, 32, and 64 cells per axis. The CLI prints vertex and triangle counts, edge incidence, and mean and maximum absolute analytic SDF at triangle centroids. The centroid residual is a quick surface check and samples each triangle once. For a report comparing different triangulations, add a shared area-weighted sampling protocol.

## What the starter implements

1. Sample the sphere or rotated box on a regular grid. Store one signed distance per grid node.
2. Find grid edges where the inside/outside classification changes. Linearly interpolate a crossing point and estimate its normal from the trilinear gradients of the four incident cells.
3. Place one vertex in each active cell at the mean of its edge crossings. Connect the four cell vertices around each crossing edge into an outward-wound quad and split each quad into two triangles.
4. When requested, run two baselines on the same samples. Classic Dual Contouring [Ju et al. 2002] moves each vertex to the minimizer of its cell's quadratic error function, built from the estimated edge points and normals. This is the paper's "[Ju et al. 2002] (estimated Hermite data)" baseline. Marching Cubes comes from scikit-image.

5. Provide the mesh geometry for refinement (milestone 1). `closest_points_on_triangles` returns closest points with barycentric weights. `closest_points_on_mesh` finds each point's nearest triangle on the global mesh, using a KD-tree to skip triangles that cannot be nearest. `face_intersections` finds where each quad side crosses the face its two cells share. `local_meshes` builds each cell's triangle fan from those points, the edge points, and the cell vertex. `test_contour.py` covers these functions.
6. Fit each cell vertex for one outer iteration (milestone 2). `assign_samples` gives each SDF sample to the cell that holds its closest point on the global mesh. It skips samples whose closest point is in a cell with no vertex, or farther than the cell diagonal plus `|s|`. `distance_rows` linearizes the distance energy along the direction to each sphere's center (Equation 9) and returns the rows and offsets from Appendix C, including the α = 0 fallback. `solve_vertex` minimizes Equation 12 with the truncated-SVD solve, relative to the previous position. `fit_cell` is the inner loop, and `fit_vertices` runs it on every cell. `count_escaped` counts vertices that left their cells. These choices are not specified in the paper:
   - The Hermite weight is `w_H` in Appendix C, so the energy uses `w_H²`.
   - Singular values below 0.01 are dropped as an absolute threshold, as in the Gpytoolbox docs.
   - The inner loop stops when a step is at most `tolerance`, which defaults to 1e-6 world units.

   On the sphere, one pass cuts the mean vertex error by about 40% at resolutions 8 and 16. On the rotated box at resolution 8, one pass makes it worse. Cells next to the box's edges start well inside it and pull the global mesh inward. Samples then reach cells whose local fans don't cover their closest point, and the α = 0 fallback moves those vertices off the faces. The outer loop's Hermite updates (milestone 3) are meant to correct this. One pass takes about 3 s at resolution 8 and 8 to 30 s at resolution 16, so 100 outer iterations will need the cells batched.

The dual mesh is the initialization from Section 3.1. `initialize_dual` consumes the sampled values, origin, and uniform spacing. It also returns the per-edge points, normals, incident cells, and cell-to-vertex order needed for refinement. The analytic SDF is used by the demo to generate samples and to score exported meshes.

## Next milestones

| Workstream | Deliverable | First check |
| --- | --- | --- |
| Mesh geometry | Add closest-point-on-triangle queries with barycentric coordinates. Build each cell's local mesh from the global mesh's face intersections: join each face intersection point, its associated Hermite point, and the cell vertex into a triangle (Section 3.2, Figure 8). | Recover known closest points on a triangle's face, edges, and vertices. |
| Local fitting | Assign SDF samples to cells by the closest point on the current mesh. Skip a sample when that point is farther than the cell diagonal plus the sample's absolute distance. Linearize the distance energy along the direction to each sphere's center (Equation 9) and minimize it with the Hermite term and a regularizer on the step from the previous position (Equation 11). Repeat as an inner loop that recomputes closest points on the local mesh until the step falls below a tolerance (Section 3.3, Appendix C). | For a fixed linearization, the solved update reduces its quadratic objective. Vertices may leave their cells, which helps recover sharp features (Figure 15), so do not clamp them. Count how often they escape. |
| Outer loop and evaluation | Fit a plane to the four incident cell vertices of each edge with PCA. Move the edge point and normal toward the fitted values by the update weight instead of replacing them (Equation 7), then repeat. Compare the initializer, refined mesh, classic Dual Contouring, and Marching Cubes. | First compare sphere surface error. Use the rotated box to inspect sharp corners and edges at matched grid resolutions. |

Algorithm 1 in the appendix connects these workstreams. Start with a small grid while implementing the closest-point queries so the team can inspect individual cells and iterations.

Use the paper's defaults unless a study varies them: Hermite energy weight 0.02, regularization weight 0.1, update weight 0.2 for both edge points and normals, and at most 100 outer and 100 inner iterations. Results are most sensitive to the Hermite weight; large values cause spikes (Figure 20). Solve each cell's 3×3 system with the truncated-SVD approach of Ju et al. [2002] (their Section 2.3). The reference implementation in Gpytoolbox drops singular values below 0.01. When a closest point has zero barycentric weight on the cell vertex, set that weight to 1 so the vertex can still move toward the sphere (Appendix C).
