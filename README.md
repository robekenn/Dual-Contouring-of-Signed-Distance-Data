# Dual Contouring of Signed Distance Data

CS 450 Group 14 project based on Carrera et al., [Dual Contouring of Signed Distance Data](https://doi.org/10.1145/3799902.3811116) (SIGGRAPH 2026). The [authors' project page](https://gatc.cs.columbia.edu/projects/dual-contouring-of-signed-distance-data.html) has an open PDF and the reference implementation.

## Run the project

Milestone 4 adds a desktop viewer for the exported OBJ meshes. Generate the meshes, then open up to four views side by side to inspect how the reconstruction methods differ.

### Install dependencies

Use Python 3.10 or newer and run these commands from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-viewer.txt
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the same install and demo commands. The reconstruction CLI only needs `requirements.txt`.

### Generate meshes and open the viewer

```sh
python contour.py --shape sphere --resolution 8 --refine 4 --compare
python contour.py --shape box --resolution 8 --refine 4 --compare
python viewer.py
```

These commands put four OBJ files per shape in `output/` for the initializer, refined mesh, classic Dual Contouring, and Marching Cubes. In the viewer, enable **Compare meshes** and click filenames to add or remove views. Drag to rotate, Shift-drag to pan, and scroll to zoom in each view. **Wireframe** and **Reset cameras** apply to all open views. Click **Refresh** after generating more files.

### Change a run's settings

| Option | Default | How to use it |
| --- | --- | --- |
| `--shape` | `sphere` | Use `sphere` for a smooth shape or `box` for a rotated shape with sharp edges. |
| `--resolution` | `32` | Set the number of grid cells per axis, at least `4`. Start at `8` for a quick refinement run. Higher values sample more detail and take longer. |
| `--refine` | `0` | Set how many refinement passes to run. A positive count adds a `<shape>-dual-refined.obj` export. |
| `--compare` | Off | Add classic Dual Contouring and Marching Cubes exports using the same SDF samples. |
| `--output` | `output/` | Set the folder for the OBJ files. Use a different folder for each experiment to keep reruns from replacing earlier exports with the same filenames. |

For example, save a two-pass box run in its own folder and open it directly.

```sh
python contour.py --shape box --resolution 8 --refine 2 --compare --output output/box-r8-p2
python viewer.py output/box-r8-p2
```

You can also switch folders inside the viewer with **Open folder**. Run `python contour.py --help` to list the CLI options or `python -m unittest` to run the reconstruction tests.

The CLI reports vertex and triangle counts, edge incidence, and mean and maximum absolute analytic SDF at triangle centroids. For a report comparing different triangulations, use a shared area-weighted sampling protocol.

## Reconstruction pipeline

1. Sample the sphere or rotated box on a regular grid. Store one signed distance per grid node.
2. Find grid edges where the inside/outside classification changes. Linearly interpolate a crossing point and estimate its normal from the trilinear gradients of the four incident cells.
3. Place one vertex in each active cell at the mean of its edge crossings. Connect the four cell vertices around each crossing edge into an outward-wound quad and split each quad into two triangles.
4. When requested, run two baselines on the same samples. Classic Dual Contouring [Ju et al. 2002] moves each vertex to the minimizer of its cell's quadratic error function, built from the estimated edge points and normals. This is the paper's "[Ju et al. 2002] (estimated Hermite data)" baseline. Marching Cubes comes from scikit-image.

5. Provide the mesh geometry for refinement (milestone 1). `closest_points_on_triangles` returns closest points with barycentric weights. `closest_points_on_mesh` finds each point's nearest triangle on the global mesh, using a KD-tree to skip triangles that cannot be nearest. `face_intersections` finds where each quad side crosses the face its two cells share. `local_meshes` builds each cell's triangle fan from those points, the edge points, and the cell vertex. `test_contour.py` covers these functions.
6. Fit each cell vertex for one outer iteration (milestone 2). `assign_samples` gives each SDF sample to the cell that holds its closest point on the global mesh. It skips samples whose closest point is in a cell with no vertex, or farther than the cell diagonal plus `|s|`. `distance_rows` linearizes the distance energy along the direction to each sphere's center (Equation 9) and returns the rows and offsets from Appendix C, including the α = 0 fallback. `solve_vertex` minimizes Equation 12 with the truncated-SVD solve, relative to the previous position. `fit_cell` is the inner loop, and `fit_vertices` runs it on every cell. `count_escaped` counts vertices that left their cells. These choices are not specified in the paper:
   - The Hermite weight is `w_H` in Appendix C, so the energy uses `w_H²`.
   - Singular values below 0.01 are dropped as an absolute threshold, as in the Gpytoolbox docs.
   - The inner loop stops when a step is at most `tolerance`, which defaults to 1e-6 world units.

   In the milestone 2 checks, one pass on the sphere cuts the mean vertex error by about 40% at resolutions 8 and 16. On the rotated box at resolution 8, one pass makes it worse. Cells next to the box's edges start well inside it and pull the global mesh inward. Samples then reach cells whose local fans don't cover their closest point, and the α = 0 fallback moves those vertices off the faces. Additional passes with updated Hermite data can improve that fit. Runtime grows quickly with resolution and pass count.

The dual mesh is the initialization from Section 3.1. `initialize_dual` consumes the sampled values, origin, and uniform spacing. It also returns the per-edge points, normals, incident cells, and cell-to-vertex order needed for refinement. The analytic SDF is used by the demo to generate samples and to score exported meshes.

## Milestone 3 — Outer refinement and comparison

The outer loop runs the local fit on the current mesh, then fits a PCA plane to the four dual vertices around each sign-changing grid edge. It updates the estimated edge crossing and normal before the next pass. This implementation follows the [Gpytoolbox reference update](https://github.com/sgsellan/gpytoolbox/blob/main/src/cpp/dual_contouring_of_signed_distance_data/hermite_update.cpp) by blending the previous and fitted normals with a weight of 0.2 and updating a crossing point only when the plane intersects its grid edge segment. If the fit has no unique plane, the crossing and normal stay unchanged. Dual vertices can move outside their original cells, and the export keeps the initializer's connectivity. As a safeguard against visible foldovers, each pass halves moves around triangles whose projected area falls below 10% of their initial area, measured along their initial normal. If these moves still conflict after 12 reductions, the pass keeps the previous mesh. This safeguard is an extension to the paper's refinement loop.

```sh
python contour.py --shape sphere --resolution 8 --refine 4 --compare
python contour.py --shape box --resolution 8 --refine 4 --compare
```

`--refine` takes the number of outer passes. Start with a small grid and a few passes. With `--compare`, each command exports four meshes to `output/`:

| OBJ filename | Method |
| --- | --- |
| `<shape>-dual-initial.obj` | Cell vertices averaged from edge crossings |
| `<shape>-dual-refined.obj` | Cell vertices after the requested fitting passes |
| `<shape>-dual-contouring.obj` | Classic Dual Contouring with estimated Hermite data |
| `<shape>-marching-cubes.obj` | scikit-image Marching Cubes |

The CLI reports the same errors and edge counts for each export, plus the number of refined vertices that left their original cells. Compare the sphere for surface accuracy and the rotated box for sharp edges and corners.

The commands above gave these mean absolute SDF values at triangle centroids:

| Shape | Initial | Refined | Classic Dual Contouring | Marching Cubes |
| --- | ---: | ---: | ---: | ---: |
| Sphere | 0.03883 | 0.00752 | 0.00263 | 0.02099 |
| Rotated box | 0.02653 | 0.00480 | 0.01184 | 0.01545 |

Both refined meshes had two faces per edge, and no triangles pointed inward on these two runs. The classic Dual Contouring box still had four inward-facing triangles. Resolution 8 is a coarse smoke test, so even correctly oriented meshes show visible facets.

## Milestone 4 — PyVista mesh viewer

The desktop viewer uses [PyVista](https://docs.pyvista.org/) and [PyVistaQt](https://github.com/pyvista/pyvistaqt) to load the reconstruction's OBJ exports. Each visible mesh has its own camera. The viewer shows the file name and mesh size or explains why a file could not be loaded. See [Run the project](#run-the-project) for installation, viewer controls, and example commands.
