"""Browse reconstructed OBJ meshes in an interactive desktop window."""

import argparse
from pathlib import Path

import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy import QtWidgets


class MeshViewer(QtWidgets.QMainWindow):
    def __init__(self, directory: Path):
        super().__init__()
        self.setWindowTitle("Dual Contouring Mesh Viewer")
        self.resize(1080, 720)
        self.directory = directory
        self.actor = None

        splitter = QtWidgets.QSplitter()
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

        sidebar = QtWidgets.QWidget()
        sidebar.setMinimumWidth(265)
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.addWidget(QtWidgets.QLabel("OBJ files"))

        self.folder = QtWidgets.QLineEdit()
        self.folder.setReadOnly(True)
        self.folder.setAccessibleName("Output folder")
        sidebar_layout.addWidget(self.folder)

        folder_actions = QtWidgets.QHBoxLayout()
        open_folder = QtWidgets.QPushButton("Open folder…")
        open_folder.clicked.connect(self.choose_folder)
        folder_actions.addWidget(open_folder)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_files)
        folder_actions.addWidget(refresh)
        sidebar_layout.addLayout(folder_actions)

        self.files = QtWidgets.QListWidget()
        self.files.setAccessibleName("OBJ files")
        self.files.currentTextChanged.connect(self.load_mesh)
        sidebar_layout.addWidget(self.files, stretch=1)
        splitter.addWidget(sidebar)

        viewport = QtWidgets.QWidget()
        viewport_layout = QtWidgets.QVBoxLayout(viewport)
        controls = QtWidgets.QHBoxLayout()
        self.wireframe = QtWidgets.QCheckBox("Wireframe")
        self.wireframe.toggled.connect(self.set_wireframe)
        controls.addWidget(self.wireframe)
        self.reset_button = QtWidgets.QPushButton("Reset camera")
        self.reset_button.clicked.connect(self.reset_camera)
        controls.addWidget(self.reset_button)
        controls.addStretch()
        viewport_layout.addLayout(controls)

        self.plotter = QtInteractor(viewport)
        self.plotter.set_background("#222932")
        self.plotter.enable_trackball_style()
        viewport_layout.addWidget(self.plotter.interactor, stretch=1)
        splitter.addWidget(viewport)
        splitter.setSizes([285, 795])
        splitter.setStretchFactor(1, 1)
        self.refresh_files()

    def choose_folder(self):
        start = self.directory if self.directory.is_dir() else Path.cwd()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open OBJ folder", str(start))
        if folder:
            self.directory = Path(folder)
            self.refresh_files()

    def refresh_files(self):
        current = self.files.currentItem()
        selected = current.text() if current else None
        self.files.clear()
        self.reset_button.setEnabled(False)
        self.wireframe.setEnabled(False)
        self.folder.setText(str(self.directory))
        self.folder.setToolTip(str(self.directory))
        self.folder.setCursorPosition(0)

        try:
            names = sorted(
                (file.name for file in self.directory.iterdir()
                 if file.suffix.lower() == ".obj" and file.is_file()),
                key=str.casefold,
            )
        except FileNotFoundError:
            self.statusBar().showMessage(
                "Output folder is missing. Generate meshes and click Refresh, or open a folder."
            )
            return
        except OSError as error:
            self.statusBar().showMessage(f"Could not list the folder ({error}).")
            return

        if not names:
            self.statusBar().showMessage("No OBJ files in this folder.")
            return

        self.files.addItems(names)
        row = names.index(selected) if selected in names else 0
        self.files.setCurrentRow(row)

    def load_mesh(self, filename):
        if self.actor is not None:
            self.plotter.remove_actor(self.actor, reset_camera=False, render=False)
            self.actor = None
        self.reset_button.setEnabled(False)
        self.wireframe.setEnabled(False)
        if not filename:
            self.plotter.render()
            return

        try:
            mesh = pv.read(self.directory / filename)
            if mesh.n_faces == 0:
                raise ValueError("file contains no mesh faces")
            self.actor = self.plotter.add_mesh(
                mesh, color="#a8d0ef", style="wireframe" if self.wireframe.isChecked() else "surface",
                reset_camera=True,
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.statusBar().showMessage(f"Could not load {filename} ({error}).")
            self.plotter.render()
            return

        self.reset_button.setEnabled(True)
        self.wireframe.setEnabled(True)
        self.statusBar().showMessage(f"{filename}  |  {mesh.n_points:,} points  |  {mesh.n_cells:,} cells")

    def set_wireframe(self, enabled):
        if self.actor is not None:
            self.actor.prop.style = "wireframe" if enabled else "surface"
            self.plotter.render()

    def reset_camera(self):
        self.plotter.view_isometric()

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("output"),
                        help="directory containing OBJ files (default: output)")
    args = parser.parse_args()
    app = QtWidgets.QApplication([])
    window = MeshViewer(args.directory.expanduser().resolve())
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
