"""Browse reconstructed OBJ meshes in an interactive desktop window."""

import argparse
from pathlib import Path

import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtWidgets


MAX_VIEWS = 4


class MeshView(QtWidgets.QWidget):
    """A labeled viewport with its own camera."""

    def __init__(self, path: Path, wireframe: bool):
        super().__init__()
        self.plotter = None
        self.actor = None
        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel(path.name)
        title.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        title.setToolTip(path.name)
        title.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                            QtWidgets.QSizePolicy.Policy.Preferred)
        layout.addWidget(title)

        try:
            mesh = pv.read(path)
            if mesh.n_faces == 0:
                raise ValueError("file contains no mesh faces")
        except (OSError, RuntimeError, ValueError) as error:
            self.message = f"Could not load {path.name} ({error})."
            details = QtWidgets.QLabel(self.message)
            details.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            details.setWordWrap(True)
            layout.addWidget(details, stretch=1)
            return

        self.plotter = QtInteractor(self, auto_update=0)
        self.plotter.set_background("#222932")
        self.plotter.enable_trackball_style()
        layout.addWidget(self.plotter.interactor, stretch=1)
        self.actor = self.plotter.add_mesh(
            mesh, color="#a8d0ef", style="wireframe" if wireframe else "surface",
            reset_camera=True,
        )
        self.message = f"{path.name}  |  {mesh.n_points:,} points  |  {mesh.n_cells:,} cells"

    def closeEvent(self, event):
        if self.plotter is not None:
            self.plotter.close()
        super().closeEvent(event)


class MeshViewer(QtWidgets.QMainWindow):
    def __init__(self, directory: Path):
        super().__init__()
        self.setWindowTitle("Dual Contouring Mesh Viewer")
        self.resize(1080, 720)
        self.directory = directory
        self.views = {}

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

        self.compare = QtWidgets.QCheckBox("Compare meshes")
        self.compare.toggled.connect(self.set_compare_mode)
        sidebar_layout.addWidget(self.compare, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.compare_hint = QtWidgets.QLabel(f"Click files to add or remove up to {MAX_VIEWS} views.")
        self.compare_hint.setWordWrap(True)
        self.compare_hint.setVisible(False)
        sidebar_layout.addWidget(self.compare_hint)

        self.files = QtWidgets.QListWidget()
        self.files.setAccessibleName("OBJ files")
        self.files.itemSelectionChanged.connect(self.show_selection)
        sidebar_layout.addWidget(self.files, stretch=1)
        splitter.addWidget(sidebar)

        viewport = QtWidgets.QWidget()
        viewport_layout = QtWidgets.QVBoxLayout(viewport)
        controls = QtWidgets.QHBoxLayout()
        self.wireframe = QtWidgets.QCheckBox("Wireframe")
        self.wireframe.toggled.connect(self.set_wireframe)
        controls.addWidget(self.wireframe)
        self.reset_button = QtWidgets.QPushButton("Reset cameras")
        self.reset_button.clicked.connect(self.reset_camera)
        controls.addWidget(self.reset_button)
        controls.addStretch()
        viewport_layout.addLayout(controls)

        self.grid = QtWidgets.QGridLayout()
        viewport_layout.addLayout(self.grid, stretch=1)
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
        selected = {item.text() for item in self.files.selectedItems()}
        with QtCore.QSignalBlocker(self.files):
            self.files.clear()
        self.show_selection()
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

        with QtCore.QSignalBlocker(self.files):
            self.files.addItems(names)
            matching = [row for row, name in enumerate(names) if name in selected]
            for row in matching or [0]:
                self.files.item(row).setSelected(True)
        self.show_selection()

    def set_compare_mode(self, enabled):
        self.compare_hint.setVisible(enabled)
        mode = QtWidgets.QAbstractItemView.SelectionMode
        with QtCore.QSignalBlocker(self.files):
            if enabled:
                self.files.setSelectionMode(mode.MultiSelection)
            else:
                selected = self.files.selectedItems()
                self.files.setSelectionMode(mode.SingleSelection)
                if selected:
                    self.files.setCurrentItem(selected[0])
                elif self.files.count():
                    self.files.setCurrentRow(0)
        if self.files.count():
            self.show_selection()

    def show_selection(self):
        selected = sorted(self.files.selectedItems(), key=self.files.row)
        names = [item.text() for item in selected[:MAX_VIEWS]]
        for name in self.views.keys() - set(names):
            view = self.views.pop(name)
            self.grid.removeWidget(view)
            view.close()
            view.deleteLater()

        columns = 2 if len(names) > 1 else 1
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, int(columns == 2))
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, int(len(names) > 2))
        for i, name in enumerate(names):
            if name not in self.views:
                self.views[name] = MeshView(self.directory / name, self.wireframe.isChecked())
            view = self.views[name]
            self.grid.addWidget(view, *divmod(i, columns))

        has_mesh = any(view.actor is not None for view in self.views.values())
        self.reset_button.setEnabled(has_mesh)
        self.wireframe.setEnabled(has_mesh)
        if not names:
            message = "Select an OBJ file to open a view."
        elif len(names) == 1:
            message = self.views[names[0]].message
        elif len(selected) > MAX_VIEWS:
            message = f"Showing {MAX_VIEWS} of {len(selected)} selections. Deselect a file to show another."
        else:
            message = f"{len(names)} views"
        self.statusBar().showMessage(message)

    def set_wireframe(self, enabled):
        for view in self.views.values():
            if view.actor is not None:
                view.actor.prop.style = "wireframe" if enabled else "surface"
                view.plotter.render()

    def reset_camera(self):
        for view in self.views.values():
            if view.plotter is not None:
                view.plotter.view_isometric()

    def closeEvent(self, event):
        for view in self.views.values():
            view.close()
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
