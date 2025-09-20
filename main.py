# ============= IMPORTS =============
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import tkinter.font as tkfont
from grid_solver import extract_grid, solver, COLOR_NAMES
import base64
import cv2
import numpy as np
import re
import sv_ttk

# ============= Global Vars =============
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = int(WINDOW_WIDTH * 9 / 16)  # initially 16:9 aspect ratio
SIDE_PAD = 12
INNER_PAD = 10
GRIDLINE = "#444"
SELECTED_SWATCH = [None, None]
N = 6

# ============= Tkinter =============
root = tk.Tk()
root.title("tk")
root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
root.minsize(900, 540)
root.resizable(True, True)

# ============= Widget Vars =============
SLIDER_WIDGET = None
SLIDER_VALUE = tk.IntVar(value=6)
PUZZLE_CANVAS = None


# ============= Helpers =============
def show_exception_box(exc, value, tb):
    """Show a messagebox with error description and stack trace."""
    import traceback

    exc_mod = getattr(exc, "__module__", "builtins")
    exc_name = getattr(exc, "__name__", "Exception")
    err_line = f"{exc_mod}.{exc_name}: {value}"

    frames = "".join(traceback.format_tb(tb))

    body = f"{err_line}\n\nTraceback (most recent call last):\n{frames}"

    messagebox.showerror("Error", body)


def camel_to_title(s: str) -> str:
    """camelCase -> Title Case."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", s).title()


def slider_callback(val):
    """Sets value of tk.IntVar by rounding to nearest integer"""
    SLIDER_VALUE.set(round(float(val)))


def snap_slider(_):
    """Snaps the slider to nearest integer value"""
    SLIDER_WIDGET.set(SLIDER_VALUE.get())


def create_color_swatch(parent, name, hex_color, size=40) -> ttk.Frame:
    """
    Creates color square + its label stacked vertically.

    Parameters:
        parent (ttk.LabelFrame):
        name (str): The name of the color.
        hex_color (str): A hex string representation ("#RRGGBB") of color.
        size (int): Size of the square of the color swatch.

    Returns:
        ttk.Frame: A frame containing colored sqaure and label.
    """
    frame = ttk.Frame(parent)

    tile = tk.Frame(
        frame,
        bg=hex_color,
        width=size,
        height=size,
        bd=0,
    )
    tile.pack(anchor=tk.CENTER)

    label = ttk.Label(frame, font=("TkDefaultFont", 10), text=camel_to_title(name))
    label.pack(anchor=tk.CENTER, pady=5)

    frame.tile = tile
    frame.label = label

    def click_handler(hc):
        select_color(hc, frame.label)

    def bind_clicks(widget, color):
        widget.bind("<Button-1>", lambda e, hc=color: click_handler(hc), add="+")
        widget.configure(cursor="hand2")

    for w in (frame, tile, label):
        bind_clicks(w, hex_color)

    return frame


def select_color(hex_color, label_widget) -> None:
    """
    Updates the global SELECTED_SWATCH variable with the selected color and
    label widget, and visually underlines the currently selected color.

    Parameters:
        hex_color (str): Hex color string in "#RRGGBB" format.
        label_widget (ttk.Label): Label widget to which the underline is added
                                  or removed.
    """
    global SELECTED_SWATCH
    font_info = tkfont.Font(font=label_widget.cget("font"))
    new_font = font_info.copy()

    # Deselect the currently selected color and remove underline from its name
    if hex_color == SELECTED_SWATCH[0]:
        SELECTED_SWATCH = [None, None]
        new_font.configure(underline=0)
    else:
        # Remove underline from previously selected color's label
        if SELECTED_SWATCH[1] is not None:
            no_font = font_info.copy()
            no_font.configure(underline=0)
            SELECTED_SWATCH[1].configure(font=no_font)

        # Store new hex color and label widget
        SELECTED_SWATCH[0] = hex_color
        SELECTED_SWATCH[1] = label_widget
        new_font.configure(underline=1)

    label_widget.configure(font=new_font)


def pick_image() -> None:
    """
    Opens a file dialog to let the user choose an image, then attempts to
    extract the puzzle grid from the image and render it on the canvas.

    Raises:
        ImageLoadError: If the selected image cannot be loaded.
        GridExtractionError: If no valid grid can be extracted from the image.
        ValueError: If the extracted grid is not square or cannot be rendered.
    """
    global N
    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=(
            ("Image files", "*.png *.jpg *.jpeg *.gif *.bmp"),
            ("All files", "*.*"),
        ),
    )

    if file_path:
        grid = extract_grid(file_path)
        mat = np.array([[(color, "*") for color in row] for row in grid])
        if PUZZLE_CANVAS:
            PUZZLE_CANVAS.regenerate_grid(mat=mat)
            N = len(mat)
            SLIDER_VALUE.set(len(mat))
            SLIDER_WIDGET.set(SLIDER_VALUE.get())


def solve_puzzle() -> None:
    """
    Attempts to solve the current puzzle grid using the solver.
    Shows a warning if any cells are empty and an error if no solution exists.
    Updates the canvas with the solved grid on success.
    """
    list_grid = [
        [color[0] for color in row] for row in PUZZLE_CANVAS.get_grid().tolist()
    ]
    if any("#FFFFFF" in x for x in list_grid):
        messagebox.showwarning(
            title="Puzzle cell empty", message="One or more puzzle cells are empty"
        )
        return
    solved_mat = solver(list_grid)
    if solved_mat is None:
        messagebox.showerror(
            title="No solution", message="No solution exists for given puzzle."
        )
    else:
        if PUZZLE_CANVAS:
            PUZZLE_CANVAS.regenerate_grid(mat=np.array(solved_mat))


def generate_grid() -> None:
    """Redraw an empty NxN grid on PUZZLE_CANVAS"""
    global N

    if N != SLIDER_VALUE.get() and PUZZLE_CANVAS:
        N = SLIDER_VALUE.get()
        PUZZLE_CANVAS.regenerate_grid(n=SLIDER_VALUE.get())


def clear_grid() -> None:
    """Reset the puzzle grid to all white cells and regenerate the canvas."""
    if PUZZLE_CANVAS:
        grid = [[("#FFFFFF", "*") for r in range(N)] for _ in range(N)]
        PUZZLE_CANVAS.regenerate_grid(mat=np.array(grid))


# ---------- Puzzle grid as a responsive Canvas ----------
class PuzzleCanvas(tk.Canvas):
    """Draws an NxN colored grid that resizes with its container and supports selection."""

    def __init__(self, parent, N, *args, **kwargs):
        super().__init__(parent, highlightthickness=0, *args, **kwargs)
        self._colors = None
        self._N = N
        self._rects = []  # same shape as grid, holds item ids
        self._image_items = [[None] * self._N for _ in range(self._N)]
        self._cell = 1  # current cell px size
        self._x0 = self._y0 = 0  # current grid top-left inside canvas
        self._selected = None  # (row, col) or None
        self.bind("<Configure>", self._on_resize)
        self.bind("<Button-1>", self._on_click)

        self._queen_cv = cv2.imread("queen.png", cv2.IMREAD_UNCHANGED)
        if self._queen_cv is None:
            raise RuntimeError("Could not find or load queen.png image")

        self.regenerate_grid(n=self._N)

    # ---- public API ----
    @property
    def selected(self):
        return self._selected

    def get_grid(self):
        return self._colors

    def select(self, r, c):
        """Highlight cell at (r,c) with outline"""
        if self._selected:
            pr, pc = self._selected
            self.itemconfigure(self._rects[pr][pc], outline=GRIDLINE, width=1)
            # Deselect if clicked on selected cell
            if pr == r and pc == c:
                self._selected = None
                return
        self._selected = (r, c)
        self.itemconfigure(self._rects[r][c], outline="#000", width=4)
        if SELECTED_SWATCH:
            self.set_cell(r, c, SELECTED_SWATCH[0])

    def set_cell(self, r, c, color):
        """Sets the color of cell at (r,c)"""
        self._colors[r, c][0] = color
        self.itemconfigure(self._rects[r][c], fill=color)

    def regenerate_grid(self, n=None, mat=None):
        if n is None and mat is None:
            raise ValueError("Both n and mat can't be None.")

        grid = []
        if (
            isinstance(mat, np.ndarray)
            and mat.ndim == 3  # NxNx2 ; where third dim is tuple[hex_color, marker]
            and mat.shape[0] == mat.shape[1]
        ):
            self._N = len(mat)
            self._colors = mat
        elif isinstance(n, int):
            self._N = n
            for r in range(n):
                row = []
                for c in range(n):
                    row.append(("#FFFFFF", "*"))
                grid.append(row)

            self._colors = np.array(grid)
        self._build()

    # ---- internal ----
    def _build(self):
        self.delete("all")
        self._rects = [[None] * self._N for _ in range(self._N)]
        self._image_items = [[None] * self._N for _ in range(self._N)]
        for i in range(self._N):
            for j in range(self._N):
                r = self.create_rectangle(
                    0, 0, 1, 1, fill=self._colors[i, j][0], outline=GRIDLINE, width=1
                )
                self._rects[i][j] = r

                if self._colors[i, j][1] == "Q":
                    # Assign image later in _relayout()
                    self._image_items[i][j] = self.create_image(0, 0, anchor="center")

        self._relayout()

    def _on_resize(self, _):
        self._relayout()

    def _relayout(self):
        if self._N <= 0:
            return
        W = max(1, self.winfo_width())
        H = max(1, self.winfo_height())

        pad = 6
        usable_w = max(1, W - 2 * pad)
        usable_h = max(1, H - 2 * pad)
        cell = max(1, min(usable_w // self._N, usable_h // self._N))

        grid_w = cell * self._N
        grid_h = cell * self._N
        x0 = (W - grid_w) // 2
        y0 = (H - grid_h) // 2

        # Remember for hit-testing
        self._cell, self._x0, self._y0 = cell, x0, y0

        # ---- resize queen ----
        size = max(1, int(0.7 * cell))
        h0, w0 = self._queen_cv.shape[:2]
        # Choose interpolation based on scale direction; Scale down = INTER_AREA, Scale up = INTER_LINEAR
        interp = cv2.INTER_AREA if size < max(h0, w0) else cv2.INTER_LINEAR
        queen_resized = cv2.resize(self._queen_cv, (size, size), interpolation=interp)
        ok, png_buf = cv2.imencode(".png", queen_resized)

        if not ok:
            raise RuntimeError("Failed to encode resized queen to PNG")
        b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

        self._queen_img = tk.PhotoImage(data=b64, format="png")

        for i in range(self._N):
            for j in range(self._N):
                x1 = x0 + j * cell
                y1 = y0 + i * cell
                self.coords(self._rects[i][j], x1, y1, x1 + cell, y1 + cell)

                if self._image_items[i][j] is not None:
                    self.itemconfigure(self._image_items[i][j], image=self._queen_img)
                    self.coords(self._image_items[i][j], x1 + cell // 2, y1 + cell // 2)

        # re-apply selection outline after relayout
        if self._selected:
            r, c = self._selected
            self.itemconfigure(self._rects[r][c], outline="#000", width=3)

    def _on_click(self, e):
        # translate pointer to row/col
        j = (e.x - self._x0) // self._cell
        i = (e.y - self._y0) // self._cell
        if 0 <= i < self._N and 0 <= j < self._N:
            self.select(int(i), int(j))


# ============= Layout =============
root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=5)
root.grid_columnconfigure(1, weight=0)

# ---- Left: Puzzle Grid ----
left = ttk.LabelFrame(root, text=" Puzzle Grid ")
left.grid(row=0, column=0, sticky="nsew", padx=(SIDE_PAD, SIDE_PAD // 2), pady=SIDE_PAD)

left.grid_rowconfigure(0, weight=1)
left.grid_columnconfigure(0, weight=1)
puzzle_canvas = PuzzleCanvas(left, 6)
puzzle_canvas.grid(row=0, column=0, sticky="nsew", padx=INNER_PAD, pady=INNER_PAD)
PUZZLE_CANVAS = puzzle_canvas

# ---- Right: Sidebar ----
right = ttk.Frame(root)
right.grid(
    row=0, column=1, sticky="nsew", padx=(SIDE_PAD // 2, SIDE_PAD), pady=SIDE_PAD
)
# Three stacked sections
right.grid_columnconfigure(0, weight=1)
right.grid_rowconfigure(0, weight=0)  # Grid Size
right.grid_rowconfigure(1, weight=0)  # Buttons
right.grid_rowconfigure(2, weight=1)  # Colors

# --- Grid Size section ---
sliderFrame = ttk.LabelFrame(right, text=" Grid Size ")
sliderFrame.grid(row=0, column=0, sticky="nsew", pady=(0, SIDE_PAD // 2))
sliderFrame.grid_columnconfigure(0, weight=1)
sliderFrame.grid_columnconfigure(1, weight=0)

SLIDER_WIDGET = ttk.Scale(
    sliderFrame,
    from_=6,
    to=12,
    orient="horizontal",
    command=slider_callback,
)
SLIDER_WIDGET.grid(
    row=0, column=0, padx=(INNER_PAD, 5), pady=(INNER_PAD, 0), sticky="ew"
)
SLIDER_WIDGET.bind("<ButtonRelease-1>", snap_slider)
SLIDER_WIDGET.bind("<KeyRelease>", snap_slider)

sliderLabel = ttk.Label(sliderFrame, textvariable=SLIDER_VALUE, width=3)
sliderLabel.grid(row=0, column=1, padx=(5, INNER_PAD), pady=(INNER_PAD, 0), sticky="w")

sliderButtonFrame = ttk.Frame(sliderFrame)
sliderButtonFrame.grid(row=1, column=0, columnspan=2, pady=(8, INNER_PAD))

generateButton = ttk.Button(sliderButtonFrame, text="Generate", command=generate_grid)
generateButton.pack(side="left", padx=5)

clearButton = ttk.Button(sliderButtonFrame, text="Clear", command=clear_grid)
clearButton.pack(side="left", padx=5)

# --- Buttons section ---
buttonFrame = ttk.LabelFrame(right, text=" Buttons ")
buttonFrame.grid(row=1, column=0, sticky="nsew", pady=(0, SIDE_PAD // 2))

pickImageButton = ttk.Button(
    buttonFrame, text="Pick Image", width=25, command=pick_image
)
pickImageButton.pack(anchor=tk.CENTER, pady=(INNER_PAD, 6))

solveButton = ttk.Button(buttonFrame, text="Solve", width=25, command=solve_puzzle)
solveButton.pack(anchor=tk.CENTER, pady=(0, INNER_PAD))

# --- Colors section ---
colorFrame = ttk.LabelFrame(right, text=" Colors ")
colorFrame.grid(row=2, column=0, sticky="nsew")
# Make the grid of swatches expand evenly
cols = 4
for c in range(cols):
    colorFrame.grid_columnconfigure(c, weight=1, uniform="swatch")

# distribute rows as content grows; set weight so frame expands nicely
# We keep the swatch boxes a fixed pixel size so the visual stays the same.
SWATCH_SIZE = 30
for i, (name, hexcolor) in enumerate(COLOR_NAMES.items()):
    swatch = create_color_swatch(colorFrame, name, hexcolor, size=SWATCH_SIZE)
    r, c = divmod(i, cols)
    swatch.grid(row=r, column=c, padx=8, pady=6, sticky="n")

rows = (len(COLOR_NAMES) + cols - 1) // cols
for r in range(rows):
    colorFrame.grid_rowconfigure(r, weight=1, uniform="swatch")

# ============= Theme & polish =============
sv_ttk.set_theme("dark")
root.bind("<Button-1>", lambda e: root.focus_set())
root.report_callback_exception = show_exception_box
root.mainloop()
