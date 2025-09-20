import cv2
import numpy as np

COLOR_NAMES = {
    "altoMain": "#DFDFDF",
    "anakiwa": "#96BEFF",
    "atomicTangerine": "#FAA889",
    "bittersweet": "#FF7B60",
    "celadon": "#B3DFA0",
    "chardonnay": "#FFC992",
    "emerald": "#5BBA6F",
    "halfBaked": "#95CBCF",
    "lavenderRose": "#FE93F1",
    "lightGreen": "#91F5AD",
    "lightOrchid": "#DFA0BF",
    "lightWisteria": "#BBA3E2",
    "nomad": "#B9B29E",
    "periwinkle": "#C9C9EE",
    "saharaSand": "#E6F388",
    "turquoiseBlue": "#55EBE2",
    "white": "#FFFFFF",
}


# ------------ Helper Functions ------------
def find_puzzle_grid(image_path, min_side=10, max_side=None):
    """
    Detects the largest square-like contour (puzzle grid) in an image and crops it.

    Parameters:
        image_path (str): Path to input image.
        min_side (int): Minimum width/height of square to consider.
        max_side (int | None): Maximum width/height of square to consider.
                               (None = no maximum)
    Returns:
        np.ndarray: Cropped image

    Raises:
        ImageLoadError: If the image cannot be loaded from the provided path.
        GridExtractionError: If no square-like contour is found in the image.
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ImageLoadError("Could not load image.")

    # Convert to grayscale + blur to reduce noise
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # Edge detection
    e = cv2.Canny(g, 80, 200)

    # Find contours
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    A = 0
    for c in cnts:
        p = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(p) == 4 and cv2.isContourConvex(p):
            x, y, w, h = cv2.boundingRect(p)
            if min(w, h) > min_side and (max_side is None or max(w, h) < max_side):
                if abs(w / h - 1) < 0.15:  # ~square
                    a = cv2.contourArea(p)
                    if a > A:
                        A = a
                        best = p

    if best is not None:
        # Get bounding box of best contour
        x, y, w, h = cv2.boundingRect(best)
        cropped = img[y : y + h, x : x + w]

        # Make result perfectly square
        side = min(cropped.shape[:2])
        start_x = (cropped.shape[1] - side) // 2
        start_y = (cropped.shape[0] - side) // 2
        cropped = cropped[start_y : start_y + side, start_x : start_x + side]

        return cropped
    else:
        raise GridExtractionError("No square-like contour found")


def find_cells(img, min_side=10, max_side=None):
    """
    Detects all square-like contours (puzzle cells) in an image and returns
    them sorted in reading order.

    Parameters:
        img (np.ndarray): Input image in BGR format (as loaded by cv2.imread).
        min_side (int): Minimum side length (in pixels) of a contour to
                        consider as a valid square.
        max_side (int | None): Maximum side length (in pixels) of a contour to
                        consider. If None, no maximum size is enforced.

    Returns:
        list[np.ndarray]: List of contours sorted reading order.

    Raises:
        ImageLoadError: If image could not be loaded.
        GridExtractionError: If no contours satisfying the square criteria are
                             found in the image.
    """
    # Load image
    if img is None:
        raise ImageLoadError("Could not load image.")

    # Convert to grayscale + blur to reduce noise
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # Edge detection
    e = cv2.Canny(g, 80, 200)

    # Find contours
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    squares = []
    for c in cnts:
        p = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(p) == 4 and cv2.isContourConvex(p):
            x, y, w, h = cv2.boundingRect(p)
            if min(w, h) > min_side and (max_side is None or max(w, h) < max_side):
                if abs(w / h - 1) < 0.15:  # ~square
                    squares.append(p)

    if squares:
        squares = sort_squares(squares)
        return squares
    else:
        raise GridExtractionError("No square-like contour found")


def sort_squares(quads, row_tol=0.4):
    """
    Sorts a list of 4-point contours (quadrilaterals) in visual reading order:
    top-to-bottom, then left-to-right within each row.

    Parameters:
        quads (list[np.ndarray]): List of contours (as returned by cv2.approxPolyDP).
        row_tol (float): Fraction of the average contour height used to group
                         items into the same row.

    Returns:
        list[np.ndarray]: The input contours sorted.
    """
    items = []
    for p in quads:
        x, y, w, h = cv2.boundingRect(p)
        cx, cy = x + w / 2.0, y + h / 2.0
        items.append((p, x, y, w, h, cx, cy))

    if items:
        avg_h = np.mean([h for _, _, _, h, _, _, _ in items])
    else:
        return quads

    items.sort(key=lambda t: (t[2], t[1]))  # (y, x)

    rows = []
    for it in items:
        placed = False
        for row in rows:
            # Compare current item's center y with the row's center y
            if abs(it[6] - row["cy_mean"]) <= row_tol * avg_h:
                row["items"].append(it)
                # update running mean of row center y
                row["cy_mean"] = np.mean([x[6] for x in row["items"]])
                placed = True
                break
        if not placed:
            rows.append({"cy_mean": it[6], "items": [it]})

    # Sort rows by their mean y, and within each row by x
    rows.sort(key=lambda r: r["cy_mean"])
    sorted_items = []
    for row in rows:
        row["items"].sort(key=lambda t: t[1])  # x
        sorted_items.extend(row["items"])

    return [t[0] for t in sorted_items]


def sample_colors_from_cells(img, squares, offset=0.1):
    """
    Computes the mean BGR color inside each square-like contour.

    Parameters:
        img (np.ndarray): Input image in BGR format (as loaded by cv2.imread).
        squares (list[np.ndarray]): List of contours representing detected
                                    squares, from cv2.approxPolyDP.
        offset (float | int): Amount to shrink the mask inward before sampling.
                              - If 0 < offset < 1: treated as a fraction of the
                                smaller side of the bounding box.
                              - If >= 1: treated as an absolute pixel amount.

    Returns:
        list[tuple[float, float, float]]: List of (B, G, R) tuples containing
                                          the mean color values for each square.
    """
    colors = []
    for p in squares:
        x, y, w, h = cv2.boundingRect(p)
        m = int((min(w, h) * offset if 0 < offset < 1 else offset))
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(mask, [p], -1, 255, -1)
        if m > 0:
            mask = cv2.erode(mask, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
        colors.append(cv2.mean(img, mask)[:3])  # (B, G, R)
    return colors


def bgr_to_hex(bgr):
    """
    Converts BGR color to its hex string representation.

    Parameters:
        bgr (tuple[int, int, int]): Tuple containing Blue, Green,
                                    Red values (0 - 255)

    Returns:
        str: A hex string representation of given BGR color
    """
    return "#%02x%02x%02x" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def closest_color(hex_str):
    """
    Returns the closest hex color from COLOR_NAMES dict to provided hex string using
    RGB Euclidean distance.
    """
    return min(
        COLOR_NAMES.items(),
        key=lambda kv: sum(
            (int(hex_str.lstrip("#")[i : i + 2], 16) - int(kv[1][i + 1 : i + 3], 16))
            ** 2
            for i in (0, 2, 4)
        ),
    )[1]


def extract_grid(img_path):
    """
    Pipeline:
        1. find_largest_square() — locate and crop the largest square-like
           contour from the image.
        2. find_squares_cells() — detect individual square cells inside the
           cropped region and sort them in row-major order.
        3. sample_colors_from_squares() — compute the mean BGR color of each
           cell and convert to hex.
        4. Map each sampled hex color to the closest named color from
           COLOR_NAMES for normalization.
        5. Reshape the list of colors into an N×N NumPy array.

    Parameters:
        img_path (str): Path to the input image containing a grid.

    Returns:
        np.ndarray: Square NumPy array of hex color strings ("#RRGGBB"),
                    representing the detected grid in row-major order.

    Raises:
        ImageLoadError: If the image cannot be loaded from the given path.
        GridExtractionError: If no grid or no square-like cells are detected.
        ValueError: If the number of detected squares cannot form a perfect
                    square (e.g. partial detection or irregular grid).
    """
    cropped = find_puzzle_grid(img_path)
    result = find_cells(cropped)
    colored = sample_colors_from_cells(cropped, result)
    colored = list(map(bgr_to_hex, colored))
    colored = list(map(closest_color, colored))
    colored = np.array(colored).reshape(
        int(len(colored) ** 0.5), -1
    )  # Convert to NxN matrix

    return colored


def solver(hex_mat):
    """
    Solves a color-constrained N-Queens-like puzzle using backtracking.

    Parameters:
        hex_mat (list[list[str]]): Square matrix of hex color strings
                                    (e.g., "#A1B2C3").

    Returns:
        list[list[tuple[str, str]]] | None: A solved grid of the same size,
                                            where each cell is a tuple
                                            (color, mark).
                                            Returns None if no valid solution
                                            exists.
    """
    n = len(hex_mat)
    # Build grid of (color, mark) ; "*" for empty cell,"Q" for occupied cell
    grid = [[(color, "*") for color in row] for row in hex_mat]

    # Sets to track used columns and colors
    cols, used_colors = set(), set()

    def backtrack(r):
        if r == n:  # All rows placed
            return True
        for c in range(n):
            color = hex_mat[r][c]

            # Skip if column or color already used
            if c in cols or color in used_colors:
                continue

            # Check only adjacent diagonals from previous row
            if r > 0:
                if c > 0 and grid[r - 1][c - 1][1] == "Q":
                    continue
                if c < n - 1 and grid[r - 1][c + 1][1] == "Q":
                    continue

            # Place queen
            cols.add(c)
            used_colors.add(color)
            grid[r][c] = (color, "Q")

            if backtrack(r + 1):  # Recurse to next row
                return True

            # Backtrack (remove queen)
            cols.remove(c)
            used_colors.remove(color)
            grid[r][c] = (color, "*")
        return False

    return grid if backtrack(0) else None


# =========== Error Classes ===========
class GridExtractionError(BaseException):
    pass


class ImageLoadError(BaseException):
    pass
