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


GRID_SIZES = range(6, 13)
WORK_SIZE = 720


def _order_quad(points):
    """Order a convex quad clockwise, starting at its upper-left corner."""
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    points = points[
        np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    ]
    return np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)


def _warp_board(image, quad):
    target = np.float32([
        [0, 0],
        [WORK_SIZE - 1, 0],
        [WORK_SIZE - 1, WORK_SIZE - 1],
        [0, WORK_SIZE - 1],
    ])
    return cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(_order_quad(quad), target),
        (WORK_SIZE, WORK_SIZE),
    )


def _preprocess_for_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    )
    high = max(12.0, float(np.percentile(gradient, 80)))
    edges = cv2.Canny(gray, high * 0.4, high)
    block = max(15, (min(gray.shape) // 20) | 1)
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 5
    )
    return edges, adaptive, cv2.bitwise_not(adaptive)


def _find_board_candidates(image, representations):
    area = image.shape[0] * image.shape[1]
    candidates = []
    for binary in representations:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < area * 0.025:
                continue
            for epsilon in (0.015, 0.03):
                quad = cv2.approxPolyDP(
                    contour, epsilon * cv2.arcLength(contour, True), True
                )
                if len(quad) != 4 or not cv2.isContourConvex(quad):
                    continue
                quad = _order_quad(quad)
                sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
                if (
                    min(sides) < min(image.shape[:2]) * 0.08
                    or max(sides) / min(sides) > 3
                ):
                    continue
                if not any(
                    np.max(np.linalg.norm(quad - q, axis=1)) < 3 for q in candidates
                ):
                    candidates.append(quad)
    return candidates


def _hough_candidates(edges):
    """Intersect long opposing lines when the outer contour is interrupted."""
    from itertools import combinations

    h, w = edges.shape
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 720,
        max(30, min(h, w) // 6),
        minLineLength=min(h, w) * 0.3,
        maxLineGap=min(h, w) * 0.06,
    )
    if lines is None:
        return []
    horizontal, vertical = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        group = (
            horizontal
            if abs(dx) > 2 * abs(dy)
            else vertical
            if abs(dy) > 2 * abs(dx)
            else None
        )
        if group is None:
            continue
        a, b = -dy, dx
        norm = np.hypot(a, b)
        line = np.array([a, b, -a * x1 - b * y1]) / norm
        mid = (y1 + y2) / 2 if group is horizontal else (x1 + x2) / 2
        if not any(abs(mid - m) < min(h, w) * 0.025 for _, m in group):
            group.append((line, mid))
    result = []
    for hp in combinations(horizontal[:12], 2):
        for vp in combinations(vertical[:12], 2):
            if abs(hp[0][1] - hp[1][1]) < h * 0.2 or abs(vp[0][1] - vp[1][1]) < w * 0.2:
                continue
            pts = []
            for hi, vi in ((0, 0), (0, 1), (1, 1), (1, 0)):
                cross = np.cross(hp[hi][0], vp[vi][0])
                if abs(cross[2]) < 1e-6:
                    break
                pts.append(cross[:2] / cross[2])
            if len(pts) == 4:
                q = _order_quad(pts)
                if (
                    (q >= 0).all()
                    and (q[:, 0] < w).all()
                    and (q[:, 1] < h).all()
                    and cv2.isContourConvex(q)
                ):
                    result.append(q)
    return result


def _grid_scores(board):
    """Reward repeated lines in BOTH axes and penalize unexplained edge energy.

    Excluding outer borders avoids mistaking a plain framed rectangle for a grid.
    A lower quantile across predicted lines tolerates a few missing separators.
    """
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    profiles = [gx[15:-15].mean(axis=0), gy[:, 15:-15].mean(axis=1)]
    scores = {}
    for n in GRID_SIZES:
        axis_scores = []
        for profile in profiles:
            spacing = (len(profile) - 1) / n
            radius = max(2, round(spacing * 0.075))
            peaks = []
            mask = np.zeros(len(profile), bool)
            for k in range(1, n):
                pos = round(k * spacing)
                mask[pos - radius : pos + radius + 1] = True
                peaks.append(float(profile[pos - radius : pos + radius + 1].max()))
            interior = profile[round(spacing * 0.3) : -round(spacing * 0.3)]
            off = profile[
                (~mask)
                & (np.arange(len(profile)) > spacing * 0.3)
                & (np.arange(len(profile)) < len(profile) - spacing * 0.3)
            ]
            baseline = float(np.mean(off))
            signal = 0.5 * np.mean(peaks) + 0.5 * np.percentile(peaks, 25)
            axis_scores.append(float((signal - baseline) / (np.mean(interior) + 1)))
        scores[n] = min(axis_scores)
    return scores, profiles


def _infer_grid_size(board):
    scores, profiles = _grid_scores(board)
    ranked = sorted(scores, key=scores.get, reverse=True)
    if scores[ranked[0]] < 1.5 or scores[ranked[0]] - scores[ranked[1]] < 0.25:
        raise GridExtractionError("No confident 6..12 grid periodicity: " + str(scores))
    return ranked[0], scores, profiles


def _sample_cell_colors(board, n):
    """Median interior samples suppress thin lines, small marks and camera noise."""
    h, w = board.shape[:2]
    samples = np.empty((n, n, 3), np.float32)
    for r in range(n):
        for c in range(n):
            x0, x1 = round((c + 0.23) * w / n), round((c + 0.77) * w / n)
            y0, y1 = round((r + 0.23) * h / n), round((r + 0.77) * h / n)
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise GridExtractionError(
                    "Cell sampling rectangle outside rectified board"
                )
            samples[r, c] = np.median(board[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    lab = cv2.cvtColor(samples / 255.0, cv2.COLOR_BGR2LAB)
    return samples, lab


def _segment_regions(lab, n):
    """Kruskal on orthogonal neighbors keeps every region spatially connected.

    Downweight luminance so gradual illumination changes do not split regions.
    """
    colors = lab.reshape(-1, 3) * np.array([0.45, 1.0, 1.0])
    parent = list(range(n * n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for r in range(n):
        for c in range(n):
            i = r * n + c
            for j in ([i + 1] if c + 1 < n else []) + ([i + n] if r + 1 < n else []):
                edges.append((float(np.linalg.norm(colors[i] - colors[j])), i, j))
    count = n * n
    for cost, i, j in sorted(edges):
        a, b = root(i), root(j)
        if a != b:
            parent[b] = a
            count -= 1
            if count == n:
                break
    return np.array([root(i) for i in range(n * n)]).reshape(n, n)


def _regions_to_hex_matrix(labels, samples):
    result = np.empty(labels.shape, dtype="<U7")
    used = set()
    for label in np.unique(labels):
        b, g, r = np.rint(np.median(samples[labels == label], axis=0)).astype(int)
        value = (r << 16) | (g << 8) | b
        while value in used:
            value = (value + 1) % 0x1000000
        used.add(value)
        result[labels == label] = f"#{value:06x}"
    return result


def _validate_extraction(matrix, n):
    if n not in GRID_SIZES or matrix.shape != (n, n) or len(np.unique(matrix)) != n:
        raise GridExtractionError("Expected an N by N board with exactly N regions")
    for label in np.unique(matrix):
        cells = set(map(tuple, np.argwhere(matrix == label)))
        pending = [cells.pop()]
        while pending:
            r, c = pending.pop()
            for cell in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if cell in cells:
                    cells.remove(cell)
                    pending.append(cell)
        if cells:
            raise GridExtractionError("Extracted region is not orthogonally connected")


def extract_grid(img_path, debug=False, debug_dir=None):
    """Extract connected region hex IDs using board geometry and relative Lab color.

    Optional debug output contains geometry, lattice, region overlay and scores.
    """
    from pathlib import Path
    import json

    image = cv2.imread(str(img_path))
    if image is None:
        raise ImageLoadError(f"Could not load image: {img_path}")
    directory = (
        Path(debug_dir or "grid_debug") if debug or debug_dir is not None else None
    )
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 1400 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    representations = _preprocess_for_edges(small)
    candidates = _find_board_candidates(small, representations)
    evaluated = []

    def evaluate(quads):
        for quad in quads:
            board = _warp_board(small, quad)
            scores, _ = _grid_scores(board)
            best = max(scores.values())
            evaluated.append((best, cv2.contourArea(quad), quad, scores))

    evaluate(candidates)
    if not evaluated or max(item[0] for item in evaluated) < 1.5:
        evaluate(_hough_candidates(representations[0]))
    if directory:
        cv2.imwrite(str(directory / "edges.png"), representations[0])
        (directory / "candidates.json").write_text(
            json.dumps(
                [
                    {"score": v[0], "quad": v[2].tolist(), "grid_scores": v[3]}
                    for v in evaluated
                ],
                indent=2,
            )
        )
    if not evaluated:
        raise GridExtractionError(
            "No plausible board quadrilateral found; include the entire board"
        )
    # Periodic subgrids can have sharper profiles than the whole board.
    # Reward extent only after requiring credible repeated grid evidence.
    credible = [item for item in evaluated if item[0] >= 1.5]
    if not credible:
        raise GridExtractionError(
            "Quadrilaterals found, but no credible grid periodicity"
        )
    _, _, quad, _ = max(credible, key=lambda item: item[0] * item[1] ** 0.75)
    board = _warp_board(image, quad / scale)
    if directory:
        outline = small.copy()
        cv2.polylines(outline, [quad.astype(np.int32)], True, (0, 0, 255), 3)
        cv2.imwrite(str(directory / "quadrilateral.png"), outline)
        cv2.imwrite(str(directory / "rectified.png"), board)
    n, scores, profiles = _infer_grid_size(board)
    samples, lab = _sample_cell_colors(board, n)
    labels = _segment_regions(lab, n)
    result = _regions_to_hex_matrix(labels, samples)
    _validate_extraction(result, n)
    if directory:
        overlay = board.copy()
        for r in range(n):
            for c in range(n):
                cv2.circle(
                    overlay,
                    (
                        round((c + 0.5) * WORK_SIZE / n),
                        round((r + 0.5) * WORK_SIZE / n),
                    ),
                    4,
                    (0, 0, 255),
                    -1,
                )
        cv2.imwrite(str(directory / "samples.png"), overlay)
        region_colors = np.array(
            [
                [tuple(int(v[i : i + 2], 16) for i in (5, 3, 1)) for v in row]
                for row in result
            ],
            np.uint8,
        )
        cv2.imwrite(
            str(directory / "regions.png"),
            cv2.resize(
                region_colors, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_NEAREST
            ),
        )
        (directory / "grid_scores.json").write_text(
            json.dumps(
                {"n": n, "scores": scores, "profiles": [p.tolist() for p in profiles]},
                indent=2,
            )
        )
    return result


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
class GridExtractionError(Exception):
    pass


class ImageLoadError(Exception):
    pass
