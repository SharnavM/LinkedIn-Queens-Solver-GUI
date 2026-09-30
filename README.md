# LinkedIn Queens Solver GUI

A GUI-based solver for the popular **LinkedIn game, Queens**. Built using **Python** and **Tkinter**, this project helps solve the puzzle much faster.

---

## 🎯 About the Puzzle

Queens is a **Constraint Satisfaction Problem (CSP)**. The constraints are:

- Each row can contain only one queen.
- Each column can contain only one queen.
- Queens can share a diagonal but **not in adjacent cells**.
- Each color is assigned to **exactly one queen**.

It is a spin on the classic **N-Queens problem**, solvable using backtracking.

---

## ✨ Features

- Ability to **load puzzles from images** (via OpenCV)
- Option to **manually create puzzles** for solving/testing
- A polished **GUI** built with `tkinter` + `sv_ttk`
- Color swatches for puzzle customization

---

## 📦 Prerequisites

Make sure you have installed the required dependencies:

```bash
pip install -r requirements.txt
```

##### Dependencies:

- `numpy`: For multi-dimensional array representation
- `opencv-python`: For extracting the puzzle from an image
- `sv_ttk`: For a polished Tkinter GUI

##### Additional requirements:

- Image named `queen.png` exists in the root directory of the project
- Tested with:
  - `python==3.9.7`
  - `numpy==2.0.2`
  - `opencv-python==4.12.0.88`
  - `sv_ttk==2.6.1`

---

## 🖥️ Screenshots

<p>
  <img src="./imgs/Screenshot2.png" />
  <img src="./imgs/Screenshot1.png" />
</p>

---

## 🎮 Interacting with the GUI

- The **Puzzle Grid** is on the left. On the right: Slider, Buttons, and Color Swatches.

- Each grid cell is internally represented as a tuple **`(hex_color, marker)`**, where marker is one of:
  
  - **`*`** → Empty cell
  - **`Q`** → Occupied cell

- Clicking a cell selects/deselects it (highlighted with a border).

- The **Slider** controls grid size:
  
  - **Generate** → Creates an empty grid of new size
  - **Clear** → Clears existing grid (resets colors to white and markers)

- **Pick Image** → Opens file dialog to load puzzle from image

- **Solve** → Attempts to solve the puzzle. Shows error popup if unsolvable.

- **Color Swatches** → Click to select a color, then click on grid cell to apply it.

---

## 📝 Usage

Directly run the `main.py` file using command-line or with your Code Editor/IDE.

---

## 📂 Expected Input

The solver works with a **clear screenshot / snip of an empty colored grid**.

<details>
<summary style="cursor: pointer;">Example Input Images</summary>

<p align="center">
  <img src="./imgs/example_inputs/1.jpg" alt="Alt 1" width="30%">
  <img src="./imgs/example_inputs/2.jpg" alt="Alt 2" width="30%">
  <img src="./imgs/example_inputs/3.jpg" alt="Alt 3" width="30%">
  <br>
  <img src="./imgs/example_inputs/6.jpg" alt="Alt 2" width="48%">
  <img src="./imgs/example_inputs/7.jpg" alt="Alt 3" width="48%">
  <br>
  <img src="./imgs/example_inputs/4.png" alt="Alt 1" width="30%">
  <img src="./imgs/example_inputs/5.png" alt="Alt 2" width="30%">
  <img src="./imgs/example_inputs/8.png" alt="Alt 3" width="30%">
  <br>
  <img src="./imgs/example_inputs/9.png" alt="Alt 1" width="30%">
  <img src="./imgs/example_inputs/10.png" alt="Alt 2" width="30%">
  <img src="./imgs/example_inputs/11.png" alt="Alt 3" width="30%">  
</p>

</details>

---

## 🚀 To-Do / Future Work

1. ~~More robust grid detection (e.g., mobile camera inputs)~~
2. Support for non-square grids
3. Handle partially filled grids
4. Refactor the codebase for maintainability

---

## 🙌 Acknowledgments

- Special thanks to [samimsu/queens-game-linkedin](https://github.com/samimsu/queens-game-linkedin) for providing the color palette.
