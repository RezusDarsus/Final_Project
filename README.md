
Numerical Programming – Final Project  
Kutaisi International University (KIU)

This project simulates an illuminated drone swarm that forms static shapes from images and dynamically tracks a moving object from a video. The simulation is numerically stable, collision-avoiding, and **crash-proof** against empty or invalid video frames.

---

## 1. Project Description

The drone show consists of **three stages**:

1. **Stage 1 – Handwritten Name Formation**  
   Drones move from their initial positions to form a handwritten name provided as an image.

2. **Stage 2 – Greeting Formation**  
   Drones smoothly transition to a second image (e.g. *Happy New Year!*).

3. **Stage 3 – Dynamic Video Tracking**  
   Drones track a moving shape extracted from a video while preserving the overall shape and avoiding crashes when detection fails.

The simulation produces:
- a rendered video visualization (`.mp4`)
- drone trajectories that can be reused for visualization or analysis

---

## 2. Features

- Numerical simulation of a large drone swarm (tested with 1000–2000 drones)
- Attraction–repulsion physical model with damping
- Collision avoidance using spatial neighbor search
- Image-based target extraction using contour and stratified sampling
- Video-based shape tracking with **crash-proof fallback**
- Reproducible runs using random seeds
- High-quality glowing visualization

---

## 3. Requirements

### Python Version
- Python **3.10+** recommended

### Required Libraries
- `numpy`
- `opencv-python`
- `scipy`

Install dependencies:
```bash
pip install numpy opencv-python scipy
````

---

## 4. Project Structure

```
project/
├── main.py
├── README.md
├── assets/
│   ├── name2.png
│   ├── nw.jpg
│   └── airplane.mp4
└── output/
    └── drone_show.mp4
```

---

## 5. How to Run

Example command:

```bash
python main.py \
  --n 1200 \
  --seed 1 \
  --name-img assets/name2.png \
  --greet-img assets/nw.jpg \
  --video assets/airplane.mp4 \
  --out output
```

### Command-Line Arguments

| Argument      | Description                          |
| ------------- | ------------------------------------ |
| `--n`         | Number of drones                     |
| `--seed`      | Random seed for reproducibility      |
| `--name-img`  | Image for Stage 1 (handwritten name) |
| `--greet-img` | Image for Stage 2 (greeting)         |
| `--video`     | Video file for Stage 3 tracking      |
| `--out`       | Output directory                     |
| `--stage1`    | Frames for Stage 1                   |
| `--stage2`    | Frames for Stage 2                   |
| `--stage3`    | Frames for Stage 3                   |

---

## 6. Mathematical Model

Each drone is modeled as a point mass in 2D (with `z = 0`):

### Forces

* **Attraction to target**
  [
  F_{att} = k_p (T_i - x_i)
  ]

* **Velocity damping**
  [
  F_{damp} = -k_d v_i
  ]

* **Repulsion (collision avoidance)**
  [
  F_{rep} \propto \frac{x_i - x_j}{|x_i - x_j|^3}
  \quad \text{if } |x_i - x_j| < r_{safe}
  ]

### Time Integration

* Semi-implicit Euler method
* Velocity clamping to `v_max`
* Stable for large swarms with damping

---

## 7. Target Generation

### Stages 1 & 2 (Images)

1. Convert to grayscale
2. Gaussian blur + Otsu thresholding
3. Morphological opening to remove noise
4. Contour extraction
5. Sampling strategy:

   * 70% contour edge sampling (arc-length uniform)
   * 30% filled-region stratified sampling
6. Normalize pixel coordinates to world space

### Stage 3 (Video)

1. Threshold grayscale frames
2. Morphological dilation to thicken shape
3. Edge + fill point sampling
4. Normalization to world coordinates
5. Spatial sorting for stability
6. Temporal smoothing

#### Crash-Proof Logic

* If a frame is empty or detection fails:

  * reuse last valid shape
  * otherwise fall back to a synthetic circle
* This prevents **shape mismatch crashes** and black-frame failures

---

## 8. Drone Assignment

* **Stages 1 & 2**:
  Hungarian algorithm (linear sum assignment) minimizes total distance between drones and targets.

* **Stage 3**:
  Spatial ordering + smoothing for efficiency and temporal coherence.

---

## 9. Output

### Visualization

* `output/drone_show.mp4`
* Shows all three stages with glowing drones

### Trajectories

* Drone positions are internally computed per frame
* Can be easily exported to CSV/NPY if required by extending the code

---

## 10. Test Cases & Limitations

### Works Well When:

* Images have good contrast
* Video contains a single bright object
* Background is mostly static
* Drone count ≥ 800 for readable text

### Known Limitations:

* Simple thresholding struggles with low contrast
* Multiple moving objects may confuse tracking
* Strong camera motion reduces shape stability

### Possible Improvements:

* Optical flow-based tracking
* Adaptive background subtraction
* Trajectory caching to file

---

## 11. Reproducibility

* Deterministic behavior via `--seed`
* Fixed simulation parameters
* Same input → same output

---

## 12. AI Usage Disclosure

AI assistance was used for:

* debugging crash scenarios
* code refactoring
* documentation drafting

All code was reviewed, tested, and validated by the author.

---

## 13. Author

**Rezo Darsavelidze**
Computer Science
Kutaisi International University
