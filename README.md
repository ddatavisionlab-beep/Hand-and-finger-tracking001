## AHA: Rigorous Attention and Gesture Project (Anaconda, Python)

**Goal**: maximum attention evaluation through complex gesture tasks and a local code agent in the style of Code Kit, entirely in Python (Anaconda).

### Features
- Hand and finger tracking: MediaPipe + OpenCV, extraction of finger relationships (MCP/PIP/DIP angles, fingertip distances, open/closed).
- Rigorous attention tests:
  - Gesture sequences (imitation)
  - Mirror task
  - Hold a stable gesture
- Local code agent: code search, proposed edits (diff), apply edits. Works offline.

### Quick Start
1) Create Conda environment
```bash
conda env create -f environment.yml
conda activate aha
```

2) Start live hand tracking with overlay
```bash
python -m aha vision stream
```

3) Run an attention test (example: sequence imitation for 60 seconds)
```bash
python -m aha tasks run --mode sequence --duration 60
```

4) Use the local code agent
```bash
python -m aha agent search --query "HandTracker" --root .
python -m aha agent edit --file aha/utils/math.py --find "angle_between_vectors" --replace "angle_between_vectors_v2" --apply
```

### Project Structure
```
aha/
  __init__.py
  __main__.py
  cli.py
  utils/
    types.py, math.py, camera.py, timing.py
  vision/
    hand_tracker.py, finger_features.py, visualizer.py
  tasks/
    attention_task_base.py, sequence_imitation.py, mirror_task.py, hold_task.py, runner.py
  agent/
    core.py, cli.py
data/
  gestures.json
tests/
  test_finger_angles.py, test_features_shape.py, test_agent_search.py
```

### Notes
- Default camera: index 0. Change via `--camera`.
- All metrics are normalized by hand size for scale invariance.
- The agent does not use external LLMs and works offline: search and edits are local.

### License
MIT


