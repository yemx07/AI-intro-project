"""Rock-Paper-Scissors realtime gesture game (course project).

Modules
-------
config      project paths and shared constants
data        dataset indexing, splits and image transforms
models      CNN architectures (baseline / deep / MobileNetV3 transfer)
train       training loop, evaluation, metrics and plots
game        pure game logic: moves, judging, scoring, match state
vision      camera streams, frame preprocessing, inference, smoothing
demo_source synthetic / dataset driven frame sources for demo & tests
"""

from .config import CLASSES, IMG_SIZE, SEED  # noqa: F401

__version__ = "1.0.0"