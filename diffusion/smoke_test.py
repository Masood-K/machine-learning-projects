"""Run the three maintained notebooks' code cells in small, offline CPU mode."""
import json
import math
import os
from pathlib import Path

os.environ["ML_DEMO_MODE"] = "smoke"
os.environ.setdefault("ML_DEVICE", "cpu")
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import torch

NOTEBOOKS = (
    "Autoencoder/Coding_Autoencoder_from_Scratch.ipynb",
    "VAE/VAE_from_scratch.ipynb",
    "DDPM/DDPM_from_scratch.ipynb",
)


def run_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for i, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{path.name}:cell-{i}", "exec"), namespace)
    return namespace


def finite_shape(tensor, shape):
    assert tuple(tensor.shape) == shape
    assert torch.isfinite(tensor).all()


def main():
    root = Path(__file__).resolve().parent
    original_show = plt.show
    plotted = []
    # In test mode render each figure headlessly to exercise the plotting code.
    def draw_and_close():
        fig = plt.gcf()
        fig.canvas.draw()
        plotted.append(fig.number)
        plt.close(fig)
    plt.show = draw_and_close

    try:
        for i, filename in enumerate(NOTEBOOKS):
            plotted.clear()
            state = run_notebook(root / filename)
            device = state["device"]
            assert next(state["model"].parameters()).device == device
            history = state["loss_history"]
            assert len(history) == 1 and math.isfinite(history[0])
            assert len(plotted) == (3, 2, 1)[i]
            if i == 0:
                finite_shape(state["x_recon"], (8, 784))
                finite_shape(state["latents"], (16, 32))
                finite_shape(state["interpolated"], (8, 784))
            elif i == 1:
                finite_shape(state["x_recon"], (8, 784))
                finite_shape(state["samples"], (16, 784))
            else:
                assert all(state[name].device == device for name in ("betas", "alphas", "alpha_bars"))
                finite_shape(state["samples"], (4, 1, 28, 28))
                assert state["model"].training
                state["model"].eval()
                sample = state["ddpm_sample"](1)
                assert sample.device == device and not state["model"].training
                finite_shape(sample, (1, 1, 28, 28))
            print(f"PASS: {filename} | {len(plotted)} plot(s) | synthetic loss {history[0]:.6f}")
    finally:
        plt.show = original_show


if __name__ == "__main__":
    main()
