import matplotlib.pyplot as plt
import numpy as np

actions = np.array([
    [-2.742965, -0.9183898],
    [ 0.17877936, -0.49908555],
    [ 0.5433598, -0.09814478],
    [-1.9077985, -0.7252242],
    [-3.6630476, -1.0643127],
    [-0.995531, -0.77091837],
    [ 0.02647919, 0.22262274],
    [ 1.2838093, -0.6150875],
    [-1.8098918, -0.35846603],
    [-2.275691, -0.6762797],
    [-3.0215757, -0.920733],
    [-3.0536351, -0.86958164],
    [-1.4981437, -0.8013384],
    [ 0.35425633, -0.4858808],
    [-0.94293946, -0.2051556],
    [-0.8896046, 0.07587822]
])

plt.figure(figsize=(8,4))
plt.plot(actions[:, 0], label="Action dim 1")
plt.plot(actions[:, 1], label="Action dim 2")
plt.title("Predicted Exo Actions (LSTM output means)")
plt.xlabel("Sample Index")
plt.ylabel("Action Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
