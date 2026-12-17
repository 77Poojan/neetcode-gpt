import numpy as np
from typing import List


class Solution:
    def forward_and_backward(
        self,
        x: List[float],
        W1: List[List[float]], b1: List[float],
        W2: List[List[float]], b2: List[float],
        y_true: List[float]
    ) -> dict:

        # Convert inputs into NumPy arrays
        x = np.array(x)
        W1 = np.array(W1)
        b1 = np.array(b1)
        W2 = np.array(W2)
        b2 = np.array(b2)
        y_true = np.array(y_true)

        # =====================================
        # Forward Propagation
        # =====================================

        # Hidden-layer weighted input
        # z1 = W1x + b1
        z1 = x @ W1.T + b1

        # ReLU activation: max(0, z1)
        a1 = np.maximum(0, z1)

        # Output-layer predictions
        # z2 = W2a1 + b2
        z2 = a1 @ W2.T + b2

        # Mean Squared Error
        L = np.mean((z2 - y_true) ** 2)

        # Number of output values
        n = y_true.size

        # =====================================
        # Backpropagation: Output Layer
        # =====================================

        # dL/dz2 = 2(z2 - y_true) / n
        dz2 = 2 * (z2 - y_true) / n

        # dL/dW2 = (dL/dz2) * (dz2/dW2)
        # dz2/dW2: incoming activations for each neuron
        #
        # (n_outputs, 1) @ (1, n_hidden)
        # Result: (n_outputs, n_hidden)
        dW2 = dz2.reshape(-1, 1) @ a1.reshape(1, -1)

        # dL/db2 = dz2 * 1
        db2 = dz2

        # =====================================
        # Backpropagation: Hidden Layer
        # =====================================

        # dL/da1 = (dL/dz2) @ (dz2/da1)
        # dz2/da1 = W2
        #
        # (1, n_outputs) @ (n_outputs, n_hidden)
        # Result: (1, n_hidden)
        da1 = dz2.reshape(1, -1) @ W2

        # Convert the 2D row vector into a 1D array
        da1 = da1.flatten()

        # dL/dz1 = (dL/da1) * (da1/dz1)
        # da1/dz1 = ReLU'(z1)
        dz1 = da1 * (z1 > 0).astype(float)

        # dL/dW1 = (dL/dz1) * (dz1/dW1)
        # dz1/dW1: incoming inputs for each neuron
        #
        # (n_hidden, 1) @ (1, n_inputs)
        # Result: (n_hidden, n_inputs)
        dW1 = dz1.reshape(-1, 1) @ x.reshape(1, -1)

        # dL/db1 = dz1 * 1
        db1 = dz1

        return {
            'loss': round(float(L), 4),
            'dW1': np.round(dW1, 4).tolist(),
            'db1': np.round(db1, 4).tolist(),
            'dW2': np.round(dW2, 4).tolist(),
            'db2': np.round(db2, 4).tolist(),
        }