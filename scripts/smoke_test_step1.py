import numpy as np
from src.system import rollout, NoiseConfig
from src.losses import drone_cost

def main():
    # Drone dynamics from the statement
    A = np.array([[1.0, 1.0],
                  [0.0, 1.0]])
    B = np.array([[0.0],
                  [1.0]])

    x0 = np.array([0.0, 0.0])
    T = 50

    # No control baseline
    def controller(t, x):
        return np.array([0.0])

    xs, us = rollout(A, B, x0, controller, T, noise=NoiseConfig(kind="gaussian", sigma=0.1, seed=0))
    cost = drone_cost()
    costs = cost.trajectory_cost(xs, us)

    print("xs shape:", xs.shape)
    print("us shape:", us.shape)
    print("costs shape:", costs.shape)
    print("total cost:", costs.sum())

if __name__ == "__main__":
    main()
