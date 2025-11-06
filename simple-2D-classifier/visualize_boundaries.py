import torch
import numpy as np
import matplotlib.pyplot as plt
from lib.networks import LinearClassifier, MLPClassifier
from lib.dataset import Simple2DDataset


def visualize_decision_boundary(model, dataset, title='Decision Boundary'):
    """
    Visualize the decision boundary of a 2D classifier.

    Args:
        model: Trained PyTorch model (LinearClassifier or MLPClassifier)
        dataset: Simple2DDataset containing the data points
        title: Title for the plot
    """
    # Get all data points
    samples = dataset.samples
    annotations = dataset.annotations.flatten()

    # Create a mesh grid covering the data space with some padding
    x_min, x_max = samples[:, 0].min() - 0.5, samples[:, 0].max() + 0.5
    y_min, y_max = samples[:, 1].min() - 0.5, samples[:, 1].max() + 0.5

    # Create grid with 200x200 resolution
    h = 0.02  # step size in the mesh
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Prepare grid points for model prediction
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.from_numpy(grid_points).float()

    # Get predictions for all grid points
    model.eval()
    with torch.no_grad():
        predictions = model(grid_tensor).numpy().reshape(xx.shape)

    # Create the plot
    plt.figure(figsize=(10, 8))

    # Plot decision boundary using contour
    contour = plt.contourf(xx, yy, predictions, levels=20, cmap='RdYlBu', alpha=0.8)
    plt.colorbar(contour, label='Prediction Probability')

    # Plot the 0.5 decision boundary as a bold line
    plt.contour(xx, yy, predictions, levels=[0.5], colors='black', linewidths=2)

    # Overlay actual data points
    class_0 = samples[annotations == 0]
    class_1 = samples[annotations == 1]

    plt.scatter(class_0[:, 0], class_0[:, 1], c='blue', edgecolors='black',
                s=50, label='Class 0', alpha=0.9)
    plt.scatter(class_1[:, 0], class_1[:, 1], c='red', edgecolors='black',
                s=50, label='Class 1', alpha=0.9)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    return plt


def main():
    """
    Main function to visualize decision boundaries for both models.
    """
    # Load validation dataset
    print("Loading validation dataset...")
    valid_dataset = Simple2DDataset(split='valid')

    # Visualize Linear Classifier
    print("\nVisualizing Linear Classifier...")
    linear_model = LinearClassifier()
    linear_model.load_state_dict(torch.load('best-linear.pth'))

    plt_linear = visualize_decision_boundary(
        linear_model,
        valid_dataset,
        title='Linear Classifier - Decision Boundary'
    )
    plt_linear.savefig('simple-2D-classifier/linear_boundary.png', dpi=150)
    print("Saved: simple-2D-classifier/linear_boundary.png")

    # Visualize MLP Classifier
    print("\nVisualizing MLP Classifier...")
    mlp_model = MLPClassifier()
    mlp_model.load_state_dict(torch.load('best-mlp.pth'))

    plt_mlp = visualize_decision_boundary(
        mlp_model,
        valid_dataset,
        title='MLP Classifier - Decision Boundary'
    )
    plt_mlp.savefig('simple-2D-classifier/mlp_boundary.png', dpi=150)
    print("Saved: simple-2D-classifier/mlp_boundary.png")

    print("\nVisualization complete! Compare the two images to see how")
    print("the MLP can learn non-linear decision boundaries.")


if __name__ == '__main__':
    main()
