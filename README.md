# MNIST Handwritten Digit Recognition

This project trains a neural network to recognize handwritten digits from 0 to 9. The forward pass, backpropagation, and weight updates are written directly in NumPy. You can follow the full path from the pixels in an MNIST image to the network’s predicted digit in [the training script](neuralnetworks_project.py).

## How the model works

Each 28 × 28 grayscale image becomes a column of 784 pixel values, scaled by dividing by 256. Two fully connected hidden layers with 16 neurons each feed into 10 output neurons, one per digit. Every layer uses a sigmoid activation. If the output for digit 7 has the highest activation, the network predicts 7.

During training, the network compares its ten outputs with a target vector that contains a 1 at the correct digit and zeros elsewhere. It shuffles the training images each epoch and updates the weights and biases after every five images. The default run uses five epochs, a learning rate of 1, and a sum-of-squares loss per image.

One detail matters when studying the backpropagation code. The hidden-layer activation gradients accumulate across images in a batch, so an earlier image can affect a later image’s contribution to the weight update. Standard mini-batch backpropagation computes those activation gradients afresh for each image and accumulates the weight and bias gradients across the batch.

## Run the project

1. Install the two Python dependencies from the repository root.

   ```sh
   python3 -m pip install numpy matplotlib
   ```

2. Download the training images, training labels, test images, and test labels from the [MNIST dataset mirror](https://github.com/cvdfoundation/mnist#download). Extract all four `.gz` files and place them next to the Python script. The script expects these exact filenames, including the **dot** before `idx`.

   | Contents | Expected filename |
   | --- | --- |
   | Training images | `train-images.idx3-ubyte` |
   | Training labels | `train-labels.idx1-ubyte` |
   | Test images | `t10k-images.idx3-ubyte` |
   | Test labels | `t10k-labels.idx1-ubyte` |

3. Start training from that same directory.

   ```sh
   python3 neuralnetworks_project.py
   ```

## What to expect

The script prints training accuracy before the first weight update, then reports when each epoch finishes. After the fifth epoch, Matplotlib displays the average training loss by epoch. Close the plot window to see the final training and test accuracies in the terminal. Weights are randomly initialized and the training order is shuffled, so results can vary between runs.
