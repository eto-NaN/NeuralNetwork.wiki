# Network Documentation

<img width="2056" height="300" alt="image" src="https://github.com/user-attachments/assets/42780cde-78f4-4ac5-ac1b-4357b63622cc" />


## Overview

The `Network` struct represents a complete neural network composed of multiple layers. It manages the full forward and backward propagation through all layers, supports various training methods including batch training with softmax and cross-entropy loss, and provides utilities for saving/loading and debugging.

## Structure

```rust
pub struct Network(pub Vec<Layer>);
```

The `Network` is a tuple struct containing a vector of `Layer` instances, representing the sequential stack of layers from input to output.

---

## Construction Methods

### `new(config: String) -> Result<Self, String>`

Creates a network from a configuration string.

**Format**: Layers separated by `"\n---\n"`:
```
<layer1_neuron1_config>
<layer1_neuron2_config>
---
<layer2_neuron1_config>
<layer2_neuron2_config>
---
...
```

**Parameters**:
- `config`: Multi-section string where each section defines one layer

**Returns**: `Result<Self, String>` - The constructed network or an error

---

### `new_random(nb_input: u32, nb_perceptron: Vec<u32>, w_range: (f64, f64), b_range: (f64, f64)) -> Network`

Creates a network with randomly initialized layers using "relu" activation.

**Parameters**:
- `nb_input`: Number of input features
- `nb_perceptron`: Vector specifying number of neurons per layer
- `w_range`: Weight initialization range (min, max)
- `b_range`: Bias initialization range (min, max)

**Returns**: Network with random parameters

**Example**: `new_random(10, vec![20, 15, 5], (-1.0, 1.0), (-0.5, 0.5))` creates:
- Input: 10 features
- Hidden layer 1: 20 neurons
- Hidden layer 2: 15 neurons
- Output layer: 5 neurons

---

### `new_random_with_output_activation(...) -> Network`

Creates a network with random initialization and a custom output layer activation.

**Parameters**:
- `nb_input`: Number of input features
- `nb_perceptron`: Vector specifying neurons per layer
- `w_range`: Weight range
- `b_range`: Bias range
- `output_activation`: Activation function for the output layer (e.g., "sigmoid", "linear")

**Returns**: Network with "relu" hidden layers and custom output activation

---

### `new_random_he(nb_input: u32, nb_perceptron: Vec<u32>, dropout_rates: Vec<f64>, output_activation: &str) -> Network`

Creates a network using He initialization with dropout support.

**Parameters**:
- `nb_input`: Number of input features
- `nb_perceptron`: Vector specifying neurons per layer
- `dropout_rates`: Dropout rate for each layer (0.0 = no dropout)
- `output_activation`: Activation for output layer (hidden layers use "relu")

**Returns**: Network with He-initialized weights and configured dropout

**Note**: This is the recommended initialization method for deep networks with "relu" activations

---

## Configuration Methods

### `set_training_mode(&mut self, training: bool)`

Sets training/inference mode for all layers in the network.

**Parameters**:
- `training`: `true` for training (enables dropout), `false` for inference

**Usage**: Call before training or evaluation to ensure proper dropout behavior

---

## Forward Propagation Methods

### `exec(&self, inputs: Vec<f64>) -> Vec<f64>`

Basic forward pass without tracking intermediate outputs.

**Parameters**:
- `inputs`: Input vector

**Returns**: Final output from the network

**Use case**: Inference when intermediate values aren't needed

---

### `forward(&self, inputs: &Vec<f64>) -> Vec<Vec<f64>>`

Forward pass that tracks all layer outputs.

**Parameters**:
- `inputs`: Reference to input vector

**Returns**: Vector of all layer outputs, including initial inputs:
- `result[0]`: Input values
- `result[1]`: First layer outputs
- `result[2]`: Second layer outputs
- ...
- `result[n]`: Final output

**Use case**: Training (needs intermediate values for backpropagation)

---

## Training Methods

### `train(&mut self, inputs: &Vec<f64>, targets: &Vec<f64>, learning_rate: f64)`

Trains the network on a single example using standard backpropagation.

**Parameters**:
- `inputs`: Input features
- `targets`: Target output values
- `learning_rate`: Step size for weight updates

**Process**:
1. Forward pass to compute outputs
2. Backward pass starting from output layer
3. Propagate errors through all layers
4. Update weights using computed gradients

---

### `train_softmax_ce(&mut self, inputs: &Vec<f64>, targets: &Vec<f64>, learning_rate: f64)`

Trains on a single example using softmax activation and cross-entropy loss.

**Parameters**:
- `inputs`: Input features
- `targets`: Target probability distribution (one-hot encoded)
- `learning_rate`: Learning rate

**Use case**: Classification tasks where outputs represent class probabilities

**Key difference**: Uses softmax on output layer and cross-entropy gradient: `delta = target - softmax(output)`

---

### `train_batch(&mut self, batch: &[(Vec<f64>, Vec<f64>)], learning_rate: f64)`

Trains on a batch of examples using standard backpropagation.

**Parameters**:
- `batch`: Slice of (input, target) pairs
- `learning_rate`: Learning rate

**Process**:
1. Accumulates gradients across all examples in the batch
2. Averages the accumulated gradients
3. Updates weights once using the averaged gradients

**Benefits**: More stable training, better generalization

---

### `train_batch_softmax_ce(&mut self, batch: &Vec<(Vec<f64>, Vec<f64>)>, learning_rate: f64)`

Trains on a batch using softmax and cross-entropy loss.

**Parameters**:
- `batch`: Vector of (input, target) pairs
- `learning_rate`: Learning rate

**Process**:
1. Accumulates weight and bias gradients separately for each example
2. Averages gradients across the batch
3. Applies averaged gradients to update all weights and biases

**Use case**: Classification with batch training for better stability

---

## Utility Methods

### `to_string(&self) -> String`

Serializes the entire network to a configuration string.

**Format**: Layers separated by `"\n---\n"`

**Returns**: String representation compatible with `new()`

---

### `save(&self, path: &str) -> Result<(), String>`

Saves the network to a file.

**Parameters**:
- `path`: File path for saving

**Returns**: `Result<(), String>` - Success or error message

**File format**: Text file containing the serialized network configuration

---

### `load(path: &str) -> Result<Self, String>`

Loads a network from a file.

**Parameters**:
- `path`: Path to saved network file

**Returns**: `Result<Self, String>` - Loaded network or error message

---

### `check_gradients(&self) -> Result<(), String>`

Validates network weights and biases for numerical stability.

**Returns**: `Ok(())` if valid, `Err(String)` with details if issues found

**Checks for**:
- NaN values (indicates numerical instability)
- Infinite values (indicates exploding gradients)
- Very large values (>1000.0, warns but doesn't fail)

**Use case**: Debugging training issues, detecting gradient problems

---

### `get_architecture(&self) -> Vec<usize>`

Returns the network's architecture as a vector of layer sizes.

**Returns**: Vector where each element is the number of neurons in that layer

**Example**: `[10, 20, 15, 5]` represents a network with 10 inputs, two hidden layers (20 and 15 neurons), and 5 outputs

---

### `count_parameters(&self) -> usize`

Counts the total number of trainable parameters (weights + biases).

**Returns**: Total parameter count

**Calculation**: For each neuron, counts all its weights plus one bias

---

## Helper Functions

### `softmax(outputs: &Vec<f64>) -> Vec<f64>`

Private method that applies softmax activation to convert outputs to probabilities.

**Formula**:
```
softmax(x)[i] = exp(x[i] - max(x)) / Σ exp(x[j] - max(x))
```

**Numerical stability**: Subtracts max value before exponentiation to prevent overflow

**Returns**: Probability distribution summing to 1.0

---

## Usage Examples

### Basic Network Creation and Training

```rust
// Create network with He initialization
let mut network = Network::new_random_he(
    784,                          // 28x28 pixel images
    vec![128, 64, 10],           // Hidden: 128, 64; Output: 10 classes
    vec![0.2, 0.2, 0.0],         // Dropout: 20%, 20%, 0%
    "linear"                      // Output activation
);

// Set training mode
network.set_training_mode(true);

// Train on single example with softmax/cross-entropy
let input = vec![0.5; 784];
let target = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // Class 2
network.train_softmax_ce(&input, &target, 0.01);
```

### Batch Training

```rust
// Prepare batch
let batch: Vec<(Vec<f64>, Vec<f64>)> = vec![
    (vec![0.5; 784], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    (vec![0.3; 784], vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    // ... more examples
];

// Train on batch
network.train_batch_softmax_ce(&batch, 0.01);

// Check for gradient issues
if let Err(e) = network.check_gradients() {
    eprintln!("Gradient problem: {}", e);
}
```

### Inference

```rust
// Switch to inference mode
network.set_training_mode(false);

// Make prediction
let test_input = vec![0.4; 784];
let output = network.exec(test_input);

// Find predicted class
let predicted_class = output
    .iter()
    .enumerate()
    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
    .map(|(idx, _)| idx)
    .unwrap();
```

### Save and Load

```rust
// Save trained network
network.save("model.txt").expect("Failed to save");

// Load network later
let loaded_network = Network::load("model.txt").expect("Failed to load");

// Get architecture info
let arch = loaded_network.get_architecture();
let params = loaded_network.count_parameters();
println!("Architecture: {:?}", arch);
println!("Total parameters: {}", params);
```

---

## Training Strategy Recommendations

### Initialization
- Use `new_random_he()` for deep networks with "relu"
- Use He initialization for better gradient flow

### Dropout
- Apply 20-50% dropout to hidden layers
- No dropout on output layer
- Disable during inference: `set_training_mode(false)`

### Learning Rate
- Start with 0.001-0.01
- Reduce if gradients explode (check with `check_gradients()`)
- Increase if learning is too slow

### Batch Training
- Use `train_batch_softmax_ce()` for classification
- Batch sizes: 32-256 typically work well
- Provides more stable gradient estimates

### Debugging
- Call `check_gradients()` regularly during training
- Monitor for NaN/infinite values
- Watch for very large weights (>1000) as warning signs