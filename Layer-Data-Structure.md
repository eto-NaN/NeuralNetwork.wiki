# Layer Documentation

<img width="1458" height="600" alt="image" src="https://github.com/user-attachments/assets/248ff761-5275-44aa-b6d4-244647096fc3" />


## Overview

The `Layer` struct represents a layer of neurons (perceptrons) in a neural network. It manages multiple perceptrons that process the same input in parallel and supports features like dropout regularization for training.

## Structure

```rust
pub struct Layer {
    pub neurons: Vec<Perceptron>,  // Collection of perceptrons in this layer
    pub dropout_rate: f64,          // Probability of dropping neurons during training
    pub training_mode: bool,        // Flag indicating if layer is in training mode
}
```

### Fields

- **`neurons`**: Vector of `Perceptron` instances that make up the layer. Each neuron processes the same input independently

- **`dropout_rate`**: Dropout probability (0.0 to 1.0). During training, neurons are randomly "dropped out" with this probability to prevent overfitting

- **`training_mode`**: Boolean flag that controls whether dropout is applied. Set to `true` during training, `false` during inference

## Methods

### Accessor Methods

#### `neurons(&self) -> &Vec<Perceptron>`

Returns an immutable reference to the layer's neurons.

**Returns**: Reference to the vector of perceptrons

---

#### `neurons_mut(&mut self) -> &mut Vec<Perceptron>`

Returns a mutable reference to the layer's neurons.

**Returns**: Mutable reference to the vector of perceptrons

---

### Construction Methods

#### `new(config: String) -> Result<Self, String>`

Creates a layer from a configuration string.

**Format**: Each line represents one perceptron configuration:
```
<activation1> <bias1> <weight1_1> <weight1_2> ...
<activation2> <bias2> <weight2_1> <weight2_2> ...
```

**Parameters**:
- `config`: Multi-line string where each line is a perceptron configuration

**Returns**: `Result<Self, String>` - The constructed layer or an error

**Note**: Initializes with `dropout_rate = 0.0` and `training_mode = false`

---

#### `new_random(nb_perceptron: u32, nb_weight: u32, w_range: &(f64, f64), b_range: &(f64, f64)) -> Layer`

Creates a layer with randomly initialized neurons using "relu" activation.

**Parameters**:
- `nb_perceptron`: Number of neurons in the layer
- `nb_weight`: Number of weights per neuron (input dimension)
- `w_range`: Weight range (min, max)
- `b_range`: Bias range (min, max)

**Returns**: Layer with random neurons and "relu" activation

---

#### `new_random_with_activation(...) -> Layer`

Creates a layer with random initialization and a specified activation function.

**Parameters**:
- `nb_perceptron`: Number of neurons in the layer
- `nb_weight`: Number of weights per neuron
- `w_range`: Weight range (min, max)
- `b_range`: Bias range (min, max)
- `activation`: Activation function identifier

**Returns**: Layer with specified activation and random parameters

---

#### `new_random_he(nb_perceptron: u32, nb_weight: u32, activation: &str) -> Layer`

Creates a layer using He initialization for better gradient flow.

**Parameters**:
- `nb_perceptron`: Number of neurons
- `nb_weight`: Number of weights per neuron
- `activation`: Activation function identifier

**Returns**: Layer with He-initialized neurons

---

### Configuration Methods

#### `set_dropout(&mut self, rate: f64)`

Sets the dropout rate for regularization.

**Parameters**:
- `rate`: Dropout probability (typically 0.0 to 0.5)

>[!NOTE]
Only applied when `training_mode` is `true`

---

#### `set_training_mode(&mut self, training: bool)`

Sets whether the layer is in training or inference mode.

**Parameters**:
- `training`: `true` for training (applies dropout), `false` for inference

---

### Forward Propagation Methods

#### `exec(&self, inputs: Vec<f64>) -> Vec<f64>`

Basic forward pass without dropout.

**Parameters**:
- `inputs`: Input vector to the layer

**Returns**: Vector of outputs, one per neuron

**Process**: Each neuron computes its output independently from the same inputs

---

#### `forward(&self, inputs: &Vec<f64>) -> Vec<f64>`

Forward pass with dropout support.

**Parameters**:
- `inputs`: Reference to input vector

**Returns**: Vector of outputs with dropout applied (if in training mode)

**Dropout Behavior**:
- **Training mode** (`training_mode = true` and `dropout_rate > 0.0`):
  - Each neuron output is randomly set to 0 with probability `dropout_rate`
  - Remaining outputs are scaled by `1 / (1 - dropout_rate)` to maintain expected values
- **Inference mode**: Returns unmodified outputs

---

### Backpropagation Methods

#### `backward_output(&self, outputs: &Vec<f64>, targets: &Vec<f64>) -> Vec<f64>`

Computes deltas (gradients) for the output layer.

**Parameters**:
- `outputs`: Actual outputs from the layer
- `targets`: Expected target values

**Returns**: Vector of deltas (error gradients) for each neuron

**Process**:
1. For each neuron, computes: `delta = (target - output) × derivative(output)`
2. Uses the derivative of each neuron's activation function

---

#### `backward_hidden(&self, outputs: &Vec<f64>, next_deltas: &Vec<f64>, next_layer: &Layer) -> Vec<f64>`

Computes deltas for a hidden layer using backpropagation.

**Parameters**:
- `outputs`: This layer's outputs
- `next_deltas`: Deltas from the next layer (closer to output)
- `next_layer`: Reference to the next layer

**Returns**: Vector of deltas for each neuron in this layer

**Process**:
1. For each neuron i:
   - Sums weighted errors: `error_sum = Σ(next_layer.weights[j][i] × next_deltas[j])`
   - Multiplies by activation derivative: `delta = error_sum × derivative(outputs[i])`

---

#### `update_weights(&mut self, deltas: &Vec<f64>, inputs: &Vec<f64>, learning_rate: f64)`

Updates weights and biases using computed deltas (gradient descent).

**Parameters**:
- `deltas`: Error gradients for each neuron
- `inputs`: Input values used in forward pass
- `learning_rate`: Step size for weight updates

**Update Rules**:
- **Weights**: `weight[i][j] += learning_rate × delta[i] × input[j]`
- **Bias**: `bias[i] += learning_rate × delta[i]`

---

### Serialization Method

#### `to_string(&self) -> String`

Serializes the layer to a configuration string.

**Format**: Multi-line string with one perceptron per line

**Returns**: String representation that can be used with `new()` to reconstruct the layer

---

## Usage Example

```rust
// Create from configuration
let config = "relu 0.5 0.3 -0.2\nrelu 0.3 0.1 0.4";
let layer1 = Layer::new(config.to_string()).unwrap();

// Create with random initialization
let layer2 = Layer::new_random(5, 3, &(-1.0, 1.0), &(-0.5, 0.5));

// Create with He initialization
let layer3 = Layer::new_random_he(10, 20, "relu");

// Configure dropout for training
let mut layer = Layer::new_random_he(5, 3, "relu");
layer.set_dropout(0.3);
layer.set_training_mode(true);

// Forward pass
let inputs = vec![1.0, 2.0, 3.0];
let outputs = layer.forward(&inputs);

// Backpropagation (output layer)
let targets = vec![0.0, 1.0, 0.0, 0.0, 1.0];
let deltas = layer.backward_output(&outputs, &targets);

// Update weights
layer.update_weights(&deltas, &inputs, 0.01);

// Switch to inference mode
layer.set_training_mode(false);
let test_outputs = layer.forward(&inputs);

// Serialize layer
let config_string = layer.to_string();
```

## Dropout Regularization

Dropout is a regularization technique that helps prevent overfitting:

- **During Training**: Randomly drops neurons with probability `dropout_rate`
- **Inverted Dropout**: Scales remaining activations by `1 / (1 - dropout_rate)` to maintain expected values
- **During Inference**: All neurons are active (no dropout applied)

**Example**:
```rust
let mut layer = Layer::new_random_he(10, 5, "relu");
layer.set_dropout(0.5);      // Drop 50% of neurons during training
layer.set_training_mode(true); // Enable dropout

// Training forward pass (with dropout)
let train_output = layer.forward(&inputs);

// Inference forward pass (no dropout)
layer.set_training_mode(false);
let test_output = layer.forward(&inputs);
```

## Mathematical Model

For a layer with n neurons processing input vector **x**:

**Forward Pass**:
```
output[i] = neuron[i].exec(x)  for i = 0 to n-1
```

**With Dropout** (training mode):
```
mask[i] ~ Bernoulli(1 - dropout_rate)
output[i] = mask[i] × neuron[i].exec(x) / (1 - dropout_rate)
```

**Backpropagation** (output layer):
```
delta[i] = (target[i] - output[i]) × activation'(output[i])
```

**Backpropagation** (hidden layer):
```
delta[i] = (Σ[j] next_weights[j][i] × next_delta[j]) × activation'(output[i])
```

**Weight Update**:
```
weight[i][j] = weight[i][j] + learning_rate × delta[i] × input[j]
bias[i] = bias[i] + learning_rate × delta[i]
```