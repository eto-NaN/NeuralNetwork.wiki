# Perceptron Documentation

<img width="1353" height="466" alt="image" src="https://github.com/user-attachments/assets/0b7bfdb4-c50a-4f72-9847-ec03c8c6fa41" />

## Overview

The `Perceptron` struct represents a single artificial neuron in a neural network. It computes a weighted sum of its inputs, adds a bias term, and applies an activation function to produce an output.

## Structure

```rust
pub struct Perceptron {
    pub func: fn(f64, f64) -> f64,  // Activation function
    pub func_id: String,              // Identifier for the activation function
    pub weights: Vec<f64>,            // Weight for each input connection
    pub biais: f64,                   // Bias term (note: French spelling)
}
```

### Fields

- **`func`**: The activation function that transforms the weighted sum. Takes two parameters:
  - Input sum (weighted sum of inputs)
  - Bias value
  - Returns the activated output

- **`func_id`**: String identifier for the activation function (e.g., "relu", "sigmoid", "tanh", or "linear")

- **`weights`**: Vector of weights, one per input. Each weight determines the strength of the corresponding input connection

- **`biais`**: Bias term added to the weighted sum before activation. Allows the neuron to shift the activation function

## Methods

### `new(config: String) -> Result<Self, String>`

Creates a perceptron from a configuration string.

**Format**: `"<activation_function> <bias> <weight1> <weight2> ..."`

**Example**: `"relu 0.5 0.3 -0.2 0.8"`

**Parameters**:
- `config`: Space-separated string containing activation function name, bias, and weights

**Returns**: `Result<Self, String>` - The constructed perceptron or an error

**Process**:
1. Parses the activation function identifier
2. Retrieves the corresponding function via `function_getter`
3. Parses the bias value
4. Parses remaining tokens as weights

---

### `new_random(nb_weight: u32, w_range: &(f64, f64), b_range: &(f64, f64)) -> Self`

Creates a perceptron with randomly initialized weights and bias using ReLU activation.

**Parameters**:
- `nb_weight`: Number of input weights to generate
- `w_range`: Tuple specifying min and max values for weight initialization
- `b_range`: Tuple specifying min and max values for bias initialization

**Returns**: Perceptron with random weights, bias, and "relu" activation

---

### `new_random_with_activation(...) -> Self`

Creates a perceptron with random initialization and a specified activation function.

**Parameters**:
- `nb_weight`: Number of input weights
- `w_range`: Weight range (min, max)
- `b_range`: Bias range (min, max)
- `activation`: String identifier for the activation function

**Returns**: Perceptron with specified activation and random parameters

---

### `new_random_he(nb_weight: u32, activation: &str) -> Self`

Creates a perceptron using He initialization, a weight initialization strategy that helps prevent vanishing/exploding gradients.

**Parameters**:
- `nb_weight`: Number of input weights
- `activation`: Activation function identifier

**He Initialization Formula**:
- For "relu": `sqrt(2 / nb_weight)`
- For others: `sqrt(1 / nb_weight)`

**Behavior**:
- Weights are sampled from a normal distribution with mean 0 and calculated standard deviation
- Bias is initialized to 0.0

**Returns**: Perceptron with He-initialized weights

---

### `exec(&self, inputs: &Vec<f64>) -> f64`

Executes the perceptron's forward pass computation.

**Parameters**:
- `inputs`: Vector of input values (must match the number of weights)

**Process**:
1. Validates input length matches weight count (panics if mismatch)
2. Computes weighted sum: `sum = Σ(input_i × weight_i)`
3. Applies activation function: `output = func(sum, bias)`

**Returns**: The activated output value

**Panics**: If `inputs.len() != weights.len()`

---

### `to_string(&self) -> String`

Serializes the perceptron to a configuration string format.

**Format**: `"<func_id> <bias> <weight1> <weight2> ..."`

**Returns**: String representation that can be used with `new()` to reconstruct the perceptron

## Usage Example

```rust
// Create from configuration string
let p1 = Perceptron::new("relu 0.5 0.3 -0.2 0.8".to_string()).unwrap();

// Create with random initialization
let p2 = Perceptron::new_random(3, &(-1.0, 1.0), &(-0.5, 0.5));

// Create with He initialization
let p3 = Perceptron::new_random_he(3, "relu");

// Execute forward pass
let inputs = vec![1.0, 2.0, 3.0];
let output = p1.exec(&inputs);

// Serialize to string
let config = p1.to_string();
```

## Mathematical Model

The perceptron computes:

```
output = activation_function(Σ(w_i × x_i), bias)
```

Where:
- `x_i` are the input values
- `w_i` are the weights
- `bias` is the bias term
- `activation_function` transforms the weighted sum








