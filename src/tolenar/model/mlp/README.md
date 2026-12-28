# MLP (Multi Layer Perceptron)
A deep learning model that allows the creation of input layers and output layers as well as `n` hidden layers.

## Layer (forward phase)
Run forward on each layer.
```md
input layer
     ||
     \/
Hidden layer
     ||
     \/
Output layer
     ||
     \/
    Loss
```

### Input Layer
The initial layer that directly processes the input.

This layer has a weight (input weight) and a bias (input bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
This layer will run the activation function before producing the results for processing by the hidden layer.

function activation can be selected via the `MLPActivationFn` enum.
```md
x = input (obtained the parameters of the method `MLP::forward` or `MLP::predict`)
input_layer(x) = f((x * input_weight) + input_bias)

Note:
* = matrix multiplication
f = activation function
```
### Hidden Layer
A layer of n that processes input from the previous layer.

This layer has a hidden weight and a hidden bias for each layer, initialized in the MLP::new method based on the `MLPWeightInit` enum.
Each hidden layer runs an activation function before producing results for processing by the next layer.

function activation can be selected via the `MLPActivationFn` enum.
```md
i = input (comes from the output of the input_layer)
hidden_layer_1(i) = h_1 = f_1((i * hidden_1_weight) + hidden_1_bias)
hidden_layer_2(h_1) = h_2 = f_2((h_1 * hidden_2_weight) + hidden_2_bias)
hidden_layer_3(h_2) = h_3 = f_3((h2 * hidden_3_weight) + hidden_3_bias)
...
hidden_layer_n(h_{n-1}) = h_n = f_n((h_{n-1} * hidden_n_weight) + hidden_n_bias)

NOTE:
* = matrix multiplication
f_n = activation function on the `n` th layer
```

### Output Layer
The last layer that receives input from the results of the hidden layer.

This layer has a weight (output weight) and bias (output bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
This layer will run the activation function before returning the final result of the forward flow.

function activation can be selected via the `MLPActivationFn` enum.
```md
h_n = input (comes from the output of the hidden_layer)
output_layer(h_n) = f((h_n * output_weight) + output_bias)
NOTE:
* = matrix multiplication
f = activation function
```

## Loss
Loss function can be selected through the type that implements it.
- LossFnState trait (used when initializing MLP using `MLP::new()`).
- LossFnForward (especially for the forward phase case).
- LossFnBackward (especially for backward phase).

when the forward phase (using MLP::forward) will be executed after the output layer gives the results,\
Loss will perform calculations using labels and outputs (predictions).

```md
label = obtained from the `MLP::backward` method parameter
o = input (comes from the output output_layer)
loss_score = Loss(label, o)

NOTE:
The calculation of `Loss` depends on the loss method selected during initialization.
```

## Layer (backward phase)
Run backward from loss to each layer up to input_layer.\
weight will be updated immediately when running MLP::backward.

```md
input layer
     /\
     ||
Hidden layer
     /\
     ||
Output layer
     /\
     ||
    Loss
```

### Loss
Directly runs the `backward` method of the `LossFnBackward` trait which produces a gradient loss against the prediction.
```md
label = obtained from the `MLP::backward` method parameter
o = input (comes from the output output_layer)
gradient = d_Loss(label, x)/d_o = d_L/d_o

NOTE:
The backward `Loss` formula depends on the loss method selected during initialization.
```

### Output Layer
```md
h_n = input (comes from the output of the hidden_layer)
output_layer(h_n) = f((h_n * output_weight) + output_bias) = o

d_L/d_h_n = [d_L/d_o * f'] * output_weight^T
d_L/d_output_bias = Σ_{batch} (d_L/d_o * f')
d_L/d_output_weight = h_n^T * [d_L/d_o * f']

NOTE:
* = matrix multiplication
f = activation function
^T = Transpose
```

### Hidden Layer
```md
i = input (comes from the output of the input_layer) = h_0
hidden_layer_n(h_{n-1}) = h_n = f_n((h_{n-1} * hidden_n_weight) + hidden_n_bias)

d_L/d_h_{n-1} = [d_L/d_h_n * f_n'] * hidden_n_weight^T
d_L/d_hidden_n_weight = h_{n-1}^T * [d_L/d_h_n * f_n']
d_L/d_hidden_n_bias = Σ_{batch}(d_L/d_h_n * f_n')

NOTE:
* = matrix multiplication
f_n = activation function pada layer ke n
^T = Transpose
```

### Input Layer
```md
x = input (obtained the parameters of the method `MLP::forward` or `MLP::predict`)
input_layer(x) = f((x * input_weight) + input_bias) = h_0

d_L/d_input_weight = x^T * [d_L/d_h_0 * f']
d_L/d_input_bias =  Σ_{batch}(d_L/d_h_0 * f')

Note:
* = matrix multiplication
f = activation function
^T = Transpose
```

#### NOTE: d_L/d_weight and d_L/d_bias
`d_L/d_weight` using matrix multiplication, it has handled the batch case > 1

`d_L/d_bias` In the case of batch > 1, broadcasting can be used, so when going backward it requires summation between batches.

## Optimizer
The optimizer can be selected via a type that implements the `Optimizer` trait.,\
initialize the Optimizer using a type that implements the `OptimizerInit` trait

Each weight will be wrapped by the optimizer, the optimizer will update the weight it wraps.
```md
weight_n_new = optimizer_n(weight_n_old, gradient)

NOTE:
The calculations in `optimizer n` depend on the optimization method chosen during initialization.
```
