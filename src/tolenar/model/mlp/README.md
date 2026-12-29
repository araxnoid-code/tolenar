# MLP (Multi Layer Perceptron)
A deep learning model that allows the creation of input layers and output layers as well as `n` hidden layers.

## Initialization `new`
using the `MLP::new` method, with the parameters below:
```rs
    pub fn new<F, OptimInit>(
        input_size: (usize, usize, MLPWeightInit, MLPActivationFn),
        hidden_size: Vec<(usize, usize, MLPWeightInit, MLPActivationFn)>,
        output_size: (usize, usize, MLPWeightInit, MLPActivationFn),
        loss_fn: LossFn,
        optimizer_init: OptimInit,
        seed: u64,
    ) -> Result<MLP<Optim, LossFn>, TolenarErr>
    where
        LossFn: LossFnState<Array2<F>>,
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
        F: Float,
        StandardNormal: Distribution<F>,
    {
        //...
    }
```

exemple code:
```rs
    let mlp = MLP::new(
        (6, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (8, 16, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (16, 16, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (16, 8, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (8, 2, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.1),
        42,
    )
    .expect("MLP initialization failed");
```

### input_bias
initialize input_layer.\
arguments:\
(in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)

will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
will initialize a 2D bias with size [1, out_features], the initial value is 0.\

`MLPActivationFn` will be the activation function for the input layer.

### hidden_size
initialize hidden_layer as many as N.\
requires an vector, the length of the vector will be the number of hidden_layers:\
(in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)

will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
will initialize a 2D bias with size [1, out_features], the initial value is 0.

`MLPActivationFn` will be the activation function for the input layer.

### output_size
initialize output_layer.\
arguments:\
(in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)

will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
will initialize a 2D bias with size [1, out_features], the initial value is 0.

`MLPActivationFn` will be the activation function for the input layer.

### Loss
Loss function can be selected through the type that implements it.
- LossFnState trait (used when initializing MLP using `MLP::new()`).
- LossFnForward (especially for the forward phase case).
- LossFnBackward (especially for backward phase).

### optimizer_init
requires a type that implements the `OptimizerInit` trait.

### seed
used for rng in weight initialization,


## Layer (forward phase)
using the `MLP::forward(&mut self, input, output)` method. To be more precise:
```rs
    pub fn forward<F, ReprI, ReprL>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<MLPForwardOutput<F>, TolenarErr>
    where
        //...
    {
        //...
    }
```
input and label are 2D arrays.

example code:
```rs
fn main() {
    let input = Array2::from_shape_vec([3, 1], vec![1., 2., 3.]).unwrap();
    let label = Array2::from_shape_vec([3, 1], vec![2., 4., 6.]).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (4, 1, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.01),
        42,
    )
    .expect("MLP initialization failed");

    let mlp_forward_output = mlp.forward(&input, &label).expect("forward error");
}
```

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
using the `MLP::backward()` method.
```rs
    pub fn backward<F, ReprI, ReprL, ReprG>(
        &mut self,
        mlp_forward: &MLPForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<(), TolenarErr>
    where
        //...
    {
        //...
    }
```
- requires `MLP Forward Output` which is obtained from the output method `MLP::forward`.\
- input and label are 2D arrays, the same input and label when forward.\
- The gradient is a 2D array that has the same shape as the label. As a standard,\
  initialize the gradient as an array of scalar ones and then broadcast it to the shape label.

exemple code:
```rs
fn main() {
    let input = Array2::from_shape_vec([3, 1], vec![1., 2., 3.]).unwrap();
    let label = Array2::from_shape_vec([3, 1], vec![2., 4., 6.]).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (4, 1, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.01),
        42,
    )
    .expect("MLP initialization failed");

    let mlp_forward_output = mlp.forward(&input, &label).expect("forward error");

    let gradient = Array1::<f32>::ones([1]);
    let broadcasted = gradient.broadcast([3, 1]).expect("broadcast err");
    mlp.backward(&mlp_forward_output, &input, &label, &broadcasted)
        .expect_err("backward error");
}
```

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

## predict
use the `MLP::predict` method
```rs
    pub fn predict<F, Repr>(&self, input: &ArrayBase<Repr, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        //...
    {
        //...
    }
```
accept input in the form of a 2D array.

This method will run a flow similar to `MLP::forward`, but without any additional steps such as storing all outputs of each layer operation and not running `loss` operations.

exemple code:
```rs
fn main() {
    let input = Array2::from_shape_vec([3, 1], vec![1., 2., 3.]).unwrap();
    let label = Array2::from_shape_vec([3, 1], vec![2., 4., 6.]).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (4, 1, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.01),
        42,
    )
    .expect("MLP initialization failed");

    let prediction = mlp.predict(&input);
}
```

## Train
use `MLP::train` method:
```rs
    pub fn train<ReprI, ReprL, F>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        epoch: usize,
        mut train_cfg: MLPTrainCfg<F>,
    ) -> Result<(), TolenarErr>
    where
        //...
    {
        //...
    }
```
Executes MLP::forward and MLP::backward in the specified standard flow.
```md
forward & validation (loss) <------
          ||                      | (repeated as many epochs)
          \/                      |
backward & optimization (optim) ---
```

Requires 2D `input` to be processed into predictions by the layer and 2D `label` as actual data to measure the model's prediction error.

exemple code:
```rs
fn main() {
    let input = Array2::from_shape_vec([3, 1], vec![1., 2., 3.]).unwrap();
    let label = Array2::from_shape_vec([3, 1], vec![2., 4., 6.]).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (4, 1, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.01),
        42,
    )
    .expect("MLP initialization failed");

    mlp.train(
        &input,
        &label,
        100,
        MLPTrainCfg {
            show_epoch_each_iteration: true,
            show_loss_each_iteration: true,
            print_step_loss_and_epoch: 5,
            ..Default::default()
        },
    )
    .expect("train error");
}
```

### train_cfg
`MLPTrainCfg` merupakan struct yang memiliki opsi konfigurasi.

## Optimizer
The optimizer can be selected via a type that implements the `Optimizer` trait.,\
initialize the Optimizer using a type that implements the `OptimizerInit` trait

Each weight will be wrapped by the optimizer, the optimizer will update the weight it wraps.
```md
weight_n_new = optimizer_n(weight_n_old, gradient)

NOTE:
The calculations in `optimizer n` depend on the optimization method chosen during initialization.
```

## Save_params
use the `MLP::save_params(&self, path: &str)` method.

Saving parameters using `serde_json`. Parameters are stored in json format.\
Requires `path` as the location and name of the file that will store the parameters.

### into save params
use the `MLP::into_save_params(self, path: &str)` method.

function is the same as `MLP::save_params(&self, path: &str)`.\
The difference is that this method will consume itself and not clone each parameter during the saving process.

## load_params
gunakan method `MLP::load_params(path: &str, loss_fn, optimizer_init)`\
loss_fn dan optimizer_init adalah Generic Type.
```rs
pub fn load_params<F, OptimInit>(
        path: &str,
        loss_fn: LossFn,
        optimizer_init: OptimInit,
    ) -> Result<Self, TolenarErr>
    where
        LossFn: LossFnState<Array2<F>>,
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
        F: Serialize + DeserializeOwned,
    {
        //...
    }
```

will initialize the MLP based on the parameters read in the path.\
Make sure the parameters read can be deserialized to `MLPParamsSaved` and have the same structure as when the parameters were saved.\

### Loss
Loss function can be selected through the type that implements it.
- LossFnState trait (used when initializing MLP using `MLP::new()`).
- LossFnForward (especially for the forward phase case).
- LossFnBackward (especially for backward phase).
- 
### optimizer_init
requires a type that implements the `OptimizerInit` trait.
