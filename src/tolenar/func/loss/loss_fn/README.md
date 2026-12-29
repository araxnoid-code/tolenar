# Loss Function
There are 3 main properties in this loss function:

## LossFnForward
```rs
pub trait LossFnForward<L, P> {
    type Output;
    fn forward(&mut self, label: &L, pred: &P) -> Result<Self::Output, TolenarErr>;
}
```
Functions for forward operations on `loss`. Has 2 generic types, including:
1. `L`, As a label type.
2. `P`, As a Prediction type.

Has an association type that is the output of the function.

## LossFnBackward
```rs
pub trait LossFnBackward<L, P, G> {
    type Output;
    fn backward(&self, label: &L, pred: &P, gradient: &G) -> Result<Self::Output, TolenarErr>;
}
```
Functions for forward operations on `loss`. Has 3 generic types, including:
1. `L`, As a label type.
2. `P`, As a Prediction type.
3. `G`, As a gradient type.

Has an association type that is the output of the function.

## LossFnState
```rs
pub trait LossFnState<State> {}
```
Functions as a marker for state types for loss types that have states.

## The type that implements it
### MAELoss (Mean Absolute Error Loss)
```rs
pub struct MAELoss;
```
Running loss operation in the form of Mean Absolute Error.

`LossFnForward` implementation using `mae` function:
```md
mae(label, pred) = 1/n * sum(|label - pred|)
```

`LossFnBackward` implementation using `mae_backward` function:
``` md
d_mae(pred, label)/d_pred = -sign(label - pred)/n
d_L/d_pred = -sign(label - pred)/n * gradient
```

`LossFnState` Just as a marker.
```rs
impl<S> LossFnState<S> for MAELoss {}
```

### MSELoss (Mean Squered Error Loss)
```rs
pub struct MSELoss;
```
Running loss operation in the form of Mean Squared Error.

`LossFnForward` implementation using `mse` function:
```md
mse(label, pred) = 1/n * sum((label - pred)^2)
```

`LossFnBackward` implementation using the `mse_backward` function:
``` md
d_mse(label, pred)/d_pred = -2(label - pred)/n
d_L/d_pred = -2(label - pred)/n * gradient
```

`LossFnState` Just as a marker.
```rs
impl<S> LossFnState<S> for MSELoss {}
```

### CELoss (Cross Entropy Loss)
```rs
pub struct CELoss;
```
Running loss operations in the form of Cross Entropy Loss.

`LossFnForward` implementation using the `cross_entropy_loss` function:
```md
eps = 1e-7
batch_size = obtained from the first index of the input shape
cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
```
#### Note
`cross_entropy_loss` does not perform softmax and accepts probabilities,\
make sure there is an output layer that has an activation function that changes logit to probability (softmax).

`LossFnBackward` implementation using the `cross_entropy_loss_backward` function:
``` md
eps = 1e-7
batch_size = obtained from the first index of the input shape
d_cel(label, prob)/d_prob = -label / ((prob + eps) * batch_size)
d_L/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
```

`LossFnState` Just as a marker.
```rs
impl<S> LossFnState<S> for CELoss {}
```

### SCELoss (Softamax + Cross Entropy Loss)
```rs
pub struct SCELoss<Arr> {
    axis: usize,
    softmax: Option<Arr>,
}
```
Running softmax and cross entropy loss operations.\
requires `axis` of type usize for softmax operation.

`LossFnForward` implementation using `softmax` and `cross_entropy_loss` functions:
```md
batch_size = obtained from the first index of the input shape
prob = softmax(logit)
cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
```

#### Note
Loss will immediately run softmax when using this type,\
make sure there is no use of softmax activation in the previous layer to avoid softmax being used twice.

`LossFnBackward` implementation using `softmax_cross_entropy_loss_backward` function:
``` md
batch_size = obtained from the first index of the input shape
d_cel(label, prob)/d_logit = (prob - label) / batch_size
d_L/d_logit = ((prob - label) / batch_size) * gradient
```
the resulting gradient is the gradient against the logit `d_L/d_logit`

This struct stores state (in the form of the results of function operations used for backward), `LossFnState` is implemented as a marker for this state.
```rs
impl<S> LossFnState<S> for SCELoss<S> {}
```
