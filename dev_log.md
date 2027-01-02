_30 Dec 2026_
- Added `scirs2-special` library to enable `erf` operations used for gelu.
- Added `TryShapeIntoDimType` utility as a helper for casting slice (`&[usize]`) to Dimension for Array.
- Added new function activations including:
  - gelu
  - gelu_with_erf_cache
  - gelu_backward
  - gelu_backward_with_erf_cache

_31 Dec 2026_
- Added `WeightInit` trait which is used to define and initialize the weight Init method.
  - for now only `HeInInit`

- ResMLP development process on model/res_mlp
  - development of the main structure and its sub layers
  - forward creation process
  - Each layer and sublayer already has a new method and already has a weight initialization process.

_31 Dec 2026_
- Completed code forward for ResMLP.
  - Fixed other bugs in ResMLP and its sub layers.

_31 Dec 2026_
- ResMLP::backward. has designed backpropagation on the output layer, hidden layers (cross-patch, and cross-channel) and embedding follows.
- Added CrossChannelSubLayer::backward.

_31 Dec 2026_
- Added CrossPatchSubLayer::backward

_1 Jan 2027_
- Added adding a backward pass for the hidden layer in ResMLP, as well as a backward pass for the linear layer that functions as an embedding.

_2 Jan 2027_
- Fixed a bug in relu_backward that produced an incorrect gradient output.

- Adding a testing_set directory, which will contain the testing dataset.
  - Added binary_odd_even
