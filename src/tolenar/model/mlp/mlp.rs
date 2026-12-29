use crate::{
    LossFnBackward, LossFnForward, LossFnState, MLPActivationFn, MLPForwardOutput, MLPParamsSaved,
    MLPTrainCfg, MLPWeightInit, Optimizer, OptimizerInit, TolenarErr, relu, relu_backward, sigmoid,
    sigmoid_backward_post_activate, softmax, softmax_backward_post_activate,
};
use ndarray::{Array2, ArrayBase, ArrayView2, Axis, Data, Dim, Dimension, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    array::TryFromSliceError,
    fmt::Display,
    fs,
    ops::{Deref, DerefMut},
};

/// # MLP (Multi Layer Perceptron)
/// A deep learning model that allows the creation of input layers and output layers as well as `n` hidden layers.
///
/// ## Layer
/// There are 3 layer divisions:
/// - input layer
/// - hidden layer sebanyak n
/// - output layer
///
/// Each layer has its own weight and bias, the backward initialization method can be selected via the `MLPWeightInit` enum.\
/// Each layer has an activation function that can be selected via `MLPActivationFn`
/// `forward` works by providing output to the next layer sequentially from the input layer to the output layer.
/// `backward` works by providing gradients sequentially from the loss to the input layer.
///
/// ## Loss
/// Loss function can be selected through the type that implements it.
/// - LossFnState trait (used when initializing MLP using `MLP::new()`).
/// - LossFnForward (especially for the forward phase case).
/// - LossFnBackward (especially for backward phase).
///
/// ## Optimizer
/// The optimizer can be selected via a type that implements the `Optimizer` trait.,\
/// initialize the Optimizer using a type that implements the `OptimizerInit` trait
pub struct MLP<Optim, LossFn> {
    // INPUT
    pub input_size: (usize, usize, MLPWeightInit, MLPActivationFn),
    pub hidden_size: Vec<(usize, usize, MLPWeightInit, MLPActivationFn)>,
    pub output_size: (usize, usize, MLPWeightInit, MLPActivationFn),

    // LOSS
    pub loss_fn: LossFn,

    // WEIGHT
    pub input_weight: Optim,
    pub input_bias: Optim,
    pub hidden_weights: Vec<Optim>,
    pub hidden_bias: Vec<Optim>,
    pub output_weight: Optim,
    pub output_bias: Optim,
}

impl<Optim, LossFn> MLP<Optim, LossFn> {
    /// # MLP::new
    /// MLP initialization
    ///
    /// ## input_bias
    /// initialize input_layer.\
    /// arguments:\
    /// (in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)
    ///
    /// will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
    /// will initialize a 2D bias with size [1, out_features], the initial value is 0.\
    /// `MLPActivationFn` will be the activation function for the input layer.
    ///
    /// ## hidden_size
    /// initialize hidden_layer as many as N.\
    /// requires an vector, the length of the vector will be the number of hidden_layers:\
    /// (in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)
    ///
    /// will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
    /// will initialize a 2D bias with size [1, out_features], the initial value is 0.
    /// `MLPActivationFn` will be the activation function for the input layer.
    ///
    /// ## output_size
    /// initialize output_layer.\
    /// arguments:\
    /// (in_features: usize, out_features: usize, `MLPWeightInit`, `MLPActivationFn`)
    ///
    /// will initialize a 2D weight of size [in_features, out_features] based on `MLPWeightInit`.\
    /// will initialize a 2D bias with size [1, out_features], the initial value is 0.
    /// `MLPActivationFn` will be the activation function for the input layer.
    ///
    /// ## Loss
    /// Loss function can be selected through the type that implements it.
    /// - LossFnState trait (used when initializing MLP using `MLP::new()`).
    /// - LossFnForward (especially for the forward phase case).
    /// - LossFnBackward (especially for backward phase).
    ///
    /// ## optimizer_init
    /// requires a type that implements the `OptimizerInit` trait.
    ///
    /// ## seed
    /// used for rng in weight initialization,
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
        let mut rng = SmallRng::seed_from_u64(seed);
        let std_dev = input_size.2.std_dev::<F>(input_size.0, input_size.1)?;

        let input_weight = optimizer_init.new_optim(Array2::random_using(
            (input_size.0, input_size.1),
            Normal::new(F::zero(), std_dev).map_err(|err| {
                TolenarErr::NDArrayNormalErr(
                    String::from("MLP::new. External Library (ndarray_rand) err"),
                    err,
                )
            })?,
            &mut rng,
        ));

        let input_bias = optimizer_init.new_optim(Array2::<F>::zeros([1, input_size.1]));

        let std_dev = output_size.2.std_dev::<F>(output_size.0, output_size.1)?;
        let output_weight = optimizer_init.new_optim(Array2::random_using(
            (output_size.0, output_size.1),
            Normal::new(F::zero(), std_dev).map_err(|err| {
                TolenarErr::NDArrayNormalErr(
                    String::from("MLP::new. External Library (ndarray_rand) err"),
                    err,
                )
            })?,
            &mut rng,
        ));
        let output_bias = optimizer_init.new_optim(Array2::<F>::zeros([1, output_size.1]));

        let mut hidden_weights = Vec::with_capacity(hidden_size.len());
        let mut hidden_bias = Vec::with_capacity(hidden_size.len());
        for size in hidden_size.iter() {
            let std_dev = size.2.std_dev::<F>(size.0, size.1)?;

            let weight = optimizer_init.new_optim(Array2::random_using(
                (size.0, size.1),
                Normal::new(F::zero(), std_dev).map_err(|err| {
                    TolenarErr::NDArrayNormalErr(
                        String::from("MLP::new. External Library (ndarray_rand) err"),
                        err,
                    )
                })?,
                &mut rng,
            ));
            let bias = optimizer_init.new_optim(Array2::<F>::zeros([1, size.1]));

            hidden_weights.push(weight);
            hidden_bias.push(bias);
        }

        Ok(Self {
            input_size,
            output_size,
            hidden_size,
            //
            loss_fn,
            //
            input_weight,
            input_bias,
            hidden_weights,
            hidden_bias,
            output_weight,
            output_bias,
        })
    }

    /// ## Layer (prediction)
    /// Run forward on each layer.
    /// ```md
    /// input layer
    ///      ||
    ///      \/
    /// Hidden layer
    ///      ||
    ///      \/
    /// Output layer
    /// ```
    ///
    /// ### Input Layer
    /// The initial layer that directly processes the input.
    ///
    /// This layer has a weight (input weight) and a bias (input bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// This layer will run the activation function before producing the results for processing by the hidden layer.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// x = input (obtained the parameters of the method `MLP::forward` or `MLP::predict`)
    /// input_layer(x) = f((x * input_weight) + input_bias)
    ///
    /// Note:
    /// * = matrix multiplication
    /// f = activation function
    /// ```
    /// ### Hidden Layer
    /// A layer of n that processes input from the previous layer.
    ///
    /// This layer has a hidden weight and a hidden bias for each layer, initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// Each hidden layer runs an activation function before producing results for processing by the next layer.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// i = input (comes from the output of the input_layer)
    /// hidden_layer_1(i) = h_1 = f_1((i * hidden_1_weight) + hidden_1_bias)
    /// hidden_layer_2(h_1) = h_2 = f_2((h_1 * hidden_2_weight) + hidden_2_bias)
    /// hidden_layer_3(h_2) = h_3 = f_3((h2 * hidden_3_weight) + hidden_3_bias)
    /// ...
    /// hidden_layer_n(h_{n-1}) = h_n = f_n((h_{n-1} * hidden_n_weight) + hidden_n_bias)
    ///
    /// NOTE:
    /// * = matrix multiplication
    /// f_n = activation function on the `n` th layer
    /// ```
    ///
    /// ### Output Layer
    /// The last layer that receives input from the results of the hidden layer.
    ///
    /// This layer has a weight (output weight) and bias (output bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// This layer will run the activation function before returning the final result of the forward flow.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// h_n = input (comes from the output of the hidden_layer)
    /// output_layer(h_n) = f((h_n * output_weight) + output_bias)
    /// NOTE:
    /// * = matrix multiplication
    /// f = activation function
    /// ```
    pub fn predict<F, Repr>(&self, input: &ArrayBase<Repr, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        Optim: Deref<Target = Array2<F>>,
        Dim<[usize; 2]>: Dimension,
        Repr: RawData<Elem = F>,
        F: Clone + Float + 'static,
        ArrayBase<Repr, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let mut input_layer = input.dot(&self.input_weight) + self.input_bias.deref();
        Self::activation_layer_forward(&mut input_layer, &self.input_size.3);

        for ((weight, bias), (_, _, _, activate_fn)) in self
            .hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .zip(self.hidden_size.iter())
        {
            input_layer = input_layer.dot(weight.deref()) + bias.deref();
            Self::activation_layer_forward(&mut input_layer, activate_fn);
        }

        let mut output_layer =
            input_layer.dot(self.output_weight.deref()) + self.output_bias.deref();
        Self::activation_layer_forward(&mut output_layer, &self.output_size.3);
        output_layer
    }

    /// ## Forward
    /// Requires 2D `input` to be processed into predictions by the layer and 2D `label` as actual data to measure the model's prediction error.
    ///
    /// ## Layer (forward phase)
    /// Run forward on each layer.
    /// ```md
    /// input layer
    ///      ||
    ///      \/
    /// Hidden layer
    ///      ||
    ///      \/
    /// Output layer
    ///      ||
    ///      \/
    ///     Loss
    /// ```
    ///
    /// ### Input Layer
    /// The initial layer that directly processes the input.
    ///
    /// This layer has a weight (input weight) and a bias (input bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// This layer will run the activation function before producing the results for processing by the hidden layer.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// x = input (obtained the parameters of the method `MLP::forward` or `MLP::predict`)
    /// input_layer(x) = f((x * input_weight) + input_bias)
    ///
    /// Note:
    /// * = matrix multiplication
    /// f = activation function
    /// ```
    /// ### Hidden Layer
    /// A layer of n that processes input from the previous layer.
    ///
    /// This layer has a hidden weight and a hidden bias for each layer, initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// Each hidden layer runs an activation function before producing results for processing by the next layer.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// i = input (comes from the output of the input_layer)
    /// hidden_layer_1(i) = h_1 = f_1((i * hidden_1_weight) + hidden_1_bias)
    /// hidden_layer_2(h_1) = h_2 = f_2((h_1 * hidden_2_weight) + hidden_2_bias)
    /// hidden_layer_3(h_2) = h_3 = f_3((h2 * hidden_3_weight) + hidden_3_bias)
    /// ...
    /// hidden_layer_n(h_{n-1}) = h_n = f_n((h_{n-1} * hidden_n_weight) + hidden_n_bias)
    ///
    /// NOTE:
    /// * = matrix multiplication
    /// f_n = activation function on the `n` th layer
    /// ```
    ///
    /// ### Output Layer
    /// The last layer that receives input from the results of the hidden layer.
    ///
    /// This layer has a weight (output weight) and bias (output bias) initialized in the MLP::new method based on the `MLPWeightInit` enum.
    /// This layer will run the activation function before returning the final result of the forward flow.
    ///
    /// function activation can be selected via the `MLPActivationFn` enum.
    /// ```md
    /// h_n = input (comes from the output of the hidden_layer)
    /// output_layer(h_n) = f((h_n * output_weight) + output_bias)
    /// NOTE:
    /// * = matrix multiplication
    /// f = activation function
    /// ```
    ///
    /// ## Loss
    /// Loss function can be selected through the type that implements it.
    /// - LossFnState trait (used when initializing MLP using `MLP::new()`).
    /// - LossFnForward (especially for the forward phase case).
    /// - LossFnBackward (especially for backward phase).
    ///
    /// when the forward phase (using MLP::forward) will be executed after the output layer gives the results,\
    /// Loss will perform calculations using labels and outputs (predictions).
    ///
    /// ```md
    /// label = obtained from the `MLP::backward` method parameter
    /// o = input (comes from the output output_layer)
    /// loss_score = Loss(label, o)
    ///
    /// NOTE:
    /// The calculation of `Loss` depends on the loss method selected during initialization.
    /// ```
    pub fn forward<F, ReprI, ReprL>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<MLPForwardOutput<F>, TolenarErr>
    where
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        F: Float + 'static + Display,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
        LossFn: LossFnForward<ArrayBase<ReprL, Dim<[usize; 2]>, F>, Array2<F>, Output = F>,
    {
        let mut input_layer = input.dot(&self.input_weight) + self.input_bias.deref();
        Self::activation_layer_forward(&mut input_layer, &self.input_size.3);

        let mut hidden_layer = Vec::<Array2<F>>::with_capacity(self.hidden_size.len());
        self.hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .enumerate()
            .try_for_each(|(i, (weight, bias))| {
                let hidden = if i == 0 {
                    &input_layer
                } else {
                    hidden_layer.get(i - 1).ok_or(TolenarErr::Model(String::from("MLP::forward. Failed to access the output of the hidden layer before n (n - 1)")))?
                };

                let mut out = hidden.dot(weight.deref()) + bias.deref();

                Self::activation_layer_forward(&mut out, &self.hidden_size[i].3);

                hidden_layer.push(out);
                Ok::<(), TolenarErr>(())
            })?;

        let mut output_layer = hidden_layer
            .last()
            .ok_or(TolenarErr::Model(String::from(
                "MLP::forward. hidden layer has no output",
            )))?
            .dot(self.output_weight.deref())
            + self.output_bias.deref();

        Self::activation_layer_forward(&mut output_layer, &self.output_size.3);

        let loss = self.loss_fn.forward(label, &output_layer)?;

        Ok(MLPForwardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss,
        })
    }

    /// ## Backward
    /// Requires `MLPForwardOutput` derived from MLP::forward.\
    /// Requires input (the same input as the MLP::forward argument).\
    /// Requires a label (the same label as the MLP::forward argument).\
    /// Requires Initial Gradient. (can be initialized an array of ones of shape [1] then broadcast to the label size).
    ///
    /// ## Layer (backward phase)
    /// Run backward from loss to each layer up to input_layer.\
    /// weight will be updated immediately when running MLP::backward.
    ///
    /// ```md
    /// input layer
    ///      /\
    ///      ||
    /// Hidden layer
    ///      /\
    ///      ||
    /// Output layer
    ///      /\
    ///      ||
    ///     Loss
    /// ```
    ///
    /// ### Loss
    /// Directly runs the `backward` method of the `LossFnBackward` trait which produces a gradient loss against the prediction.
    /// ```md
    /// label = obtained from the `MLP::backward` method parameter
    /// o = input (comes from the output output_layer)
    /// gradient = d_Loss(label, x)/d_o = d_L/d_o
    ///
    /// NOTE:
    /// The backward `Loss` formula depends on the loss method selected during initialization.
    /// ```
    ///
    /// ### Output Layer
    /// ```md
    /// h_n = input (comes from the output of the hidden_layer)
    /// output_layer(h_n) = f((h_n * output_weight) + output_bias) = o
    ///
    /// d_L/d_h_n = [d_L/d_o * f'] * output_weight^T
    /// d_L/d_output_bias = Σ_{batch} (d_L/d_o * f')
    /// d_L/d_output_weight = h_n^T * [d_L/d_o * f']
    ///
    /// NOTE:
    /// * = matrix multiplication
    /// f = activation function
    /// ^T = Transpose
    /// ```
    ///
    /// ### Hidden Layer
    /// ```md
    /// i = input (comes from the output of the input_layer) = h_0
    /// hidden_layer_n(h_{n-1}) = h_n = f_n((h_{n-1} * hidden_n_weight) + hidden_n_bias)
    ///
    /// d_L/d_h_{n-1} = [d_L/d_h_n * f_n'] * hidden_n_weight^T
    /// d_L/d_hidden_n_weight = h_{n-1}^T * [d_L/d_h_n * f_n']
    /// d_L/d_hidden_n_bias = Σ_{batch}(d_L/d_h_n * f_n')
    ///
    /// NOTE:
    /// * = matrix multiplication
    /// f_n = activation function pada layer ke n
    /// ^T = Transpose
    /// ```
    ///
    /// ### Input Layer
    /// ```md
    /// x = input (obtained the parameters of the method `MLP::forward` or `MLP::predict`)
    /// input_layer(x) = f((x * input_weight) + input_bias) = h_0
    ///
    /// d_L/d_input_weight = x^T * [d_L/d_h_0 * f']
    /// d_L/d_input_bias =  Σ_{batch}(d_L/d_h_0 * f')
    ///
    /// Note:
    /// * = matrix multiplication
    /// f = activation function
    /// ^T = Transpose
    /// ```
    ///
    /// #### NOTE: d_L/d_weight and d_L/d_bias
    /// `d_L/d_weight` using matrix multiplication, it has handled the batch case > 1
    ///
    /// `d_L/d_bias` In the case of batch > 1, broadcasting can be used, so when going backward it requires summation between batches.
    ///
    /// ## Optimizer
    /// The optimizer can be selected via a type that implements the `Optimizer` trait.,\
    /// initialize the Optimizer using a type that implements the `OptimizerInit` trait
    ///
    /// Each weight will be wrapped by the optimizer, the optimizer will update the weight it wraps.
    /// ```md
    /// weight_n_new = optimizer_n(weight_n_old, gradient)
    ///
    /// NOTE:
    /// The calculations in `optimizer n` depend on the optimization method chosen during initialization.
    /// ```
    pub fn backward<F, ReprI, ReprL, ReprG>(
        &mut self,
        mlp_forward: &MLPForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<(), TolenarErr>
    where
        Optim: Deref<Target = Array2<F>> + DerefMut<Target = Array2<F>> + Optimizer<Array2<F>>,
        ReprG: RawData<Elem = F> + Data,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        F: Float + 'static + Display,
        LossFn: LossFnBackward<
                ArrayBase<ReprL, Dim<[usize; 2]>, F>,
                Array2<F>,
                ArrayBase<ReprG, Dim<[usize; 2]>, F>,
                Output = Array2<F>,
            >,
    {
        let MLPForwardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss: _loss,
        } = mlp_forward;

        let mut loss_gradient = self.loss_fn.backward(label, output_layer, gradient)?;
        Self::activation_layer_backward(output_layer, &mut loss_gradient, &self.output_size.3);

        // OUTPUT
        if self.output_bias.shape() == loss_gradient.shape() {
            self.output_bias.optim(&loss_gradient);
        } else {
            self.output_bias
                .optim(&loss_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        };

        let mut hidden_gradient = loss_gradient.dot(&self.output_weight.t());
        self.output_weight.optim(
            &hidden_layer
                .last()
                .ok_or(TolenarErr::Model(String::from(
                    "MLP::backward. hidden layer has no output",
                )))?
                .t()
                .dot(&loss_gradient),
        );

        // HIDDEN
        for (i, (hidden_weight, hidden_bias)) in self
            .hidden_weights
            .iter_mut()
            .zip(self.hidden_bias.iter_mut())
            .enumerate()
            .rev()
        {
            // ACITIVATION
            Self::activation_layer_backward(
                &hidden_layer[i],
                &mut hidden_gradient,
                &self.hidden_size[i].3,
            );

            // WEIGHT AND BIAS
            if hidden_bias.shape() == hidden_gradient.shape() {
                hidden_bias.optim(&hidden_gradient);
            } else {
                hidden_bias.optim(&hidden_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
            }
            let input = if i != 0 {
                hidden_layer
                    .get(i - 1)
                    .ok_or(TolenarErr::Model(String::from(
                        "MLP::backward. Failed to access the output of the hidden layer before n (n - 1)",
                    )))?
            } else {
                input_layer
            };

            let save = hidden_gradient.dot(&hidden_weight.t());
            hidden_weight.optim(&input.t().dot(&hidden_gradient));
            hidden_gradient = save;
        }

        // INPUT
        Self::activation_layer_backward(input_layer, &mut hidden_gradient, &self.input_size.3);

        if self.input_bias.shape() == hidden_gradient.shape() {
            self.input_bias.optim(&hidden_gradient);
        } else {
            self.input_bias
                .optim(&hidden_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        self.input_weight.optim(&input.t().dot(&hidden_gradient));

        Ok(())
    }

    /// ## Train
    /// Executes MLP::forward and MLP::backward in the specified standard flow.
    /// ```md
    /// forward & validation (loss) <------
    ///           ||                      | (repeated as many epochs)
    ///           \/                      |
    /// backward & optimization (optim) ---
    /// ```
    ///
    /// Requires 2D `input` to be processed into predictions by the layer and 2D `label` as actual data to measure the model's prediction error.
    ///
    /// ## train_cfg
    /// `MLPTrainCfg` merupakan struct yang memiliki opsi konfigurasi.
    pub fn train<ReprI, ReprL, F>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        epoch: usize,
        mut train_cfg: MLPTrainCfg<F>,
    ) -> Result<(), TolenarErr>
    where
        F: Float + 'static + Display,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        Optim: Deref<Target = Array2<F>> + DerefMut<Target = Array2<F>> + Optimizer<Array2<F>>,
        for<'a> LossFn: LossFnForward<ArrayBase<ReprL, Dim<[usize; 2]>, F>, Array2<F>, Output = F>
            + LossFnBackward<
                ArrayBase<ReprL, Dim<[usize; 2]>, F>,
                Array2<F>,
                ArrayView2<'a, F>,
                Output = Array2<F>,
            >,
    {
        for epoch in 0..epoch {
            let print_step = ((epoch + 1) % train_cfg.print_step_loss_and_epoch) == 0;
            if train_cfg.show_epoch_each_iteration && print_step {
                println!("Epoch: {}", epoch);
            }

            let mlp_forward = self.forward(input, label)?;
            if train_cfg.show_loss_each_iteration && print_step {
                println!("Loss: {}\n", mlp_forward.loss);
            }

            if let Some(save) = &mut train_cfg.save_loss_each_epoch {
                if (epoch + 1) % save.1 == 0 {
                    save.0.push(mlp_forward.loss);
                }
            }

            let shape: [usize; 2] =
                mlp_forward
                    .output_layer
                    .shape()
                    .try_into()
                    .map_err(|err: TryFromSliceError| {
                        TolenarErr::StdTryFromSliceErr(
                            format!(
                                "MLP::train. Cannot cast {:?} to [usize;2]",
                                mlp_forward.output_layer.shape()
                            ),
                            err,
                        )
                    })?;

            let gradient = Array2::<F>::ones([1, 1]);
            let broadcaseted = gradient.broadcast(shape).ok_or(TolenarErr::Model(format!(
                "Model::train. cannot broadcast on Array zeros [1, 1] becomes {:?}",
                shape
            )))?;

            self.backward(&mlp_forward, input, label, &broadcaseted)?;
        }

        Ok(())
    }

    /// ## save_params
    /// Saving parameters using `serde_json`. Parameters are stored in json format.\
    /// Requires `path` as the location and name of the file that will store the parameters.
    pub fn save_params<F>(&self, path: &str) -> Result<(), TolenarErr>
    where
        Optim: Into<Array2<F>> + Clone,
        F: Serialize,
    {
        let mlp_param_saved = MLPParamsSaved {
            input_size: self.input_size.clone(),
            hidden_size: self.hidden_size.clone(),
            output_size: self.output_size.clone(),
            // PARAMS
            input_weight: self.input_weight.clone().into(),
            input_bias: self.input_bias.clone().into(),
            hidden_weights: self
                .hidden_weights
                .clone()
                .into_iter()
                .map(|weight| weight.into())
                .collect::<Vec<Array2<F>>>(),
            hidden_bias: self
                .hidden_bias
                .clone()
                .into_iter()
                .map(|bias| bias.into())
                .collect::<Vec<Array2<F>>>(),
            output_weight: self.output_weight.clone().into(),
            output_bias: self.output_bias.clone().into(),
        };

        let serialize = serde_json::to_string(&mlp_param_saved).map_err(|err| {
            TolenarErr::SerdeJsonErr(
                String::from("MLP::save_params. serde_json err, Failed to serialize."),
                err,
            )
        })?;

        std::fs::write(path, serialize).map_err(|err| {
            TolenarErr::StdReadWriteErr(
                String::from("MLP::save_params. fs::write err, failed to write json."),
                err,
            )
        })?;

        Ok(())
    }

    /// ## into_save_params
    /// Saving parameters using `serde_json`. Parameters are stored in json format.\
    /// Will consume self and not use `clone` in the process of storing parameters.\
    /// Requires `path` as the location and name of the file that will store the parameters.
    pub fn into_save_params<F>(self, path: &str) -> Result<(), TolenarErr>
    where
        Optim: Into<Array2<F>>,
        F: Serialize,
    {
        let mlp_param_saved = MLPParamsSaved {
            input_size: self.input_size,
            hidden_size: self.hidden_size,
            output_size: self.output_size,
            // PARAMS
            input_weight: self.input_weight.into(),
            input_bias: self.input_bias.into(),
            hidden_weights: self
                .hidden_weights
                .into_iter()
                .map(|weight| weight.into())
                .collect::<Vec<Array2<F>>>(),
            hidden_bias: self
                .hidden_bias
                .into_iter()
                .map(|bias| bias.into())
                .collect::<Vec<Array2<F>>>(),
            output_weight: self.output_weight.into(),
            output_bias: self.output_bias.into(),
        };

        let serialize = serde_json::to_string(&mlp_param_saved).map_err(|err| {
            TolenarErr::SerdeJsonErr(
                String::from("MLP::save_params. serde_json err, Failed to serialize."),
                err,
            )
        })?;

        std::fs::write(path, serialize).map_err(|err| {
            TolenarErr::StdReadWriteErr(
                String::from("MLP::save_params. fs::write err, failed to write json."),
                err,
            )
        })?;

        Ok(())
    }

    /// # load_params
    /// will initialize the MLP based on the parameters read in the path.\
    /// Make sure the parameters read can be deserialized to `MLPParamsSaved` and have the same structure as when the parameters were saved.\
    ///
    /// ## Loss
    /// Loss function can be selected through the type that implements it.
    /// - LossFnState trait (used when initializing MLP using `MLP::new()`).
    /// - LossFnForward (especially for the forward phase case).
    /// - LossFnBackward (especially for backward phase).
    ///
    /// ## optimizer_init
    /// requires a type that implements the `OptimizerInit` trait.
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
        let json = fs::read_to_string(path).map_err(|err| {
            TolenarErr::StdReadWriteErr(format!("MLP::load_params. Failed to read {path}"), err)
        })?;

        let params = serde_json::from_str::<MLPParamsSaved<F>>(&json).map_err(|err| {
            TolenarErr::SerdeJsonErr(
                format!("MLP::load_params. serde_json err. Failed to deserialize on params {path}"),
                err,
            )
        })?;

        let input_weight = optimizer_init.new_optim(params.input_weight);
        let input_bias = optimizer_init.new_optim(params.input_bias);
        let hidden_weights = params
            .hidden_weights
            .into_iter()
            .map(|weight| optimizer_init.new_optim(weight))
            .collect::<Vec<Optim>>();
        let hidden_bias = params
            .hidden_bias
            .into_iter()
            .map(|weight| optimizer_init.new_optim(weight))
            .collect::<Vec<Optim>>();
        let output_weight = optimizer_init.new_optim(params.output_weight);
        let output_bias = optimizer_init.new_optim(params.output_bias);

        Ok(Self {
            input_size: params.input_size,
            hidden_size: params.hidden_size,
            output_size: params.output_size,
            // PARAMS
            input_weight,
            input_bias,
            hidden_weights,
            hidden_bias,
            output_weight,
            output_bias,
            loss_fn,
        })
    }

    /// function helper to run the function activation layer when forward.
    fn activation_layer_forward<F>(array: &mut Array2<F>, activation: &MLPActivationFn)
    where
        F: Float + 'static,
    {
        match activation {
            MLPActivationFn::Identity => (),
            MLPActivationFn::Relu => {
                *array = relu(array);
            }
            MLPActivationFn::Sigmoid => {
                *array = sigmoid(array);
            }
            MLPActivationFn::Softmax(axis) => {
                *array = softmax(array, *axis);
            }
        }
    }

    /// function helper to run the function activation layer when backward.
    fn activation_layer_backward<F>(
        array: &Array2<F>,
        gradient: &mut Array2<F>,
        activation: &MLPActivationFn,
    ) where
        F: Float,
    {
        match activation {
            MLPActivationFn::Identity => (),
            MLPActivationFn::Relu => {
                *gradient = relu_backward(array, gradient);
            }
            MLPActivationFn::Sigmoid => {
                *gradient = sigmoid_backward_post_activate(array, gradient);
            }
            MLPActivationFn::Softmax(axis) => {
                *gradient = softmax_backward_post_activate(array, gradient, *axis);
            }
        }
    }
}
