use std::{
    array::{self, TryFromSliceError},
    fmt::Display,
    ops::{Deref, DerefMut},
};

use ndarray::{Array2, ArrayBase, ArrayView2, Axis, Data, Dim, Dimension, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{
    LossFnBackward, LossFnForward, LossFnState, MLPActivationFn, MLPForwardOutput, MLPTrainCfg,
    MLPWeightInit, Optimizer, OptimizerInit, TolenarErr, relu, relu_backward, sigmoid,
    sigmoid_backward_post_activate, softmax, softmax_backward_post_activate,
};

pub struct MLP<Optim, LossFn, const N: usize> {
    // INPUT
    pub input_size: (usize, usize, MLPWeightInit, MLPActivationFn),
    pub hidden_size: [(usize, usize, MLPWeightInit, MLPActivationFn); N],
    pub output_size: (usize, usize, MLPWeightInit, MLPActivationFn),

    // CONF
    pub loss_fn: LossFn,

    // WEIGHT
    pub input_weight: Optim,
    pub input_bias: Optim,
    pub hidden_weights: [Optim; N],
    pub hidden_bias: [Optim; N],
    pub output_weight: Optim,
    pub output_bias: Optim,
}

impl<Optim, LossFn, const N: usize> MLP<Optim, LossFn, N> {
    pub fn new<F, OptimInit>(
        input_size: (usize, usize, MLPWeightInit, MLPActivationFn),
        hidden_size: [(usize, usize, MLPWeightInit, MLPActivationFn); N],
        output_size: (usize, usize, MLPWeightInit, MLPActivationFn),
        loss_fn: LossFn,
        optimizer_init: OptimInit,
        seed: u64,
    ) -> Result<MLP<Optim, LossFn, N>, TolenarErr>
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
                TolenarErr::NDArrayNormalError(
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
                TolenarErr::NDArrayNormalError(
                    String::from("MLP::new. External Library (ndarray_rand) err"),
                    err,
                )
            })?,
            &mut rng,
        ));
        let output_bias = optimizer_init.new_optim(Array2::<F>::zeros([1, output_size.1]));

        let hidden_weights: [Optim; N] = array::from_fn(|i| {
            let size = &hidden_size[i];
            let std_dev = size
                .2
                .std_dev::<F>(size.0, size.1)
                .expect("MLP::new. MLPAWeightInit::std_dev error");

            optimizer_init.new_optim(Array2::random_using(
                (size.0, size.1),
                Normal::new(F::zero(), std_dev)
                    .expect("MLP::new. External Library (ndarray_rand) err"),
                &mut rng,
            ))
        });
        let hidden_bias: [Optim; N] = array::from_fn(|i| {
            let size = &hidden_size[i];
            optimizer_init.new_optim(Array2::<F>::zeros([1, size.1]))
        });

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
        F: Float + 'static,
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

    pub fn forward<F, ReprI, ReprL>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<MLPForwardOutput<F>, TolenarErr>
    where
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        F: Float + 'static,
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

    pub fn train<ReprI, ReprL, F>(
        &mut self,
        train_cfg: MLPTrainCfg<
            ArrayBase<ReprI, Dim<[usize; 2]>, F>,
            ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        >,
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
        for epoch in 0..train_cfg.epoch {
            let print_step = ((epoch + 1) % train_cfg.print_step_loss_and_epoch) == 0;
            if train_cfg.show_epoch_each_iteration && print_step {
                println!("Epoch: {}", epoch);
            }

            let mlp_forward = self.forward(&train_cfg.input, &train_cfg.label)?;
            if train_cfg.show_loss_each_iteration && print_step {
                println!("Loss: {}\n", mlp_forward.loss);
            }

            let shape: [usize; 2] =
                mlp_forward
                    .output_layer
                    .shape()
                    .try_into()
                    .map_err(|err: TryFromSliceError| {
                        TolenarErr::StdTryFromSliceError(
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

            self.backward(
                &mlp_forward,
                &train_cfg.input,
                &train_cfg.label,
                &broadcaseted,
            )?;
        }

        Ok(())
    }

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
