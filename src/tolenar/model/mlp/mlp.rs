use std::{
    array,
    fmt::Display,
    ops::{AddAssign, Deref, DerefMut, Mul, Sub},
};

use ndarray::{
    Array, Array2, ArrayBase, ArrayView2, Axis, Data, Dim, Dimension, RawData, linalg::Dot,
};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{
    MLPActivationFn, MLPForwardOutput, MLPLossFn, Optimizer, OptimizerInit, TolenarErr,
    cross_entropy_loss, cross_entropy_loss_backward, mae, mae_backward, mse, mse_backward, relu,
    relu_backward, sigmoid, sigmoid_backward_post_activate, softmax,
    softmax_backward_post_activate, softmax_cross_entropy_loss_backward,
};

pub struct MLP<F, Optim, const N: usize> {
    // INPUT
    pub input_size: (usize, usize, MLPActivationFn),
    pub hidden_size: [(usize, usize, MLPActivationFn); N],
    pub output_size: (usize, usize, MLPActivationFn),

    // CONF
    pub loss_fn: MLPLossFn<Array2<F>>,

    // WEIGHT
    pub input_weight: Optim,
    pub input_bias: Optim,
    pub hidden_weights: [Optim; N],
    pub hidden_bias: [Optim; N],
    pub output_weight: Optim,
    pub output_bias: Optim,
}

impl<F, Optim, const N: usize> MLP<F, Optim, N>
where
    F: Display,
{
    pub fn new<OptimInit>(
        input_size: (usize, usize, MLPActivationFn),
        hidden_size: [(usize, usize, MLPActivationFn); N],
        output_size: (usize, usize, MLPActivationFn),
        loss_fn: MLPLossFn<Array2<F>>,
        optimizer_init: OptimInit,
        seed: u64,
    ) -> Result<MLP<F, Optim, N>, TolenarErr>
    where
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
        F: Float,
        StandardNormal: Distribution<F>,
    {
        let mut rng = SmallRng::seed_from_u64(seed);
        let std_dev = ((F::one() + F::one())
            / F::from(input_size.0).ok_or(TolenarErr::Model(String::from(
                "MLP::new. failed to cast usize to F",
            )))?)
        .sqrt();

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

        let std_dev = ((F::one() + F::one())
            / F::from(output_size.0).ok_or(TolenarErr::Model(String::from(
                "MLP::new. failed to cast usize to F",
            )))?)
        .sqrt();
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
            let std_dev = ((F::one() + F::one())
                / F::from(size.0).expect("MLP::new. failed to cast usize to F"))
            .sqrt();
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

    pub fn predict<Repr>(&self, input: &ArrayBase<Repr, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        Optim: Deref<Target = Array2<F>>,
        Dim<[usize; 2]>: Dimension,
        Repr: RawData<Elem = F>,
        F: Clone + Float + 'static,
        ArrayBase<Repr, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let mut input_layer = input.dot(&self.input_weight) + self.input_bias.deref();
        Self::activation_layer_forward(&mut input_layer, &self.input_size.2);

        for ((weight, bias), (_, _, activate_fn)) in self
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
        Self::activation_layer_forward(&mut output_layer, &self.output_size.2);
        output_layer
    }

    pub fn backward<'b, ReprI, ReprL, ReprG>(
        &mut self,
        mlp_forward: &'b MLPForwardOutput<F>,
        input: &'b ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &'b ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &'b ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<(), TolenarErr>
    where
        for<'a> Optim: Deref<Target = Array2<F>>
            + DerefMut<Target = Array2<F>>
            + Optimizer<Array2<F>>
            + Optimizer<ArrayView2<'a, F>>,
        ReprG: RawData<Elem = F> + Data,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        Dim<[usize; 2]>: Dimension,
        F: Clone + Float + 'static,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
        for<'a> &'a F: Sub<&'a F, Output = F>,
        for<'a> F: Mul<&'a F, Output = F>,
        for<'a> Array2<F>: AddAssign<&'a Array2<F>>,
        for<'a> Array2<F>: AddAssign<&'a ArrayView2<'a, F>>,
    {
        let MLPForwardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss: _loss,
        } = mlp_forward;

        let mut loss_gradient = self.loss_layer_backward(label, output_layer, gradient)?;
        Self::activation_layer_backward(output_layer, &mut loss_gradient, &self.output_size.2);

        // OUTPUT
        if self.output_bias.shape() == loss_gradient.shape() {
            self.output_bias.optim(&loss_gradient);
        } else {
            self.output_bias
                .optim(&loss_gradient.sum_axis(Axis(0)).view().insert_axis(Axis(0)));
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
                &self.hidden_size[i].2,
            );

            // WEIGHT AND BIAS
            if hidden_bias.shape() == hidden_gradient.shape() {
                hidden_bias.optim(&hidden_gradient);
            } else {
                hidden_bias.optim(
                    &hidden_gradient
                        .sum_axis(Axis(0))
                        .view()
                        .insert_axis(Axis(0)),
                );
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
        Self::activation_layer_backward(input_layer, &mut hidden_gradient, &self.input_size.2);

        if self.input_bias.shape() == hidden_gradient.shape() {
            self.input_bias.optim(&hidden_gradient);
        } else {
            self.input_bias.optim(
                &hidden_gradient
                    .sum_axis(Axis(0))
                    .view()
                    .insert_axis(Axis(0)),
            );
        }
        self.input_weight.optim(&input.t().dot(&hidden_gradient));

        Ok(())
    }

    pub fn forward<ReprI, ReprL>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<MLPForwardOutput<F>, TolenarErr>
    where
        Optim: Deref<Target = Array2<F>>,
        for<'a> &'a F: Sub<&'a F, Output = F>,
        Dim<[usize; 2]>: Dimension,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        F: Clone + Float + 'static,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let mut input_layer = input.dot(&self.input_weight) + self.input_bias.deref();
        Self::activation_layer_forward(&mut input_layer, &self.input_size.2);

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

                Self::activation_layer_forward(&mut out, &self.hidden_size[i].2);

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

        Self::activation_layer_forward(&mut output_layer, &self.output_size.2);

        let loss = self.loss_layer_forward(label, &output_layer)?;

        Ok(MLPForwardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss,
        })
    }

    fn loss_layer_forward<ReprL, ReprP>(
        &mut self,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        pred: &ArrayBase<ReprP, Dim<[usize; 2]>, F>,
    ) -> Result<F, TolenarErr>
    where
        ReprL: RawData<Elem = F> + Data,
        ReprP: RawData<Elem = F> + Data,
        F: Float + 'static,
    {
        match &mut self.loss_fn {
            MLPLossFn::MAE => mae(label, pred),
            MLPLossFn::MSE => mse(label, pred),
            MLPLossFn::CEL(batch_size) => cross_entropy_loss(label, pred, *batch_size),
            MLPLossFn::SCEL(batch_size, axis, prop) => {
                let softmax = softmax(pred, *axis);
                // println!("{}", softmax);
                let cel = cross_entropy_loss(label, &softmax, *batch_size);
                prop.replace(softmax);
                cel
            }
        }
    }

    fn loss_layer_backward<ReprL, ReprP, ReprG>(
        &mut self,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        pred: &ArrayBase<ReprP, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<Array<F, Dim<[usize; 2]>>, TolenarErr>
    where
        ReprL: RawData<Elem = F> + Data,
        ReprP: RawData<Elem = F> + Data,
        ReprG: RawData<Elem = F> + Data,
        F: Float,
    {
        match &mut self.loss_fn {
            MLPLossFn::MAE => mae_backward(label, pred, gradient),
            MLPLossFn::MSE => mse_backward(label, pred, gradient),
            MLPLossFn::CEL(batch_size) => {
                cross_entropy_loss_backward(label, pred, *batch_size, gradient)
            }
            MLPLossFn::SCEL(batch_size, _, softmax) => {
                let softmax = softmax.take().ok_or(TolenarErr::Model(String::from(
                    "MLP::loss_layer_backward. softmax is None while backward phase",
                )))?;
                softmax_cross_entropy_loss_backward(label, &softmax, *batch_size, gradient)
            }
        }
    }

    fn activation_layer_forward(array: &mut Array2<F>, activation: &MLPActivationFn)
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

    fn activation_layer_backward(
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
