use std::{
    array,
    ops::{AddAssign, Deref, DerefMut, Mul, Sub},
};

use ndarray::{Array2, ArrayBase, ArrayView2, Axis, Data, Dim, Dimension, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{
    MLPActivationFn, MLPForwardOutput, MLPLossFn, Optimizer, OptimizerInit, TolenarErr, mae,
    mae_backward, mse, mse_backward, relu, relu_backward,
};

pub struct MLP<Optim, const N: usize> {
    // INPUT
    pub input_size: (usize, usize, MLPActivationFn),
    pub hidden_size: [(usize, usize, MLPActivationFn); N],
    pub output_size: (usize, usize, MLPActivationFn),

    // CONF
    pub loss_fn: MLPLossFn,

    // WEIGHT
    pub input_weight: Optim,
    pub input_bias: Optim,
    pub hidden_weights: [Optim; N],
    pub hidden_bias: [Optim; N],
    pub output_weight: Optim,
    pub output_bias: Optim,
}

impl<Optim, const N: usize> MLP<Optim, N> {
    pub fn new<F, OptimInit>(
        input_size: (usize, usize, MLPActivationFn),
        hidden_size: [(usize, usize, MLPActivationFn); N],
        output_size: (usize, usize, MLPActivationFn),
        loss_fn: MLPLossFn,
        optimizer_init: OptimInit,
    ) -> MLP<Optim, N>
    where
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
        F: Float,
        StandardNormal: Distribution<F>,
    {
        let std_dev = ((F::one() + F::one()) / F::from(input_size.0).unwrap()).sqrt();

        let input_weight = optimizer_init.new_optim(Array2::random(
            (input_size.0, input_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        ));

        let input_bias = optimizer_init.new_optim(Array2::<F>::zeros([1, input_size.1]));

        let std_dev = ((F::one() + F::one()) / F::from(output_size.0).unwrap()).sqrt();
        let output_weight = optimizer_init.new_optim(Array2::random(
            (output_size.0, output_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        ));
        let output_bias = optimizer_init.new_optim(Array2::<F>::zeros([1, output_size.1]));

        let hidden_weights: [Optim; N] = array::from_fn(|i| {
            let size = &hidden_size[i];
            let std_dev = ((F::one() + F::one()) / F::from(size.0).unwrap()).sqrt();
            optimizer_init.new_optim(Array2::random(
                (size.0, size.1),
                Normal::new(F::zero(), std_dev).unwrap(),
            ))
        });
        let hidden_bias: [Optim; N] = array::from_fn(|i| {
            let size = &hidden_size[i];
            optimizer_init.new_optim(Array2::<F>::zeros([1, size.1]))
        });

        Self {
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
        }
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
        if let MLPActivationFn::Relu = self.input_size.2 {
            input_layer = relu(&input_layer);
        };

        for ((weight, bias), (_, _, activate_fn)) in self
            .hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .zip(self.hidden_size.iter())
        {
            input_layer = input_layer.dot(weight.deref()) + bias.deref();
            if let MLPActivationFn::Relu = activate_fn {
                input_layer = relu(&input_layer);
            };
        }

        match self.output_size.2 {
            MLPActivationFn::Identity => {
                input_layer.dot(self.output_weight.deref()) + self.output_bias.deref()
            }
            MLPActivationFn::Relu => {
                relu(&(input_layer.dot(self.output_weight.deref()) + self.output_bias.deref()))
            }
        }
    }

    pub fn backward<F, ReprI, ReprL, ReprG>(
        &mut self,
        mlp_forward: &MLPForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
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

        let mut loss_gradient = match self.loss_fn {
            MLPLossFn::MAE => mae_backward(label, output_layer, gradient)?,
            MLPLossFn::MSE => mse_backward(label, output_layer, gradient)?,
        };

        if let MLPActivationFn::Relu = &mut self.output_size.2 {
            loss_gradient = relu_backward(output_layer, &loss_gradient);
        }

        // OUTPUT
        if self.output_bias.shape() == loss_gradient.shape() {
            self.output_bias.optim(&loss_gradient);
        } else {
            self.output_bias
                .optim(&loss_gradient.sum_axis(Axis(0)).view().insert_axis(Axis(0)));
        };

        let mut hidden_gradient = loss_gradient.dot(&self.output_weight.t());
        self.output_weight
            .optim(&hidden_layer.last().unwrap().t().dot(&loss_gradient));

        // HIDDEN
        for (i, (hidden_weight, hidden_bias)) in self
            .hidden_weights
            .iter_mut()
            .zip(self.hidden_bias.iter_mut())
            .enumerate()
            .rev()
        {
            // ACITIVATION
            if let MLPActivationFn::Relu = &mut self.hidden_size[i].2 {
                hidden_gradient = relu_backward(&hidden_layer[i], &hidden_gradient);
            }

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
                hidden_layer.get(i - 1).unwrap()
            } else {
                input_layer
            };

            let save = hidden_gradient.dot(&hidden_weight.t());
            hidden_weight.optim(&input.t().dot(&hidden_gradient));
            hidden_gradient = save;
        }

        // INPUT
        if let MLPActivationFn::Relu = &mut self.input_size.2 {
            hidden_gradient = relu_backward(input_layer, &hidden_gradient);
        }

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

    pub fn forward<F, ReprI, ReprL>(
        &self,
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
        if let MLPActivationFn::Relu = &self.input_size.2 {
            input_layer = relu(&input_layer);
        }

        let mut hidden_layer = Vec::<Array2<F>>::with_capacity(self.hidden_size.len());
        self.hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .enumerate()
            .for_each(|(i, (weight, bias))| {
                let hidden = if i == 0 {
                    &input_layer
                } else {
                    hidden_layer.get(i - 1).unwrap()
                };

                let mut out = hidden.dot(weight.deref()) + bias.deref();
                if let MLPActivationFn::Relu = &self.hidden_size[i].2 {
                    out = relu(&out);
                }
                hidden_layer.push(out);
            });

        let mut output_layer =
            hidden_layer.last().unwrap().dot(self.output_weight.deref()) + self.output_bias.deref();

        if let MLPActivationFn::Relu = &self.output_size.2 {
            output_layer = relu(&output_layer);
        }

        let loss = match self.loss_fn {
            MLPLossFn::MAE => mae(label, &output_layer)?,
            MLPLossFn::MSE => mse(label, &output_layer)?,
        };

        Ok(MLPForwardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss,
        })
    }
}
