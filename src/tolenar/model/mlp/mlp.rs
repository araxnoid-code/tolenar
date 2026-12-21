use std::{
    array,
    ops::{AddAssign, Mul, Sub},
};

use ndarray::{
    Array, Array2, ArrayBase, ArrayView2, Axis, Data, Dim, Dimension, OwnedRepr, RawData,
    linalg::Dot,
};
use ndarray_rand::{
    RandomExt,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{MLPFowardOutput, MLPLossFn, TolenarErr, mae, mae_backward, mse, mse_backward};

pub struct MLP<F, const N: usize> {
    // INPUT
    pub input_size: (usize, usize),
    pub hidden_size: [(usize, usize); N],
    pub output_size: (usize, usize),

    // CONF
    pub loss_fn: MLPLossFn,

    // WEIGHT
    pub input_weight: Array2<F>,
    pub input_bias: Array2<F>,
    pub hidden_weights: [Array2<F>; N],
    pub hidden_bias: [Array2<F>; N],
    pub output_weight: Array2<F>,
    pub output_bias: Array2<F>,
}

impl<F, const N: usize> MLP<F, N> {
    pub fn new(
        input_size: (usize, usize),
        hidden_size: [(usize, usize); N],
        output_size: (usize, usize),
        loss_fn: MLPLossFn,
    ) -> MLP<F, N>
    where
        F: Float,
        StandardNormal: Distribution<F>,
    {
        let std_dev = ((F::one() + F::one()) / F::from(input_size.1).unwrap()).sqrt();
        let input_weight = Array2::random(
            (input_size.0, input_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        );
        let input_bias = Array2::<F>::zeros([1, input_size.1]);

        let std_dev = ((F::one() + F::one()) / F::from(output_size.1).unwrap()).sqrt();
        let output_weight = Array2::random(
            (output_size.0, output_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        );
        let output_bias = Array2::<F>::zeros([1, output_size.1]);

        let hidden_weights: [Array2<F>; N] = array::from_fn(|i| {
            let size = hidden_size[i];
            let std_dev = ((F::one() + F::one()) / F::from(size.1).unwrap()).sqrt();
            Array2::random((size.0, size.1), Normal::new(F::zero(), std_dev).unwrap())
        });
        let hidden_bias: [Array2<F>; N] = array::from_fn(|i| {
            let size = hidden_size[i];
            Array2::<F>::zeros([1, size.1])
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

    pub fn predict<Repr>(&self, input: &ArrayBase<Repr, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        Dim<[usize; 2]>: Dimension,
        Repr: RawData<Elem = F>,
        F: Clone + Float + 'static,
        ArrayBase<Repr, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let mut input_layer = input.dot(&self.input_weight) + &self.input_bias;
        for (weight, bias) in self.hidden_weights.iter().zip(self.hidden_bias.iter()) {
            input_layer = input_layer.dot(weight) + bias;
        }

        input_layer.dot(&self.output_weight) + &self.output_bias
    }

    pub fn backward<ReprI, ReprL, ReprG>(
        &mut self,
        mlp_forward: &MLPFowardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<(), TolenarErr>
    where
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
        let MLPFowardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss: _loss,
        } = mlp_forward;

        let loss_gradient = match self.loss_fn {
            MLPLossFn::MAE => mae_backward(label, output_layer, gradient)?,
            MLPLossFn::MSE => mse_backward(label, output_layer, gradient)?,
        };

        // OUTPUT
        if self.output_bias.shape() == loss_gradient.shape() {
            self.output_bias.add_assign(&loss_gradient);
        } else {
            self.output_bias
                .add_assign(&loss_gradient.sum_axis(Axis(0)).view().insert_axis(Axis(0)));
        };

        let mut hidden_gradient = loss_gradient.dot(&self.output_weight.t());
        self.output_weight
            .add_assign(&hidden_layer.last().unwrap().t().dot(&loss_gradient));

        // HIDDEN
        for ((i, hidden_weight), hidden_bias) in self
            .hidden_weights
            .iter_mut()
            .enumerate()
            .zip(self.hidden_bias.iter_mut())
            .rev()
        {
            if hidden_bias.shape() == hidden_gradient.shape() {
                hidden_bias.add_assign(&hidden_gradient);
            } else {
                hidden_bias.add_assign(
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
            hidden_weight.add_assign(&input.t().dot(&hidden_gradient));
            hidden_gradient = save;
        }

        // INPUT
        if self.input_bias.shape() == hidden_gradient.shape() {
            self.input_bias.add_assign(&hidden_gradient);
        } else {
            self.input_bias.add_assign(
                &hidden_gradient
                    .sum_axis(Axis(0))
                    .view()
                    .insert_axis(Axis(0)),
            );
        }
        self.input_weight
            .add_assign(&input.t().dot(&hidden_gradient));

        Ok(())
    }

    pub fn forward<ReprI, ReprL>(
        &self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<MLPFowardOutput<F>, TolenarErr>
    where
        for<'a> &'a F: Sub<&'a F, Output = F>,
        Dim<[usize; 2]>: Dimension,
        ReprI: RawData<Elem = F> + Data,
        ReprL: RawData<Elem = F> + Data,
        F: Clone + Float + 'static,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let input_layer = input.dot(&self.input_weight) + &self.input_bias;

        let mut hidden: Option<ArrayBase<OwnedRepr<F>, Dim<[usize; 2]>, F>> = None;
        let hidden_layer = self
            .hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .map(|(weight, bias)| {
                if let Some(hidden) = hidden.as_mut() {
                    *hidden = hidden.dot(weight) + bias;
                    hidden.clone()
                } else {
                    let out = input_layer.dot(weight) + bias;
                    hidden = Some(out.clone());
                    out
                }
            })
            .collect::<Vec<Array2<F>>>();

        let output_layer =
            hidden_layer.last().unwrap().dot(&self.output_weight) + &self.output_bias;

        let loss = match self.loss_fn {
            MLPLossFn::MAE => mae(label, &output_layer)?,
            MLPLossFn::MSE => mse(label, &output_layer)?,
        };

        Ok(MLPFowardOutput {
            input_layer,
            hidden_layer,
            output_layer,
            loss,
        })
    }
}
