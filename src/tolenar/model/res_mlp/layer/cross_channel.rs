use std::ops::{Add, Deref, Mul};

use ndarray::{Array2, ArrayBase, ArrayRef2, Axis, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::rngs::SmallRng,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::{Float, FromPrimitive};

use crate::{
    CrossChannelForwardOutput, FloatPI, Optimizer, OptimizerInit, TolenarErr, WeightInit,
    gelu_backward_with_erf_cache, gelu_with_erf_cache,
};

pub struct CrossChannelSubLayer<Optim> {
    // AFFINE LAYER 1.
    pub affine_1_alpha: Optim,
    pub affine_1_beta: Optim,

    // AFFINE LAYER 2
    pub affine_2_alpha: Optim,
    pub affine_2_beta: Optim,

    // LINEAR 1
    pub weight_1: Optim,
    pub bias_1: Optim,

    // LINEAR 2
    pub weight_2: Optim,
    pub bias_2: Optim,
}

impl<Optim> CrossChannelSubLayer<Optim> {
    pub fn new<F, WInit, OptimInit>(
        dimension: usize,
        weight_init: &WInit,
        optimizer_init: &OptimInit,
        rng: &mut SmallRng,
    ) -> Result<Self, TolenarErr>
    where
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
        F: Float,
        StandardNormal: Distribution<F>,
        WInit: WeightInit<F>,
    {
        // AFFINE 1
        let affine_1_alpha = optimizer_init.new_optim(Array2::ones([1, dimension]));
        let affine_1_beta = optimizer_init.new_optim(Array2::zeros([1, dimension]));

        // LINEAR 1
        let mean = weight_init.mean()?;
        let std_dev = weight_init.std_dev(dimension, dimension * 4)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight_1 = optimizer_init.new_optim(Array2::random_using(
            [dimension, dimension * 4],
            normal,
            rng,
        ));

        let bias_1 = optimizer_init.new_optim(Array2::zeros([1, dimension * 4]));

        // LINEAR 2
        let std_dev = weight_init.std_dev(dimension * 4, dimension)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight_2 = optimizer_init.new_optim(Array2::random_using(
            [dimension * 4, dimension],
            normal,
            rng,
        ));

        let bias_2 = optimizer_init.new_optim(Array2::zeros([1, dimension]));

        // AFFINE 2
        let affine_2_alpha = optimizer_init.new_optim(Array2::ones([1, dimension]));
        let affine_2_beta = optimizer_init.new_optim(Array2::zeros([1, dimension]));

        let sub_layer = Self {
            affine_1_alpha,
            affine_1_beta,
            affine_2_alpha,
            affine_2_beta,
            weight_1,
            bias_1,
            weight_2,
            bias_2,
        };

        Ok(sub_layer)
    }

    pub fn forward<F, ReprI>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
    ) -> Result<CrossChannelForwardOutput<F>, TolenarErr>
    where
        F: Float + FromPrimitive,
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        for<'a> &'a ArrayBase<ReprI, Dim<[usize; 2]>, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a Array2<F>, Output = Array2<F>>
            + Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Dot<Array2<F>, Output = Array2<F>>,
        for<'a> &'a Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>,
    {
        let affine_1 = input.mul(&self.affine_1_alpha) + self.affine_1_beta.deref();

        let linear_1 = affine_1.dot(&self.weight_1) + self.bias_1.deref();

        let (gelu, erf_cache) = gelu_with_erf_cache(&linear_1)?;

        let linear_2 = gelu.dot(&self.weight_2) + self.bias_2.deref();

        let affine_2 = &linear_2 * self.affine_2_alpha.deref() + self.affine_2_beta.deref();

        let output = &affine_2 + input;

        let output = CrossChannelForwardOutput {
            affine_1_out: affine_1,
            affine_2_out: affine_2,
            gelu: (gelu, erf_cache),
            linear_1_out: linear_1,
            linear_2_out: linear_2,
            output,
        };

        Ok(output)
    }

    pub fn backward<F, ReprI, ReprG>(
        &mut self,
        cross_channel_forward_output: CrossChannelForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<Array2<F>, TolenarErr>
    where
        F: Float + 'static + FromPrimitive + FloatPI,
        Optim: Optimizer<Array2<F>>
            + Optimizer<ArrayBase<ReprG, Dim<[usize; 2]>, F>>
            + Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        ReprG: RawData<Elem = F>,
        ArrayBase<ReprG, Dim<[usize; 2]>, F>: Deref<Target = ArrayRef2<F>>,
        for<'a> &'a Array2<F>: Mul<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Mul<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Mul<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Add<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>,
    {
        let CrossChannelForwardOutput {
            affine_1_out,
            linear_1_out,
            gelu: (gelu, erf_cache),
            linear_2_out,
            affine_2_out,
            output,
        } = cross_channel_forward_output;
        drop(output);
        drop(affine_2_out);

        // AFFINE 2
        let linear_2_gradient = self.affine_2_alpha.deref() * gradient;

        let alpha_gradient = linear_2_out * gradient;
        if self.affine_2_alpha.shape() == alpha_gradient.shape() {
            self.affine_2_alpha.optim(&alpha_gradient);
        } else {
            self.affine_2_alpha
                .optim(&alpha_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        if self.affine_2_beta.shape() == gradient.shape() {
            self.affine_2_beta.optim(gradient);
        } else {
            self.affine_2_beta
                .optim(&gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        drop(alpha_gradient);

        // LINEAR 2
        let gelu_gradient = linear_2_gradient.dot(&self.weight_2.t());

        self.weight_2.optim(&gelu.t().dot(&linear_2_gradient));
        if self.bias_2.shape() == linear_2_gradient.shape() {
            self.bias_2.optim(&linear_2_gradient);
        } else {
            self.bias_2
                .optim(&linear_2_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        drop(gelu);
        drop(linear_2_gradient);

        // GELU
        let linear_1_gradient =
            gelu_backward_with_erf_cache(&linear_1_out, &erf_cache, &gelu_gradient)?;
        drop(linear_1_out);
        drop(erf_cache);
        drop(gelu_gradient);

        //  LINEAR 1
        let affine_1_gradient = linear_1_gradient.dot(&self.weight_1.t());
        self.weight_1
            .optim(&affine_1_out.t().dot(&linear_1_gradient));
        if self.bias_1.shape() == linear_1_gradient.shape() {
            self.bias_1.optim(&linear_1_gradient);
        } else {
            self.bias_1
                .optim(&linear_1_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        drop(linear_1_gradient);
        drop(affine_1_out);

        //  AFFINE 1
        let input_gradient = (self.affine_1_alpha.deref() * &affine_1_gradient) + gradient;

        if self.affine_1_beta.shape() == affine_1_gradient.shape() {
            self.affine_1_beta.optim(&affine_1_gradient);
        } else {
            self.affine_1_beta
                .optim(&affine_1_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        let alpha_gradient = affine_1_gradient * input;
        if self.affine_1_alpha.shape() == alpha_gradient.shape() {
            self.affine_1_alpha.optim(&alpha_gradient);
        } else {
            self.affine_1_alpha
                .optim(&alpha_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        Ok(input_gradient)
    }
}
