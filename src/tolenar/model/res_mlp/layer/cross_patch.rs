use std::ops::{Add, Deref, Mul};

use ndarray::{Array2, ArrayBase, ArrayRef2, ArrayView2, Axis, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::rngs::SmallRng,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{CrossPatchForwardOutput, Optimizer, OptimizerInit, TolenarErr, WeightInit};

pub struct CrossPatchSubLayer<Optim> {
    // AFFINE LAYER 1.
    pub affine_1_alpha: Optim,
    pub affine_1_beta: Optim,

    // AFFINE LAYER 2
    pub affine_2_alpha: Optim,
    pub affine_2_beta: Optim,

    // LINEAR
    pub weight: Optim,
    pub bias: Optim,
}

impl<Optim> CrossPatchSubLayer<Optim> {
    pub fn new<F, WInit, OptimInit>(
        dimension: usize,
        total_patch: usize,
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

        // LINEAR
        let mean = weight_init.mean()?;
        let std_dev = weight_init.std_dev(total_patch, total_patch)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight = optimizer_init.new_optim(Array2::random_using(
            [total_patch, total_patch],
            normal,
            rng,
        ));

        let bias = optimizer_init.new_optim(Array2::zeros([1, total_patch]));

        // AFFINE 2
        let affine_2_alpha = optimizer_init.new_optim(Array2::ones([1, dimension]));
        let affine_2_beta = optimizer_init.new_optim(Array2::zeros([1, dimension]));

        let sub_layer = Self {
            affine_1_alpha,
            affine_1_beta,
            affine_2_alpha,
            affine_2_beta,
            weight,
            bias,
        };

        Ok(sub_layer)
    }

    pub fn forward<F, ReprI>(
        &self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
    ) -> CrossPatchForwardOutput<F>
    where
        F: Float + 'static,
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        for<'a> &'a ArrayBase<ReprI, Dim<[usize; 2]>, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> &'a ArrayView2<'a, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Add<&'a Array2<F>, Output = Array2<F>>,
        for<'a> &'a Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>,
    {
        let affine_1 = input * self.affine_1_alpha.deref() + self.affine_1_beta.deref();
        let linear = affine_1.t().dot(self.weight.deref()) + self.bias.deref();
        let affine_2 = linear.t().mul(self.affine_2_alpha.deref()) + self.affine_2_beta.deref();
        let residual = (&affine_2).add(input);

        let output = CrossPatchForwardOutput {
            affine_1_out: affine_1,
            affine_2_out: affine_2,
            linear,
            output: residual,
        };

        output
    }

    pub fn backward<F, ReprI, ReprG>(
        &mut self,
        cross_patch_forward_output: CrossPatchForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Array2<F>
    where
        F: Float + 'static,
        ReprI: RawData<Elem = F>,
        ReprG: RawData<Elem = F>,
        ArrayBase<ReprG, Dim<[usize; 2]>, F>: Deref<Target = ArrayRef2<F>>,
        for<'a> Optim: Deref<Target = Array2<F>>
            + Optimizer<ArrayBase<ReprG, Dim<[usize; 2]>, F>>
            + Optimizer<ArrayView2<'a, F>>
            + Optimizer<Array2<F>>,
        for<'a> &'a Array2<F>: Mul<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Mul<&'a Array2<F>, Output = Array2<F>>
            + Mul<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>,
        for<'a> ArrayView2<'a, F>: Mul<&'a ArrayBase<ReprG, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Mul<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>,
    {
        let CrossPatchForwardOutput {
            affine_1_out,
            linear,
            affine_2_out,
            output,
        } = cross_patch_forward_output;
        drop(output);
        drop(affine_2_out);

        // AFFINE 2
        let linear_gradient = self.affine_2_alpha.deref() * gradient;

        if self.affine_2_beta.shape() == gradient.shape() {
            self.affine_2_beta.optim(gradient);
        } else {
            self.affine_2_beta
                .optim(&gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        let alpha_gradient = linear.t() * gradient;
        if self.affine_2_alpha.shape() == alpha_gradient.shape() {
            self.affine_2_alpha.optim(&alpha_gradient);
        } else {
            self.affine_2_alpha
                .optim(&alpha_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        drop(alpha_gradient);

        // TRANSPOSE
        let linear_gradient_t = linear_gradient.t();

        // LINEAR
        let affine_1_gradient = linear_gradient_t.dot(&self.weight.t());

        if self.bias.shape() == linear_gradient_t.shape() {
            self.bias.optim(&linear_gradient_t);
        } else {
            self.bias
                .optim(&linear_gradient_t.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        self.weight.optim(&affine_1_out.dot(&linear_gradient_t));
        drop(linear_gradient);

        // TRANSPOSE
        let affine_1_gradient_t = affine_1_gradient.t();

        // AFFINE 1
        let input_gradient = (self.affine_1_alpha.deref() * &affine_1_gradient_t) + gradient;

        if self.affine_1_beta.shape() == affine_1_gradient_t.shape() {
            self.affine_1_beta.optim(&affine_1_gradient_t);
        } else {
            self.affine_1_beta
                .optim(&affine_1_gradient_t.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        let alpha_gradient = affine_1_gradient_t * input;
        if self.affine_1_alpha.shape() == alpha_gradient.shape() {
            self.affine_1_alpha.optim(&alpha_gradient);
        } else {
            self.affine_1_alpha
                .optim(&alpha_gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        input_gradient
    }
}
