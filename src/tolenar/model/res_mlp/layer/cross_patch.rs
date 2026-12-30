use std::ops::{Add, Deref, Mul};

use ndarray::{Array2, ArrayBase, ArrayView2, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::rngs::SmallRng,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

use crate::{OptimizerInit, TolenarErr, WeightInit};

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
        let affine_1_beta = optimizer_init.new_optim(Array2::ones([1, dimension]));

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
        let affine_2_beta = optimizer_init.new_optim(Array2::ones([1, dimension]));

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

    pub fn forward<F, ReprI>(&self, input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        F: Float + 'static,
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        for<'a> &'a ArrayBase<ReprI, Dim<[usize; 2]>, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        Array2<F>: Dot<Array2<F>>,
        for<'a> ArrayView2<'a, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Add<&'a Array2<F>, Output = Array2<F>>,
    {
        let affine_1 = input * self.affine_1_alpha.deref() + self.affine_1_beta.deref();
        let linear = affine_1.t().dot(self.weight.deref()) + self.bias.deref();
        let affine_2 = linear.t() * self.affine_2_alpha.deref() + self.affine_2_beta.deref();
        let residual = affine_2.add(input);

        residual
    }
}
