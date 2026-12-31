use std::ops::{Add, Deref, Mul};

use ndarray::{Array2, ArrayBase, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::rngs::SmallRng,
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::{Float, FromPrimitive};

use crate::{OptimizerInit, TolenarErr, WeightInit, gelu_with_erf_cache};

pub struct CrossChannelSubLayer<Optim, F> {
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

    // CACHE
    erf_cache: Option<Array2<F>>,
}

impl<Optim, F> CrossChannelSubLayer<Optim, F> {
    pub fn new<WInit, OptimInit>(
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
            erf_cache: None,
        };

        Ok(sub_layer)
    }

    pub fn forward<ReprI>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
    ) -> Result<Array2<F>, TolenarErr>
    where
        F: Float + FromPrimitive,
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        for<'a> &'a ArrayBase<ReprI, Dim<[usize; 2]>, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a Array2<F>, Output = Array2<F>>
            + Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Dot<Array2<F>, Output = Array2<F>>,
    {
        let affine_1 = input.mul(&self.affine_1_alpha) + self.affine_1_beta.deref();
        let linear_1 = affine_1.dot(&self.weight_1) + self.bias_1.deref();
        let (gelu, erf_cache) = gelu_with_erf_cache(&linear_1)?;
        self.erf_cache = Some(erf_cache);
        let linear_2 = gelu.dot(&self.weight_2) + self.bias_2.deref();
        let affine_2 = linear_2 * self.affine_2_alpha.deref() + self.affine_2_beta.deref();

        Ok(affine_2 + input)
    }
}
