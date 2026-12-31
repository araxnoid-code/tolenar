use std::{
    fmt::Display,
    ops::{Deref, Mul},
};

use crate::{OptimizerInit, ResMlpLayer, TolenarErr, WeightInit};
use ndarray::{Array2, ArrayBase, Axis, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::{Float, FromPrimitive};

pub struct ResMlp<F, Optim> {
    pub weight_1: Optim,
    pub bias_1: Optim,
    pub weight_2: Optim,
    pub bias_2: Optim,
    pub layers: Vec<ResMlpLayer<F, Optim>>,
}

impl<F, Optim> ResMlp<F, Optim> {
    pub fn new<WInit, OptimInit>(
        in_features: usize,
        out_features: usize,
        total_patch: usize,
        dimension: usize,
        weight_init: WInit,
        optimizer_init: OptimInit,
        layer_len: usize,
        seed: u64,
    ) -> Result<Self, TolenarErr>
    where
        F: Float,
        StandardNormal: Distribution<F>,
        WInit: WeightInit<F>,
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
    {
        // LINEAR
        // LINEAR 1
        let mut rng = SmallRng::seed_from_u64(seed);
        let mean = weight_init.mean()?;
        let std_dev = weight_init.std_dev(in_features, dimension)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight_1 = optimizer_init.new_optim(Array2::random_using(
            [in_features, dimension],
            normal,
            &mut rng,
        ));
        let bias_1 = optimizer_init.new_optim(Array2::zeros([1, dimension]));

        // LINEAR 2
        let std_dev = weight_init.std_dev(dimension, out_features)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight_2 = optimizer_init.new_optim(Array2::random_using(
            [dimension, out_features],
            normal,
            &mut rng,
        ));
        let bias_2 = optimizer_init.new_optim(Array2::zeros([1, out_features]));

        // LAYERS
        let mut layers = Vec::with_capacity(layer_len);
        for _ in 0..layer_len {
            let layer = ResMlpLayer::new(
                dimension,
                total_patch,
                &weight_init,
                &optimizer_init,
                &mut rng,
            )?;
            layers.push(layer);
        }

        Ok(Self {
            weight_1,
            bias_1,
            weight_2,
            bias_2,
            layers,
        })
    }

    pub fn forward<ReprI>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
    ) -> Result<Array2<F>, TolenarErr>
    where
        F: Float + Display + FromPrimitive + 'static,
        ReprI: RawData<Elem = F>,
        Optim: Deref<Target = Array2<F>>,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
        Optim: Deref<Target = Array2<F>>,
        for<'a> &'a Array2<F>: Mul<&'a Array2<F>, Output = Array2<F>>,
    {
        // EMBEDDING
        let embedding = input.dot(&self.weight_1) + self.bias_1.deref();

        // LAYER
        let mut input = None;

        for layer in &mut self.layers {
            let x = if let Some(input) = &input {
                input
            } else {
                &embedding
            };

            let output = layer.forward(x)?;
            input = Some(output);
        }

        // AVG POOL
        let layer_output = input.ok_or(TolenarErr::Model(String::from(
            "ResMLP::forward. ResMLP layer has no output",
        )))?;

        let pooling = layer_output
            .mean_axis(Axis(0))
            .ok_or(TolenarErr::Model(format!(
                "ResMLP::forward. failed to axis 0 avarage pooling on input of shape {:?}",
                layer_output.shape()
            )))?
            .insert_axis(Axis(0));

        let output = pooling.dot(self.weight_2.deref()) + self.bias_2.deref();

        Ok(output)
    }
}
