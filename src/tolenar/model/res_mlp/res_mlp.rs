use std::{fmt::Display, ops::Deref};

use crate::{OptimizerInit, ResMlpLayer, TolenarErr, WeightInit};
use ndarray::{Array2, Array3, ArrayBase, Dim, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::Float;

pub struct ResMlp<F, Optim> {
    pub weight: Optim,
    pub bias: Optim,
    pub layers: Vec<ResMlpLayer<F, Optim>>,
}

impl<F, Optim> ResMlp<F, Optim> {
    pub fn new<WInit, OptimInit>(
        in_features: usize,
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
        let mut rng = SmallRng::seed_from_u64(seed);
        let mean = weight_init.mean()?;
        let std_dev = weight_init.std_dev(in_features, dimension)?;
        let normal = Normal::new(mean, std_dev).map_err(|err| {
            TolenarErr::NDArrayNormalErr(
                String::from("MLP::new. External Library (ndarray_rand) err"),
                err,
            )
        })?;

        let weight = optimizer_init.new_optim(Array2::random_using(
            [in_features, dimension],
            normal,
            &mut rng,
        ));
        let bias = optimizer_init.new_optim(Array2::zeros([1, dimension]));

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
            weight,
            bias,
            layers,
        })
    }

    pub fn forward<ReprI>(&self, input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>)
    where
        F: Display,
        ReprI: RawData<Elem = F>,
        Optim: Deref<Target = Array2<F>>,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let embedding = input.dot(&self.weight);
        println!("{}", embedding);
    }
}
