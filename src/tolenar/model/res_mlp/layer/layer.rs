use crate::{CrossChannelSubLayer, CrossPatchSubLayer, OptimizerInit, TolenarErr, WeightInit};
use ndarray::Array2;
use ndarray_rand::{
    rand::rngs::SmallRng,
    rand_distr::{Distribution, StandardNormal},
};
use num_traits::Float;
pub struct ResMlpLayer<F, Optim> {
    pub cross_patch: CrossPatchSubLayer<Optim>,
    pub cross_channel: CrossChannelSubLayer<Optim, F>,
}

impl<F, Optim> ResMlpLayer<F, Optim> {
    pub fn new<WInit, OptimInit>(
        dimension: usize,
        total_patch: usize,
        weight_init: &WInit,
        optimizer_init: &OptimInit,
        rng: &mut SmallRng,
    ) -> Result<ResMlpLayer<F, Optim>, TolenarErr>
    where
        F: Float,
        StandardNormal: Distribution<F>,
        WInit: WeightInit<F>,
        OptimInit: OptimizerInit<Array2<F>, F, Optim = Optim>,
    {
        let cross_patch =
            CrossPatchSubLayer::new(dimension, total_patch, weight_init, optimizer_init, rng)?;
        let cross_channel = CrossChannelSubLayer::new(dimension, weight_init, optimizer_init, rng)?;

        Ok(Self {
            cross_patch,
            cross_channel,
        })
    }
}
