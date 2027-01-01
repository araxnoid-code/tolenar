use std::ops::{Add, Deref, Mul};

use crate::{CrossChannelSubLayer, CrossPatchSubLayer, OptimizerInit, TolenarErr, WeightInit};
use ndarray::{Array2, ArrayBase, Dim, OwnedRepr, RawData, linalg::Dot};
use ndarray_rand::{
    rand::rngs::SmallRng,
    rand_distr::{Distribution, StandardNormal},
};
use num_traits::{Float, FromPrimitive};
pub struct ResMlpLayer<Optim> {
    pub cross_patch: CrossPatchSubLayer<Optim>,
    pub cross_channel: CrossChannelSubLayer<Optim>,
}

impl<Optim> ResMlpLayer<Optim> {
    pub fn new<F, WInit, OptimInit>(
        dimension: usize,
        total_patch: usize,
        weight_init: &WInit,
        optimizer_init: &OptimInit,
        rng: &mut SmallRng,
    ) -> Result<ResMlpLayer<Optim>, TolenarErr>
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

    pub fn forward<F, ReprI>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
    ) -> Result<ArrayBase<OwnedRepr<F>, Dim<[usize; 2]>, F>, TolenarErr>
    where
        F: Float + FromPrimitive + 'static,
        Optim: Deref<Target = Array2<F>>,
        ReprI: RawData<Elem = F>,
        for<'a> &'a ArrayBase<ReprI, Dim<[usize; 2]>, F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        for<'a> Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>
            + Add<&'a Array2<F>, Output = Array2<F>>
            + Dot<Array2<F>, Output = Array2<F>>,
        for<'a> &'a Array2<F>: Add<&'a ArrayBase<ReprI, Dim<[usize; 2]>, F>, Output = Array2<F>>,
    {
        let cross_patch = self.cross_patch.forward(input);

        let cross_channel = self
            .cross_channel
            .forward::<F, OwnedRepr<F>>(&cross_patch.output)?;

        panic!()
        // Ok(cross_channel)
    }
}
