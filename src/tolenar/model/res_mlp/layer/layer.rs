use std::ops::{Add, Deref, Mul};

use crate::{
    CrossChannelSubLayer, CrossPatchSubLayer, FloatPI, Optimizer, OptimizerInit,
    ResMLPLayerForwardOutput, TolenarErr, WeightInit,
};
use ndarray::{
    Array2, ArrayBase, ArrayRef2, ArrayView2, Data, Dim, OwnedRepr, RawData, linalg::Dot,
};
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
    ) -> Result<ResMLPLayerForwardOutput<F>, TolenarErr>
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

        Ok(ResMLPLayerForwardOutput {
            cross_patch_forward_output: cross_patch,
            cross_channel_forward_output: cross_channel,
        })
    }

    pub fn backward<F, ReprI, ReprG>(
        &mut self,
        res_mlp_layer_forward_output: &ResMLPLayerForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<Array2<F>, TolenarErr>
    where
        ReprI: RawData<Elem = F> + Data,
        ReprG: RawData<Elem = F> + Data,
        F: Float + 'static + FromPrimitive + FloatPI,
        for<'a> Optim: Optimizer<Array2<F>>
            + Optimizer<ArrayBase<ReprG, Dim<[usize; 2]>, F>>
            + Deref<Target = Array2<F>>
            + Optimizer<ArrayView2<'a, F>>,
        Array2<F>: Deref<Target = ArrayRef2<F>>,
        ArrayBase<ReprG, Dim<[usize; 2]>, F>: Deref<Target = ArrayRef2<F>>,
    {
        let ResMLPLayerForwardOutput {
            cross_patch_forward_output,
            cross_channel_forward_output,
        } = res_mlp_layer_forward_output;

        let gradient = self.cross_channel.backward(
            cross_channel_forward_output,
            &cross_patch_forward_output.output,
            gradient,
        )?;

        let gradient = self.cross_patch.backward::<_, _, OwnedRepr<F>>(
            cross_patch_forward_output,
            input,
            &gradient,
        );

        Ok(gradient)
    }
}
