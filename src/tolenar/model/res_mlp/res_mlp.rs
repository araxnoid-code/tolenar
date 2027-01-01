use crate::{
    FloatPI, LossFnBackward, LossFnForward, LossFnState, Optimizer, OptimizerInit,
    ResMLPForwardOutput, ResMLPLayerForwardOutput, ResMlpLayer, TolenarErr, WeightInit,
};
use ndarray::{
    Array2, ArrayBase, ArrayRef2, ArrayView2, Axis, Dim, OwnedRepr, RawData, ScalarOperand,
    ViewRepr, linalg::Dot,
};
use ndarray_rand::{
    RandomExt,
    rand::{SeedableRng, rngs::SmallRng},
    rand_distr::{Distribution, Normal, StandardNormal},
};
use num_traits::{Float, FromPrimitive};
use std::{
    fmt::Display,
    ops::{Deref, Mul},
};

pub struct ResMlp<Optim, LossFn> {
    // HEADER
    pub total_patch: usize,
    pub dimension: usize,

    // LINEAR 1
    pub weight_1: Optim,
    pub bias_1: Optim,

    // LINEAR 2
    pub weight_2: Optim,
    pub bias_2: Optim,

    // LAYERS
    pub layers: Vec<ResMlpLayer<Optim>>,

    // LossFn
    pub loss_fn: LossFn,
}

impl<Optim, LossFn> ResMlp<Optim, LossFn> {
    pub fn new<F, WInit, OptimInit>(
        in_features: usize,
        out_features: usize,
        total_patch: usize,
        dimension: usize,
        weight_init: WInit,
        loss_fn: LossFn,
        optimizer_init: OptimInit,
        layer_len: usize,
        seed: u64,
    ) -> Result<Self, TolenarErr>
    where
        LossFn: LossFnState<Array2<F>>,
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
            total_patch,
            dimension,
            weight_1,
            bias_1,
            weight_2,
            bias_2,
            layers,
            loss_fn,
        })
    }

    pub fn forward<F, ReprI, ReprL>(
        &mut self,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
    ) -> Result<ResMLPForwardOutput<F>, TolenarErr>
    where
        F: Float + Display + FromPrimitive + 'static,
        ReprI: RawData<Elem = F>,
        ReprL: RawData<Elem = F>,
        Optim: Deref<Target = Array2<F>>,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
        Optim: Deref<Target = Array2<F>>,
        for<'a> &'a Array2<F>: Mul<&'a Array2<F>, Output = Array2<F>>,
        LossFn: LossFnForward<ArrayBase<ReprL, Dim<[usize; 2]>, F>, Array2<F>, Output = F>,
    {
        // EMBEDDING
        let embedding = input.dot(&self.weight_1) + self.bias_1.deref();

        // LAYER
        let mut hidden_layer: Vec<Option<ResMLPLayerForwardOutput<F>>> =
            Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            let output = if let Some(input) = hidden_layer.last() {
                let input = &input.as_ref()
                    .ok_or(TolenarErr::Model(String::from(
                        "ResMLP::forward. hidden layer Failed to access previous hidden layer output",
                    )))?
                    .cross_channel_forward_output
                    .output;

                layer.forward(&input)?
            } else {
                layer.forward(&embedding)?
            };
            hidden_layer.push(Some(output));
        }

        // AVG POOL
        let layer_output = &hidden_layer
            .last()
            .ok_or(TolenarErr::Model(String::from(
                "ResMLP::forward. ResMLP layer has no output",
            )))?
            .as_ref()
            .ok_or(TolenarErr::Model(String::from(
                "ResMLP::forward. the last hidden layer has a value of None",
            )))?
            .cross_channel_forward_output
            .output;

        let pooling = layer_output
            .mean_axis(Axis(0))
            .ok_or(TolenarErr::Model(format!(
                "ResMLP::forward. failed to axis 0 avarage pooling on input of shape {:?}",
                layer_output.shape()
            )))?
            .insert_axis(Axis(0));

        let output_layer = pooling.dot(self.weight_2.deref()) + self.bias_2.deref();

        let loss = self.loss_fn.forward(label, &output_layer)?;

        let output = ResMLPForwardOutput {
            loss,
            embedding,
            hidden_layer,
            pooling,
            output_layer,
        };

        Ok(output)
    }

    pub fn backward<F, ReprI, ReprL, ReprG>(
        &mut self,
        res_mlp_forward_output: ResMLPForwardOutput<F>,
        input: &ArrayBase<ReprI, Dim<[usize; 2]>, F>,
        label: &ArrayBase<ReprL, Dim<[usize; 2]>, F>,
        gradient: &ArrayBase<ReprG, Dim<[usize; 2]>, F>,
    ) -> Result<(), TolenarErr>
    where
        F: Float + Display + FromPrimitive + ScalarOperand + FloatPI + 'static,
        ReprI: RawData<Elem = F>,
        ReprL: RawData<Elem = F>,
        ReprG: RawData<Elem = F>,
        ArrayBase<ReprI, Dim<[usize; 2]>, F>: Deref<Target = ArrayRef2<F>>,
        for<'a> Optim:
            Deref<Target = Array2<F>> + Optimizer<Array2<F>> + Optimizer<ArrayView2<'a, F>>,
        LossFn: LossFnBackward<
                ArrayBase<ReprL, Dim<[usize; 2]>, F>,
                Array2<F>,
                ArrayBase<ReprG, Dim<[usize; 2]>, F>,
                Output = Array2<F>,
            >,
    {
        let ResMLPForwardOutput {
            loss: _loss,
            embedding,
            mut hidden_layer,
            pooling,
            output_layer,
        } = res_mlp_forward_output;

        // OUTPUT LAYER
        let gradient = self.loss_fn.backward(label, &output_layer, gradient)?;

        let pooling_gradient = gradient.dot(&self.weight_2.t());

        if self.bias_2.shape() == gradient.shape() {
            self.bias_2.optim(&gradient);
        } else {
            self.bias_2
                .optim(&gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }
        self.weight_2.optim(&pooling.t().dot(&gradient));
        drop(gradient);

        let total_patch_recip = F::from(self.total_patch)
            .ok_or(TolenarErr::Model(String::from(
                "ResMLP::backward. failed to cast total_patch (usize) to F",
            )))?
            .recip();

        let hidden_grad = &pooling_gradient * total_patch_recip;
        let hidden_gradient = hidden_grad
            .broadcast([self.total_patch, self.dimension])
            .ok_or(
                TolenarErr::Model(
                    format!("ResMLP::backward. failed to broadcast the gradient (pooling gradient) {:?} becomes {:?}", pooling_gradient.shape(), [self.total_patch, self.dimension]),
                )
            )?;
        drop(pooling_gradient);

        let mut iteration_grad: Option<Array2<F>> = None;
        for (i, layer) in self.layers.iter_mut().enumerate().rev() {
            let layer_forward_output = hidden_layer
                .get_mut(i)
                .ok_or(TolenarErr::Model(format!(
                    "ResMLP::backward. invalid index {i} for accessing ResMLPLayerForwardOutput",
                )))?
                .take()
                .ok_or(TolenarErr::Model(format!(
                    "ResMLP::backward. ResMLPLayerForwardOutput at index {i} is None"
                )))?;

            let input = if i == 0 {
                &embedding
            } else {
                &hidden_layer
                    .get(i - 1)
                    .ok_or(TolenarErr::Model(format!(
                        "ResMLP::backward. hidden layer ({i}) accesses invalid index ({}). access the previous output layer",
                        i - 1
                    )))?.as_ref()
                    .ok_or(TolenarErr::Model(format!(
                        "ResMLP::backward. hidden layer ({i}) finds None in layer ({}). access the previous output layer",
                        i - 1
                    )))?
                    .cross_channel_forward_output
                    .output
            };

            let grad = if let Some(iter_grad) = iteration_grad {
                layer.backward::<_, _, OwnedRepr<F>>(&layer_forward_output, input, &iter_grad)?
            } else {
                layer.backward::<_, _, ViewRepr<&F>>(
                    &layer_forward_output,
                    input,
                    &hidden_gradient,
                )?
            };

            iteration_grad = Some(grad);
        }

        // EMBBEDDING
        let gradient = &iteration_grad.ok_or(TolenarErr::Model(String::from(
            "ResMLP::backward. can't continue gradient, hidden layer is empty.",
        )))?;
        if self.bias_1.shape() == gradient.shape() {
            self.bias_1.optim(gradient);
        } else {
            self.bias_1
                .optim(&gradient.sum_axis(Axis(0)).insert_axis(Axis(0)));
        }

        self.weight_1.optim(&input.t().dot(gradient));

        Ok(())
    }
}
