use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, RawData};
use num_traits::Float;

use crate::{LossFnBackward, LossFnForward, LossFnState, TolenarErr, mae, mae_backward};

pub struct MAELoss;

impl<ReprL, ReprP, D, F> LossFnForward<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>>
    for MAELoss
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type Output = F;

    fn forward(
        &mut self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mae(label, pred)
    }
}

impl<ReprL, ReprP, ReprG, D, F>
    LossFnBackward<
        ArrayBase<ReprL, Dim<D>, F>,
        ArrayBase<ReprP, Dim<D>, F>,
        ArrayBase<ReprG, Dim<D>, F>,
    > for MAELoss
where
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    F: Float,
    Dim<D>: Dimension,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type Output = Array<F, Dim<D>>;

    fn backward(
        &self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
        gradient: &ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mae_backward(label, pred, gradient)
    }
}

impl<S> LossFnState<S> for MAELoss {}
