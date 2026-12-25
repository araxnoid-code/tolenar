use crate::{LossFn, TolenarErr};
use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, OwnedRepr, RawData, Zip};
use num_traits::Float;
use std::ops::{Mul, Sub};

/// # MSE (Mean Squared Error)
/// type that implements LossFn. Execute the `mse` function when forward and `mse_backward` when backward
/// formula:
/// ```md
/// # Forward
/// mse(pred, label) = 1/n * sum((label - pred)^2)
///
/// # Backward
/// d_mse(pred, label)/d_pred = -2(label - pred)/n
/// d_L/d_pred = -2(label - pred)/n * gradient
/// ```
pub struct MSE;
impl<ReprL, ReprP, ReprG, F, D>
    LossFn<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>, ArrayBase<ReprG, Dim<D>, F>>
    for MSE
where
    F: Float,
    D:,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a F: Sub<&'a F, Output = F>,
    for<'a> F: Mul<&'a F, Output = F>,
{
    type ForwardOutput = F;
    type BackwardOutput = Array<F, Dim<D>>;

    /// Execute `mse` function
    /// '''md
    /// mse(pred, label) = 1/n * sum((label - pred)^2)
    /// '''
    fn forward<'a>(
        &self,
        label: &'a ArrayBase<ReprL, Dim<D>, F>,
        pred: &'a ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::ForwardOutput, TolenarErr> {
        mse(label, pred)
    }

    /// Execute the `mse_backward` function
    /// '''md
    /// d_mse(pred, label)/d_pred = -2(label - pred)/n
    /// d_L/d_pred = -2(label - pred)/n * gradient
    /// '''
    fn backward<'a>(
        &self,
        label: &'a ArrayBase<ReprL, Dim<D>, F>,
        pred: &'a ArrayBase<ReprP, Dim<D>, F>,
        gradient: &'a ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::BackwardOutput, TolenarErr> {
        mse_backward(label, pred, gradient)
    }
}

/// # MSE (Mean Squared Error)
/// '''md
/// mse(pred, label) = 1/n * sum((label - pred)^2)
/// '''
pub fn mse<'a, ReprL, ReprP, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprP, Dim<D>, F>,
) -> Result<F, TolenarErr>
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a F: Sub<&'a F, Output = F>,
{
    Ok(Zip::from(label)
        .and(pred)
        .map_collect(|label, pred| (label - pred).powi(2))
        .sum()
        / F::from(pred.len()).ok_or(TolenarErr::Loss(String::from(
            "mse. failed to cast usize to F",
        )))?)
}

/// # MSE (Mean Squared Error)
/// '''md
/// d_mse(pred, label)/d_pred = -2(label - pred)/n
/// d_L/d_pred = -2(label - pred)/n * gradient
/// '''
pub fn mse_backward<'a, ReprL, ReprP, ReprG, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprP, Dim<D>, F>,
    gradient: &'a ArrayBase<ReprG, Dim<D>, F>,
) -> Result<ArrayBase<OwnedRepr<F>, Dim<D>, F>, TolenarErr>
where
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    F: Float,
    Dim<D>: Dimension,
    &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a F: Sub<&'a F, Output = F>,
    F: Mul<&'a F, Output = F>,
{
    let n_recip = F::from(pred.len())
        .ok_or(TolenarErr::Loss(String::from(
            "mse. failed to cast usize to F",
        )))?
        .recip();

    Ok(Zip::from(label)
        .and(pred)
        .and(gradient)
        .map_collect(|label, pred, grad| {
            let sub = label - pred;
            (-(sub + sub)) * n_recip * grad
        }))
}
