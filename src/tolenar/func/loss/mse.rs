use std::ops::{Add, Mul, Sub};

use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, OwnedRepr, RawData, Zip};
use num_traits::Float;

use crate::TolenarErr;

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
        / F::from(pred.len()).ok_or(TolenarErr::Loss(String::from("mse. failed to cast")))?)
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
        .ok_or(TolenarErr::Loss(String::from("mse. failed to cast")))?
        .recip();

    Ok(Zip::from(label)
        .and(pred)
        .and(gradient)
        .map_collect(|label, pred, grad| {
            let sub = label - pred;
            (-(sub + sub)) * n_recip * grad
        }))
}
