use std::ops::Sub;

use ndarray::{Array, Array2, ArrayBase, Dim, Dimension, IntoNdProducer, RawData, Zip};
use num_traits::Float;

/// # MAE (Mean Absolute Error)
/// ``` md
/// mae(pred, label) = 1/n sum(|label - pred|)
/// ```
pub fn mae<'a, ReprL, ReprI, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprI, Dim<D>, F>,
) -> F
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprI: RawData<Elem = F>,
    &'a ArrayBase<ReprL, Dim<D>, F>:
        Sub<&'a ArrayBase<ReprI, Dim<D>, F>, Output = Array<F, Dim<D>>>,
{
    (label - pred).sum() / F::from(pred.len()).unwrap()
}

/// # MAE (Mean Absolute Error) Backward
/// ``` md
/// d_mae(pred, label)/d_pred = -sign(label - pred)/n
/// ```
pub fn mae_backward<'a, ReprL, ReprI, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprI, Dim<D>, F>,
) where
    ReprL: RawData<Elem = F>,
    ReprI: RawData<Elem = F>,
    F: Float,
    Dim<D>: Dimension,
    &'a ArrayBase<ReprL, Dim<D>, F>: Sub<&'a ArrayBase<ReprI, Dim<D>, F>, Output = Array<F, Dim<D>>>
        + IntoNdProducer<Dim = Dim<D>, Item = F>,
    &'a ArrayBase<ReprI, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = F>,
{
    let n_recip = F::from(pred.len()).unwrap().recip();

    Zip::from(pred).and(label).map_collect(|pred, label| {
        let sub = label - pred;
        if sub.is_zero() {
            sub
        } else {
            -sub.signum() * n_recip
        }
    });
}
