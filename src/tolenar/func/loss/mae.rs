use std::ops::Sub;

use ndarray::{Array, Array2, ArrayBase, Dim, Dimension, IntoNdProducer, RawData, Zip};
use num_traits::Float;

/// # MAE (Mean Absolute Error)
/// ``` md
/// mae(i, l) = 1/n sum(|i - l|)
/// ```
pub fn mae<'a, ReprI, ReprL, F, D>(
    pred: &'a ArrayBase<ReprI, Dim<D>, F>,
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
) -> F
where
    F: Float,
    Dim<D>: Dimension,
    ReprI: RawData<Elem = F>,
    ReprL: RawData<Elem = F>,
    &'a ArrayBase<ReprI, Dim<D>, F>:
        Sub<&'a ArrayBase<ReprL, Dim<D>, F>, Output = Array<F, Dim<D>>>,
{
    (pred - label).sum() / F::from(pred.len()).unwrap()
}
