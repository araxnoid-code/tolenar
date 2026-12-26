use crate::TolenarErr;

/// # LossFn
/// The trait intended for the loss method
pub trait LossFn<L, P, G> {
    type ForwardOutput;
    type BackwardOutput;
    fn forward(&self, label: &L, pred: &P) -> Result<Self::ForwardOutput, TolenarErr>;
    fn backward(
        &self,
        label: &L,
        pred: &P,
        gradient: &G,
    ) -> Result<Self::BackwardOutput, TolenarErr>;
}
