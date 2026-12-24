use crate::TolenarErr;

/// # LossFn
/// The trait intended for the loss method
pub trait LossFn<L, P, G> {
    type ForwardOutput;
    type BackwardOutput;
    fn forward<'a>(&self, label: &'a L, pred: &'a P) -> Result<Self::ForwardOutput, TolenarErr>;
    fn backward<'a>(
        &self,
        label: &'a L,
        pred: &'a P,
        gradient: &'a G,
    ) -> Result<Self::BackwardOutput, TolenarErr>;
}
