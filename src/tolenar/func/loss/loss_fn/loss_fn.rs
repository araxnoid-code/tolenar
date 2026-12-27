use crate::TolenarErr;

/// # LossFnForward
/// Trait that plays a role in forward
pub trait LossFnForward<L, P> {
    type Output;
    fn forward(&mut self, label: &L, pred: &P) -> Result<Self::Output, TolenarErr>;
}

/// # LossFnBackward
/// Trait that plays a role in backward
pub trait LossFnBackward<L, P, G> {
    type Output;
    fn backward(&self, label: &L, pred: &P, gradient: &G) -> Result<Self::Output, TolenarErr>;
}

/// # LossFnState
/// Traits that play a role in providing markers.
pub trait LossFnState<State> {}
