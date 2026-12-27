use crate::TolenarErr;

pub trait LossFnForward<L, P> {
    type Output;
    fn forward(&mut self, label: &L, pred: &P) -> Result<Self::Output, TolenarErr>;
}

pub trait LossFnBackward<L, P, G> {
    type Output;
    fn backward(&self, label: &L, pred: &P, gradient: &G) -> Result<Self::Output, TolenarErr>;
}

pub trait LossFnState<State> {}
