use crate::TolenarErr;

pub trait WeightInit<F> {
    fn mean(&self) -> Result<F, TolenarErr>;
    fn std_dev(&self, in_features: usize, out_features: usize) -> Result<F, TolenarErr>;
}
