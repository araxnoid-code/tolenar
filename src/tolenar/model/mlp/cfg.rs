pub enum MLPActivationFn {
    Identity,
    Relu,
    Sigmoid,
    Softmax(usize),
}

pub enum MLPLossFn<A> {
    MAE,
    MSE,
    CEL(usize),
    SCEL(usize, usize, Option<A>),
}

impl<A> MLPLossFn<A> {
    pub fn mae() -> Self {
        MLPLossFn::MAE
    }

    pub fn mse() -> Self {
        MLPLossFn::MSE
    }

    pub fn cross_entropy_loss(batch_size: usize) -> Self {
        MLPLossFn::CEL(batch_size)
    }

    pub fn softmax_cross_entropy_loss(batch_size: usize, axis: usize) -> Self {
        MLPLossFn::SCEL(batch_size, axis, None)
    }
}
