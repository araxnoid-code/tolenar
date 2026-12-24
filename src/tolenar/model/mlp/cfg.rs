pub enum MLPLossFn {
    MAE,
    MSE,
}

pub enum MLPActivationFn<Arr> {
    Identity,
    Relu(Option<Arr>),
}
