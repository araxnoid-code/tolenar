use ndarray_rand::rand_distr::NormalError;

#[derive(Debug)]
pub enum TolenarErr {
    Utilities(String),
    Model(String),
    Loss(String),

    //
    NDArrayNormalError(String, NormalError),
}
