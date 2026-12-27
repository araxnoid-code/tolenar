use std::array::TryFromSliceError;

use ndarray_rand::rand_distr::NormalError;

#[derive(Debug)]
pub enum TolenarErr {
    Utilities(String),
    Model(String),
    Loss(String),

    // std
    StdTryFromSliceError(String, TryFromSliceError),

    // NDArray
    NDArrayNormalError(String, NormalError),
}
