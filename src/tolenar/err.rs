use ndarray_rand::rand_distr::NormalError;
use std::array::TryFromSliceError;

#[derive(Debug)]
pub enum TolenarErr {
    Utilities(String),
    Model(String),
    Loss(String),
    Activation(String),

    // std
    StdTryFromSliceErr(String, TryFromSliceError),
    StdReadWriteErr(String, std::io::Error),

    // NDArray
    NDArrayShapeErr(String, ndarray::ShapeError),
    NDArrayNormalErr(String, NormalError),

    // serde_json
    SerdeJsonErr(String, serde_json::Error),
}
