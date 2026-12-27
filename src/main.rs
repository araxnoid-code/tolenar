use std::{fmt::Debug, ops::Deref};

use ndarray::{Array, Array1, Array2, Array3, ArrayRef, ArrayView3, Axis, Dim};
use ndarray_rand::{RandomExt, rand_distr::Uniform};
use tolenar::{
    CELoss, LossFnForward, MAELoss, MLP, MLPActivationFn, MLPTrainCfg, MLPWeightInit, MSELoss,
    NDArrayGetShape, OptimizerInit, SCELoss, SgdInit, cross_entropy_loss, mae, mae_backward, relu,
    sigmoid_backward_post_activate, softmax, softmax_backward_post_activate,
    softmax_backward_pre_activate,
};

fn main() {
    let input = (1..33).map(|i| i as f32).collect::<Vec<f32>>();
    let mut label = Vec::with_capacity(input.len() * 2);
    input.iter().for_each(|x| {
        if (*x as i32) % 2 != 0 {
            label.extend_from_slice(&[1., 0.]);
        } else {
            label.extend_from_slice(&[0., 1.]);
        }
    });

    let input = Array2::from_shape_vec(
        [32, 1],
        input.iter().map(|i| *i * 0.1).collect::<Vec<f32>>(),
    )
    .unwrap();
    let label = Array2::from_shape_vec([32, 2], label).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        [
            (4, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
            (8, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
            (8, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        ],
        (4, 2, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        SCELoss::new(1, 32),
        SgdInit::new(0.01),
        42,
    )
    .unwrap();

    mlp.train(MLPTrainCfg {
        input,
        label,
        epoch: 100,
        show_epoch_each_iteration: true,
        show_loss_each_iteration: true,
        ..Default::default()
    })
    .unwrap();
}
