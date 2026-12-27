use std::{fmt::Debug, ops::Deref};

use ndarray::{Array, Array1, Array2, Array3, ArrayRef, ArrayView3, Axis, Dim};
use ndarray_rand::{RandomExt, rand_distr::Uniform};
use tolenar::{
    CELoss, LossFnForward, MAELoss, MLP, MLPActivationFn, MLPLossFn, MLPWeightInit,
    NDArrayGetShape, OptimizerInit, SCELoss, SgdInit, cross_entropy_loss, mae, mae_backward, relu,
    sigmoid_backward_post_activate, softmax, softmax_backward_post_activate,
    softmax_backward_pre_activate,
};

// fn main() {
//     let vec = (0..32).map(|i| i as f32).collect::<Vec<f32>>();
//     let input = Array2::<f32>::from_shape_vec([32, 1], vec).unwrap();
//
//     let vec = (0..32).map(|i| i as f32 * 2.).collect::<Vec<f32>>();
//     let label = Array2::<f32>::from_shape_vec([32, 1], vec).unwrap();
//
//     let mut mlp = MLP::new(
//         (1, 4, MLPActivationFn::Identity),
//         [(4, 4, MLPActivationFn::Identity)],
//         (4, 1, MLPActivationFn::Identity),
//         MLPLossFn::MSE,
//         SgdInit::new(0.0001),
//     );
//
//     for epoch in 0..32 {
//         let mlp_forward_output = mlp.forward(&input, &label).unwrap();
//         println!("loss: {}", mlp_forward_output.loss);
//
//         let gradient = Array2::<f32>::ones([1, 1]);
//         let broadcasted = gradient.broadcast([32, 1]).unwrap();
//         mlp.backward(&mlp_forward_output, &input, &label, &broadcasted)
//             .unwrap();
//     }
//
//     let predict = mlp.predict(&input);
//     println!("{}", predict);
//     println!("actual\n{}", label);
// }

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

    let a: &ArrayRef<f32, Dim<[usize; 2]>> = input.deref();

    // let mut mae = CELoss { batch_size: 2 };
    // mae.forward(&input, &label);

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

    for epoch in 0..100 {
        let mlp_forward_output = mlp.forward(&input, &label).unwrap();
        // println!("pred\n{}", mlp_forward_output.output_layer);
        println!("loss: {}", mlp_forward_output.loss);

        println!("{}", label);
        println!("pred:\n{}", softmax(&mlp_forward_output.output_layer, 1));

        let gradient = Array2::<f32>::ones([1, 1]);
        let broadcasted = gradient.broadcast([32, 2]).unwrap();
        mlp.backward(&mlp_forward_output, &input, &label, &broadcasted)
            .unwrap();
    }
}
