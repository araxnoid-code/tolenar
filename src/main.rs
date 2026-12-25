use std::fmt::Debug;

use ndarray::{Array, Array1, Array2, Array3, ArrayView3, Axis};
use ndarray_rand::{RandomExt, rand_distr::Uniform};
use tolenar::{
    MAE, MLP, MLPActivationFn, OptimizerInit, SgdInit, cross_entropy_loss, mae, mae_backward, relu,
    sigmoid_backward_post_activate, softmax, softmax_backward_post_activate,
    softmax_backward_pre_activate, softmax_cross_entropy_loss,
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
    let pred = Array2::random([16, 4], Uniform::new(0.1, 1.).unwrap());
    let grad = Array2::random([16, 4], Uniform::new(0.1, 1.).unwrap());
    println!("{}", 1e-7);

    cross_entropy_loss::<_, _, _, _>(&pred, &grad, 16).unwrap();
    softmax_cross_entropy_loss(&pred, &grad, 1, 16).unwrap();
    // softmax(&pred, 2);
    // softmax_backward_post_activate(&pred, &grad, 0);
    // softmax_backward_pre_activate(&pred, &grad, 0);
    // let softmax = softamx(&pred.view(), 1);
    // println!("{}", softmax);
    // println!("{}", softmax.sum_axis(Axis(1)));

    //     let input = Array2::from_shape_vec([4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.]).unwrap();
    //     let label = Array2::from_shape_vec([4, 1], vec![0., 1., 1., 0.]).unwrap();
    //
    //     softamx(&input, 2);
    //     // input.exp();
    //
    //     let mut mlp = MLP::new(
    //         (2, 4, MLPActivationFn::Relu),     // ← ReLU!
    //         [(4, 4, MLPActivationFn::Relu)],   // ← ReLU!
    //         (4, 1, MLPActivationFn::Identity), // ← Identity untuk output
    //         MAE,
    //         SgdInit::new(0.01),
    //         42,
    //     )
    //     .unwrap();
    //     //
    //     for epoch in 0..32 {
    //         let mlp_forward_output = mlp.forward(&input, &label).unwrap();
    //         println!("loss: {}", mlp_forward_output.loss);
    //
    //         let gradient = Array2::<f32>::ones([1, 1]);
    //         let broadcasted = gradient.broadcast([4, 1]).unwrap();
    //         mlp.backward(&mlp_forward_output, &input, &label, &broadcasted)
    //             .unwrap();
    //     }
}
