use std::ops::{Deref, Mul};

use ndarray::{Array2, Array3, ArrayRef2, ArrayView, ArrayView2};
use tolenar::{
    HeInInit, MLP, MLPActivationFn, MLPTrainCfg, MLPWeightInit, MSELoss, ResMlp, SCELoss, SgdInit,
    binary_odd_even, softmax,
};

fn main() {
    let (input, label) = binary_odd_even(32);

    let mut mlp = MLP::new(
        (6, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (8, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
            (8, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        ],
        (8, 2, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        SCELoss::new(1),
        SgdInit::new(0.01),
        42,
    )
    .unwrap();

    mlp.train(
        &input,
        &label,
        600,
        MLPTrainCfg {
            show_epoch_each_iteration: true,
            show_loss_each_iteration: true,
            ..Default::default()
        },
    )
    .unwrap();

    let predict = mlp.predict(&input);
    let prop = softmax(&predict, 1);
    println!("{}", prop);
}

// fn main() {
//     let shape = [6, 6];
//     let vector = (1..=shape.iter().product())
//         .map(|x| x as f32)
//         .collect::<Vec<f32>>();
//     let dataset = Array2::<f32>::from_shape_vec(shape, vector).unwrap();
//     println!("{}", dataset);
//
//     let reshape = dataset.to_shape([3, 2, 6]).unwrap();
//     println!("{}", reshape);
//     let permute = reshape.permuted_axes([2, 0, 1]);
//     println!("{}", permute);
//
//     // permute.mul(10.);
//     let reshape = permute.to_shape([4, 27]).unwrap();
//
//     let label = Array2::<f32>::ones([1, 2]);
//
//     let mut res_mlp =
//         ResMlp::new(27, 2, 4, 8, HeInInit, MSELoss, SgdInit::new(0.01), 3, 42).unwrap();
//     let output = res_mlp.forward(&reshape, &label).unwrap();
//
//     //
//     // reshape.t().mul(label);
//     // let a = reshape.t();
//     // let d: &ArrayRef2<f32> = a.deref();
//
//     //
//
//     let a = Array2::<f32>::zeros([2, 2]);
//     res_mlp.backward(output, &reshape, &label, &a);
// }
//
// // impl Mul<ArrayView2<'_, f32>> for Array2<f32> {}
