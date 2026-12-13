use ndarray::{Array, Array2, ArrayBase, Dim, Dimension, ShapeBuilder};
use num_traits::Zero;
use tolenar::{AddTool, Forward, WrapTool};

fn main() {
    let a = Array2::<f32>::zeros([2, 2]);
    a.shape();

    let sequence =
        AddTool::new::<Array2<f32>>(Array2::from_shape_vec([1, 2], vec![1., 1.]).unwrap());

    let sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![2., 2.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![3., 3.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![4., 4.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![5., 5.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![6., 6.]).unwrap(),
    ));

    let mut sequence = sequence.then(AddTool::new::<Array2<f32>>(
        Array2::from_shape_vec([1, 2], vec![7., 7.]).unwrap(),
    ));

    // let mut sequence = sequence.then(WrapTool::new(
    //     AddTool::new::<Array2<f32>>(Array2::from_shape_vec([2, 1], vec![8., 8.]).unwrap()),
    //     |tool, input: &Array2<f32>| {
    //         // SLICE
    //         let permute = input.view().permuted_axes([1, 0]);
    //         tool.forward(&permute)
    //     },
    // ));

    println!("{:?}", sequence);
    let result = Forward::forward(
        &mut sequence,
        &Array2::<f32>::from_shape_vec([1, 2], vec![0., 0.]).unwrap(),
    );
    println!("{:?}", sequence);
    //
    //     println!("{}", result);
}
