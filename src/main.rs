use std::ops::{Add, AddAssign};

use ndarray::{Array, Array2, ArrayBase, ArrayRef, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Zero;
use tolenar::{AddTool, Backward, Forward, NDArrayGradientAble};

fn main() {
    let mut seq = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    let mut seq = AddTool::new(seq, Array2::<f32>::ones([2, 2]));
    // let mut seq = AddTool::new(seq, Array2::<f32>::ones([2, 2]));

    seq.predict();

    seq.backward();

    println!("{:?}", seq);
}

// struct Branch<T> {
//     tool:
// }
