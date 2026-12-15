use std::{
    cell::RefCell,
    ops::{Add, AddAssign},
    rc::Rc,
};

use ndarray::{Array, Array2, ArrayBase, ArrayRef, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Zero;
use tolenar::{
    AddTool, Backward, BranchInit, Forward, Gradient, NDArrayGetShape, NDArrayGradientAble,
};

fn main() {
    let seq1 = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    let mut seq1 = AddTool::new(seq1, Array2::<f32>::ones([2, 2]));
    //     let seq1 = AddTool::new(seq1, Array2::<f32>::ones([2, 2]));
    //     let shared = seq1.into_shared_gradient();
    //     let branch_init = BranchInit::new(shared);
    //
    //     let seq2 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    //     let seq2 = AddTool::new(seq2, Array2::<f32>::ones([2, 2]));
    //
    //     let seq3 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    //     let seq3 = AddTool::new(seq3, Array2::<f32>::ones([2, 2]));
    //
    //     let mut seq4 = AddTool::new(seq2, seq3);
    //     let predict = seq4.predict();
    // println!("{}", predict);

    Backward::backward(&mut seq1);

    println!("{:?}", seq1);
}
