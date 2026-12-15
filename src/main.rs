use std::ops::Add;

use ndarray::{Array, Array2, ArrayBase, ArrayRef, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Zero;
use tolenar::{AddTool, Forward};

fn main() {
    let seq = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    let val = Array2::<f32>::ones([2, 2]);
    let seq = AddTool::new(seq, val.view());
    let mut seq = AddTool::new(seq, Array2::<f32>::ones([2, 2]));

    let a = seq.predict();
}

//

//

pub trait Backward<PrvG> {
    fn backward(&mut self, prev_grad: Option<PrvG>);
}
