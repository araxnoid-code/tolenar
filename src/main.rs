use std::ops::AddAssign;

use ndarray::{
    Array, Array2, Array3, ArrayBase, ArrayView, ArrayView2, ArrayView3, Dim, Dimension, OwnedRepr,
    ShapeBuilder, s,
};
use num_traits::Zero;
use tolenar::{AddTool, Backward, BottomTool, Forward, GetGradient, WrapTool};

fn main() {
    let arr = Array2::from_shape_vec([2, 2], vec![1., 1., 1., 1.]).unwrap();
    let sequence = AddTool::new(arr.view());

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([2, 2], vec![2., 2., 2., 2.]).unwrap(),
    ));
    //
    //     let sequence = sequence.then(AddTool::new::<Array2<f32>>(
    //         Array2::from_shape_vec([2, 2], vec![3., 3., 3., 3.]).unwrap(),
    //     ));

    let mut sequence = sequence.then(WrapTool::new::<Array2<f32>, ArrayView2<f32>, Array2<f32>>(
        AddTool::new(Array2::from_shape_vec([2, 1], vec![4., 4.]).unwrap()),
        |tool, input| {
            // SLICE
            let broadcasted = input.slice(s![.., 1..2]);
            tool.forward(broadcasted)
        },
        |tool, input, prev_gradient| {
            prev_gradient
                .slice_mut(s![.., 1..2])
                .add_assign(tool.get_gradient().unwrap());
        },
    ));

    // println!("{:?}", sequence);
    let result = Forward::forward(
        &mut sequence,
        Array2::<f32>::from_shape_vec([1, 2], vec![0., 0.]).unwrap(),
    );

    println!("{}", result);
    //
    // Backward::fit(
    //     &mut sequence,
    //     &Array2::<f32>::from_shape_vec([1, 2], vec![0., 0.]).unwrap(),
    //     None,
    // );
    //     println!("=========\n{:?}", sequence);
    //
    //     println!("{}", result);
}

pub struct Test<'a, V, G, B> {
    value: V,
    gradient: G,
    borrow: &'a mut B,
}

impl Test<'_, ArrayView2<'_, f32>, Array2<f32>, Array2<f32>> {
    pub fn other(&mut self) -> Test<'_, ArrayView2<'_, f32>, Array2<f32>, Array2<f32>> {
        Test {
            value: self.value.view(),
            gradient: Array2::zeros([1, 1]),
            borrow: &mut self.gradient,
        }
    }
}
