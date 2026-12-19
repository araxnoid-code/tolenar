use std::ops::AddAssign;

use ndarray::{
    ArcArray, Array, Array2, Array3, ArrayBase, ArrayD, ArrayRef, ArrayView, ArrayView2, Axis, Dim,
    Dimension, IntoDimension, Ix2, OwnedRepr, ViewRepr,
};
use tolenar::{AddTool, Backward, Forward, Permute, ViewBackward, ViewForward, ViewTool};

fn main() {
    let array = Array3::<f32>::zeros([2, 3, 2]);
    let mut grad = Array2::<f32>::zeros([2, 3]);

    println!("{}", grad);

    //
    //     let permute = Permute::new([1, 0], permute);

    //     let mut view = ViewTool::new(array.view(), grad.view_mut())
    //         .then(
    //             |v| Permute::init([1, 0, 0], v),
    //             |g| Permute::init([1, 0], g),
    //         )
    //         .then(
    //             |v| Permute::init([1, 0, 0], v),
    //             |g| Permute::init([1, 0], g),
    //         );
    //
    //     let backward = view.forward();
    // println!("{}", backward);
    // //
    // let mut test = Array2::<f32>::from_shape_vec([2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
    // println!("{}", test);
    // backward.add_assign(&test);
    // println!("{}", grad);
    // println!("{}", view.forward());

    // println!("{}", view.ba)

    let seq1 = AddTool::new(Array2::<f32>::zeros([2, 4]), Array2::<f32>::ones([2, 4]));
    let seq1 = AddTool::new(seq1, Array2::<f32>::ones([2, 4]));
    let mut seq1 = AddTool::new(seq1, Array2::<f32>::ones([4, 2]));

    let mut view = ViewTool::new(seq1)
        //
        .then(|v| Permute::init([0, 1], v))
        // .then(|v| Permute::init([0, 1], v))
    ;

    let mut a = Array2::<f32>::zeros([2, 2]);
    let b = Array2::<f32>::zeros([2, 2]);

    a.view_mut().add_assign(&b);

    // Backward::<Array2<f32>>::backward_rec(&mut view, None);

    // ViewForward::forward(&mut view.value);

    // ViewBackward::backward(&mut view.gradient);
    // view.forward();
    // Forward::forward(&mut view);
    // let a = view.view_forward();
    // view.view_forward();
    // ViewForward::forward(&mut view.value);
    // view.
    // view.view_forward();

    // ViewForward::forward(&mut view);

    // Forward::forward(&mut view);
    // println!("{}", view.);

    // let view = ViewTool::new(seq1);
    // let a = PermuteComp::new::<ArrayView2<f32>, ArrayView2<f32>>([1, 0]);
    // .then(PermuteComp::new([1, 0]))
    // .then(PermuteComp::new([0, 1]))

    // let array_a = Array2::<f32>::zeros([2, 2]);
    // CompForward::forward(&a, &array_a.view());
    // test(&array_a.view(), a);

    // CompForward::forward(&a, &array_a.view());
    // let a = PermuteComp::<_, Array2<f32>, _>::new([10, 20]).then(PermuteComp::new([10, 20]));
    //     let mut view = ViewTool::new(
    //         seq1,
    //         PermuteComp::new([0, 1]).then(PermuteComp::new([0, 1])),
    //     );
    //
    //     Forward::predict(&mut view);

    // println!("{}", Forward::predict(&mut seq1));
    // Forward::predict(&mut seq1);

    // seq1.predict();
    //
    // seq1.backward();
    //
    //     let shared = seq1.into_shared_gradient();
    //
    //     let branch_init = BranchInit::new(shared);
    //
    //     let seq2 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    //     let seq2 = AddTool::new(seq2, Array2::<f32>::ones([2, 2]));
    //
    //     let seq3 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    //     let seq3 = AddTool::new(seq3, Array2::<f32>::ones([2, 2]));
    //
    //     let seq4 = AddTool::new(seq2, seq3);
    //
    //     let mut seq5 = AddTool::new(seq4, branch_init.branch());
    //
    //     seq5.predict();
    //     seq5.backward();
    //
    //     println!("{:?}", seq5);

    //     let mut array = ArrayD::<f32>::zeros(vec![3, 2]);
    //     let b = ArrayD::from_shape_vec(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
    //     println!("{}", b);
    //     let mut permute = array.view_mut().permuted_axes(vec![1, 0]);
    //
    //     permute.add_assign(&b);
    //     println!("{}", array);
}
