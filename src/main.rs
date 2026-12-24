use ndarray::{Array1, Array2, Array3, ArrayView3, Axis};
use tolenar::{
    MLP, MLPLossFn, OptimizerInit, SgdInit, mae, mae_backward, relu, sigmoid_backward_post_activate,
};

fn main() {
    //     let (mut add_1, out_1) = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    //     let (mut add_2, out_2) = AddTool::new(out_1.view(), Array2::<f32>::ones([2, 2]));
    //     let mut add_2_view_grad = add_2.gradient_to_view_mut().unwrap();
    //
    //     let (mut view_1, out_3) = PermuteTool::new([0, 1], &out_2, &mut add_2_view_grad);
    //     let (view_1, out_4) = PermuteTool::new([1, 0], &out_3, view_1.gradient_to_view_mut());

    // let optim_init = SgdInit::new(0.1);

    //     optim_init.new_optim(array_2);
    //
    //     sigmoid_backward_post_activate(post_activate, gradient);

    // let array_1 = Array2::<f32>::zeros([32, 2]);
    // let array_2 = Array2::<f32>::zeros([2, 2]);
    // let array_3 = Array2::<f32>::zeros([2, 2]);

    // sigmoid_backward_post_activate(&array_1, &array_2);
    // sigmoid_backward_post_activate(&array_3, &array_2.view());

    // relu(&array_2);
    // let relu = Relu {};
    // let id = Identity {};

    // let a = id.forward(&array_2);
    // let a = relu.forward(&array_2);

    // let mut mlp = MLP::new(
    //     (2, 4),
    //     [(4, 8), (8, 8)],
    //     (8, 1),
    //     MLPLossFn::MAE,
    //     SgdInit::new(0.1),
    // );

    // let a = mlp.forward(&array_1, &array_2).unwrap();
    // mlp.backward(&a, &array_1.view(), &array_2, &array_3.view())
    //     .unwrap();

    // let data = array_1 + array_2;

    // let array_2 = Array2::<f32>::zeros([2, 2]);
    // let array_3 = Array2::<f32>::zeros([2, 2]);
    // mae(&array_1, &array_2);
    // mae_backward(&array_1, &array_2, &array_3);
}
