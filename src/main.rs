use ndarray::{Array2, Axis};
use tolenar::{AddTool, PermuteTool, mae, mae_backward};

fn main() {
    //     let (mut add_1, out_1) = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    //     let (mut add_2, out_2) = AddTool::new(out_1.view(), Array2::<f32>::ones([2, 2]));
    //     let mut add_2_view_grad = add_2.gradient_to_view_mut();
    //
    //     let (mut view_1, out_3) = Permute::new([0, 1], &out_2, &mut add_2_view_grad);
    //     let (view_1, out_4) = Permute::new([1, 0], &out_3, view_1.gradient_to_view_mut());

    let array_1 = Array2::<f32>::zeros([2, 2]);
    let array_2 = Array2::<f32>::zeros([2, 2]);
    let array_3 = Array2::<f32>::zeros([2, 2]);
    // mae(&array_1, &array_2);
    // mae_backward(&array_1, &array_2, &array_3);
}
