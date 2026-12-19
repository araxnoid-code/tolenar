use ndarray::{Array, Array2};
use ndarray_rand::{RandomExt, rand_distr::Uniform};
use tolenar::{AddTool, BranchInit, MLP, mae};

fn main() {
    //     let mlp = MLP::<f32, 2>::new((16, 8), [(8, 8), (8, 4)], (4, 2));
    //
    //     let array = Array2::random([8, 16], Uniform::new(0., 10.).unwrap());
    //     println!("{}", array);
    //     let pred = mlp.pred(&array);
    //     println!("{}", pred);
    let array_a = Array2::<f32>::zeros([2, 2]);
    let array_b = Array2::<f32>::zeros([2, 2]);

    //     let (mut add_1, out_1) = AddTool::new(Array2::<f32>::ones([2, 2]).dot(rhs), Array2::<f32>::ones([2, 2]));
    //     let (mut add_2, out_2) = AddTool::new(out_1.view(), Array2::<f32>::ones([2, 2]));
    //     let (mut add_3, out_3) = AddTool::new(out_1.view(), out_2.view());
    //
    //     add_3.bakcward(&Array2::<f32>::ones([2, 2]), |l, r| {
    //         // add_1.bakcward(&add_1, ||);
    //         //
    //     });
}
