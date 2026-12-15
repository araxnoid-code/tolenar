use ndarray::Array2;
use tolenar::{AddTool, Backward, BranchInit, Forward};

fn main() {
    let seq1 = AddTool::new(Array2::<f32>::zeros([2, 2]), Array2::<f32>::ones([2, 2]));
    let seq1 = AddTool::new(seq1, Array2::<f32>::ones([2, 2]));

    let shared = seq1.into_shared_gradient();

    let branch_init = BranchInit::new(shared);

    let seq2 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    let seq2 = AddTool::new(seq2, Array2::<f32>::ones([2, 2]));

    let seq3 = AddTool::new(branch_init.branch(), Array2::<f32>::ones([2, 2]));
    let seq3 = AddTool::new(seq3, Array2::<f32>::ones([2, 2]));

    let seq4 = AddTool::new(seq2, seq3);

    let mut seq5 = AddTool::new(seq4, branch_init.branch());

    seq5.predict();
    seq5.backward();

    println!("{:?}", seq5);
}
