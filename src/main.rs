use ndarray::{Array1, Array2, Array3, Array4, ArrayView3, ArrayView4, Axis};
use tolenar::{HeInInit, ResMlp, SgdInit};

fn main() {
    let shape = [3, 6, 6];
    let vector = (1..=shape.iter().product())
        .map(|x| x as f32)
        .collect::<Vec<f32>>();
    let dataset = Array3::<f32>::from_shape_vec(shape, vector).unwrap();
    println!("{}", dataset);

    let reshape = dataset.to_shape([3, 2, 3, 2, 3]).unwrap();
    let permute = reshape.permuted_axes([1, 3, 0, 2, 4]);
    let reshape = permute.to_shape([4, 27]).unwrap();

    let mut res_mlp = ResMlp::new(27, 2, 4, 8, HeInInit, SgdInit::new(0.01), 1, 42).unwrap();
    let output = res_mlp.forward(&reshape).unwrap();
    println!("{}", output);
}
