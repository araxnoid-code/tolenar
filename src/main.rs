use ndarray::Array2;
use tolenar::{
    CELoss, MLP, MLPActivationFn, MLPTrainCfg, MLPWeightInit, MSELoss, SCELoss, SgdInit,
};

fn main() {
    let numbers: Vec<i32> = (1..=32).collect();

    let input: Vec<f32> = numbers
        .iter()
        .flat_map(|&n| (0..6).map(move |bit| ((n >> bit) & 1) as f32))
        .collect();

    let label: Vec<f32> = numbers
        .iter()
        .flat_map(|&n| if n % 2 != 0 { [1., 0.] } else { [0., 1.] })
        .collect();

    let input = Array2::from_shape_vec([32, 6], input).unwrap();
    let label = Array2::from_shape_vec([32, 2], label).unwrap();

    let mut mlp = MLP::new(
        (6, 8, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        [
            (8, 16, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (16, 16, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (16, 8, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (8, 2, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        SCELoss::new(1),
        // MSELoss::new(),
        // CELoss::new(),
        SgdInit::new(0.1),
        42,
    )
    .unwrap();

    let mut loss = Vec::new();

    mlp.train(
        &input,
        &label,
        1000,
        MLPTrainCfg {
            show_epoch_each_iteration: true,
            show_loss_each_iteration: true,
            save_loss_each_epoch: Some((&mut loss, 1)),
            ..Default::default()
        },
    )
    .unwrap();
}
