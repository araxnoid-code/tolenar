use std::fs;

use ndarray::{Array1, Array2};
use tolenar::{
    CELoss, MLP, MLPActivationFn, MLPParamsSaved, MLPTrainCfg, MLPWeightInit, MSELoss, SCELoss,
    SgdInit,
};

fn main() {
    let input = Array2::from_shape_vec([3, 1], vec![1., 2., 3.]).unwrap();
    let label = Array2::from_shape_vec([3, 1], vec![2., 4., 6.]).unwrap();

    let mut mlp = MLP::new(
        (1, 4, MLPWeightInit::HeIn, MLPActivationFn::Relu),
        vec![
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
            (4, 4, MLPWeightInit::HeIn, MLPActivationFn::Sigmoid),
        ],
        (4, 1, MLPWeightInit::HeIn, MLPActivationFn::Identity),
        MSELoss::new(),
        SgdInit::new(0.01),
        42,
    )
    .expect("MLP initialization failed");

    mlp.train(
        &input,
        &label,
        100,
        MLPTrainCfg {
            show_epoch_each_iteration: true,
            show_loss_each_iteration: true,
            print_step_loss_and_epoch: 5,
            ..Default::default()
        },
    )
    .expect("train error");
}

// [[1.051842, -0.19369297],
//  [1.030673, -0.20908359],
//  [1.0417477, -0.17233853],
//  [1.0354365, -0.24463585],
//  [1.0442275, -0.19998969],
//  [1.0271001, -0.22093248],
//  [1.0362992, -0.1806393],
//  [1.0473058, -0.22094202],
//  [1.0599271, -0.18187417],
//  [1.0362386, -0.19909881],
//  [1.0498219, -0.1647846],
//  [1.0426693, -0.2209841],
//  [1.0504987, -0.1859981],
//  [1.0323975, -0.20312193],
//  [1.0411972, -0.17063874],
//  [1.0521901, -0.1675983],
//  [1.057153, -0.1467766],
//  [1.0430219, -0.157316],
//  [1.0481225, -0.14233127],
//  [1.044648, -0.17466198],
//  [1.0498059, -0.14971797],
//  [1.0391272, -0.16270404],
//  [1.041516, -0.14549853],
//  [1.0579759, -0.16231541],
//  [1.0601107, -0.14958353],
//  [1.0494765, -0.15199603],
//  [1.0522128, -0.14314105],
//  [1.0510561, -0.1642679],
//  [1.0545756, -0.1479156],
//  [1.0415133, -0.15654075],
//  [1.046115, -0.14270961],
//  [1.0490856, -0.23655652]]
