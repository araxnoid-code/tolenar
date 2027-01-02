use ndarray::Array2;
use num_traits::Float;

pub fn binary_odd_even<F>(batch: usize) -> (Array2<F>, Array2<F>)
where
    F: Float,
{
    let numbers: Vec<usize> = (1..=batch).collect();

    let input: Vec<F> = numbers
        .iter()
        .flat_map(|&n| (0..6).map(move |bit| F::from((n >> bit) & 1).unwrap()))
        .collect();

    let zero = F::zero();
    let one = F::one();
    let label: Vec<F> = numbers
        .iter()
        .flat_map(|&n| if n % 2 != 0 { [one, zero] } else { [one, zero] })
        .collect();

    let input = Array2::from_shape_vec([32, 6], input).unwrap();
    let label = Array2::from_shape_vec([32, 2], label).unwrap();

    (input, label)
}
