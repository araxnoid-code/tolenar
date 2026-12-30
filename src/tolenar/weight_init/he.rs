use num_traits::Float;

use crate::{TolenarErr, WeightInit};

pub struct HeInInit;

impl<F> WeightInit<F> for HeInInit
where
    F: Float,
{
    fn mean(&self) -> Result<F, crate::TolenarErr> {
        Ok(F::zero())
    }

    fn std_dev(&self, in_features: usize, out_features: usize) -> Result<F, TolenarErr> {
        if in_features == 0 {
            return Err(TolenarErr::Model(String::from(
                "MLPAWeightInit::std_dev. in_feature must be > 0",
            )));
        }

        if out_features == 0 {
            return Err(TolenarErr::Model(String::from(
                "MLPAWeightInit::std_dev. out_feature must be > 0",
            )));
        }

        let two = F::from(2).ok_or(TolenarErr::Model(String::from(
            "MLPAWeightInit::std_dev. failed to cast 2 to F",
        )))?;

        let in_size = F::from(in_features).ok_or(TolenarErr::Model(String::from(
            "MLPAWeightInit::std_dev. failed to cast usize to F",
        )))?;

        Ok((two / in_size).sqrt())
    }
}
