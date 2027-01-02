mod model;
pub use model::*;

mod func;
pub use func::*;

mod err;
pub use err::*;

mod optimizer;
pub use optimizer::*;

mod util;
pub use util::*;

mod weight_init;
pub use weight_init::*;

mod testing_set;
pub use testing_set::*;

pub use ndarray;
