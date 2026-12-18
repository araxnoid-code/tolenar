use ndarray::{ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension};

/// # NDArrayPermutedOutput
/// ### Trait Khusus untuk `ViewTool`
/// Trait khusus yang menginisialisasikan hubungan antara axes, input, dan output pada Array.
/// Tidak memiliki operasi logika apapun
pub trait NDArrayPermutedOutput<E> {
    type Out<'a>
    where
        Self: 'a;
}

/// # NDArrayPermute
/// ### Trait Khusus untuk `ViewTool`
/// Trait wrapper untuk Array. bertujuan memungkinkan operasi permute di dalam `ViewTool`
pub trait NDArrayPermute {
    type D;
    type Out<'a>
    where
        Self: 'a;

    fn permute<E>(&self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>;
}

/// # NDArrayPermuteMut
/// ### Trait Khusus untuk `ViewTool`
/// Trait wrapper untuk Array. bertujuan memungkinkan operasi permute mutable di dalam `ViewTool`
pub trait NDArrayPermuteMut {
    type D;
    type Out<'a>
    where
        Self: 'a;

    fn permute<E>(&mut self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>;
}
