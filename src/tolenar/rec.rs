pub trait ThenDownRecursiveAble {}

#[derive(Debug)]
pub struct BottomTool;

pub trait ThenDownRecursive<T> {
    type Out;
    fn rec(self, then: T) -> Self::Out;
}
