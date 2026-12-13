use std::marker::PhantomData;

use crate::{BottomTool, Forward, ThenDownRecursive, ThenDownRecursiveAble};

#[derive(Debug)]
pub struct WrapTool<Tool, I, F, Then> {
    f: F,
    tool: Tool,
    then: Then,
    _phantom: PhantomData<fn(&mut I)>,
}

impl<Tool, I, F> WrapTool<Tool, I, F, BottomTool>
where
    Tool: Forward<I>,
    F: Fn(&mut Tool, &I) -> Tool::Res,
{
    pub fn new(tool: Tool, f: F) -> WrapTool<Tool, I, F, BottomTool> {
        Self {
            f,
            tool,
            then: BottomTool,
            _phantom: PhantomData::default(),
        }
    }
}

impl<Tool, I, F, Then> ThenDownRecursiveAble for WrapTool<Tool, I, F, Then> where Tool: Forward<I> {}

impl<Tool, I, F, Then> ThenDownRecursive<Then> for WrapTool<Tool, I, F, BottomTool>
where
    Tool: Forward<I>,
{
    type Out = WrapTool<Tool, I, F, Then>;
    fn rec(self, then: Then) -> Self::Out {
        WrapTool {
            f: self.f,
            tool: self.tool,
            then,
            _phantom: self._phantom,
        }
    }
}

impl<Tl, I, F, Th, Then> ThenDownRecursive<Then> for WrapTool<Tl, I, F, Th>
where
    Th: ThenDownRecursiveAble + ThenDownRecursive<Then>,
{
    type Out = WrapTool<Tl, I, F, <Th as ThenDownRecursive<Then>>::Out>;

    fn rec(self, then: Then) -> Self::Out {
        WrapTool {
            f: self.f,
            tool: self.tool,
            then: self.then.rec(then),
            _phantom: self._phantom,
        }
    }
}

impl<Tool, I, F, Th> WrapTool<Tool, I, F, Th>
where
    Tool: Forward<I>,
{
    pub fn then<Then>(self, then: Then) -> <Self as ThenDownRecursive<Then>>::Out
    where
        Self: ThenDownRecursive<Then>,
    {
        self.rec(then)
    }
}

// FORWARD
impl<Tl, I, F, Th> Forward<I> for WrapTool<Tl, I, F, Th>
where
    Tl: Forward<I>,
    F: Fn(&mut Tl, &I) -> Tl::Res,
    Th: Forward<Tl::Res> + ThenDownRecursiveAble,
{
    type Res = Th::Res;

    fn forward(&mut self, input: &I) -> Self::Res {
        let forward = (self.f)(&mut self.tool, input);
        self.then.forward(&forward)
    }
}

impl<Tl, I, F> Forward<I> for WrapTool<Tl, I, F, BottomTool>
where
    Tl: Forward<I>,
    F: Fn(&mut Tl, &I) -> Tl::Res,
{
    type Res = Tl::Res;

    fn forward(&mut self, input: &I) -> Self::Res {
        let forward = (self.f)(&mut self.tool, input);
        forward
    }
}
