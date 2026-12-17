pub struct ViewTool<V, G> {
    value: V,
    gradient: G,
}

impl<V, G> ViewTool<V, G> {
    pub fn new(value: V, gradient: G) -> ViewTool<V, G> {
        Self { value, gradient }
    }

    pub fn then<F, FG, TV, TG>(self, f: F, g: FG) -> ViewTool<TV, TG>
    where
        F: Fn(V) -> TV,
        FG: Fn(G) -> TG,
    {
        ViewTool {
            value: (&f)(self.value),
            gradient: g(self.gradient),
        }
    }

    pub fn forward<'a>(&'a mut self) -> &'a <V as ViewForward<'a>>::Out
    where
        V: ViewForward<'a>,
    {
        self.value.forward()
    }

    pub fn backward<'a>(&'a mut self) -> &'a mut <G as ViewBackward<'a>>::Out
    where
        G: ViewBackward<'a>,
    {
        self.gradient.backward()
    }
}

//
pub trait ViewForward<'a> {
    type Out;
    fn forward(&'a mut self) -> &'a Self::Out;
}

pub trait ViewBackward<'a> {
    type Out;
    fn backward(&'a mut self) -> &'a mut Self::Out;
}

// /
