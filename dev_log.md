_30 Dec 2026_
- Added `scirs2-special` library to enable `erf` operations used for gelu.
- Added `TryShapeIntoDimType` utility as a helper for casting slice (`&[usize]`) to Dimension for Array.
- Added new function activations including:
  - gelu
  - gelu_with_erf_cache
  - gelu_backward
  - gelu_backward_with_erf_cache
