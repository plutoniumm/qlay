//! Where a system settles, and its energies.
pub use eig::eig;
mod eig;
mod steady;
pub use steady::{solve, steady};
