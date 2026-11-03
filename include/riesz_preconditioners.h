// =====================================================================
//  Norm-based (Mardal-Winther) operator preconditioners for the
//  fictitious-domain / distributed Lagrange multiplier saddle-point system
//
//     [ A1    0      C^T   ] [u ]   [f1]
//     [ 0     A2    -C_2^T ] [u2] = [f2]
//     [ C    -C_2    0     ] [l ]   [0 ]
//
//  with A1 the operator on the background domain Omega, A2 the jump operator on
//  the immersed domain Omega2, C the non-matching coupling and C_2 the coupling
//  between the multiplier and the immersed field (the immersed mass matrix for
//  equal-order spaces). This header defines the block-diagonal Riesz-map
//  preconditioner
//
//     B = diag( B1, B2, B3 ),      B3 = c * M^{-1} R M^{-1}
//
//  and its block upper-triangular variant, where
//
//     B1 ~ A1^{-1}        is the Riesz map of the background space,
//     B2 ~ (A2 + w*M)^{-1} is the Riesz map of the immersed space. A2 alone is
//                         only a seminorm (its kernel holds the constants, or
//                         the rigid-body modes), which the mass term removes.
//     B3                  is the discrete H^{-1}(Omega2) Riesz map: the
//                         multiplier lives in H^{-1} because the L^2 constraint
//                         is tested against H^1 fields. R is the H^1(Omega2)
//                         Riesz map on the multiplier space, M the mass matrix
//                         of that space and c a coefficient weight.
//
//  The classes are written only in terms of the action of these operators, so
//  every example supplies its own kernels and vector types:
//
//     example                                B1, B2            M^{-1}
//     -------------------------------------  ----------------  ---------
//     elliptic_interface_riesz               AMG or UMFPACK    UMFPACK
//     immersed_elasticity_riesz_mpi          AMG or MUMPS      MUMPS
//     immersed_elasticity_riesz_matrix_free  matrix-free GMG   Chebyshev
//
//     example                                R                      c
//     -------------------------------------  ---------------------  ---------
//     elliptic_interface_riesz               K2 + M                 c_lambda
//     immersed_elasticity_riesz_mpi          K_eff + c_M_modulus*M  1
//     immersed_elasticity_riesz_matrix_free  K_eff + c_M_modulus*M  1
//
//  with c_lambda = beta_1*delta/(beta_1+delta) and delta = beta_2-beta_1. K2 is
//  the unit-coefficient immersed stiffness. K_eff is the elasticity form with
//  the harmonic means of the Lame parameters, which plays the role of
//  c_lambda*K2 in the scalar case, so there the weight sits inside R.
// =====================================================================

#ifndef OP4FDD_RIESZ_PRECONDITIONERS_H
#define OP4FDD_RIESZ_PRECONDITIONERS_H

#include <functional>
#include <utility>

namespace OP4FDD {

// The action dst = Op * src of one operator on a vector.
template <typename VectorType>
using OperatorAction = std::function<void(VectorType &, const VectorType &)>;

// The action of the vmult() of any matrix, solver or preconditioner. The object
// is captured by reference, so it has to outlive the returned action.
template <typename VectorType, typename OperatorType>
OperatorAction<VectorType> vmult_of(const OperatorType &op) {
  return [&op](VectorType &dst, const VectorType &src) { op.vmult(dst, src); };
}

// ---------------------------------------------------------------------------
// Block-diagonal Riesz-map preconditioner
//
//     B = diag( B1, B2, c * M^{-1} R M^{-1} ) .
//
// It stays a fixed SPD operator as long as B1, B2, M^{-1} and R are fixed SPD
// linear operators, which is what makes MINRES applicable. In particular, none
// of them may be a Krylov solve, which would depend on the right-hand side.
//
// multiplier_layout is only used to set up the two temporaries of B3: they get
// its size and parallel layout, and its values are not read.
// ---------------------------------------------------------------------------
template <typename BlockVectorType> class RieszPreconditioner {
public:
  using VectorType = typename BlockVectorType::BlockType;
  using Action = OperatorAction<VectorType>;

  RieszPreconditioner(Action B1, Action B2, Action mass_inverse,
                      Action riesz_map, const VectorType &multiplier_layout,
                      const double c = 1.)
      : B1(std::move(B1)), B2(std::move(B2)),
        mass_inverse(std::move(mass_inverse)), riesz_map(std::move(riesz_map)),
        c(c) {
    t1.reinit(multiplier_layout);
    t2.reinit(multiplier_layout);
  }

  void vmult(BlockVectorType &dst, const BlockVectorType &src) const {
    apply_B1(dst.block(0), src.block(0));
    apply_B2(dst.block(1), src.block(1));
    apply_B3(dst.block(2), src.block(2));
  }

protected:
  void apply_B1(VectorType &dst, const VectorType &src) const { B1(dst, src); }
  void apply_B2(VectorType &dst, const VectorType &src) const { B2(dst, src); }
  // B3 = c * M^{-1} R M^{-1}
  void apply_B3(VectorType &dst, const VectorType &src) const {
    mass_inverse(t1, src);
    riesz_map(t2, t1);
    mass_inverse(dst, t2);
    if (c != 1.)
      dst *= c;
  }

private:
  const Action B1, B2, mass_inverse, riesz_map;
  const double c;
  mutable VectorType t1, t2;
};

// ---------------------------------------------------------------------------
// Block UPPER-TRIANGULAR variant of the same preconditioner, for FGMRES.
//
// Group the two primal fields as K = diag(A1, A2) and let B = [C, -C_2] be the
// multiplier row, so that the saddle-point operator factorizes as
//
//     A = [ K    B^T ] = [ I         0 ] [ K   B^T ]
//         [ B     0  ]   [ B K^{-1}  I ] [ 0   -S  ]
//
// with B^T = [C^T, -C_2^T]^T and S = B K^{-1} B^T. The Schur complement of A is
// therefore the NEGATIVE definite matrix -S, and B3 approximates S^{-1}. With
// K_hat^{-1} = diag(B1, B2) and S_hat^{-1} = B3, the preconditioner is the
// upper factor with its blocks replaced by these approximations:
//
//     P = [ K_hat    B^T  ]
//         [   0    -S_hat ]
//
// It is inverted by back-substitution: solve for the multiplier first, then
// correct the primal blocks with the coupling. That makes it non-symmetric,
// which is why MINRES is no longer admissible for it.
//
// The minus sign matters. For K_hat = K one gets
//
//     A P^{-1} = [ I          0            ]
//                [ B K^{-1}   S S_hat^{-1} ]
//
// so the spectrum is {1} plus the eigenvalues of S S_hat^{-1}, which are
// positive (and all equal to 1 for S_hat = S). With +S_hat they would be
// negative instead, the spectrum would straddle the origin and FGMRES would
// need more iterations: measured over jumps from 1e1 to 1e6, in 2D and 3D, with
// direct, AMG and GMG blocks, the minus sign saves 16-48% of the iterations on
// the finest level.
//
// Ct is the action of C^T and C2_T the action of C_2^T. background_layout and
// immersed_layout set up the temporaries, as multiplier_layout does above.
// ---------------------------------------------------------------------------
template <typename BlockVectorType>
class RieszBlockTriangularPreconditioner
    : public RieszPreconditioner<BlockVectorType> {
public:
  using Base = RieszPreconditioner<BlockVectorType>;
  using typename Base::Action;
  using typename Base::VectorType;

  RieszBlockTriangularPreconditioner(Action B1, Action B2, Action mass_inverse,
                                     Action riesz_map,
                                     const VectorType &multiplier_layout,
                                     Action Ct, Action C2_T,
                                     const VectorType &background_layout,
                                     const VectorType &immersed_layout,
                                     const double c = 1.)
      : Base(std::move(B1), std::move(B2), std::move(mass_inverse),
             std::move(riesz_map), multiplier_layout, c),
        Ct(std::move(Ct)), C2_T(std::move(C2_T)) {
    tmp_bg.reinit(background_layout);
    tmp_fg.reinit(immersed_layout);
  }

  void vmult(BlockVectorType &dst, const BlockVectorType &src) const {
    // 1) multiplier block:  z2 = -B3 * r2
    this->apply_B3(dst.block(2), src.block(2));
    dst.block(2) *= -1.;

    // 2) background:  z0 = B1 * (r0 - C^T*z2)
    Ct(tmp_bg, dst.block(2));
    tmp_bg *= -1.;
    tmp_bg += src.block(0);
    this->apply_B1(dst.block(0), tmp_bg);

    // 3) immersed:  z1 = B2 * (r1 + C_2^T*z2)
    //    [the (1,2) entry of B^T is -C_2^T]
    C2_T(tmp_fg, dst.block(2));
    tmp_fg += src.block(1);
    this->apply_B2(dst.block(1), tmp_fg);
  }

private:
  const Action Ct, C2_T;
  mutable VectorType tmp_bg, tmp_fg;
};

} // namespace OP4FDD

#endif
