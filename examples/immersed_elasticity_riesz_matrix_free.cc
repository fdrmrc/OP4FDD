// =====================================================================
//  MATRIX-FREE version of immersed_elasticity_riesz_mpi.cc.
//
//  Same problem, same discretisation and the SAME block-diagonal Riesz-map
//  (Mardal-Winther) preconditioner:
//
//     [ A1    0    C^T ] [u ]   [f1]
//     [ 0     A2  -M   ] [u2] = [f2]
//     [ C    -M    0   ] [l ]   [0 ]
//
//     B = diag( A1^{-1}, (A2 + c_M*M_im)^{-1},
//               M_L^{-1}(K_eff + c_M_modulus*M_L)M_L^{-1} )
//
//  (the preconditioner itself is defined in riesz_preconditioners.h)
//
//  The multiplier has its OWN space Lambda = [FE_Q(p_mult)]^d on the immersed
//  mesh ("FE degree multiplier"), so the constraint operator
//  C_2(mu, v_2) = int_{Omega2} mu . v_2 is in general RECTANGULAR; it degenerates
//  to the square immersed mass matrix exactly when p_mult = p_im, which is what
//  "FE degree multiplier = 0" selects. B3 lives on Lambda accordingly: M_L is
//  the multiplier mass matrix and K_eff the harmonic-mean elasticity form on
//  Lambda.
//
//  but NOTHING is assembled any more except the coupling matrix Ct, which is
//  intrinsically non-matching and has no matrix-free counterpart. A1, A2, M and
//  K_eff + c_M_modulus*M are evaluated with deal.II's matrix-free framework, and
//  the two primal Riesz blocks are inverted by matrix-free GEOMETRIC MULTIGRID.
//
//  It declares every parameter the baseline program declares, so the very same
//  .prm file drives both binaries and the results can be compared line by line.
//
//  ------------------------------------------------------------------------
//  BOTH GRIDS ARE parallel::distributed, THANKS TO PARTICLES
//  ------------------------------------------------------------------------
//  NonMatching::create_coupling_mass_matrix cannot be used with a distributed
//  IMMERSED grid: it loops over every immersed active cell and calls
//  cell->get_dof_indices() unguarded, which asserts on artificial cells. That
//  used to force Omega2 onto a parallel::shared::Triangulation with
//  allow_artificial_cells = false, i.e. a full copy of the immersed mesh on
//  every rank.
//
//  setup_coupling() therefore assembles Ct with PARTICLES instead: one particle
//  per immersed quadrature point, carrying the immersed shape values, dof
//  indices and components as properties. deal.II migrates each particle to the
//  rank owning the background cell that contains it, so the immersed side is
//  never queried from the background loop and both triangulations can be fully
//  distributed. Omega2's storage and its dof handling are now partitioned like
//  everything else.
//
//  The multigrid uses GLOBAL COARSENING on both grids. With both grids
//  distributed the classic local-smoothing hierarchy would now be available
//  too, but global coarsening needs no level DoFs, keeps one code path for the
//  two blocks, and leaves the triangulations exactly as the assembled baseline
//  builds them (no construct_multigrid_hierarchy, no mesh-smoothing flag), so
//  the comparison between the two programs stays honest.
//
//  ------------------------------------------------------------------------
//  WHY EVERY PIECE OF B IS A FIXED LINEAR OPERATOR
//  ------------------------------------------------------------------------
//  MINRES is only valid for a preconditioner that is a fixed SPD *linear*
//  operator. Three consequences, all deliberate:
//
//   * The requested number of V-cycles is applied as a STATIONARY iteration
//     z <- z + V(b - Az), never as a Krylov solve. Then I - T_n A = (I - VA)^n,
//     i.e. T_n = A^{-1}(I - (I - VA)^n), which is symmetric because
//     A(I-VA)^n = (I-AV)^n A. This is exactly what ML's "n_cycles" does in the
//     baseline, so the two are directly comparable.
//   * The coarse-grid solve is a Chebyshev polynomial (step-37's
//     MGCoarseGridApplySmoother with smoothing_range = 1e-3), not a CG solve:
//     a Krylov coarse solver would make B depend on the right-hand side.
//   * M^{-1} in the third block is a fixed-degree Chebyshev polynomial. Being
//     p(D^{-1}M)D^{-1} = D^{-1/2} p(D^{-1/2}MD^{-1/2}) D^{-1/2}, it is
//     symmetric, so B3 = Cheb(M) (K_eff + c_M_modulus M) Cheb(M) is a
//     congruence of an SPD matrix and stays SPD. Its spectral interval is fixed
//     once, at initialize() time, from a Lanczos estimate of BOTH extreme
//     eigenvalues of D^{-1}M rather than from a smoothing_range guess --
//     kappa(D^{-1}M) grows with the polynomial degree, so a hard-wired range is
//     not p-robust.
//
//  Run with:
//     mpirun -np <N> ./immersed_elasticity_riesz_matrix_free <file.prm> [dim]
// =====================================================================

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/mg_level_object.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/types.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_minres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/operators.h>
#include <deal.II/matrix_free/tools.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/multigrid.h>
#include <deal.II/non_matching/coupling.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/rtree.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/particles/particle_handler.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "riesz_preconditioners.h"

using namespace dealii;

using Number = double;
using VectorType = LinearAlgebra::distributed::Vector<Number>;
using BlockVectorType = LinearAlgebra::distributed::BlockVector<Number>;

// The coupling matrix Ct is the one object that cannot go matrix-free.
// TrilinosWrappers::SparseMatrix::vmult/Tvmult are documented (and explicitly
// instantiated) for LinearAlgebra::distributed::Vector<double>: they take an
// Epetra view over the locally owned range, which is exactly the [begin(),
// end()) range of a distributed vector. So it interoperates with everything
// below.
using CouplingMatrixType = TrilinosWrappers::SparseMatrix;

// ---------------------------------------------------------------------------
// Settings of one matrix-free multigrid block.
// ---------------------------------------------------------------------------
// The defaults are the values measured to plateau on the 2D baseline test case
// (see parameters_immersed_elasticity_riesz_mf.prm), so that feeding the
// BASELINE parameter file -- which has no GMG subsections -- to this program
// already produces the converged configuration.
struct GMGSettings {
  unsigned int n_cycles = 3;
  unsigned int smoother_sweeps = 5;
  double smoothing_range = 15.;
};

// ---------------------------------------------------------------------------
// Parameters. Every entry the baseline program declares is declared here too,
// so that parameters_immersed_elasticity_riesz.prm can be fed to both binaries
// unchanged. The ones that have no meaning without assembled matrices
// ("Use direct solver for diagonal blocks", the two AMG subsections,
// "Export matrices for eigs-analysis") are accepted and ignored, with a
// warning.
// ---------------------------------------------------------------------------
template <int dim> class ProblemParameters : public ParameterAcceptor {
public:
  ProblemParameters();

  std::string output_directory = ".";

  unsigned int initial_background_refinement = 4;
  unsigned int initial_immersed_refinement = 1;

  std::string name_of_background_grid = "hyper_cube";
  std::string arguments_for_background_grid = "-1: 1: true";
  std::string name_of_immersed_grid = "hyper_cube";
  std::string arguments_for_immersed_grid = "-0.24: 0.44: true";

  double immersed_rotation_angle_deg = 0.;
  std::vector<double> immersed_rotation_axis{0., 1., 0.};

  unsigned int n_refinement_cycles = 5;

  mutable double lambda_background = 2.;
  mutable double mu_background = 1.;
  mutable double lambda_immersed = 20.;
  mutable double mu_immersed = 10.;

  std::list<types::boundary_id> dirichlet_ids{0, 1, 2, 3};

  unsigned int background_space_finite_element_degree = 1;
  unsigned int immersed_space_finite_element_degree = 1;
  // 0 means "same space as the immersed primal", which reproduces the
  // equal-order formulation exactly (C_2 is then the immersed mass matrix).
  unsigned int multiplier_space_finite_element_degree = 0;
  unsigned int coupling_quadrature_order = 3;

  bool do_sanity_checks = true;
  bool export_matrices_for_eig_analysis = false;  // ignored
  bool use_direct_solver_diagonal_blocks = false; // ignored
  double immersed_block_mass_weight = -1.;

  bool use_block_triangular_fgmres = false;

  // Accepted for prm compatibility with the baseline, ignored here.
  unsigned int amg_bg_n_cycles = 1;
  unsigned int amg_bg_smoother_sweeps = 3;
  double amg_bg_aggregation_threshold = 1e-2;
  unsigned int amg_im_n_cycles = 1;
  unsigned int amg_im_smoother_sweeps = 3;
  double amg_im_aggregation_threshold = 1e-2;
  std::string amg_bg_smoother_type = "Chebyshev";
  std::string amg_im_smoother_type = "Chebyshev";

  // ---- matrix-free specific ----
  GMGSettings gmg_bg;
  GMGSettings gmg_im;
  unsigned int mass_chebyshev_degree = 10;
  double mass_chebyshev_range = 0.;
  bool verify_matrix_free_operators = false;

  mutable ParameterAcceptorProxy<ReductionControl> outer_solver_control;

  ParameterAcceptorProxy<Functions::ParsedFunction<dim>> f_1;
  ParameterAcceptorProxy<Functions::ParsedFunction<dim>> f_2_minus_f;
};

template <int dim>
ProblemParameters<dim>::ProblemParameters()
    : ParameterAcceptor("Immersed Elasticity Problem/"),
      outer_solver_control("Outer solver control"),
      f_1("Right hand side f_1", dim),
      f_2_minus_f("Right hand side f_2 - f", dim) {
  add_parameter("FE degree background", background_space_finite_element_degree,
                "", this->prm, Patterns::Integer(1));
  add_parameter("FE degree immersed", immersed_space_finite_element_degree,
                "Degree of the immersed PRIMAL space.", this->prm,
                Patterns::Integer(1));
  add_parameter(
      "FE degree multiplier", multiplier_space_finite_element_degree,
      "Degree of the Lagrange multiplier space, an [FE_Q]^d on the immersed "
      "mesh. 0 means 'same as the immersed primal', in which case the "
      "constraint operator C_2 = <lambda, v_2> is the square immersed mass "
      "matrix and the formulation is the equal-order one. Any other value "
      "makes C_2 genuinely RECTANGULAR.",
      this->prm, Patterns::Integer(0));
  add_parameter("Coupling quadrature order", coupling_quadrature_order);
  add_parameter("Output directory", output_directory);
  add_parameter("lambda background", lambda_background);
  add_parameter("mu background", mu_background);
  add_parameter("lambda immersed", lambda_immersed);
  add_parameter("mu immersed", mu_immersed);
  add_parameter("Homogeneous Dirichlet boundary ids", dirichlet_ids);
  add_parameter("Perform sanity checks", do_sanity_checks,
                "Check the constraint residual after solve().");
  add_parameter("Export matrices for eigs-analysis",
                export_matrices_for_eig_analysis,
                "Ignored: this program never assembles the blocks.");
  add_parameter("Use direct solver for diagonal blocks",
                use_direct_solver_diagonal_blocks,
                "Ignored: the diagonal blocks are always inverted by "
                "matrix-free geometric multigrid here. Accepted so that the "
                "baseline parameter file can be reused unchanged.");
  add_parameter("Use block-triangular version with FGMRES",
                use_block_triangular_fgmres,
                "Use the block upper-triangular Riesz preconditioner with "
                "FGMRES instead of the block-diagonal one with MINRES.");
  add_parameter("Immersed block mass weight", immersed_block_mass_weight,
                "Weight w of the mass term in B2 = (A2 + w*M)^{-1}. "
                "Non-positive selects the default w = c_M.");
  add_parameter("Verify matrix-free operators", verify_matrix_free_operators,
                "Assemble A1, A2 and M once and compare their vmult against "
                "the matrix-free evaluation. Debugging aid: it allocates the "
                "very matrices this program exists to avoid.");

  enter_subsection("Grid generation");
  {
    add_parameter("Background grid generator", name_of_background_grid);
    add_parameter("Background grid generator arguments",
                  arguments_for_background_grid);
    add_parameter("Immersed grid generator", name_of_immersed_grid);
    add_parameter("Immersed grid generator arguments",
                  arguments_for_immersed_grid);
    add_parameter("Immersed grid rotation angle (degrees)",
                  immersed_rotation_angle_deg,
                  "Rotate the immersed grid about the ORIGIN.");
    add_parameter("Immersed grid rotation axis", immersed_rotation_axis,
                  "Rotation axis, 3D only.");
  }
  leave_subsection();

  enter_subsection("Refinement and remeshing");
  {
    add_parameter("Initial background refinement",
                  initial_background_refinement);
    add_parameter("Initial immersed refinement", initial_immersed_refinement);
    add_parameter("Refinemented cycles", n_refinement_cycles);
  }
  leave_subsection();

  // ---- declared for prm compatibility only ----
  enter_subsection("AMG background block (A1)");
  {
    add_parameter("Number of cycles", amg_bg_n_cycles, "Ignored (see GMG).");
    add_parameter("Smoother sweeps", amg_bg_smoother_sweeps, "Ignored.");
    add_parameter("Aggregation threshold", amg_bg_aggregation_threshold,
                  "Ignored.");
    add_parameter("Smoother type", amg_bg_smoother_type, "Ignored.");
  }
  leave_subsection();

  enter_subsection("AMG immersed block (A2 + c*M)");
  {
    add_parameter("Number of cycles", amg_im_n_cycles, "Ignored (see GMG).");
    add_parameter("Smoother sweeps", amg_im_smoother_sweeps, "Ignored.");
    add_parameter("Aggregation threshold", amg_im_aggregation_threshold,
                  "Ignored.");
    add_parameter("Smoother type", amg_im_smoother_type, "Ignored.");
  }
  leave_subsection();

  // ---- the settings that actually drive this program ----
  enter_subsection("GMG background block (A1)");
  {
    add_parameter("Number of cycles", gmg_bg.n_cycles,
                  "Number of V-cycles applied per preconditioner application, "
                  "as a stationary iteration (see the header).");
    add_parameter("Smoother sweeps", gmg_bg.smoother_sweeps,
                  "Degree of the Chebyshev smoother, i.e. the number of "
                  "smoothing steps per level.");
    add_parameter("Smoothing range", gmg_bg.smoothing_range,
                  "Chebyshev smoothing range on levels > 0.");
  }
  leave_subsection();

  enter_subsection("GMG immersed block (A2 + c*M)");
  {
    add_parameter("Number of cycles", gmg_im.n_cycles);
    add_parameter("Smoother sweeps", gmg_im.smoother_sweeps);
    add_parameter("Smoothing range", gmg_im.smoothing_range);
  }
  leave_subsection();

  enter_subsection("Immersed mass inverse (Chebyshev)");
  {
    add_parameter("Degree", mass_chebyshev_degree,
                  "Degree of the Chebyshev polynomial approximating M^{-1} in "
                  "the third Riesz block.");
    add_parameter(
        "Smoothing range", mass_chebyshev_range,
        "Spectral interval [lambda_max/range, lambda_max] the polynomial is "
        "built on. A value BELOW 1 (the default) makes PreconditionChebyshev "
        "estimate BOTH extreme eigenvalues by Lanczos instead, which is what "
        "this block wants: unlike a smoother, it has to approximate the FULL "
        "inverse. It is also the only p-robust choice -- see the header of the "
        "parameter file.");
  }
  leave_subsection();

  outer_solver_control.declare_parameters_call_back.connect([]() -> void {
    ParameterAcceptor::prm.set("Max steps", "2000");
    ParameterAcceptor::prm.set("Reduction", "1.e-6");
    ParameterAcceptor::prm.set("Tolerance", "1.e-9");
    ParameterAcceptor::prm.set("Log history", "false");
    ParameterAcceptor::prm.set("Log result", "true");
  });
}

// ---------------------------------------------------------------------------
// The one matrix-free operator this program needs:
//
//     (rho*u, v) + lambda*(div u, div v) + 2*mu*(eps(u), eps(v))
//
// Every block is an instance of it:
//     A1                    = (0,           lambda_1,   mu_1  )
//     A2                    = (0,           d_lambda,   d_mu  )
//     M                     = (1,           0,          0     )
//     A2 + c_M*M            = (c_M,         d_lambda,   d_mu  )
//     K_eff + c_M_modulus*M = (c_M_modulus, lambda_eff, mu_eff)
//
// Note that 2*mu*(eps(u):eps(v)) is submitted as the gradient test term
// 2*mu*eps(u) : grad(v): the two agree because eps(u) is symmetric, and this
// avoids symmetrising the test function.
// ---------------------------------------------------------------------------
template <int dim, int fe_degree>
class ElasticityOperator : public MatrixFreeOperators::Base<dim, VectorType> {
public:
  using FEEvalType = FEEvaluation<dim, fe_degree, fe_degree + 1, dim, Number>;

  ElasticityOperator() = default;

  void set_coefficients(const double rho_in, const double lambda_in,
                        const double mu_in) {
    rho = rho_in;
    lambda = lambda_in;
    mu = mu_in;
  }

  void compute_diagonal() override;

  // The integrand, shared by the cell loop and by the diagonal computation so
  // that the two can never drift apart.
  void do_cell(FEEvalType &phi) const {
    const EvaluationFlags::EvaluationFlags flags =
        (rho != 0.) ? (EvaluationFlags::values | EvaluationFlags::gradients)
                    : EvaluationFlags::gradients;
    phi.evaluate(flags);
    for (unsigned int q = 0; q < phi.n_q_points; ++q) {
      const Tensor<2, dim, VectorizedArray<Number>> grad = phi.get_gradient(q);

      VectorizedArray<Number> div = grad[0][0];
      for (unsigned int d = 1; d < dim; ++d)
        div += grad[d][d];

      Tensor<2, dim, VectorizedArray<Number>> stress;
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int e = 0; e < dim; ++e)
          stress[d][e] = mu * (grad[d][e] + grad[e][d]); // = 2*mu*eps(u)
      for (unsigned int d = 0; d < dim; ++d)
        stress[d][d] += lambda * div;

      phi.submit_gradient(stress, q);
      if (rho != 0.)
        phi.submit_value(rho * phi.get_value(q), q);
    }
    phi.integrate(flags);
  }

private:
  void apply_add(VectorType &dst, const VectorType &src) const override {
    this->data->cell_loop(&ElasticityOperator::local_apply, this, dst, src);
  }

  void
  local_apply(const MatrixFree<dim, Number> &data, VectorType &dst,
              const VectorType &src,
              const std::pair<unsigned int, unsigned int> &cell_range) const {
    FEEvalType phi(data);
    for (unsigned int cell = cell_range.first; cell < cell_range.second;
         ++cell) {
      phi.reinit(cell);
      phi.read_dof_values(src);
      do_cell(phi);
      phi.distribute_local_to_global(dst);
    }
  }

  double rho = 0., lambda = 0., mu = 0.;
};

template <int dim, int fe_degree>
void ElasticityOperator<dim, fe_degree>::compute_diagonal() {
  Assert(this->data.get() != nullptr, ExcNotInitialized());

  this->inverse_diagonal_entries =
      std::make_shared<DiagonalMatrix<VectorType>>();
  this->diagonal_entries = std::make_shared<DiagonalMatrix<VectorType>>();
  VectorType &inverse_diagonal = this->inverse_diagonal_entries->get_vector();
  VectorType &diagonal = this->diagonal_entries->get_vector();
  this->initialize_dof_vector(inverse_diagonal);
  this->initialize_dof_vector(diagonal);

  const std::function<void(FEEvalType &)> cell_operation(
      [this](FEEvalType &phi) { this->do_cell(phi); });
  MatrixFreeTools::compute_diagonal(*this->data, diagonal, cell_operation);

  // Constrained rows would otherwise carry a zero diagonal.
  this->set_constrained_entries_to_one(diagonal);

  inverse_diagonal = diagonal;
  for (unsigned int i = 0; i < inverse_diagonal.locally_owned_size(); ++i) {
    Assert(inverse_diagonal.local_element(i) > 0.,
           ExcMessage("The diagonal of an SPD operator must be positive."));
    inverse_diagonal.local_element(i) = 1. / inverse_diagonal.local_element(i);
  }
}

// ---------------------------------------------------------------------------
// A matrix-free multigrid block: it owns the coarsening sequence, one
// MatrixFree + one operator per level, the transfer, the smoothers and the
// coarse solver, plus any number of auxiliary FINEST-LEVEL operators that share
// the finest MatrixFree object (for the immersed block that is A2).
//
// fe_degree has to be a compile-time constant for the fast matrix-free kernels,
// which is why the implementation is hidden behind this dim-only interface: the
// background and the immersed space can then pick their degrees independently
// without instantiating the cross product.
// ---------------------------------------------------------------------------
template <int dim> class MatrixFreeBlockBase {
public:
  virtual ~MatrixFreeBlockBase() = default;

  virtual void setup(const Mapping<dim> &mapping,
                     const Triangulation<dim> &tria,
                     const std::list<types::boundary_id> &dirichlet_ids,
                     const std::array<double, 3> &mg_coefficients,
                     const std::vector<std::array<double, 3>> &aux_coefficients,
                     const GMGSettings &gmg) = 0;

  virtual void initialize_dof_vector(VectorType &v) const = 0;

  // Finest-level application of the operator the multigrid inverts.
  virtual void vmult_mg_operator(VectorType &dst,
                                 const VectorType &src) const = 0;
  // Finest-level application of auxiliary operator `index`.
  virtual void vmult_aux(const unsigned int index, VectorType &dst,
                         const VectorType &src) const = 0;

  virtual void apply_inverse(VectorType &dst, const VectorType &src) const = 0;

  virtual const DoFHandler<dim> &get_dof_handler() const = 0;
  virtual const AffineConstraints<double> &get_constraints() const = 0;
  virtual unsigned int n_levels() const = 0;
};

template <int dim, int fe_degree>
class MatrixFreeBlock : public MatrixFreeBlockBase<dim> {
public:
  using OperatorType = ElasticityOperator<dim, fe_degree>;
  using SmootherType = PreconditionChebyshev<OperatorType, VectorType,
                                             DiagonalMatrix<VectorType>>;
  using TransferType = MGTransferMatrixFree<dim, Number>;

  explicit MatrixFreeBlock(const FiniteElement<dim> &fe) : fe(fe.clone()) {}

  void setup(const Mapping<dim> &mapping, const Triangulation<dim> &tria,
             const std::list<types::boundary_id> &dirichlet_ids,
             const std::array<double, 3> &mg_coefficients,
             const std::vector<std::array<double, 3>> &aux_coefficients,
             const GMGSettings &gmg) override;

  void initialize_dof_vector(VectorType &v) const override {
    matrix_free[max_level]->initialize_dof_vector(v);
  }

  void vmult_mg_operator(VectorType &dst,
                         const VectorType &src) const override {
    mg_operators[max_level].vmult(dst, src);
  }

  void vmult_aux(const unsigned int index, VectorType &dst,
                 const VectorType &src) const override {
    AssertIndexRange(index, aux_operators.size());
    aux_operators[index]->vmult(dst, src);
  }

  void apply_inverse(VectorType &dst, const VectorType &src) const override;

  const DoFHandler<dim> &get_dof_handler() const override {
    return *dof_handlers[max_level];
  }
  const AffineConstraints<double> &get_constraints() const override {
    return *constraints[max_level];
  }
  unsigned int n_levels() const override { return max_level + 1; }

private:
  std::unique_ptr<FiniteElement<dim>> fe;

  GMGSettings settings;
  unsigned int max_level = 0;

  // Coarse triangulations (the last entry aliases the input triangulation).
  std::vector<std::shared_ptr<const Triangulation<dim>>> level_triangulations;
  std::vector<std::unique_ptr<DoFHandler<dim>>> dof_handlers;
  std::vector<std::unique_ptr<AffineConstraints<double>>> constraints;
  std::vector<std::shared_ptr<MatrixFree<dim, Number>>> matrix_free;

  MGLevelObject<OperatorType> mg_operators;
  MGLevelObject<std::shared_ptr<MGTwoLevelTransfer<dim, VectorType>>>
      two_level_transfers;

  std::unique_ptr<TransferType> transfer;
  std::unique_ptr<mg::Matrix<VectorType>> mg_matrix;
  std::unique_ptr<
      MGSmootherPrecondition<OperatorType, SmootherType, VectorType>>
      mg_smoother;
  std::unique_ptr<MGCoarseGridApplySmoother<VectorType>> mg_coarse;
  std::unique_ptr<Multigrid<VectorType>> mg;
  std::unique_ptr<PreconditionMG<dim, VectorType, TransferType>>
      mg_preconditioner;

  // Only used for a single-level grid (see setup()).
  std::unique_ptr<SmootherType> plain_chebyshev;

  std::vector<std::unique_ptr<OperatorType>> aux_operators;

  mutable VectorType residual, correction;
};

template <int dim, int fe_degree>
void MatrixFreeBlock<dim, fe_degree>::setup(
    const Mapping<dim> &mapping, const Triangulation<dim> &tria,
    const std::list<types::boundary_id> &dirichlet_ids,
    const std::array<double, 3> &mg_coefficients,
    const std::vector<std::array<double, 3>> &aux_coefficients,
    const GMGSettings &gmg) {
  settings = gmg;

  // Tear the previous cycle down in reverse construction order: these objects
  // hold references into each other and into the level data below.
  mg_preconditioner.reset();
  mg.reset();
  mg_coarse.reset();
  mg_smoother.reset();
  mg_matrix.reset();
  transfer.reset();
  plain_chebyshev.reset();
  aux_operators.clear();

  // ---- 1. geometric coarsening sequence -----------------------------------
  // This is what makes the whole thing work on the immersed grid: it needs no
  // level DoFs, and for parallel::shared it propagates with_artificial_cells().
  level_triangulations =
      MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
          tria);
  max_level = level_triangulations.size() - 1;

  // ---- 2. per-level DoFs, constraints, MatrixFree, operator ---------------
  dof_handlers.clear();
  constraints.clear();
  matrix_free.clear();
  dof_handlers.resize(max_level + 1);
  constraints.resize(max_level + 1);
  matrix_free.resize(max_level + 1);
  mg_operators.resize(0, max_level);

  typename MatrixFree<dim, Number>::AdditionalData additional_data;
  additional_data.tasks_parallel_scheme =
      MatrixFree<dim, Number>::AdditionalData::none;
  additional_data.mapping_update_flags =
      update_values | update_gradients | update_JxW_values;

  for (unsigned int l = 0; l <= max_level; ++l) {
    dof_handlers[l] =
        std::make_unique<DoFHandler<dim>>(*level_triangulations[l]);
    dof_handlers[l]->distribute_dofs(*fe);

    constraints[l] = std::make_unique<AffineConstraints<double>>();
    const IndexSet relevant =
        DoFTools::extract_locally_relevant_dofs(*dof_handlers[l]);
    constraints[l]->reinit(dof_handlers[l]->locally_owned_dofs(), relevant);
    for (const types::boundary_id id : dirichlet_ids)
      VectorTools::interpolate_boundary_values(
          *dof_handlers[l], id, Functions::ZeroFunction<dim>(dim),
          *constraints[l]);
    constraints[l]->close();

    matrix_free[l] = std::make_shared<MatrixFree<dim, Number>>();
    matrix_free[l]->reinit(mapping, *dof_handlers[l], *constraints[l],
                           QGauss<1>(fe_degree + 1), additional_data);

    mg_operators[l].set_coefficients(mg_coefficients[0], mg_coefficients[1],
                                     mg_coefficients[2]);
    mg_operators[l].initialize(matrix_free[l]);
    mg_operators[l].compute_diagonal();
  }

  // ---- 3. auxiliary finest-level operators, sharing that MatrixFree -------
  for (const auto &c : aux_coefficients) {
    auto op = std::make_unique<OperatorType>();
    op->set_coefficients(c[0], c[1], c[2]);
    op->initialize(matrix_free[max_level]);
    aux_operators.push_back(std::move(op));
  }

  initialize_dof_vector(residual);
  initialize_dof_vector(correction);

  // ---- 4. multigrid ------------------------------------------------------
  // A single-level grid has no hierarchy to build; fall back to a plain
  // Chebyshev iteration on the finest (= only) operator. This is not a user
  // option: it only triggers for a coarse mesh that was never refined.
  if (max_level == 0) {
    typename SmootherType::AdditionalData data;
    data.degree = settings.smoother_sweeps;
    data.smoothing_range = settings.smoothing_range;
    data.eig_cg_n_iterations = 20;
    data.preconditioner = mg_operators[max_level].get_matrix_diagonal_inverse();
    plain_chebyshev = std::make_unique<SmootherType>();
    plain_chebyshev->initialize(mg_operators[max_level], data);
    return;
  }

  // The collection must span the SAME level range as the operators, 0..max,
  // with entry 0 left empty: MGTransferMatrixFree only ever dereferences
  // entries min_level+1 .. max_level, and takes its level range from here. A
  // range starting at 1 silently shifts the whole hierarchy by one level.
  two_level_transfers.resize(0, max_level);
  for (unsigned int l = 1; l <= max_level; ++l) {
    two_level_transfers[l] =
        std::make_shared<MGTwoLevelTransfer<dim, VectorType>>();
    two_level_transfers[l]->reinit(*dof_handlers[l], *dof_handlers[l - 1],
                                   *constraints[l], *constraints[l - 1]);
  }

  transfer = std::make_unique<TransferType>();
  transfer->initialize_two_level_transfers(two_level_transfers);
  transfer->build([&](const unsigned int l, VectorType &vec) {
    matrix_free[l]->initialize_dof_vector(vec);
  });

  // Smoothers: step-37's configuration. Level 0 is solved essentially exactly
  // by a Chebyshev polynomial whose degree is picked at initialize() time from
  // the eigenvalue estimate -- a FIXED polynomial afterwards, which is what
  // keeps the whole preconditioner linear.
  MGLevelObject<typename SmootherType::AdditionalData> smoother_data(0,
                                                                     max_level);
  for (unsigned int l = 0; l <= max_level; ++l) {
    if (l > 0) {
      smoother_data[l].smoothing_range = settings.smoothing_range;
      smoother_data[l].degree = settings.smoother_sweeps;
      smoother_data[l].eig_cg_n_iterations = 10;
    } else {
      smoother_data[0].smoothing_range = 1e-3;
      smoother_data[0].degree = numbers::invalid_unsigned_int;
      smoother_data[0].eig_cg_n_iterations =
          std::min<unsigned int>(mg_operators[0].m(), 200);
    }
    smoother_data[l].preconditioner =
        mg_operators[l].get_matrix_diagonal_inverse();
  }

  mg_smoother = std::make_unique<
      MGSmootherPrecondition<OperatorType, SmootherType, VectorType>>();
  mg_smoother->initialize(mg_operators, smoother_data);

  mg_coarse = std::make_unique<MGCoarseGridApplySmoother<VectorType>>();
  mg_coarse->initialize(*mg_smoother);

  mg_matrix = std::make_unique<mg::Matrix<VectorType>>(mg_operators);

  mg = std::make_unique<Multigrid<VectorType>>(
      *mg_matrix, *mg_coarse, *transfer, *mg_smoother, *mg_smoother);
  mg_preconditioner =
      std::make_unique<PreconditionMG<dim, VectorType, TransferType>>(
          *dof_handlers[max_level], *mg, *transfer);
}


// n_cycles V-cycles applied as a STATIONARY iteration:  z <- z + V(b - Az).
// The result is A^{-1}(I - (I - VA)^n), symmetric and positive definite for a
// convergent symmetric V-cycle -- see the file header.
template <int dim, int fe_degree>
void MatrixFreeBlock<dim, fe_degree>::apply_inverse(
    VectorType &dst, const VectorType &src) const {
  if (!mg_preconditioner) {
    plain_chebyshev->vmult(dst, src);
    for (unsigned int k = 1; k < settings.n_cycles; ++k) {
      mg_operators[max_level].vmult(residual, dst);
      residual.sadd(-1., 1., src);
      plain_chebyshev->vmult(correction, residual);
      dst += correction;
    }
    return;
  }

  mg_preconditioner->vmult(dst, src);
  for (unsigned int k = 1; k < settings.n_cycles; ++k) {
    mg_operators[max_level].vmult(residual, dst);
    residual.sadd(-1., 1., src); // residual = src - A*dst
    correction = 0.;
    mg_preconditioner->vmult(correction, residual);
    dst += correction;
  }
}

// Runtime dispatch on the polynomial degree.
template <int dim>
std::unique_ptr<MatrixFreeBlockBase<dim>>
create_matrix_free_block(const unsigned int degree,
                         const FiniteElement<dim> &fe) {
  switch (degree) {
  case 1:
    return std::make_unique<MatrixFreeBlock<dim, 1>>(fe);
  case 2:
    return std::make_unique<MatrixFreeBlock<dim, 2>>(fe);
  case 3:
    return std::make_unique<MatrixFreeBlock<dim, 3>>(fe);
  default:
    AssertThrow(false,
                ExcMessage("Matrix-free kernels are instantiated for FE "
                           "degrees 1, 2 and 3 only; got " +
                           std::to_string(degree) +
                           ". Add a case to create_matrix_free_block()."));
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Right-hand side assembly. Deliberately still FEValues-based, with the
// baseline's QGauss(2*degree+1): the load f_1 = -1*(x>0.6) is DISCONTINUOUS, so
// a different quadrature rule would produce a different right-hand side and the
// iteration counts would no longer be comparable with the assembled program.
// No matrix is ever built here.
// ---------------------------------------------------------------------------
template <int dim>
void assemble_rhs(const FiniteElement<dim> &fe,
                  const DoFHandler<dim> &dof_handler,
                  const AffineConstraints<double> &constraints,
                  const Function<dim> &rhs_function, VectorType &system_rhs) {
  const QGauss<dim> quad(2 * fe.degree + 1);
  FEValues<dim> fe_values(
      fe, quad, update_values | update_quadrature_points | update_JxW_values);

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  Vector<double> cell_rhs(dofs_per_cell);
  const FEValuesExtractors::Vector displacements(0);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  std::vector<Vector<double>> rhs_values(quad.size(), Vector<double>(dim));

  system_rhs = 0.;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned()) {
      cell_rhs = 0;
      fe_values.reinit(cell);
      rhs_function.vector_value_list(fe_values.get_quadrature_points(),
                                     rhs_values);

      for (unsigned int q = 0; q < quad.size(); ++q)
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const Tensor<1, dim> phi_i = fe_values[displacements].value(i, q);
          double rhs_dot_phi = 0.;
          for (unsigned int d = 0; d < dim; ++d)
            rhs_dot_phi += rhs_values[q][d] * phi_i[d];
          cell_rhs(i) += rhs_dot_phi * fe_values.JxW(q);
        }

      cell->get_dof_indices(local_dof_indices);
      constraints.distribute_local_to_global(cell_rhs, local_dof_indices,
                                             system_rhs);
    }
  system_rhs.compress(VectorOperation::add);
}

// ---------------------------------------------------------------------------
// Assembly of the full elasticity/mass matrix. Used ONLY by
// "Verify matrix-free operators", never in a production run.
// ---------------------------------------------------------------------------
template <int dim>
void assemble_reference_matrix(const FiniteElement<dim> &fe,
                               const DoFHandler<dim> &dof_handler,
                               const AffineConstraints<double> &constraints,
                               const double rho, const double lambda,
                               const double mu,
                               TrilinosWrappers::SparseMatrix &matrix) {
  const QGauss<dim> quad(2 * fe.degree + 1);
  FEValues<dim> fe_values(fe, quad,
                          update_values | update_gradients | update_JxW_values);

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  const FEValuesExtractors::Vector displacements(0);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned()) {
      cell_matrix = 0;
      fe_values.reinit(cell);
      for (unsigned int q = 0; q < quad.size(); ++q)
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const Tensor<1, dim> phi_i = fe_values[displacements].value(i, q);
          const SymmetricTensor<2, dim> eps_i =
              fe_values[displacements].symmetric_gradient(i, q);
          const double div_i = fe_values[displacements].divergence(i, q);
          for (unsigned int j = 0; j <= i; ++j) {
            const Tensor<1, dim> phi_j = fe_values[displacements].value(j, q);
            const SymmetricTensor<2, dim> eps_j =
                fe_values[displacements].symmetric_gradient(j, q);
            const double div_j = fe_values[displacements].divergence(j, q);
            cell_matrix(i, j) +=
                (rho * (phi_i * phi_j) + lambda * div_i * div_j +
                 2. * mu * (eps_i * eps_j)) *
                fe_values.JxW(q);
          }
        }
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        for (unsigned int j = i + 1; j < dofs_per_cell; ++j)
          cell_matrix(i, j) = cell_matrix(j, i);

      cell->get_dof_indices(local_dof_indices);
      constraints.distribute_local_to_global(cell_matrix, local_dof_indices,
                                             matrix);
    }
  matrix.compress(VectorOperation::add);
}

// ---------------------------------------------------------------------------
// C_2, the constraint operator pairing the multiplier with the immersed primal
// field:
//
//     C_2(mu, v_2) = int_{Omega2} mu . v_2      ->   M : V_im -> Lambda'
//
// When the two spaces coincide this IS the square immersed mass matrix; when
// they differ (say Q2 primal against a Q1 multiplier) it is genuinely
// RECTANGULAR, n_mult x n_im. Both fields live on the same immersed mesh, so no
// non-matching machinery is needed -- only the background coupling Ct is
// non-matching. One MatrixFree holds both immersed DoFHandlers (index 0 =
// primal, index 1 = multiplier) and the two actions are plain evaluations of
// one field against the other:
//
//     (M u2)_j = int phi_j^{mult} . u2          (transpose: (M^T l)_i = int phi_i^{im} . l)
//
// The shared quadrature is QGauss(max(deg_im, deg_mult) + 1), which integrates
// the product exactly on affine cells and reduces to the equal-order rule when
// the degrees match.
// ---------------------------------------------------------------------------
template <int dim> class MultiplierCouplingBase {
public:
  virtual ~MultiplierCouplingBase() = default;
  virtual void setup(const Mapping<dim> &mapping, const DoFHandler<dim> &dh_im,
                     const AffineConstraints<double> &c_im,
                     const DoFHandler<dim> &dh_mult,
                     const AffineConstraints<double> &c_mult) = 0;
  // M : primal -> multiplier
  virtual void vmult(VectorType &dst_mult, const VectorType &src_im) const = 0;
  // M^T : multiplier -> primal
  virtual void Tvmult(VectorType &dst_im, const VectorType &src_mult) const = 0;
  virtual void initialize_multiplier_vector(VectorType &v) const = 0;
};

template <int dim, int deg_im, int deg_mult>
class MultiplierCoupling : public MultiplierCouplingBase<dim> {
public:
  static constexpr int n_q = (deg_im > deg_mult ? deg_im : deg_mult) + 1;
  using FEEvalPrimal = FEEvaluation<dim, deg_im, n_q, dim, Number>;
  using FEEvalMult = FEEvaluation<dim, deg_mult, n_q, dim, Number>;

  void setup(const Mapping<dim> &mapping, const DoFHandler<dim> &dh_im,
             const AffineConstraints<double> &c_im,
             const DoFHandler<dim> &dh_mult,
             const AffineConstraints<double> &c_mult) override {
    typename MatrixFree<dim, Number>::AdditionalData additional_data;
    additional_data.tasks_parallel_scheme =
        MatrixFree<dim, Number>::AdditionalData::none;
    additional_data.mapping_update_flags = update_values | update_JxW_values;

    const std::vector<const DoFHandler<dim> *> dhs{&dh_im, &dh_mult};
    const std::vector<const AffineConstraints<double> *> cs{&c_im, &c_mult};
    const std::vector<Quadrature<1>> quads{QGauss<1>(n_q)};
    matrix_free.reinit(mapping, dhs, cs, quads, additional_data);
  }

  void vmult(VectorType &dst_mult, const VectorType &src_im) const override {
    dst_mult = 0.;
    matrix_free.template cell_loop<VectorType, VectorType>(
        [](const auto &data, auto &dst, const auto &src, const auto &range) {
          FEEvalPrimal phi(data, 0);
          FEEvalMult psi(data, 1);
          for (unsigned int cell = range.first; cell < range.second; ++cell) {
            phi.reinit(cell);
            psi.reinit(cell);
            phi.gather_evaluate(src, EvaluationFlags::values);
            for (unsigned int q = 0; q < psi.n_q_points; ++q)
              psi.submit_value(phi.get_value(q), q);
            psi.integrate_scatter(EvaluationFlags::values, dst);
          }
        },
        dst_mult, src_im);
  }

  void Tvmult(VectorType &dst_im, const VectorType &src_mult) const override {
    dst_im = 0.;
    matrix_free.template cell_loop<VectorType, VectorType>(
        [](const auto &data, auto &dst, const auto &src, const auto &range) {
          FEEvalPrimal phi(data, 0);
          FEEvalMult psi(data, 1);
          for (unsigned int cell = range.first; cell < range.second; ++cell) {
            phi.reinit(cell);
            psi.reinit(cell);
            psi.gather_evaluate(src, EvaluationFlags::values);
            for (unsigned int q = 0; q < phi.n_q_points; ++q)
              phi.submit_value(psi.get_value(q), q);
            phi.integrate_scatter(EvaluationFlags::values, dst);
          }
        },
        dst_im, src_mult);
  }

  void initialize_multiplier_vector(VectorType &v) const override {
    matrix_free.initialize_dof_vector(v, 1);
  }

private:
  MatrixFree<dim, Number> matrix_free;
};

// deg_im and deg_mult are independent compile-time constants, so the factory
// dispatches on the pair. Degrees 1..3 are instantiated for each.
template <int dim, int deg_im>
std::unique_ptr<MultiplierCouplingBase<dim>>
create_multiplier_coupling_im(const unsigned int deg_mult) {
  switch (deg_mult) {
  case 1:
    return std::make_unique<MultiplierCoupling<dim, deg_im, 1>>();
  case 2:
    return std::make_unique<MultiplierCoupling<dim, deg_im, 2>>();
  case 3:
    return std::make_unique<MultiplierCoupling<dim, deg_im, 3>>();
  default:
    AssertThrow(false, ExcMessage("Multiplier degrees 1, 2, 3 only; got " +
                                  std::to_string(deg_mult) + "."));
    return nullptr;
  }
}

template <int dim>
std::unique_ptr<MultiplierCouplingBase<dim>>
create_multiplier_coupling(const unsigned int deg_im,
                           const unsigned int deg_mult) {
  switch (deg_im) {
  case 1:
    return create_multiplier_coupling_im<dim, 1>(deg_mult);
  case 2:
    return create_multiplier_coupling_im<dim, 2>(deg_mult);
  case 3:
    return create_multiplier_coupling_im<dim, 3>(deg_mult);
  default:
    AssertThrow(false, ExcMessage("Immersed degrees 1, 2, 3 only; got " +
                                  std::to_string(deg_im) + "."));
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// The ingredients of the multiplier Riesz block, now living on the MULTIPLIER
// space rather than on the immersed primal one:
//
//     B3 = M_L^{-1} (K_eff + c_M_modulus * M_L) M_L^{-1}
//
// B3 itself is applied by OP4FDD::RieszPreconditioner, from the two actions
// provided here (vmult_mass_inverse() and vmult_middle()).
//
// with M_L the multiplier mass matrix and K_eff the elasticity form with the
// harmonic-mean Lame parameters, both assembled on Lambda. When the multiplier
// space equals the immersed primal space this is bit-for-bit the block the
// equal-order code applied.
//
// M_L^{-1} is a fixed-degree Chebyshev polynomial whose spectral interval comes
// from a Lanczos estimate of BOTH extreme eigenvalues (smoothing range < 1),
// the only p-robust choice: kappa(D^{-1}M) grows with the polynomial degree.
// ---------------------------------------------------------------------------
template <int dim> class MultiplierRieszBase {
public:
  virtual ~MultiplierRieszBase() = default;
  virtual void setup(const Mapping<dim> &mapping, const DoFHandler<dim> &dh,
                     const AffineConstraints<double> &constraints,
                     const double c_M_modulus, const double lambda_eff,
                     const double mu_eff, const unsigned int cheb_degree,
                     const double cheb_range) = 0;
  virtual void initialize_dof_vector(VectorType &v) const = 0;
  virtual void vmult_mass_inverse(VectorType &dst,
                                  const VectorType &src) const = 0;
  virtual void vmult_mass(VectorType &dst, const VectorType &src) const = 0;
  virtual void vmult_middle(VectorType &dst, const VectorType &src) const = 0;
};

template <int dim, int deg_mult>
class MultiplierRiesz : public MultiplierRieszBase<dim> {
public:
  using OperatorType = ElasticityOperator<dim, deg_mult>;
  using ChebyshevType =
      PreconditionChebyshev<OperatorType, VectorType, DiagonalMatrix<VectorType>>;

  void setup(const Mapping<dim> &mapping, const DoFHandler<dim> &dh,
             const AffineConstraints<double> &constraints,
             const double c_M_modulus, const double lambda_eff,
             const double mu_eff, const unsigned int cheb_degree,
             const double cheb_range) override {
    typename MatrixFree<dim, Number>::AdditionalData additional_data;
    additional_data.tasks_parallel_scheme =
        MatrixFree<dim, Number>::AdditionalData::none;
    additional_data.mapping_update_flags =
        update_values | update_gradients | update_JxW_values;

    matrix_free = std::make_shared<MatrixFree<dim, Number>>();
    matrix_free->reinit(mapping, dh, constraints, QGauss<1>(deg_mult + 1),
                        additional_data);

    mass.set_coefficients(1., 0., 0.);
    mass.initialize(matrix_free);
    mass.compute_diagonal();

    middle.set_coefficients(c_M_modulus, lambda_eff, mu_eff);
    middle.initialize(matrix_free);

    typename ChebyshevType::AdditionalData data;
    data.degree = cheb_degree;
    data.smoothing_range = cheb_range;
    data.eig_cg_n_iterations = 20;
    data.preconditioner = mass.get_matrix_diagonal_inverse();
    mass_inverse = std::make_unique<ChebyshevType>();
    mass_inverse->initialize(mass, data);
  }

  void initialize_dof_vector(VectorType &v) const override {
    matrix_free->initialize_dof_vector(v);
  }
  void vmult_mass_inverse(VectorType &dst,
                          const VectorType &src) const override {
    mass_inverse->vmult(dst, src);
  }
  void vmult_mass(VectorType &dst, const VectorType &src) const override {
    mass.vmult(dst, src);
  }
  void vmult_middle(VectorType &dst, const VectorType &src) const override {
    middle.vmult(dst, src);
  }

private:
  std::shared_ptr<MatrixFree<dim, Number>> matrix_free;
  OperatorType mass, middle;
  std::unique_ptr<ChebyshevType> mass_inverse;
};

template <int dim>
std::unique_ptr<MultiplierRieszBase<dim>>
create_multiplier_riesz(const unsigned int deg_mult) {
  switch (deg_mult) {
  case 1:
    return std::make_unique<MultiplierRiesz<dim, 1>>();
  case 2:
    return std::make_unique<MultiplierRiesz<dim, 2>>();
  case 3:
    return std::make_unique<MultiplierRiesz<dim, 3>>();
  default:
    AssertThrow(false, ExcMessage("Multiplier degrees 1, 2, 3 only."));
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// The symmetric saddle-point operator. A1, A2 and M are matrix-free; only Ct
// is a sparse matrix.
// ---------------------------------------------------------------------------
template <int dim> class SaddlePointOperator {
public:
  SaddlePointOperator(const MatrixFreeBlockBase<dim> &block_bg,
                      const MatrixFreeBlockBase<dim> &block_fg,
                      const unsigned int aux_A2,
                      const MultiplierCouplingBase<dim> &coupling,
                      const CouplingMatrixType &Ct)
      : block_bg(block_bg), block_fg(block_fg), aux_A2(aux_A2),
        coupling(coupling), Ct(Ct) {
    block_bg.initialize_dof_vector(tmp_bg);
    block_fg.initialize_dof_vector(tmp_fg);
    coupling.initialize_multiplier_vector(tmp_mult);
  }

  void vmult(BlockVectorType &dst, const BlockVectorType &src) const {
    // row 0:  A1*u + C^T*lambda
    block_bg.vmult_mg_operator(dst.block(0), src.block(0));
    Ct.vmult(tmp_bg, src.block(2));
    dst.block(0) += tmp_bg;

    // row 1:  A2*u2 - C_2^T*lambda
    block_fg.vmult_aux(aux_A2, dst.block(1), src.block(1));
    coupling.Tvmult(tmp_fg, src.block(2));
    dst.block(1) -= tmp_fg;

    // row 2:  C*u - C_2*u2       (C = Ct^T)
    Ct.Tvmult(dst.block(2), src.block(0));
    coupling.vmult(tmp_mult, src.block(1));
    dst.block(2) -= tmp_mult;
  }

private:
  const MatrixFreeBlockBase<dim> &block_bg, &block_fg;
  const unsigned int aux_A2;
  const MultiplierCouplingBase<dim> &coupling;
  const CouplingMatrixType &Ct;
  mutable VectorType tmp_bg, tmp_fg, tmp_mult;
};

// ---------------------------------------------------------------------------
template <int dim> class ImmersedElasticityDLMMatrixFree {
public:
  ImmersedElasticityDLMMatrixFree(const ProblemParameters<dim> &prm);

  void generate_grids();
  void set_mass_weight();
  void system_setup();
  void setup_coupling();
  void assemble_right_hand_side();
  void verify_operators() const;
  unsigned int solve(const unsigned int ref_cycle);
  void output_results(const unsigned int ref_cycle) const;
  void run();

private:
  // The immersed block now carries a single auxiliary operator, A2: the mass
  // matrix and K_eff moved to the multiplier space, where they belong.
  static constexpr unsigned int aux_A2 = 0;

  // Degree actually used for the multiplier ("FE degree multiplier", or the
  // immersed primal degree when that is 0).
  unsigned int multiplier_degree() const {
    return parameters.multiplier_space_finite_element_degree > 0
               ? parameters.multiplier_space_finite_element_degree
               : parameters.immersed_space_finite_element_degree;
  }

  const ProblemParameters<dim> &parameters;

  MPI_Comm mpi_communicator;
  ConditionalOStream pcout;

  double d_lambda, d_mu, s_delta, lambda_eff, mu_eff;
  double c_M_modulus, c_M = 0.;

  parallel::distributed::Triangulation<dim> tria_bg;
  parallel::distributed::Triangulation<dim> tria_fg;

  MappingQ1<dim> mapping;

  FESystem<dim> fe_bg, fe_fg, fe_mult;

  std::unique_ptr<MatrixFreeBlockBase<dim>> block_bg, block_fg;

  // The multiplier space lives on the immersed mesh but has its own
  // DoFHandler, so it may differ from the immersed primal space.
  DoFHandler<dim> dof_handler_mult;
  AffineConstraints<double> constraints_mult;
  std::unique_ptr<MultiplierCouplingBase<dim>> coupling;  // C_2
  std::unique_ptr<MultiplierRieszBase<dim>> riesz_mult;   // B3

  CouplingMatrixType coupling_matrix; // Ct

  BlockVectorType system_rhs_block, system_solution_block;

  mutable TimerOutput computing_timer;
  mutable ConvergenceTable convergence_table;
};

template <int dim>
ImmersedElasticityDLMMatrixFree<dim>::ImmersedElasticityDLMMatrixFree(
    const ProblemParameters<dim> &prm)
    : parameters(prm), mpi_communicator(MPI_COMM_WORLD),
      pcout(std::cout, Utilities::MPI::this_mpi_process(mpi_communicator) == 0),
      tria_bg(mpi_communicator), tria_fg(mpi_communicator),
      fe_bg(FE_Q<dim>(parameters.background_space_finite_element_degree), dim),
      fe_fg(FE_Q<dim>(parameters.immersed_space_finite_element_degree), dim),
      fe_mult(FE_Q<dim>(parameters.multiplier_space_finite_element_degree > 0
                            ? parameters.multiplier_space_finite_element_degree
                            : parameters.immersed_space_finite_element_degree),
              dim),
      dof_handler_mult(tria_fg),
      computing_timer(mpi_communicator, pcout,
                      TimerOutput::every_call_and_summary,
                      TimerOutput::wall_times) {
  AssertThrow(parameters.mu_background > 0.,
              ExcMessage("mu background must be positive."));
  AssertThrow(parameters.lambda_background >= 0.,
              ExcMessage("lambda background must be non-negative."));

  d_lambda = parameters.lambda_immersed - parameters.lambda_background;
  d_mu = parameters.mu_immersed - parameters.mu_background;
  AssertThrow(d_lambda >= 0.,
              ExcMessage("lambda immersed must be >= lambda background."));
  AssertThrow(d_mu >= 0., ExcMessage("mu immersed must be >= mu background."));

  s_delta = 2. * d_mu + d_lambda;
  AssertThrow(s_delta > 0.,
              ExcMessage("The jump in the Lame parameters is zero."));

  lambda_eff = (parameters.lambda_background + d_lambda > 0.)
                   ? parameters.lambda_background * d_lambda /
                         (parameters.lambda_background + d_lambda)
                   : 0.;
  mu_eff = parameters.mu_background * d_mu / (parameters.mu_background + d_mu);
  c_M_modulus = 2. * mu_eff + lambda_eff;
  AssertThrow(c_M_modulus > 0., ExcMessage("Effective modulus is zero."));

  block_bg = create_matrix_free_block<dim>(
      parameters.background_space_finite_element_degree, fe_bg);
  block_fg = create_matrix_free_block<dim>(
      parameters.immersed_space_finite_element_degree, fe_fg);
  coupling = create_multiplier_coupling<dim>(
      parameters.immersed_space_finite_element_degree, multiplier_degree());
  riesz_mult = create_multiplier_riesz<dim>(multiplier_degree());

  pcout << "Running with " << Utilities::MPI::n_mpi_processes(mpi_communicator)
        << " MPI rank(s)  [MATRIX-FREE, geometric multigrid]\n"
        << "Background (lambda, mu) = (" << parameters.lambda_background << ", "
        << parameters.mu_background << ")\n"
        << "Immersed   (lambda, mu) = (" << parameters.lambda_immersed << ", "
        << parameters.mu_immersed << ")\n"
        << "Jump       (lambda, mu) = (" << d_lambda << ", " << d_mu
        << "),  s_delta = " << s_delta << "\n"
        << "Effective  (lambda, mu) = (" << lambda_eff << ", " << mu_eff
        << "),  c_M modulus = " << c_M_modulus << "\n"
        << "Spaces: background Q"
        << parameters.background_space_finite_element_degree
        << ", immersed primal Q"
        << parameters.immersed_space_finite_element_degree << ", multiplier Q"
        << multiplier_degree()
        << (multiplier_degree() ==
                    parameters.immersed_space_finite_element_degree
                ? "  (C_2 is the square immersed mass matrix)"
                : "  (C_2 is RECTANGULAR)")
        << std::endl;

  if (parameters.use_direct_solver_diagonal_blocks)
    pcout << "NOTE: 'Use direct solver for diagonal blocks' is ignored by the "
             "matrix-free program; the blocks are inverted by GMG."
          << std::endl;
  if (parameters.export_matrices_for_eig_analysis)
    pcout << "NOTE: 'Export matrices for eigs-analysis' is ignored: no block "
             "is ever assembled here."
          << std::endl;

  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0) {
    if (!std::filesystem::exists(parameters.output_directory))
      std::filesystem::create_directory(parameters.output_directory);
  }
}

template <int dim> void ImmersedElasticityDLMMatrixFree<dim>::generate_grids() {
  TimerOutput::Scope t(computing_timer, "Grid generation");

  GridGenerator::generate_from_name_and_arguments(
      tria_bg, parameters.name_of_background_grid,
      parameters.arguments_for_background_grid);
  tria_bg.refine_global(parameters.initial_background_refinement);

  GridGenerator::generate_from_name_and_arguments(
      tria_fg, parameters.name_of_immersed_grid,
      parameters.arguments_for_immersed_grid);
  tria_fg.refine_global(parameters.initial_immersed_refinement);

  const double rotation_angle =
      parameters.immersed_rotation_angle_deg * numbers::PI / 180.;
  if (rotation_angle != 0.) {
    if constexpr (dim == 2)
      GridTools::rotate(rotation_angle, tria_fg);
    else if constexpr (dim == 3) {
      AssertThrow(parameters.immersed_rotation_axis.size() == 3,
                  ExcMessage("The immersed rotation axis needs 3 entries."));
      Tensor<1, 3> axis;
      for (unsigned int d = 0; d < 3; ++d)
        axis[d] = parameters.immersed_rotation_axis[d];
      GridTools::rotate(axis / axis.norm(), rotation_angle, tria_fg);
    }
  }

  const double h_background = GridTools::maximal_cell_diameter(tria_bg);
  const double h_immersed = GridTools::maximal_cell_diameter(tria_fg);
  pcout << "h background = " << h_background << "\n"
        << "h immersed = " << h_immersed << "\n"
        << "grids ratio (background/immersed) = " << h_background / h_immersed
        << std::endl;
}

// See the baseline program for the derivation: c_M carries the length scale of
// Omega2, c_M = (2*mu_eff + lambda_eff) / diam(Omega2)^2.
//
// GridTools::diameter can no longer be used now that Omega2 is
// parallel::distributed: it only sees the locally owned cells and would return
// a per-rank value -- its guard against exactly that is a DEBUG-ONLY Assert, so
// in a release build it would silently return the wrong weight. We reproduce
// its algorithm instead (largest distance between two BOUNDARY vertices) with
// an all-gather, which is O(h^{-(d-1)}) points and therefore cheap.
template <int dim>
void ImmersedElasticityDLMMatrixFree<dim>::set_mass_weight() {
  std::vector<Point<dim>> local_boundary_vertices;
  for (const auto &cell : tria_fg.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary())
          for (const unsigned int v : cell->face(f)->vertex_indices())
            local_boundary_vertices.push_back(cell->face(f)->vertex(v));

  std::vector<Point<dim>> vertices;
  for (const auto &chunk :
       Utilities::MPI::all_gather(mpi_communicator, local_boundary_vertices))
    vertices.insert(vertices.end(), chunk.begin(), chunk.end());

  double diameter = 0.;
  for (unsigned int i = 0; i < vertices.size(); ++i)
    for (unsigned int j = i + 1; j < vertices.size(); ++j)
      diameter = std::max(diameter, vertices[i].distance(vertices[j]));

  AssertThrow(diameter > 0.,
              ExcMessage("The immersed grid has zero diameter."));

  const double automatic = c_M_modulus / (diameter * diameter);
  const bool overridden = (parameters.immersed_block_mass_weight > 0.);
  c_M = overridden ? parameters.immersed_block_mass_weight : automatic;

  pcout << "Immersed mass weight c_M = " << c_M;
  if (overridden)
    pcout << "  (from the parameters file; automatic value would be "
          << automatic << ")";
  else
    pcout << "  = " << c_M_modulus << " / " << diameter << "^2  (automatic)";
  pcout << std::endl;
}

template <int dim> void ImmersedElasticityDLMMatrixFree<dim>::system_setup() {
  TimerOutput::Scope t(computing_timer, "System setup (matrix-free + GMG)");

  // Background: the multigrid inverts A1 itself; no auxiliary operators.
  block_bg->setup(
      mapping, tria_bg, parameters.dirichlet_ids,
      {{0., parameters.lambda_background, parameters.mu_background}}, {},
      parameters.gmg_bg);

  // Immersed: the multigrid inverts A2 + c_M*M_im. A2 is the only auxiliary
  // operator it still has to provide -- the mass matrix and K_eff moved to the
  // multiplier space below.
  block_fg->setup(mapping, tria_fg, /*dirichlet_ids=*/{},
                  {{c_M, d_lambda, d_mu}}, {{{0., d_lambda, d_mu}}},
                  parameters.gmg_im);

  // The multiplier space: its own DoFHandler on the immersed mesh, no
  // constraints (it carries no boundary conditions).
  dof_handler_mult.distribute_dofs(fe_mult);
  constraints_mult.clear();
  constraints_mult.reinit(
      dof_handler_mult.locally_owned_dofs(),
      DoFTools::extract_locally_relevant_dofs(dof_handler_mult));
  constraints_mult.close();

  coupling->setup(mapping, block_fg->get_dof_handler(),
                  block_fg->get_constraints(), dof_handler_mult,
                  constraints_mult);
  riesz_mult->setup(mapping, dof_handler_mult, constraints_mult, c_M_modulus,
                    lambda_eff, mu_eff, parameters.mass_chebyshev_degree,
                    parameters.mass_chebyshev_range);

  system_rhs_block.reinit(3);
  system_solution_block.reinit(3);
  block_bg->initialize_dof_vector(system_rhs_block.block(0));
  block_fg->initialize_dof_vector(system_rhs_block.block(1));
  coupling->initialize_multiplier_vector(system_rhs_block.block(2));
  block_bg->initialize_dof_vector(system_solution_block.block(0));
  block_fg->initialize_dof_vector(system_solution_block.block(1));
  coupling->initialize_multiplier_vector(system_solution_block.block(2));
  system_rhs_block.collect_sizes();
  system_solution_block.collect_sizes();

  pcout << "N DoF background: " << block_bg->get_dof_handler().n_dofs()
        << "   (GMG levels: " << block_bg->n_levels() << ")" << std::endl;
  pcout << "N DoF immersed: " << block_fg->get_dof_handler().n_dofs()
        << "   (GMG levels: " << block_fg->n_levels() << ")" << std::endl;
  pcout << "N DoF multiplier: " << dof_handler_mult.n_dofs() << "   (Q"
        << multiplier_degree() << ")" << std::endl;
  pcout << "==================================================================="
           "==="
           "=================="
        << std::endl;
}

// ---------------------------------------------------------------------------
// Particle-based assembly of the coupling matrix Ct, entry
//
//     Ct(i,j) = int_{Omega2} phi_i^{bg} . phi_j^{imm} ,
//
// evaluated with a quadrature rule on the IMMERSED cells. One particle is
// placed at every immersed quadrature point and carries, as properties,
// everything the background side needs to close the integral without ever
// looking the immersed cell up again:
//
//     [0]                            JxW of the immersed cell
//     [1              .. n]          immersed scalar shape values at that point
//     [1 +   n        .. 2n]         immersed global dof indices
//     [1 + 2*n        .. 3n]         immersed dof components
//
// (FESystem-of-FE_Q is primitive, so every shape function has a single nonzero
// component and the vector dot product collapses to a scalar product gated on
// the components matching -- the same reduction NonMatching::
// create_coupling_mass_matrix performs with its two default ComponentMasks.)
//
// This replaces NonMatching::create_coupling_mass_matrix, which requires the
// immersed triangulation NOT to be parallel::distributed -- it loops over every
// immersed active cell and calls get_dof_indices() unguarded. Particles are
// migrated to whichever rank owns the surrounding background cell, so both
// grids can now be fully distributed.
// ---------------------------------------------------------------------------
template <int dim> void ImmersedElasticityDLMMatrixFree<dim>::setup_coupling() {
  TimerOutput::Scope t(computing_timer, "Coupling setup (particles)");

  const DoFHandler<dim> &dof_handler_bg = block_bg->get_dof_handler();
  const DoFHandler<dim> &dof_handler_mu = dof_handler_mult;
  const AffineConstraints<double> &constraints_bg = block_bg->get_constraints();
  const AffineConstraints<double> &constraints_mu = constraints_mult;

  const IndexSet owned_bg = dof_handler_bg.locally_owned_dofs();
  const IndexSet owned_mu = dof_handler_mu.locally_owned_dofs();
  const IndexSet relevant_bg =
      DoFTools::extract_locally_relevant_dofs(dof_handler_bg);

  const unsigned int n_bg_dofs = fe_bg.n_dofs_per_cell();
  const unsigned int n_mu_dofs = fe_mult.n_dofs_per_cell();
  const unsigned int n_props = 1 + 3 * n_mu_dofs;

  // ---- 1. one particle per immersed quadrature point ----------------------
  Particles::ParticleHandler<dim> particles;
  {
    std::vector<BoundingBox<dim>> all_local_boxes;
    all_local_boxes.reserve(tria_bg.n_locally_owned_active_cells());
    for (const auto &cell : tria_bg.active_cell_iterators())
      if (cell->is_locally_owned())
        all_local_boxes.emplace_back(cell->bounding_box());
    const auto tree = pack_rtree(all_local_boxes);
    const auto local_boxes = extract_rtree_level(tree, 2);
    const auto global_boxes =
        Utilities::MPI::all_gather(mpi_communicator, local_boxes);

    particles.initialize(tria_bg, mapping, n_props);

    // Same rule NonMatching::create_coupling_mass_matrix was given, so the
    // assembled Ct is the same matrix.
    const QGauss<dim> quad(parameters.coupling_quadrature_order);
    FEValues<dim> fe_v_mu(mapping, fe_mult, quad,
                           update_values | update_quadrature_points |
                               update_JxW_values);

    std::vector<Point<dim>> points;
    std::vector<std::vector<double>> props;
    std::vector<types::global_dof_index> mu_ldi(n_mu_dofs);
    for (const auto &cell : dof_handler_mu.active_cell_iterators())
      if (cell->is_locally_owned()) {
        fe_v_mu.reinit(cell);
        cell->get_dof_indices(mu_ldi);
        const auto &qpts = fe_v_mu.get_quadrature_points();
        for (unsigned int q = 0; q < qpts.size(); ++q) {
          points.push_back(qpts[q]);
          std::vector<double> p(n_props, 0.);
          p[0] = fe_v_mu.JxW(q);
          for (unsigned int i = 0; i < n_mu_dofs; ++i) {
            p[1 + i] = fe_v_mu.shape_value(i, q);
            p[1 + n_mu_dofs + i] = static_cast<double>(mu_ldi[i]);
            p[1 + 2 * n_mu_dofs + i] =
                static_cast<double>(fe_mult.system_to_component_index(i).first);
          }
          props.push_back(std::move(p));
        }
      }
    particles.insert_global_particles(points, global_boxes, props);
  }
  pcout << "Inserted " << particles.n_global_particles()
        << " coupling particles." << std::endl;

  // Cache the background dof components once.
  std::vector<unsigned int> bg_comp(n_bg_dofs);
  for (unsigned int i = 0; i < n_bg_dofs; ++i)
    bg_comp[i] = fe_bg.system_to_component_index(i).first;

  std::vector<types::global_dof_index> bg_ldi(n_bg_dofs);

  // Collect, for one background cell, the sorted unique multiplier columns
  // its particles touch.
  auto multiplier_columns_of = [&](const auto &pic) {
    std::vector<types::global_dof_index> cols;
    for (const auto &p : pic) {
      const auto &pp = p.get_properties();
      for (unsigned int j = 0; j < n_mu_dofs; ++j)
        cols.push_back(
            static_cast<types::global_dof_index>(pp[1 + n_mu_dofs + j]));
    }
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    return cols;
  };

  // ---- 2. sparsity pattern ------------------------------------------------
  // Rows are background dofs and every particle sits in a locally owned
  // background cell, so relevant_bg covers every row that gets written.
  DynamicSparsityPattern dsp(dof_handler_bg.n_dofs(), dof_handler_mu.n_dofs(),
                             relevant_bg);
  {
    auto particle = particles.begin();
    while (particle != particles.end()) {
      const auto &cell = particle->get_surrounding_cell();
      typename DoFHandler<dim>::cell_iterator dh_cell(*cell, &dof_handler_bg);
      dh_cell->get_dof_indices(bg_ldi);
      const auto pic = particles.particles_in_cell(cell);
      const auto mu_cols = multiplier_columns_of(pic);
      constraints_bg.add_entries_local_to_global(bg_ldi, constraints_mu,
                                                 mu_cols, dsp);
      particle = pic.end();
    }
  }
  SparsityTools::distribute_sparsity_pattern(dsp, owned_bg, mpi_communicator,
                                             relevant_bg);
  coupling_matrix.reinit(owned_bg, owned_mu, dsp, mpi_communicator);

  // ---- 3. values ----------------------------------------------------------
  {
    FullMatrix<double> local_C(n_bg_dofs, n_mu_dofs);
    std::vector<types::global_dof_index> mu_cols(n_mu_dofs);
    std::vector<double> bg_vals(n_bg_dofs);

    auto particle = particles.begin();
    while (particle != particles.end()) {
      const auto &cell = particle->get_surrounding_cell();
      typename DoFHandler<dim>::cell_iterator dh_cell(*cell, &dof_handler_bg);
      dh_cell->get_dof_indices(bg_ldi);

      const auto pic = particles.particles_in_cell(cell);
      for (const auto &p : pic) {
        const auto ref = p.get_reference_location();
        const auto &pp = p.get_properties();
        const double JxW = pp[0];

        for (unsigned int i = 0; i < n_bg_dofs; ++i)
          bg_vals[i] = fe_bg.shape_value(i, ref);
        for (unsigned int j = 0; j < n_mu_dofs; ++j)
          mu_cols[j] =
              static_cast<types::global_dof_index>(pp[1 + n_mu_dofs + j]);

        local_C = 0;
        for (unsigned int i = 0; i < n_bg_dofs; ++i)
          for (unsigned int j = 0; j < n_mu_dofs; ++j) {
            const unsigned int c_imm =
                static_cast<unsigned int>(pp[1 + 2 * n_mu_dofs + j]);
            if (bg_comp[i] == c_imm)
              local_C(i, j) = bg_vals[i] * pp[1 + j] * JxW;
          }

        constraints_bg.distribute_local_to_global(
            local_C, bg_ldi, constraints_mu, mu_cols, coupling_matrix);
      }
      particle = pic.end();
    }
  }
  coupling_matrix.compress(VectorOperation::add);
}

template <int dim>
void ImmersedElasticityDLMMatrixFree<dim>::assemble_right_hand_side() {
  TimerOutput::Scope t(computing_timer, "Assemble right-hand side");

  assemble_rhs<dim>(fe_bg, block_bg->get_dof_handler(),
                    block_bg->get_constraints(), parameters.f_1,
                    system_rhs_block.block(0));
  assemble_rhs<dim>(fe_fg, block_fg->get_dof_handler(),
                    block_fg->get_constraints(), parameters.f_2_minus_f,
                    system_rhs_block.block(1));
  system_rhs_block.block(2) = 0.;
}

// ---------------------------------------------------------------------------
// Correctness gate: compare the matrix-free evaluations of A1, A2 and M with
// the assembled ones on a pseudo-random vector. On the affine grids of the
// baseline test case the matrix-free rule (fe_degree+1 points/direction) is
// exact for these forms, so the two must agree to round-off.
// ---------------------------------------------------------------------------
template <int dim>
void ImmersedElasticityDLMMatrixFree<dim>::verify_operators() const {
  TimerOutput::Scope t(computing_timer, "Verify matrix-free operators");

  // Compare a matrix-free SQUARE operator on one space against an assembled
  // reference built with FEValues.
  auto compare = [&](const std::string &name, const FiniteElement<dim> &fe,
                     const DoFHandler<dim> &dh,
                     const AffineConstraints<double> &constraints,
                     const std::function<void(VectorType &, const VectorType &)>
                         &apply,
                     const double rho, const double lambda, const double mu) {
    const IndexSet owned = dh.locally_owned_dofs();
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dh);

    DynamicSparsityPattern dsp(relevant);
    DoFTools::make_sparsity_pattern(dh, dsp, constraints, false);
    SparsityTools::distribute_sparsity_pattern(dsp, owned, mpi_communicator,
                                               relevant);
    TrilinosWrappers::SparseMatrix reference;
    reference.reinit(owned, owned, dsp, mpi_communicator);
    assemble_reference_matrix<dim>(fe, dh, constraints, rho, lambda, mu,
                                   reference);

    VectorType x(owned, mpi_communicator), y_mf(owned, mpi_communicator),
        y_ref(owned, mpi_communicator);
    for (unsigned int i = 0; i < x.locally_owned_size(); ++i)
      x.local_element(i) = std::sin(0.1 * (i + 1) + 0.7);
    constraints.set_zero(x);

    apply(y_mf, x);
    reference.vmult(y_ref, x);
    constraints.set_zero(y_mf);
    constraints.set_zero(y_ref);

    y_ref -= y_mf;
    const double rel_error =
        (y_mf.l2_norm() > 0.) ? y_ref.l2_norm() / y_mf.l2_norm() : 0.;
    pcout << "  " << name << ": ||MF - assembled|| / ||MF|| = " << rel_error
          << std::endl;
    AssertThrow(rel_error < 1e-10,
                ExcMessage("The matrix-free operator " + name +
                           " disagrees with the assembled one (relative "
                           "error " +
                           std::to_string(rel_error) + ")."));
  };

  pcout << "Verifying matrix-free operators against assembled references:"
        << std::endl;

  const DoFHandler<dim> &dh_bg = block_bg->get_dof_handler();
  const DoFHandler<dim> &dh_im = block_fg->get_dof_handler();

  compare("A1", fe_bg, dh_bg, block_bg->get_constraints(),
          [&](VectorType &y, const VectorType &x) {
            block_bg->vmult_mg_operator(y, x);
          },
          0., parameters.lambda_background, parameters.mu_background);
  compare("A2", fe_fg, dh_im, block_fg->get_constraints(),
          [&](VectorType &y, const VectorType &x) {
            block_fg->vmult_aux(aux_A2, y, x);
          },
          0., d_lambda, d_mu);
  compare("A2 + c_M*M_im", fe_fg, dh_im, block_fg->get_constraints(),
          [&](VectorType &y, const VectorType &x) {
            block_fg->vmult_mg_operator(y, x);
          },
          c_M, d_lambda, d_mu);
  compare("M_mult", fe_mult, dof_handler_mult, constraints_mult,
          [&](VectorType &y, const VectorType &x) {
            riesz_mult->vmult_mass(y, x);
          },
          1., 0., 0.);
  compare("K_eff + c_M_modulus*M_mult", fe_mult, dof_handler_mult, constraints_mult,
          [&](VectorType &y, const VectorType &x) {
            riesz_mult->vmult_middle(y, x);
          },
          c_M_modulus, lambda_eff, mu_eff);

  // ---- C_2, the RECTANGULAR constraint operator ---------------------------
  // This is the one the mixed-degree formulation introduces, so it gets an
  // assembled reference of its own: rows = multiplier dofs, columns = immersed
  // primal dofs, entries int phi_i^{mult} . phi_j^{im}. Both vmult and Tvmult
  // are checked, which also verifies that they really are transposes.
  {
    const IndexSet owned_mult = dof_handler_mult.locally_owned_dofs();
    const IndexSet owned_im = dh_im.locally_owned_dofs();
    const IndexSet relevant_mult =
        DoFTools::extract_locally_relevant_dofs(dof_handler_mult);

    const unsigned int n_mult = fe_mult.n_dofs_per_cell();
    const unsigned int n_im = fe_fg.n_dofs_per_cell();
    const QGauss<dim> quad(std::max(fe_mult.degree, fe_fg.degree) + 1);
    FEValues<dim> fe_v_mult(mapping, fe_mult, quad,
                            update_values | update_JxW_values);
    FEValues<dim> fe_v_im(mapping, fe_fg, quad, update_values);

    DynamicSparsityPattern dsp(dof_handler_mult.n_dofs(), dh_im.n_dofs(),
                               relevant_mult);
    std::vector<types::global_dof_index> ldi_mult(n_mult), ldi_im(n_im);
    for (const auto &cell : dof_handler_mult.active_cell_iterators())
      if (cell->is_locally_owned()) {
        cell->get_dof_indices(ldi_mult);
        typename DoFHandler<dim>::cell_iterator cell_im(
            &cell->get_triangulation(), cell->level(), cell->index(), &dh_im);
        cell_im->get_dof_indices(ldi_im);
        constraints_mult.add_entries_local_to_global(
            ldi_mult, block_fg->get_constraints(), ldi_im, dsp);
      }
    SparsityTools::distribute_sparsity_pattern(dsp, owned_mult,
                                               mpi_communicator, relevant_mult);
    TrilinosWrappers::SparseMatrix reference;
    reference.reinit(owned_mult, owned_im, dsp, mpi_communicator);

    FullMatrix<double> cell_matrix(n_mult, n_im);
    for (const auto &cell : dof_handler_mult.active_cell_iterators())
      if (cell->is_locally_owned()) {
        cell_matrix = 0;
        fe_v_mult.reinit(cell);
        typename DoFHandler<dim>::cell_iterator cell_im(
            &cell->get_triangulation(), cell->level(), cell->index(), &dh_im);
        fe_v_im.reinit(cell_im);
        cell->get_dof_indices(ldi_mult);
        cell_im->get_dof_indices(ldi_im);
        for (unsigned int q = 0; q < quad.size(); ++q)
          for (unsigned int i = 0; i < n_mult; ++i)
            for (unsigned int j = 0; j < n_im; ++j)
              if (fe_mult.system_to_component_index(i).first ==
                  fe_fg.system_to_component_index(j).first)
                cell_matrix(i, j) += fe_v_mult.shape_value(i, q) *
                                     fe_v_im.shape_value(j, q) *
                                     fe_v_mult.JxW(q);
        constraints_mult.distribute_local_to_global(
            cell_matrix, ldi_mult, block_fg->get_constraints(), ldi_im,
            reference);
      }
    reference.compress(VectorOperation::add);

    VectorType x_im(owned_im, mpi_communicator),
        y_mf(owned_mult, mpi_communicator), y_ref(owned_mult, mpi_communicator);
    for (unsigned int i = 0; i < x_im.locally_owned_size(); ++i)
      x_im.local_element(i) = std::cos(0.13 * (i + 1) + 0.31);
    block_fg->get_constraints().set_zero(x_im);
    coupling->vmult(y_mf, x_im);
    reference.vmult(y_ref, x_im);
    y_ref -= y_mf;
    const double err_C2 =
        (y_mf.l2_norm() > 0.) ? y_ref.l2_norm() / y_mf.l2_norm() : 0.;

    VectorType x_mult(owned_mult, mpi_communicator),
        z_mf(owned_im, mpi_communicator), z_ref(owned_im, mpi_communicator);
    for (unsigned int i = 0; i < x_mult.locally_owned_size(); ++i)
      x_mult.local_element(i) = std::sin(0.17 * (i + 1) + 0.53);
    coupling->Tvmult(z_mf, x_mult);
    reference.Tvmult(z_ref, x_mult);
    block_fg->get_constraints().set_zero(z_mf);
    block_fg->get_constraints().set_zero(z_ref);
    z_ref -= z_mf;
    const double err_C2T =
        (z_mf.l2_norm() > 0.) ? z_ref.l2_norm() / z_mf.l2_norm() : 0.;

    pcout << "  C_2   (" << dof_handler_mult.n_dofs() << " x " << dh_im.n_dofs()
          << "): ||MF - assembled|| / ||MF|| = " << err_C2 << std::endl;
    pcout << "  C_2^T                  : ||MF - assembled|| / ||MF|| = "
          << err_C2T << std::endl;
    AssertThrow(err_C2 < 1e-10 && err_C2T < 1e-10,
                ExcMessage("The matrix-free C_2 disagrees with its assembled "
                           "reference."));
  }
}

template <int dim>
unsigned int
ImmersedElasticityDLMMatrixFree<dim>::solve(const unsigned int ref_cycle) {
  SaddlePointOperator<dim> system_operator(*block_bg, *block_fg, aux_A2,
                                           *coupling, coupling_matrix);

  // The preconditioners are defined in riesz_preconditioners.h:
  //   B1 ~ A1^{-1}, B2 ~ (A2 + c_M*M)^{-1} : matrix-free GMG V-cycles,
  //   B3 = M_L^{-1}(K_eff + c_M_modulus*M_L)M_L^{-1} : Chebyshev(M_L) and
  //   matrix-free evaluation of the middle term.
  using Action = OP4FDD::OperatorAction<VectorType>;
  const Action B1 = [this](VectorType &dst, const VectorType &src) {
    block_bg->apply_inverse(dst, src);
  };
  const Action B2 = [this](VectorType &dst, const VectorType &src) {
    block_fg->apply_inverse(dst, src);
  };
  const Action M_inverse = [this](VectorType &dst, const VectorType &src) {
    riesz_mult->vmult_mass_inverse(dst, src);
  };
  const Action Keff_plus_M = [this](VectorType &dst, const VectorType &src) {
    riesz_mult->vmult_middle(dst, src);
  };
  const Action C2_T = [this](VectorType &dst, const VectorType &src) {
    coupling->Tvmult(dst, src);
  };

  // The temporaries of B3 take the partitioner of the MatrixFree object that
  // applies it, which saves re-adjusting the ghost range at each application.
  VectorType multiplier_layout;
  riesz_mult->initialize_dof_vector(multiplier_layout);

  const OP4FDD::RieszPreconditioner<BlockVectorType> preconditioner(
      B1, B2, M_inverse, Keff_plus_M, multiplier_layout);
  const OP4FDD::RieszBlockTriangularPreconditioner<BlockVectorType>
      preconditioner_tri(B1, B2, M_inverse, Keff_plus_M, multiplier_layout,
                         OP4FDD::vmult_of<VectorType>(coupling_matrix), C2_T,
                         system_rhs_block.block(0), system_rhs_block.block(1));

  {
    TimerOutput::Scope t(computing_timer, "Solve system");
    system_solution_block = 0;

    if (parameters.use_block_triangular_fgmres) {
      typename SolverFGMRES<BlockVectorType>::AdditionalData data_fgmres;
      data_fgmres.max_basis_size = 100;
      SolverFGMRES<BlockVectorType> solver_fgmres(
          parameters.outer_solver_control, data_fgmres);
      solver_fgmres.solve(system_operator, system_solution_block,
                          system_rhs_block, preconditioner_tri);
    } else {
      SolverMinRes<BlockVectorType> solver_minres(
          parameters.outer_solver_control);
      solver_minres.solve(system_operator, system_solution_block,
                          system_rhs_block, preconditioner);
    }

    block_bg->get_constraints().distribute(system_solution_block.block(0));
    block_fg->get_constraints().distribute(system_solution_block.block(1));
    constraints_mult.distribute(system_solution_block.block(2));
  }

  const unsigned int n_outer_iterations =
      parameters.outer_solver_control.last_step();

  {
    VectorType ghosted(
        block_bg->get_dof_handler().locally_owned_dofs(),
        DoFTools::extract_locally_relevant_dofs(block_bg->get_dof_handler()),
        mpi_communicator);
    ghosted.copy_locally_owned_data_from(system_solution_block.block(0));
    ghosted.update_ghost_values();
    Vector<double> difference;
    VectorTools::integrate_difference(
        mapping, block_bg->get_dof_handler(), ghosted,
        Functions::ZeroFunction<dim>(dim), difference,
        QGauss<dim>(parameters.background_space_finite_element_degree + 1),
        VectorTools::L2_norm);
    pcout << "Norm of solution: "
          << VectorTools::compute_global_error(tria_bg, difference,
                                               VectorTools::L2_norm)
          << std::endl;
  }

  convergence_table.add_value("cells", tria_bg.n_global_active_cells());
  convergence_table.add_value("DoF background",
                              block_bg->get_dof_handler().n_dofs());
  convergence_table.add_value("DoF immersed",
                              block_fg->get_dof_handler().n_dofs());
  convergence_table.add_value(parameters.use_block_triangular_fgmres
                                  ? "Outer iterations (block-triangular FGMRES)"
                                  : "Outer iterations (MINRES)",
                              n_outer_iterations);

  pcout << "Solved in " << n_outer_iterations << " iterations" << std::endl;

  if (parameters.do_sanity_checks) {
    // Partition-of-unity check on the particle-assembled Ct. Summing every
    // entry gives
    //     sum_ij int_{Omega2} phi_i^{bg} . phi_j^{imm} = dim * |Omega2| ,
    // since both bases are componentwise partitions of unity. This is the
    // cheapest GLOBAL check that no coupling particle was lost, duplicated or
    // attributed to the wrong rank -- the characteristic failure modes of a
    // distributed particle assembly, and ones the iteration counts would not
    // notice. (It assumes no constrained background dof has a nonzero row,
    // i.e. Omega2 does not touch the Dirichlet boundary; those rows are zeroed
    // by distribute_local_to_global and would show up as a deficit here.)
    VectorType ones_mult, row_sums_bg;
    coupling->initialize_multiplier_vector(ones_mult);
    block_bg->initialize_dof_vector(row_sums_bg);
    ones_mult = 1.;
    coupling_matrix.vmult(row_sums_bg, ones_mult);
    double local_sum = 0.;
    for (unsigned int i = 0; i < row_sums_bg.locally_owned_size(); ++i)
      local_sum += row_sums_bg.local_element(i);
    const double measured = Utilities::MPI::sum(local_sum, mpi_communicator);
    const double expected = dim * GridTools::volume(tria_fg, mapping);
    pcout << "Sum of Ct entries " << measured << " vs dim*|Omega2| " << expected
          << "  (relative error " << std::abs(measured - expected) / expected
          << ")" << std::endl;

    // ||C u - C_2 u_2||_inf, the discrete constraint residual, now measured in
    // the multiplier space.
    VectorType difference, tmp;
    coupling->initialize_multiplier_vector(difference);
    coupling->initialize_multiplier_vector(tmp);
    coupling_matrix.Tvmult(difference, system_solution_block.block(0));
    difference *= -1.;
    coupling->vmult(tmp, system_solution_block.block(1));
    difference += tmp;
    pcout << "L infty norm of constraints residual " << difference.linfty_norm()
          << std::endl;
  }

  (void)ref_cycle;
  return n_outer_iterations;
}

template <int dim>
void ImmersedElasticityDLMMatrixFree<dim>::output_results(
    const unsigned int ref_cycle) const {
  TimerOutput::Scope t(computing_timer, "Output results");

  pcout << "==================================================================="
           "==="
           "=================="
        << std::endl;
  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    convergence_table.write_text(
        std::cout, TableHandler::TextOutputFormat::org_mode_table);
  pcout << "==================================================================="
           "==="
           "=================="
        << std::endl;

  if (tria_bg.n_global_active_cells() > 2e6)
    return;

  const std::vector<DataComponentInterpretation::DataComponentInterpretation>
      vector_interpretation(
          dim, DataComponentInterpretation::component_is_part_of_vector);
  {
    const DoFHandler<dim> &dh = block_bg->get_dof_handler();
    VectorType ghosted(dh.locally_owned_dofs(),
                       DoFTools::extract_locally_relevant_dofs(dh),
                       mpi_communicator);
    ghosted.copy_locally_owned_data_from(system_solution_block.block(0));
    ghosted.update_ghost_values();

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dh);
    data_out.add_data_vector(ghosted, std::vector<std::string>(dim, "u"),
                             DataOut<dim>::type_dof_data,
                             vector_interpretation);
    Vector<float> subdomain(tria_bg.n_active_cells());
    subdomain = tria_bg.locally_owned_subdomain();
    data_out.add_data_vector(subdomain, "subdomain");
    data_out.build_patches();
    data_out.write_vtu_with_pvtu_record(parameters.output_directory + "/",
                                        "solution-background", ref_cycle,
                                        mpi_communicator, 2);
  }
  {
    const DoFHandler<dim> &dh = block_fg->get_dof_handler();
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dh);
    VectorType ghosted_u2(dh.locally_owned_dofs(), relevant, mpi_communicator);
    ghosted_u2.copy_locally_owned_data_from(system_solution_block.block(1));
    ghosted_u2.update_ghost_values();

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dh);
    data_out.add_data_vector(ghosted_u2, std::vector<std::string>(dim, "u2"),
                             DataOut<dim>::type_dof_data,
                             vector_interpretation);
    data_out.build_patches();
    data_out.write_vtu_with_pvtu_record(parameters.output_directory + "/",
                                        "solution-immersed", ref_cycle,
                                        mpi_communicator, 2);
  }
  {
    // The multiplier has its own space now, so it needs its own output.
    const IndexSet relevant =
        DoFTools::extract_locally_relevant_dofs(dof_handler_mult);
    VectorType ghosted_l(dof_handler_mult.locally_owned_dofs(), relevant,
                         mpi_communicator);
    ghosted_l.copy_locally_owned_data_from(system_solution_block.block(2));
    ghosted_l.update_ghost_values();

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler_mult);
    data_out.add_data_vector(ghosted_l, std::vector<std::string>(dim, "lambda"),
                             DataOut<dim>::type_dof_data,
                             vector_interpretation);
    data_out.build_patches();
    data_out.write_vtu_with_pvtu_record(parameters.output_directory + "/",
                                        "solution-multiplier", ref_cycle,
                                        mpi_communicator, 2);
  }
  pcout << "Solutions written to disk." << std::endl;
}

template <int dim> void ImmersedElasticityDLMMatrixFree<dim>::run() {

  {
    const unsigned int n_vect_doubles = VectorizedArray<double>::size();
    const unsigned int n_vect_bits = 8 * sizeof(double) * n_vect_doubles;

    pcout << "Vectorization over " << n_vect_doubles
          << " doubles = " << n_vect_bits << " bits ("
          << Utilities::System::get_current_vectorization_level() << ')'
          << std::endl;
  }

  for (unsigned int ref_cycle = 0; ref_cycle < parameters.n_refinement_cycles;
       ++ref_cycle) {
    pcout << "================================================================="
             "==="
             "===================="
          << std::endl;
    pcout << "Refinement cycle: " << ref_cycle << std::endl;
    if (ref_cycle == 0) {
      generate_grids();
    } else {
      tria_bg.refine_global(1);
      tria_fg.refine_global(1);
    }

    set_mass_weight();
    system_setup();
    setup_coupling();
    assemble_right_hand_side();
    if (parameters.verify_matrix_free_operators)
      verify_operators();
    solve(ref_cycle);
    output_results(ref_cycle);
  }
}

namespace {
template <int dim> void run_simulation(const std::string &parameter_file) {
  ProblemParameters<dim> parameters;
  ParameterAcceptor::initialize(parameter_file, "used_parameters_mf.prm");
  ImmersedElasticityDLMMatrixFree<dim> solver(parameters);
  solver.run();
}
} // namespace

int main(int argc, char *argv[]) {
  try {

    Utilities::MPI::MPI_InitFinalize mpi_initialization(
        argc, argv, numbers::invalid_unsigned_int);
    deallog.depth_console(
        Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0 ? 10 : 0);

    std::string parameter_file =
        (argc > 1) ? std::string(argv[1])
                   : "../parameters/parameters_immersed_elasticity_riesz_mf.prm";
    const unsigned int dim = (argc > 2) ? std::stoi(argv[2]) : 2u;

    AssertThrow(dim == 2 || dim == 3,
                ExcMessage("Only dim = 2 or dim = 3 are supported."));
    if (dim == 3)
      run_simulation<3>(parameter_file);
    else
      run_simulation<2>(parameter_file);
  } catch (std::exception &exc) {
    std::cerr << std::endl
              << "----------------------------------------------------"
              << std::endl
              << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;
    return 1;
  } catch (...) {
    std::cerr << std::endl
              << "----------------------------------------------------"
              << std::endl
              << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;
    return 1;
  }
  return 0;
}
