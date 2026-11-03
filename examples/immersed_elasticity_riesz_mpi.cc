// =====================================================================
//  MPI-parallel fictitious-domain / distributed Lagrange multiplier solver for
//  an immersed linear elasticity interface problem, with the block-diagonal
//  Riesz-map (Mardal-Winther) preconditioner of riesz_preconditioners.h applied
//  with MINRES:
//
//     [ A1    0    C^T ] [u ]   [f1]
//     [ 0     A2  -M   ] [u2] = [f2]
//     [ C    -M    0   ] [l ]   [0 ]
//
//     B = diag( A1^{-1}, (A2 + c_M*M)^{-1},
//               M^{-1}(K_eff + c_M_modulus*M)M^{-1} )
//
//  PARALLEL DESIGN
//  ---------------
//  * Background Omega : parallel::distributed::Triangulation (p4est).
//  * Immersed Omega2  : parallel::shared::Triangulation, built WITHOUT
//    artificial cells. Every rank therefore stores the whole immersed mesh
//    while the immersed DoFs are still partitioned. This is required by the
//    non-matching coupling below, and is cheap because Omega2 is small.
//  * Linear algebra   : Trilinos (TrilinosWrappers::MPI).
//  * Exact block solves: dealii::SparseDirectMUMPS (the native wrapper in
//    <deal.II/lac/sparse_direct.h>, guarded by DEAL_II_WITH_MUMPS -- not to be
//    confused with PETScWrappers::SparseDirectMUMPS, which is unusable here
//    because DEAL_II_PETSC_WITH_MUMPS is undefined). It is explicitly
//    instantiated for TrilinosWrappers::SparseMatrix and
//    TrilinosWrappers::MPI::Vector, and unlike Amesos_Klu it factorizes in a
//    genuinely distributed way instead of redistributing to one rank. All three
//    blocks it is applied to (A1, A2+c_M*M, M) are SPD, so it is configured
//    symmetric + positive definite.
//
//  WHY THIS TRIANGULATION COMBINATION IS THE RIGHT ONE.
//  NonMatching::create_coupling_{sparsity_pattern,mass_matrix} assert that the
//  IMMERSED triangulation is not parallel::distributed, but they do support a
//  parallel BACKGROUND: internally `qpoints_over_locally_owned_cells` keeps
//  only those immersed cells whose bounding box overlaps a locally owned
//  background cell, and the assembly loop then guards every contribution with
//  `if (ocell->is_locally_owned())`. So each background cell is integrated
//  exactly once globally, and no particle machinery is needed.
//
//  Run with:
//     mpirun -np <N> ./immersed_elasticity_riesz_mpi <file.prm> [dim]
// =====================================================================

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/types.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/shared_tria.h>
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
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_minres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/non_matching/coupling.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "riesz_preconditioners.h"

using namespace dealii;

using MatrixType = TrilinosWrappers::SparseMatrix;
using VectorType = TrilinosWrappers::MPI::Vector;
using BlockVectorType = TrilinosWrappers::MPI::BlockVector;

// ---------------------------------------------------------------------------
// Parameters. immersed_elasticity_riesz_matrix_free declares all of them too, so
// that one .prm drives both binaries.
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
  unsigned int coupling_quadrature_order = 3;

  bool do_sanity_checks = true;
  bool export_matrices_for_eig_analysis = false;
  bool use_direct_solver_diagonal_blocks = false;
  double immersed_block_mass_weight = -1.;

  // If true, use the block UPPER-TRIANGULAR Riesz preconditioner with GMRES
  // instead of the block-diagonal one with MINRES. The triangular variant is
  // non-symmetric, which is why it needs GMRES.
  bool use_block_triangular_fgmres = false;

  unsigned int amg_bg_n_cycles = 1;
  unsigned int amg_bg_smoother_sweeps = 3;
  double amg_bg_aggregation_threshold = 1e-2;
  unsigned int amg_im_n_cycles = 1;
  unsigned int amg_im_smoother_sweeps = 3;
  double amg_im_aggregation_threshold = 1e-2;
  std::string amg_bg_smoother_type = "Chebyshev";
  std::string amg_im_smoother_type = "Chebyshev";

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
  add_parameter("FE degree immersed", immersed_space_finite_element_degree, "",
                this->prm, Patterns::Integer(1));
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
                "Not implemented in the MPI version (ignored).");
  add_parameter("Use direct solver for diagonal blocks",
                use_direct_solver_diagonal_blocks,
                "Invert the primal diagonal blocks A1 and (A2 + c_M*M) exactly "
                "with the distributed sparse direct solver MUMPS instead of "
                "AMG V-cycles.");
  add_parameter(
      "Use block-triangular version with FGMRES", use_block_triangular_fgmres,
      "Use the block upper-triangular Riesz preconditioner with "
      "FGMRES instead of the block-diagonal one with MINRES. The "
      "triangular variant keeps the same three blocks but adds the "
      "coupling terms, which makes it non-symmetric -- hence FGMRES.");
  add_parameter("Immersed block mass weight", immersed_block_mass_weight,
                "Weight w of the mass term in B2 = (A2 + w*M)^{-1}. "
                "Non-positive selects the default w = c_M.");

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

  enter_subsection("AMG background block (A1)");
  {
    add_parameter("Number of cycles", amg_bg_n_cycles);
    add_parameter("Smoother sweeps", amg_bg_smoother_sweeps);
    add_parameter("Aggregation threshold", amg_bg_aggregation_threshold);
    add_parameter("Smoother type", amg_bg_smoother_type);
  }
  leave_subsection();

  enter_subsection("AMG immersed block (A2 + c*M)");
  {
    add_parameter("Number of cycles", amg_im_n_cycles);
    add_parameter("Smoother sweeps", amg_im_smoother_sweeps);
    add_parameter("Aggregation threshold", amg_im_aggregation_threshold);
    add_parameter("Smoother type", amg_im_smoother_type);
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
// Assembly of  rho*(u,v) + lambda*(div u, div v) + 2*mu*(eps(u),eps(v))
// together with the vector-valued right-hand side, on locally owned cells.
//
// Passing (rho, lambda, mu) directly lets us build every immersed matrix in a
// single pass: M is (1,0,0), A2 is (0,d_lam,d_mu), A2+c_M*M is (c_M,d_lam,d_mu)
// and K_eff+c_M_modulus*M is (c_M_modulus,lam_eff,mu_eff).
// ---------------------------------------------------------------------------
template <int dim>
void assemble_elasticity_subsystem(
    const FiniteElement<dim> &fe, const DoFHandler<dim> &dof_handler,
    const AffineConstraints<double> &constraints, const double rho,
    const double lambda, const double mu, const Function<dim> *rhs_function,
    MatrixType &system_matrix, VectorType *system_rhs) {
  const QGauss<dim> quad(2 * fe.degree + 1);
  FEValues<dim> fe_values(fe, quad,
                          update_values | update_gradients |
                              update_quadrature_points | update_JxW_values);

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double> cell_rhs(dofs_per_cell);
  const FEValuesExtractors::Vector displacements(0);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  std::vector<Vector<double>> rhs_values(quad.size(), Vector<double>(dim));

  const bool do_rhs = (rhs_function != nullptr && system_rhs != nullptr);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned()) {
      cell_matrix = 0;
      cell_rhs = 0;
      fe_values.reinit(cell);
      if (do_rhs)
        rhs_function->vector_value_list(fe_values.get_quadrature_points(),
                                        rhs_values);

      for (unsigned int q = 0; q < quad.size(); ++q) {
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const Tensor<1, dim> phi_i = fe_values[displacements].value(i, q);
          const SymmetricTensor<2, dim> eps_i =
              fe_values[displacements].symmetric_gradient(i, q);
          const double div_i = fe_values[displacements].divergence(i, q);

          // Every term of the integrand -- rho*(phi_i.phi_j),
          // lambda*div_i*div_j and 2*mu*(eps_i:eps_j) -- is symmetric in
          // (i,j), so only the lower triangle is accumulated here and the
          // upper one is mirrored once per cell after the quadrature loop.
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

          if (do_rhs) {
            double rhs_dot_phi = 0.;
            for (unsigned int d = 0; d < dim; ++d)
              rhs_dot_phi += rhs_values[q][d] * phi_i[d];
            cell_rhs(i) += rhs_dot_phi * fe_values.JxW(q);
          }
        }
      }

      // Mirror the lower triangle into the upper one.
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        for (unsigned int j = i + 1; j < dofs_per_cell; ++j)
          cell_matrix(i, j) = cell_matrix(j, i);

      cell->get_dof_indices(local_dof_indices);
      if (do_rhs)
        constraints.distribute_local_to_global(cell_matrix, cell_rhs,
                                               local_dof_indices, system_matrix,
                                               *system_rhs);
      else
        constraints.distribute_local_to_global(cell_matrix, local_dof_indices,
                                               system_matrix);
    }

  system_matrix.compress(VectorOperation::add);
  if (do_rhs)
    system_rhs->compress(VectorOperation::add);
}

// ---------------------------------------------------------------------------
// The symmetric saddle-point operator, applied matrix-free at the block level.
// (Explicit vmult rather than LinearOperator: it avoids the Trilinos payload
// machinery and keeps the parallel data flow obvious.)
// ---------------------------------------------------------------------------
class SaddlePointOperator {
public:
  SaddlePointOperator(const MatrixType &A1, const MatrixType &A2,
                      const MatrixType &M, const MatrixType &Ct,
                      const IndexSet &owned_bg, const IndexSet &owned_fg,
                      const MPI_Comm comm)
      : A1(A1), A2(A2), M(M), Ct(Ct), tmp_bg(owned_bg, comm),
        tmp_fg(owned_fg, comm) {}

  void vmult(BlockVectorType &dst, const BlockVectorType &src) const {
    // row 0:  A1*u + C^T*lambda
    A1.vmult(dst.block(0), src.block(0));
    Ct.vmult(tmp_bg, src.block(2));
    dst.block(0) += tmp_bg;

    // row 1:  A2*u2 - M*lambda
    A2.vmult(dst.block(1), src.block(1));
    M.vmult(tmp_fg, src.block(2));
    dst.block(1) -= tmp_fg;

    // row 2:  C*u - M*u2       (C = Ct^T)
    Ct.Tvmult(dst.block(2), src.block(0));
    M.vmult(tmp_fg, src.block(1));
    dst.block(2) -= tmp_fg;
  }

private:
  const MatrixType &A1, &A2, &M, &Ct;
  mutable VectorType tmp_bg, tmp_fg;
};

// ---------------------------------------------------------------------------
template <int dim> class ImmersedElasticityDLMParallel {
public:
  ImmersedElasticityDLMParallel(const ProblemParameters<dim> &prm);

  void generate_grids();
  void system_setup();
  void setup_coupling();
  void set_mass_weight();
  void assemble();
  unsigned int solve(const unsigned int ref_cycle);
  void output_results(const unsigned int ref_cycle) const;
  void run();

private:
  void setup_matrix(const DoFHandler<dim> &dh,
                    const AffineConstraints<double> &constraints,
                    const IndexSet &owned, const IndexSet &relevant,
                    MatrixType &matrix) const;

  const ProblemParameters<dim> &parameters;

  MPI_Comm mpi_communicator;
  ConditionalOStream pcout;

  double d_lambda, d_mu, s_delta, lambda_eff, mu_eff;
  // c_M_modulus = 2*mu_eff + lambda_eff, a pure MODULUS: the mass weight in the
  //               Riesz map of the multiplier block B3.
  // c_M         = the mass weight in B2. It carries the length scale of Omega2
  //               and is set by set_mass_weight() once the immersed grid exists
  //               (see there for the derivation).
  double c_M_modulus, c_M = 0.;

  parallel::distributed::Triangulation<dim> tria_bg;
  parallel::shared::Triangulation<dim> tria_fg;

  MappingQ1<dim> mapping;

  FESystem<dim> fe_bg, fe_fg;
  DoFHandler<dim> dof_handler_bg, dof_handler_fg;

  IndexSet owned_bg, relevant_bg, owned_fg, relevant_fg;

  AffineConstraints<double> constraints_bg, constraints_fg;

  MatrixType stiffness_matrix_bg;        // A1
  MatrixType stiffness_matrix_fg;        // A2
  MatrixType mass_matrix_fg;             // M
  MatrixType stiffness_matrix_fg_plus_M; // A2 + w*M
  MatrixType stiffness_matrix_fg_eff;    // K_eff + c_M_modulus*M
  MatrixType coupling_matrix;            // Ct

  BlockVectorType system_rhs_block, system_solution_block;

  mutable TimerOutput computing_timer;
  mutable ConvergenceTable convergence_table;
};

template <int dim>
ImmersedElasticityDLMParallel<dim>::ImmersedElasticityDLMParallel(
    const ProblemParameters<dim> &prm)
    : parameters(prm), mpi_communicator(MPI_COMM_WORLD),
      pcout(std::cout, Utilities::MPI::this_mpi_process(mpi_communicator) == 0),
      tria_bg(mpi_communicator),
      // No artificial cells: the coupling loops over ALL immersed cells on
      // every rank (only the background side is distributed).
      tria_fg(mpi_communicator, Triangulation<dim>::none,
              /*allow_artificial_cells=*/false),
      fe_bg(FE_Q<dim>(parameters.background_space_finite_element_degree), dim),
      fe_fg(FE_Q<dim>(parameters.immersed_space_finite_element_degree), dim),
      dof_handler_bg(tria_bg), dof_handler_fg(tria_fg),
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

  pcout << "Running with " << Utilities::MPI::n_mpi_processes(mpi_communicator)
        << " MPI rank(s)\n"
        << "Background (lambda, mu) = (" << parameters.lambda_background << ", "
        << parameters.mu_background << ")\n"
        << "Immersed   (lambda, mu) = (" << parameters.lambda_immersed << ", "
        << parameters.mu_immersed << ")\n"
        << "Jump       (lambda, mu) = (" << d_lambda << ", " << d_mu
        << "),  s_delta = " << s_delta << "\n"
        << "Effective  (lambda, mu) = (" << lambda_eff << ", " << mu_eff
        << "),  c_M modulus = " << c_M_modulus << std::endl;

  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0) {
    if (!std::filesystem::exists(parameters.output_directory))
      std::filesystem::create_directory(parameters.output_directory);
  }
}

template <int dim> void ImmersedElasticityDLMParallel<dim>::generate_grids() {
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

template <int dim>
void ImmersedElasticityDLMParallel<dim>::setup_matrix(
    const DoFHandler<dim> &dh, const AffineConstraints<double> &constraints,
    const IndexSet &owned, const IndexSet &relevant, MatrixType &matrix) const {
  DynamicSparsityPattern dsp(relevant);
  DoFTools::make_sparsity_pattern(dh, dsp, constraints, false);
  SparsityTools::distribute_sparsity_pattern(dsp, owned, mpi_communicator,
                                             relevant);
  matrix.reinit(owned, owned, dsp, mpi_communicator);
}

template <int dim> void ImmersedElasticityDLMParallel<dim>::system_setup() {
  TimerOutput::Scope t(computing_timer, "System setup");

  dof_handler_bg.distribute_dofs(fe_bg);
  dof_handler_fg.distribute_dofs(fe_fg);

  owned_bg = dof_handler_bg.locally_owned_dofs();
  relevant_bg = DoFTools::extract_locally_relevant_dofs(dof_handler_bg);
  owned_fg = dof_handler_fg.locally_owned_dofs();
  relevant_fg = DoFTools::extract_locally_relevant_dofs(dof_handler_fg);

  constraints_bg.clear();
  constraints_bg.reinit(owned_bg, relevant_bg);
  for (const types::boundary_id id : parameters.dirichlet_ids)
    VectorTools::interpolate_boundary_values(
        dof_handler_bg, id, Functions::ZeroFunction<dim>(dim), constraints_bg);
  constraints_bg.close();

  constraints_fg.clear();
  constraints_fg.reinit(owned_fg, relevant_fg);
  constraints_fg.close();

  setup_matrix(dof_handler_bg, constraints_bg, owned_bg, relevant_bg,
               stiffness_matrix_bg);
  setup_matrix(dof_handler_fg, constraints_fg, owned_fg, relevant_fg,
               stiffness_matrix_fg);
  setup_matrix(dof_handler_fg, constraints_fg, owned_fg, relevant_fg,
               mass_matrix_fg);
  setup_matrix(dof_handler_fg, constraints_fg, owned_fg, relevant_fg,
               stiffness_matrix_fg_plus_M);
  setup_matrix(dof_handler_fg, constraints_fg, owned_fg, relevant_fg,
               stiffness_matrix_fg_eff);

  const std::vector<IndexSet> owned_partitioning{owned_bg, owned_fg, owned_fg};
  system_rhs_block.reinit(owned_partitioning, mpi_communicator);
  system_solution_block.reinit(owned_partitioning, mpi_communicator);

  pcout << "N DoF background: " << dof_handler_bg.n_dofs() << std::endl;
  pcout << "N DoF immersed: " << dof_handler_fg.n_dofs() << std::endl;
  pcout << "==================================================================="
           "==="
           "=================="
        << std::endl;
}

template <int dim> void ImmersedElasticityDLMParallel<dim>::setup_coupling() {
  TimerOutput::Scope t(computing_timer, "Coupling setup");

  const QGauss<dim> quad(parameters.coupling_quadrature_order);

  DynamicSparsityPattern dsp(dof_handler_bg.n_dofs(), dof_handler_fg.n_dofs(),
                             relevant_bg);
  NonMatching::create_coupling_sparsity_pattern(
      dof_handler_bg, dof_handler_fg, quad, dsp, constraints_bg,
      ComponentMask(), ComponentMask(), mapping, mapping, constraints_fg);
  SparsityTools::distribute_sparsity_pattern(dsp, owned_bg, mpi_communicator,
                                             relevant_bg);

  coupling_matrix.reinit(owned_bg, owned_fg, dsp, mpi_communicator);
  NonMatching::create_coupling_mass_matrix(
      dof_handler_bg, dof_handler_fg, quad, coupling_matrix, constraints_bg,
      ComponentMask(), ComponentMask(), mapping, mapping, constraints_fg);
  coupling_matrix.compress(VectorOperation::add);
}

// ---------------------------------------------------------------------------
// Set the weight c_M of the mass term that regularises the rigid-body kernel of
// A2 in B2 = (A2 + c_M*M)^{-1}. The multiplier block
// B3 = M^{-1}(K_eff + c_M_modulus*M)M^{-1} uses the bare modulus instead.
//
// 2*mu_eff + lambda_eff is a pure MODULUS, but the mass term has to balance the
// smallest nonzero eigenvalue of K_eff, which scales like modulus / L^2 with
// L = diam(Omega2). The weight therefore carries a length scale:
//
//     c_M = (2*mu_eff + lambda_eff) / diam(Omega2)^2 .
//
// Using the bare modulus is correct only when Omega2 happens to have unit
// diameter; on an elongated inclusion it overshoots by diam^2 and costs a large
// fraction of the iteration count. diam(Omega2) is a property of the
// **domain**, not of the mesh, so this is computed once the immersed grid
// exists and does not change under refinement.
//
// GridTools::diameter is safe here: the immersed triangulation is
// parallel::shared (all vertices are present on every rank), not
// parallel::distributed, which is the case that function refuses to handle.
// ---------------------------------------------------------------------------
template <int dim> void ImmersedElasticityDLMParallel<dim>::set_mass_weight() {
  const double diameter = GridTools::diameter(tria_fg);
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

template <int dim> void ImmersedElasticityDLMParallel<dim>::assemble() {
  TimerOutput::Scope t(computing_timer, "Assemble matrices");

  assemble_elasticity_subsystem<dim>(
      fe_bg, dof_handler_bg, constraints_bg, /*rho=*/0.,
      parameters.lambda_background, parameters.mu_background, &parameters.f_1,
      stiffness_matrix_bg, &system_rhs_block.block(0));

  assemble_elasticity_subsystem<dim>(
      fe_fg, dof_handler_fg, constraints_fg, /*rho=*/0., d_lambda, d_mu,
      &parameters.f_2_minus_f, stiffness_matrix_fg, &system_rhs_block.block(1));

  assemble_elasticity_subsystem<dim>(fe_fg, dof_handler_fg, constraints_fg,
                                     /*rho=*/1., 0., 0., nullptr,
                                     mass_matrix_fg, nullptr);

  // A2 + c_M*M (block B2) and K_eff + c_M_modulus*M (block B3), assembled
  // directly (see the note above).
  //
  assemble_elasticity_subsystem<dim>(fe_fg, dof_handler_fg, constraints_fg, c_M,
                                     d_lambda, d_mu, nullptr,
                                     stiffness_matrix_fg_plus_M, nullptr);

  assemble_elasticity_subsystem<dim>(fe_fg, dof_handler_fg, constraints_fg,
                                     c_M_modulus, lambda_eff, mu_eff, nullptr,
                                     stiffness_matrix_fg_eff, nullptr);
}

template <int dim>
unsigned int
ImmersedElasticityDLMParallel<dim>::solve(const unsigned int ref_cycle) {
  TrilinosWrappers::PreconditionAMG amg_prec_A11, amg_prec_A22;

  // All three matrices handed to MUMPS are symmetric positive definite.
  SparseDirectMUMPS::AdditionalData mumps_data;
  mumps_data.symmetric = true;
  mumps_data.posdef = true;
  SparseDirectMUMPS direct_A11(mumps_data, mpi_communicator);
  SparseDirectMUMPS direct_A22(mumps_data, mpi_communicator);
  SparseDirectMUMPS direct_M(mumps_data, mpi_communicator);

  // M^{-1} is always exact: it is applied twice inside B3, and keeping it a
  // fixed linear SPD operator is what makes MINRES applicable.
  {
    TimerOutput::Scope t(computing_timer, "Factorize immersed mass matrix");
    direct_M.initialize(mass_matrix_fg);
  }

  if (parameters.use_direct_solver_diagonal_blocks) {
    TimerOutput::Scope t(computing_timer, "Factorize diagonal blocks (direct)");
    direct_A11.initialize(stiffness_matrix_bg);
    direct_A22.initialize(stiffness_matrix_fg_plus_M);
    pcout << "Initialized direct (MUMPS) solvers for A1 and (A2 + c_M*M)"
          << std::endl;
  } else {
    TimerOutput::Scope t(computing_timer, "Initialize AMG diagonal blocks");
    // The rigid-body modes as near-null space (with Dirichlet entries zeroed)
    // and ML's "PDE equations" = dim, which deal.II's AdditionalData never
    // sets.
    auto setup_amg = [&](const MatrixType &matrix,
                         const DoFHandler<dim> &dof_handler,
                         const AffineConstraints<double> &constraints,
                         const unsigned int n_cycles,
                         const unsigned int smoother_sweeps,
                         const double aggregation_threshold,
                         const std::string &smoother_type,
                         const bool higher_order_elements,
                         TrilinosWrappers::PreconditionAMG &amg_prec) {
      typename TrilinosWrappers::PreconditionAMG::AdditionalData data;

      // Degenerate-partition guard. ML cannot cope with a matrix in which some
      // rank owns no rows: the null-space Epetra_MultiVector has zero local
      // length there, ML warns ("no nullspace vector is specified") and then
      // segfaults inside the aggregation. This happens for the small immersed
      // block on coarse levels (tens of DoFs) once the rank count gets large.
      // Let the code throw instead of segfaulting.
      const unsigned int min_local_dofs = Utilities::MPI::min(
          dof_handler.locally_owned_dofs().n_elements(), mpi_communicator);
      AssertThrow(
          min_local_dofs > 0,
          ExcMessage(
              "This block has " + std::to_string(dof_handler.n_dofs()) +
              " DoFs spread over " +
              std::to_string(
                  Utilities::MPI::n_mpi_processes(mpi_communicator)) +
              " MPI ranks, and at least one rank owns none of them. Trilinos "
              "ML "
              "segfaults in that situation. Use fewer ranks, or start from a "
              "finer mesh (raise 'Initial immersed refinement'), or switch on "
              "'Use direct solver for diagonal blocks' (MUMPS handles empty "
              "local ranges)."));

      data.constant_modes_values = DoFTools::extract_rigid_body_modes(
          mapping, dof_handler, ComponentMask());
      // Zero the constrained entries. The modes are stored per locally owned
      // DoF, so index through the owned set.
      for (auto &mode : data.constant_modes_values) {
        unsigned int k = 0;
        for (const auto i : dof_handler.locally_owned_dofs()) {
          if (constraints.is_constrained(i))
            mode[k] = 0.;
          ++k;
        }
      }
      data.elliptic = true;
      data.higher_order_elements = higher_order_elements;
      data.n_cycles = n_cycles;
      data.smoother_sweeps = smoother_sweeps;
      data.aggregation_threshold = aggregation_threshold;
      data.smoother_type = smoother_type.c_str();

      Teuchos::ParameterList parameter_list;
      std::unique_ptr<Epetra_MultiVector> distributed_constant_modes;
      data.set_parameters(parameter_list, distributed_constant_modes, matrix);
      parameter_list.set("PDE equations", static_cast<int>(dim));

      amg_prec.initialize(matrix.trilinos_matrix(), parameter_list);
    };

    setup_amg(stiffness_matrix_bg, dof_handler_bg, constraints_bg,
              parameters.amg_bg_n_cycles, parameters.amg_bg_smoother_sweeps,
              parameters.amg_bg_aggregation_threshold,
              parameters.amg_bg_smoother_type,
              parameters.background_space_finite_element_degree > 1,
              amg_prec_A11);

    setup_amg(stiffness_matrix_fg_plus_M, dof_handler_fg, constraints_fg,
              parameters.amg_im_n_cycles, parameters.amg_im_smoother_sweeps,
              parameters.amg_im_aggregation_threshold,
              parameters.amg_im_smoother_type,
              parameters.immersed_space_finite_element_degree > 1,
              amg_prec_A22);

    pcout << "Initialized AMG (rigid-body modes, PDE equations=" << dim
          << ") for A1 (n_cycles=" << parameters.amg_bg_n_cycles
          << ", sweeps=" << parameters.amg_bg_smoother_sweeps
          << ", thr=" << parameters.amg_bg_aggregation_threshold
          << ") and (A2 + c_M*M) (n_cycles=" << parameters.amg_im_n_cycles
          << ", sweeps=" << parameters.amg_im_smoother_sweeps
          << ", thr=" << parameters.amg_im_aggregation_threshold << ")"
          << std::endl;
  }

  SaddlePointOperator system_operator(stiffness_matrix_bg, stiffness_matrix_fg,
                                      mass_matrix_fg, coupling_matrix, owned_bg,
                                      owned_fg, mpi_communicator);

  // The preconditioners are defined in riesz_preconditioners.h. Each primal
  // block is either an AMG V-cycle sweep or an exact MUMPS solve.
  const OP4FDD::OperatorAction<VectorType> B1 =
      parameters.use_direct_solver_diagonal_blocks
          ? OP4FDD::vmult_of<VectorType>(direct_A11)
          : OP4FDD::vmult_of<VectorType>(amg_prec_A11);
  const OP4FDD::OperatorAction<VectorType> B2 =
      parameters.use_direct_solver_diagonal_blocks
          ? OP4FDD::vmult_of<VectorType>(direct_A22)
          : OP4FDD::vmult_of<VectorType>(amg_prec_A22);
  const auto M_inverse = OP4FDD::vmult_of<VectorType>(direct_M);
  const auto Keff_plus_M = OP4FDD::vmult_of<VectorType>(stiffness_matrix_fg_eff);

  const OP4FDD::RieszPreconditioner<BlockVectorType> preconditioner(
      B1, B2, M_inverse, Keff_plus_M, system_rhs_block.block(2));

  const OP4FDD::RieszBlockTriangularPreconditioner<BlockVectorType>
      preconditioner_tri(B1, B2, M_inverse, Keff_plus_M,
                         system_rhs_block.block(2),
                         OP4FDD::vmult_of<VectorType>(coupling_matrix),
                         OP4FDD::vmult_of<VectorType>(mass_matrix_fg),
                         system_rhs_block.block(0), system_rhs_block.block(1));

  {
    TimerOutput::Scope t(computing_timer, "Solve system");
    system_rhs_block.block(2) = 0;
    system_solution_block = 0;

    if (parameters.use_block_triangular_fgmres) {
      // FGMRES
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

    constraints_bg.distribute(system_solution_block.block(0));
    constraints_fg.distribute(system_solution_block.block(1));
    constraints_fg.distribute(system_solution_block.block(2));
  }

  const unsigned int n_outer_iterations =
      parameters.outer_solver_control.last_step();

  {
    // The L^2 norm of the solution, not the l^2 norm of its coefficients.
    // integrate_difference() reads the ghost values on the locally owned cells
    // and only fills those cells, so compute_global_error() has to add up the
    // contributions of all the ranks.
    VectorType ghosted(owned_bg, relevant_bg, mpi_communicator);
    ghosted = system_solution_block.block(0);
    Vector<double> norm_per_cell;
    VectorTools::integrate_difference(
        mapping, dof_handler_bg, ghosted, Functions::ZeroFunction<dim>(dim),
        norm_per_cell,
        QGauss<dim>(parameters.background_space_finite_element_degree + 1),
        VectorTools::L2_norm);
    pcout << "Norm of solution: "
          << VectorTools::compute_global_error(tria_bg, norm_per_cell,
                                               VectorTools::L2_norm)
          << std::endl;
  }

  convergence_table.add_value("cells", tria_bg.n_global_active_cells());
  convergence_table.add_value("DoF background", dof_handler_bg.n_dofs());
  convergence_table.add_value("DoF immersed", dof_handler_fg.n_dofs());
  convergence_table.add_value(parameters.use_block_triangular_fgmres
                                  ? "Outer iterations (block-triangular FGMRES)"
                                  : "Outer iterations (MINRES)",
                              n_outer_iterations);

  pcout << "Solved in " << n_outer_iterations << " iterations" << std::endl;

  if (parameters.do_sanity_checks) {
    // ||C^T u - M u_2||_inf, the discrete constraint residual.
    VectorType difference(owned_fg, mpi_communicator);
    VectorType tmp(owned_fg, mpi_communicator);
    coupling_matrix.Tvmult(difference, system_solution_block.block(0));
    difference *= -1.;
    mass_matrix_fg.vmult(tmp, system_solution_block.block(1));
    difference += tmp;
    pcout << "L infty norm of constraints residual " << difference.linfty_norm()
          << std::endl;
  }

  (void)ref_cycle;
  return n_outer_iterations;
}

template <int dim>
void ImmersedElasticityDLMParallel<dim>::output_results(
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
    VectorType ghosted(owned_bg, relevant_bg, mpi_communicator);
    ghosted = system_solution_block.block(0);
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler_bg);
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
    VectorType ghosted_u2(owned_fg, relevant_fg, mpi_communicator);
    VectorType ghosted_l(owned_fg, relevant_fg, mpi_communicator);
    ghosted_u2 = system_solution_block.block(1);
    ghosted_l = system_solution_block.block(2);
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler_fg);
    data_out.add_data_vector(ghosted_u2, std::vector<std::string>(dim, "u2"),
                             DataOut<dim>::type_dof_data,
                             vector_interpretation);
    data_out.add_data_vector(ghosted_l, std::vector<std::string>(dim, "lambda"),
                             DataOut<dim>::type_dof_data,
                             vector_interpretation);
    data_out.build_patches();
    data_out.write_vtu_with_pvtu_record(parameters.output_directory + "/",
                                        "solution-immersed", ref_cycle,
                                        mpi_communicator, 2);
  }
  pcout << "Solutions written to disk." << std::endl;
}

template <int dim> void ImmersedElasticityDLMParallel<dim>::run() {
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

    system_setup();
    set_mass_weight();
    setup_coupling();
    assemble();
    solve(ref_cycle);
    output_results(ref_cycle);
  }
}

namespace {
template <int dim> void run_simulation(const std::string &parameter_file) {
  ProblemParameters<dim> parameters;
  ParameterAcceptor::initialize(parameter_file, "used_parameters_mpi.prm");
  ImmersedElasticityDLMParallel<dim> solver(parameters);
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
                   : "../parameters/parameters_immersed_elasticity_riesz.prm";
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
