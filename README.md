<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="doc/logo/op4fdd-banner-dark-bricolage.svg">
    <img alt="OP4FDD — Operator Preconditioning for Fictitious Domain Discretizations"
         src="doc/logo/op4fdd-banner-light-bricolage.svg" width="520">
  </picture>
<!-- 
  <p>
    <a href="https://github.com/fdrmrc/OP4FDD/actions/workflows/dealii-master.yml"><img src="https://github.com/fdrmrc/OP4FDD/actions/workflows/dealii-master.yml/badge.svg" alt="deal.II master"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--only-blue.svg" alt="License: GPL-3.0-only"></a>
  </p> -->

  <p>
    Development repository containing operator preconditioning strategies for fictitious domain discretizations.<br>
    Experiments are based on the <a href="https://www.dealii.org">deal.II library</a>.
  </p>
</div>

---

## Prerequisites

### Toolchain & libraries

| Dependency | Requirement |
| :--- | :--- |
| **CMake** | `>= 3.13.4` |
| **C++17 compiler** | GCC `>= 11.4.0` **or** Clang `>= 15` |
| **Open MPI** | `>= 4.0.3` |
| **Trilinos** | `>= 13.4.1` |
| **deal.II** | `>= 9.8` |
| **Supporting libraries** | p4est, muparser, UMFPACK, and MUMPS |

> [!NOTE]
> **Tested with deal.II `9.8.0-pre`**, a development build of deal.II 9.8.

<details>
<summary><strong>Required deal.II configuration</strong></summary>

Enable **all** of the following options when configuring deal.II:

```text
DEAL_II_WITH_MPI=ON
DEAL_II_WITH_TRILINOS=ON
DEAL_II_WITH_P4EST=ON
DEAL_II_WITH_MUPARSER=ON
DEAL_II_WITH_UMFPACK=ON
DEAL_II_WITH_MUMPS=ON
```

</details>

## Building and running

With deal.II installed and configured as above:

```bash
git clone https://github.com/fdrmrc/OP4FDD.git
cd OP4FDD
mkdir build && cd build
cmake .. -DDEAL_II_DIR=/path/to/deal.II -DCMAKE_BUILD_TYPE=Release
make -j 4
```
Replace `/path/to/deal.II` with your installation path and adjust `4` to the
desired number of build jobs. Without `-DCMAKE_BUILD_TYPE=Release`, a Debug build is
generated.

The configuration step scans all the dependencies listed above. If something is
missing or too old, it stops and lists what has to be fixed. The executables are generated in `build/`.

### Running the examples

The sources are in `examples/` and the parameter files in `parameters/`. All the
examples share the preconditioners defined in `include/riesz_preconditioners.h`.
Each executable takes a parameter file, and optionally the space dimension:

| Executable | Runs with | Parameter file (in `parameters/`) | Test case | Diagonal blocks | Dimension |
|---|---|---|---|---|---|
| `elliptic_interface_riesz` | one process | `parameters_elliptic_interface_riesz.prm` | scalar problem, square inclusion | AMG | 2D |
| `elliptic_interface_riesz` | one process | `parameters_elliptic_interface_riesz_ball.prm` | scalar problem, ball inclusion | AMG | 2D |
| `elliptic_interface_riesz` | one process | `parameters_elliptic_interface_riesz_3d.prm` | scalar problem, cube inclusion | AMG | 3D |
| `immersed_elasticity_riesz_mpi` | MPI | `parameters_immersed_elasticity_riesz.prm` | linear elasticity, square inclusion | MUMPS | 2D |
| `immersed_elasticity_riesz_mpi` | MPI | `parameters_immersed_elasticity_riesz_3d.prm` | linear elasticity, cube inclusion | AMG | 3D |
| `immersed_elasticity_riesz_matrix_free` | MPI | `parameters_immersed_elasticity_riesz_mf.prm` | linear elasticity, square inclusion, matrix-free | geometric multigrid | 2D |

From the `build/` directory, the corresponding commands are:

```bash
./elliptic_interface_riesz ../parameters/parameters_elliptic_interface_riesz.prm
./elliptic_interface_riesz ../parameters/parameters_elliptic_interface_riesz_ball.prm
./elliptic_interface_riesz ../parameters/parameters_elliptic_interface_riesz_3d.prm 3

mpirun -np 4 ./immersed_elasticity_riesz_mpi ../parameters/parameters_immersed_elasticity_riesz.prm
mpirun -np 4 ./immersed_elasticity_riesz_mpi ../parameters/parameters_immersed_elasticity_riesz_3d.prm 3

# For a parallel, matrix-free version with geometric multigrid on blocks:
mpirun -np 4 ./immersed_elasticity_riesz_matrix_free ../parameters/parameters_immersed_elasticity_riesz_mf.prm
```

Some remarks:
- **3D runs:** append a trailing `3` to run the 3D instantiation instead. Without   it, the program runs in 2D.
- `elliptic_interface_riesz` is a serial prototype.
- Each program writes the solutions to the `Output directory` of the parameter file, and the parameters it used to `used_parameters*.prm`, both relative to the directory it runs from.

### Compiling and running *all* the experiments

The script `compile_and_run_experiments.sh` configures and compiles the code in
Release mode, and then runs the following sweeps, for 14 experiments in total:

| Executable | Parameter file | Swept parameters | Values |
|---|---|---|---|
| `elliptic_interface_riesz` | `parameters_elliptic_interface_riesz.prm` | `Beta_2` | 10, 1e3, 1e5, 1e7 |
| `elliptic_interface_riesz` | `parameters_elliptic_interface_riesz_ball.prm` | `Beta_2` | 10, 1e3, 1e5, 1e7 |
| `immersed_elasticity_riesz_mpi` | `parameters_immersed_elasticity_riesz.prm` | `lambda immersed`, `mu immersed` | (20, 10), (200, 100), (2000, 1000) |
| `immersed_elasticity_riesz_mpi` | `parameters_immersed_elasticity_riesz_3d.prm` (3D, stopping after 4 refinement cycles) | `lambda immersed`, `mu immersed` | (20, 10), (200, 100), (2000, 1000) |

Run it from anywhere, for instance from the top level directory:

```bash
export DEAL_II_DIR=/path/to/deal.II   # if CMake does not find it by itself
./compile_and_run_experiments.sh
```

The full sweep might be demanding at the last refinement cycles. To check that
everything works first, limit the number of refinement cycles with `N_CYCLES`:

```bash
N_CYCLES=2 ./compile_and_run_experiments.sh
```

The files in `parameters/` are not modified. Each experiment derives its own copy
of the parameter file and runs in its own directory, which then holds `parameters.prm`, `log.txt`, `used_parameters*.prm` and the solutions. Running the
script again replaces these directories.

```
results/
  summary.txt                                        # final iteration table of each experiment
  elliptic_interface_riesz/square/beta_2_<value>/
  elliptic_interface_riesz/ball/beta_2_<value>/
  immersed_elasticity_riesz_mpi/2d/lambda_<value>_mu_<value>/
  immersed_elasticity_riesz_mpi/3d/lambda_<value>_mu_<value>/
```

If an experiment fails, the script carries on with the next ones, lists the failed
experiments at the end and exits with an error. The following environment
variables change its behavior:

| Variable | Meaning | Default |
|---|---|---|
| `DEAL_II_DIR` | where to find deal.II | found by CMake |
| `BUILD_DIR` | build directory | `build` |
| `RESULTS_DIR` | results directory | `results` |
| `N_JOBS` | number of build jobs | 4 |
| `N_RANKS` | MPI ranks of `immersed_elasticity_riesz_mpi` | 4 |
| `MPIEXEC` | MPI launcher | the `MPI launcher` found by CMake |
| `N_CYCLES` | overrides `Refinemented cycles` in all the experiments | 4 for the 3D elasticity experiments, otherwise the values in the parameter files |



<!-- ## Citations

If you use one of the codes above in your research, please cite the following paper:

[*Operator preconditioning for fictitious domain discretizations of elliptic interface problems* (arXiv)](https://www.)

```bibtex
@article{OpPrecElliptic,
      title = {Operator preconditioning for fictitious domain discretizations of elliptic interface problems},
      author={Marco Feder},
      year={},
      eprint={},
      archivePrefix={arXiv},
      primaryClass={math.NA},
      url={https://arxiv.org/pdf/}
}
``` -->


## Author and contact information

This repository is developed and maintained by:
- [Marco Feder](https://www.math.sissa.it/users/marco-feder) ([@fdrmrc](https://github.com/fdrmrc)), Numerical Analysis Group - Università di Pisa, IT.

For inquiries or special requests, you can either contact the author by email or open an issue.

## License

The code in this repository is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).
