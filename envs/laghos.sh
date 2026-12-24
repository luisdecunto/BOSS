#!/bin/bash
# Build Laghos 3.2 (shock waves on top of MFEM; BSD licence) with MFEM 4.10 from source. Needs micromamba and git; about 30 minutes on 2 cores.
# bash envs/laghos.sh [FOLDER]      default folder: ~/laghos; for another one, set LAGHOS_HOME when you run the benchmarks
set -e
P=$(realpath -m "${1:-$HOME/laghos}"); mkdir -p "$P"; cd "$P"
micromamba create -y -n bloss-laghos -c conda-forge "mfem=*=mpi_mpich*" cmake make compilers      # the packaged MFEM is too old for Laghos 3.2, but brings matching hypre, METIS and MPI
git clone --depth 1 --branch v4.10 https://github.com/mfem/mfem; git clone https://github.com/CEED/Laghos src; (cd src; git checkout 8016009)
cat > build.sh <<'X'
set -e; C=$CONDA_PREFIX; cd mfem
make parallel -j2 MFEM_CXX=mpicxx MPICXX=mpicxx CXXFLAGS="-O3 -march=native" MFEM_USE_METIS_5=YES METIS_DIR=$C "METIS_OPT=-I$C/include" "METIS_LIB=-L$C/lib -Wl,-rpath,$C/lib -lmetis" HYPRE_DIR=$C "HYPRE_OPT=-I$C/include" "HYPRE_LIB=-L$C/lib -Wl,-rpath,$C/lib -lHYPRE"
cd ../src; make laghos.o laghos_assembly.o laghos_solver.o sedov/sedov_sol.o MFEM_DIR=../mfem -j2
# Linked by hand: otherwise the linker takes the old packaged MFEM.
mpicxx -O3 -march=native -o laghos laghos.o laghos_assembly.o laghos_solver.o sedov/sedov_sol.o ../mfem/libmfem.a -L$C/lib -Wl,-rpath,$C/lib -lHYPRE -lmetis -lrt
X
micromamba run -n bloss-laghos bash build.sh; echo "Laghos is ready: $P/src/laghos"
