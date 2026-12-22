#!/bin/bash
# Build Aphros (ETH Zurich, MIT licence) from source; there is no conda package. Needs git, make and g++; about 10 minutes on 3 cores.
# bash envs/aphros.sh [FOLDER]      default folder: ~/aphros; for another one, set APHROS_HOME when you run the benchmarks
set -e
P=$(realpath -m "${1:-$HOME/aphros}"); mkdir -p "$P"; cd "$P"
git clone https://github.com/cselab/aphros src; cd src; git checkout d8d3976; cd src; sh ../make/bootstrap
make -j3 -f Makefile_legacy ./main USE_MPI=0 USE_HDF=0 USE_OPENCL=0 USE_AVX=0 CXXFLAGS="-O3 -march=native -fopenmp" CFLAGS="-O3 -march=native -fopenmp" LDFLAGS="-fopenmp"
cp main "$P/ap.mfer"; cp ../deploy/scripts/sim_base.conf "$P/"; echo "Aphros is ready in $P"
