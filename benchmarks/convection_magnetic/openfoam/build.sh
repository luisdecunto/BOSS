# source build.sh          compiles magConvection.C with g++ (30 s)
S="$CONDA_PREFIX/include/OpenFOAM-2412/src"; I=""; for q in finiteVolume meshTools OpenFOAM OSspecific/POSIX; do I="$I -I$S/$q/lnInclude"; done
g++ -std=c++17 -O2 -fno-tree-vectorize -DOPENFOAM=2412 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository $I magConvection.C -o magConvection -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib",-rpath,"$CONDA_PREFIX/lib/mpich-3.3" -Wl,--no-as-needed -lfiniteVolume -lmeshTools -lOpenFOAM -L"$CONDA_PREFIX/lib/mpich-3.3" -lPstream -ldl -lm 2> build.log || { tail -20 build.log; exit 1; }
