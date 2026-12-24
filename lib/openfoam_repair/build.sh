# source build.sh          compiles friction.C once (needs g++, 20 s) and sets REPAIR to the file for LD_PRELOAD
# -fno-tree-vectorize matters: GCC 13.3 gets this function wrong with -O2 -ftree-vectorize, the flags that conda-forge uses
REPAIR="$CONDA_PREFIX/lib/libbloss_friction2.so"
if [ ! -f "$REPAIR" ]; then
    S="$CONDA_PREFIX/include/OpenFOAM-2412/src"; I=""; for q in TurbulenceModels/turbulenceModels TurbulenceModels/incompressible transportModels/incompressible finiteVolume meshTools OpenFOAM OSspecific/POSIX; do I="$I -I$S/$q/lnInclude"; done
    g++ --version | head -1; g++ -std=c++17 -O2 -fno-tree-vectorize -fPIC -shared -DOPENFOAM=2412 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository $I -I$S/transportModels "$BLOSS_LIB/openfoam_repair/friction.C" -o "$REPAIR.$$" && mv "$REPAIR.$$" "$REPAIR" || { echo "could not compile the repair"; exit 1; }
fi
export REPAIR
