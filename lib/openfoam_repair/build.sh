# source build.sh          compiles friction.C once (needs g++, 20 s) and sets REPAIR to the file for LD_PRELOAD
REPAIR="$CONDA_PREFIX/lib/libboss_friction.so"
if [ ! -f "$REPAIR" ]; then
    S="$CONDA_PREFIX/include/OpenFOAM-2412/src"; I=""; for q in TurbulenceModels/turbulenceModels TurbulenceModels/incompressible transportModels/incompressible finiteVolume meshTools OpenFOAM OSspecific/POSIX; do I="$I -I$S/$q/lnInclude"; done
    g++ -std=c++17 -O2 -fPIC -shared -DOPENFOAM=2412 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository $I -I$S/transportModels "$BOSS_LIB/openfoam_repair/friction.C" -o "$REPAIR.$$" && mv "$REPAIR.$$" "$REPAIR" || { echo "could not compile the repair"; exit 1; }
fi
export REPAIR
