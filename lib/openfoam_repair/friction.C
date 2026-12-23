// OpenFOAM 2412 as built by conda-forge (build h946d6a9_1) gets one part of the friction term wrong in 3D: the explicit part, div(nu dev2(T(grad U))),
// which simpleFoam, pimpleFoam and interFoam use, but icoFoam does not. In a plain square duct it is zero in reality, but not in the library in every second cell at the walls.
// The cause is the way it was compiled: GCC 13.3 with -O2 -ftree-vectorize gives the wrong result, without vectorization or with -O3 it is right.
// Here the same source file, unchanged, is compiled again without vectorization. Loaded in front (LD_PRELOAD) it replaces the function in the library. Test: benchmarks/duct_flow.
#include "fvCFD.H"
#include "singlePhaseTransportModel.H"
#include "turbulentTransportModel.H"
#include "linearViscousStress.H"
#include "laminarModel.H"
#include "RASModel.H"
#include "LESModel.H"
#include "IncompressibleTurbulenceModel.H"
namespace Foam
{
    typedef IncompressibleTurbulenceModel<transportModel> base;
    template class linearViscousStress<laminarModel<base>>;
    template class linearViscousStress<RASModel<base>>;
    template class linearViscousStress<LESModel<base>>;
}
