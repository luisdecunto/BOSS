// Convection of a liquid metal in a magnetic field: flow, heat and electric currents (small magnetic Reynolds number, Boussinesq).
// dU/dt + div(UU) = -grad p + nu lap U + T ez + Ha nu J x b,   J = -grad V + Ha U x b,  div J = 0,   dT/dt + div(UT) = kappa lap T
// The current is computed as a flux through the faces, so that it is conserved, and then turned into a vector in each cell (Ni et al. 2007).
#include "fvCFD.H"
#include "fixedFluxPressureFvPatchScalarField.H"
int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    IOdictionary d(IOobject("transportProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE));
    const dimensionedScalar nu("nu", dimViscosity, d), kappa("kappa", dimViscosity, d); const scalar Ha(d.get<scalar>("Ha")); const vector b(d.get<vector>("b"));
    auto need = [&](const word& n) { return IOobject(n, runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE); };
    volVectorField U(need("U"), mesh); volScalarField p(need("p"), mesh), T(need("T"), mesh), V(need("V"), mesh);
    surfaceScalarField phi(IOobject("phi", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE), fvc::flux(U));
    volVectorField F(IOobject("F", runTime.timeName(), mesh), mesh, dimensionedVector(dimAcceleration, Zero), "zeroGradient");
    const dimensionedScalar one("one", dimAcceleration, 1.), lor("lor", dimless/dimTime, Ha*nu.value()); const surfaceVectorField& S = mesh.Sf();
    label pRef = 0, vRef = 0; scalar pVal = 0, vVal = 0; setRefCell(p, mesh.solutionDict().subDict("PISO"), pRef, pVal);
    const label nCorr(mesh.solutionDict().subDict("PISO").get<label>("nCorrectors")); OFstream log(runTime.globalPath()/"history.txt"); const label hot = mesh.boundaryMesh().findPatchID("hot"); label n = 0;
    while (runTime.loop())
    {
        surfaceScalarField C(Ha*((fvc::interpolate(U)^b) & S));                                     // flux of the voltage made by the flow
        fvScalarMatrix VE(fvm::laplacian(V) == fvc::div(C)); VE.setReference(vRef, vVal); VE.solve();
        surfaceScalarField j(C-VE.flux()); volVectorField J(fvc::surfaceIntegrate(j*mesh.Cf())-mesh.C()*fvc::surfaceIntegrate(j));
        fvScalarMatrix TE(fvm::ddt(T)+fvm::div(phi, T)-fvm::laplacian(kappa, T)); TE.solve();
        F.primitiveFieldRef() = T.primitiveField()*vector(0, 0, 1)+lor.value()*(J.primitiveField()^b); F.correctBoundaryConditions();
        fvVectorMatrix UE(fvm::ddt(U)+fvm::div(phi, U)-fvm::laplacian(nu, U)); surfaceScalarField Ff(fvc::interpolate(F) & S);
        solve(UE == fvc::reconstruct(Ff-fvc::snGrad(p)*mesh.magSf()));
        for (label k = 0; k < nCorr; k++)
        {
            volScalarField rAU(1.0/UE.A()); surfaceScalarField rAUf(fvc::interpolate(rAU)); volVectorField HbyA(constrainHbyA(rAU*UE.H(), U, p)); surfaceScalarField g(rAUf*Ff), q(fvc::flux(HbyA)+rAUf*fvc::ddtCorr(U, phi)+g);
            setSnGrad<fixedFluxPressureFvPatchScalarField>(p.boundaryFieldRef(), (q.boundaryField()-(S.boundaryField() & U.boundaryField()))/(mesh.magSf().boundaryField()*rAUf.boundaryField()));
            fvScalarMatrix pE(fvm::laplacian(rAUf, p) == fvc::div(q)); pE.setReference(pRef, pVal); pE.solve(mesh.solver(p.select(k == nCorr-1)));
            phi = q-pE.flux(); U = HbyA+rAU*fvc::reconstruct((g-pE.flux())/rAUf); U.correctBoundaryConditions();
        }
        if (++n % 20 == 0)
        {
            const scalar E = 0.5*gSum(magSqr(U.primitiveField())*mesh.V().field()), Nu = gSum(T.boundaryField()[hot].snGrad()*mesh.magSf().boundaryField()[hot]), Co = 0.5*gMax(fvc::surfaceSum(mag(phi))().primitiveField()/mesh.V().field())*runTime.deltaTValue();
            if (Pstream::master()) { log << runTime.value() << tab << Nu << tab << E << tab << Co << endl; }
            if (n % 1000 == 0) Info<< "t " << runTime.value() << " Nu " << Nu << " E " << E << " Co " << Co << " clock " << runTime.elapsedClockTime() << endl;
        }
        runTime.write();
    }
    Info<< "ClockTime = " << runTime.elapsedClockTime() << nl << "End" << endl; return 0;
}
