#include "gpuMappedFvPatchVectorField.H"
#include "mappedPatchBase.H"
#include "mapDistribute.H"
#include "volFields.H"
#include "executors.H"
#include "PstreamReduceOps.H"
#include "addToRunTimeSelectionTable.H"
#include <vector>
namespace Foam
{
makePatchTypeField(fvPatchVectorField,gpuMappedFvPatchVectorField);
void gpuMappedFvPatchVectorField::updateCoeffs()
{
    if (updated()) return;
    const fvMesh& mesh=patch().boundaryMesh().mesh();
    if (mesh.changing())
    {
        checked_=false;
        Base::updateCoeffs();
        return;
    }
    const int oldTag=UPstream::incrMsgType();
    if (!checked_)
    {
        local_=mapper_.mode()==mappedPatchBase::NEARESTCELL
            && mapper_.sameRegion() && mapper_.sameWorld()
            && !mapper_.sampleDatabase() && interpolationScheme_=="cell";
        // All ranks must select the same branch, including empty inlet patches.
        reduce(local_,andOp<bool>());
        if (local_)
        {
            const mapDistribute& map=mapper_.map();
            const label me=Pstream::myProcNo(map.comm());
            const auto& sub=map.subMap();
            const auto& con=map.constructMap();
            local_=!map.subHasFlip() && !map.constructHasFlip()
                && map.constructSize()==size() && sub[me].size()==con[me].size();
            forAll(sub,proci)
                if (proci!=me && (sub[proci].size() || con[proci].size())) local_=false;
            // Require a bijection onto the patch: no races, holes or duplicates.
            std::vector<bool> seen(size(),false);
            const label nCells=sampleField().size();
            forAll(con[me],i)
            {
                const label dst=con[me][i];
                if (dst<0 || dst>=size()) local_=false;
                else { if (seen[dst]) local_=false; seen[dst]=true; }
            }
            forAll(sub[me],i)
                if (sub[me][i]<0 || sub[me][i]>=nCells) local_=false;
            for (bool hit:seen) if (!hit) local_=false;
            reduce(local_,andOp<bool>(),UPstream::msgType(),map.comm());
            if (local_)
            {
                sourceCells_=sub[me]; targetFaces_=con[me];
            }
        }
        checked_=true;
        Info<< "gpuMapped patch " << patch().name()
            << ": local gather " << (local_ ? "enabled" : "unavailable; using mapped fallback") << endl;
    }
    if (!local_)
    {
        UPstream::msgType(oldTag);
        Base::updateCoeffs();
        return;
    }
    const vectorField& input=sampleField().primitiveField();
    vectorField values(size());
    const vector* inp=input.cdata(); vector* out=values.data();
    const label* src=sourceCells_.cdata(); const label* dst=targetFaces_.cdata();
    auto gather=[=](label i){out[dst[i]]=inp[src[i]];};
    if (sourceCells_.size())
    {
        if (input.usePool() && values.usePool() && sourceCells_.usePool() && targetFaces_.usePool())
        {
            foamExecutor exec; exec.parallelFor(gather,sourceCells_.size());
        }
        else forAll(sourceCells_,i) gather(i);
    }
    // Exactly the normalization used by mappedPatchFieldBase::mappedField.
    if (setAverage_)
    {
        const vector averagePsi=gWeightedAverage(patch().magSf(),values);
        if (mag(averagePsi)>0.5*mag(average_)) values*=mag(average_)/mag(averagePsi);
        else values+=(average_-averagePsi);
    }
    UPstream::msgType(oldTag);
    this->operator==(values);
    fixedValueFvPatchVectorField::updateCoeffs();
}
// Keep checkpoints readable by standard postProcess/ParaView. The solver
// reinstates the equivalent GPU implementation after reading a mapped patch.
void gpuMappedFvPatchVectorField::write(Ostream& os) const
{
    os.writeEntry("type", type());   // gpuMapped: a restart keeps the GPU gather
    if (!patchType().empty()) os.writeEntry("patchType",patchType());
    if (useImplicit()) os.writeEntry("useImplicit","true");
    mappedPatchFieldBase<vector>::write(os);
    fvPatchField<vector>::writeValueEntry(os);
}
}
