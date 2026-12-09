// SPUMA-local acceleration of static, same-rank nearest-cell velocity mapping.
// Other mappings retain the original mapped boundary implementation.
// Layer: library. Put in place of the mapped velocity patches by the solver
// (createFields.H).
#ifndef gpuMappedFvPatchVectorField_H
#define gpuMappedFvPatchVectorField_H
#include "mappedFixedValueFvPatchField.H"
namespace Foam
{
class gpuMappedFvPatchVectorField : public mappedFixedValueFvPatchField<vector>
{
    using Base = mappedFixedValueFvPatchField<vector>;
    bool checked_ = false;
    bool local_ = false;
    labelList sourceCells_ = labelList(poolSwitch(true));
    labelList targetFaces_ = labelList(poolSwitch(true));
public:
    TypeName("gpuMapped");
    using Base::Base;
    gpuMappedFvPatchVectorField(const Base& p,
        const DimensionedField<vector,volMesh>& f) : Base(p,f) {}
    gpuMappedFvPatchVectorField(const gpuMappedFvPatchVectorField& p)
    : Base(p) {}
    gpuMappedFvPatchVectorField(const gpuMappedFvPatchVectorField& p,
        const DimensionedField<vector,volMesh>& f) : Base(p,f) {}
    gpuMappedFvPatchVectorField(const gpuMappedFvPatchVectorField& p,
        const fvPatch& patch,const DimensionedField<vector,volMesh>& f,
        const fvPatchFieldMapper& m) : Base(p,patch,f,m) {}
    tmp<fvPatchField<vector>> clone() const override
    { return fvPatchField<vector>::Clone(*this); }
    tmp<fvPatchField<vector>> clone(const DimensionedField<vector,volMesh>& f) const override
    { return fvPatchField<vector>::Clone(*this,f); }
    void updateCoeffs() override;
    void write(Ostream&) const override;
};
}
#endif
