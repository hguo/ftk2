#include "vtkFTK2LevelSetFilter.h"

#include <vtkObjectFactory.h>
#include <vtkInformation.h>
#include <vtkInformationVector.h>
#include <vtkDataSet.h>
#include <vtkImageData.h>
#include <vtkUnstructuredGrid.h>
#include <vtkPolyData.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPointData.h>
#include <vtkDataArray.h>
#include <vtkFloatArray.h>
#include <vtkIntArray.h>
#include <vtkSmartPointer.h>
#include <vtkCell.h>

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ndarray/ndarray.hh>

#include <map>
#include <vector>

vtkStandardNewMacro(vtkFTK2LevelSetFilter);

vtkFTK2LevelSetFilter::vtkFTK2LevelSetFilter()
{
  this->SetNumberOfInputPorts(1);
  this->SetNumberOfOutputPorts(1);
}

vtkFTK2LevelSetFilter::~vtkFTK2LevelSetFilter()
{
  this->SetScalarArrayName(nullptr);
}

void vtkFTK2LevelSetFilter::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
  os << indent << "ScalarArrayName: " << (this->ScalarArrayName ? this->ScalarArrayName : "(none)") << "\n";
  os << indent << "Isovalue: " << this->Isovalue << "\n";
  os << indent << "SOSQuantization: " << this->SOSQuantization << "\n";
}

int vtkFTK2LevelSetFilter::FillInputPortInformation(int port, vtkInformation* info)
{
  if (port == 0) {
    info->Set(vtkAlgorithm::INPUT_REQUIRED_DATA_TYPE(), "vtkDataSet");
    return 1;
  }
  return 0;
}

namespace {

void FillLevelSetOutput(const ftk2::FeatureComplex& complex,
                        const ftk2::Mesh& mesh,
                        double isovalue,
                        vtkPolyData* output)
{
  auto points = vtkSmartPointer<vtkPoints>::New();
  auto trackIds = vtkSmartPointer<vtkIntArray>::New();
  auto scalars = vtkSmartPointer<vtkFloatArray>::New();
  auto times = vtkSmartPointer<vtkFloatArray>::New();

  trackIds->SetName("TrackID");
  scalars->SetName("Scalar");
  times->SetName("Time");
  scalars->SetName("Isovalue");

  for (const auto& el : complex.vertices) {
    std::vector<double> phys(mesh.get_total_dimension(), 0.0);
    for (int i = 0; i <= el.simplex.dimension; ++i) {
      auto vc = mesh.get_vertex_coordinates(el.simplex.vertices[i]);
      for (size_t j = 0; j < phys.size() && j < vc.size(); ++j)
        phys[j] += static_cast<double>(el.barycentric_coords[0][i]) * vc[j];
    }
    double p[3] = {0, 0, 0};
    for (int j = 0; j < 3 && j < static_cast<int>(phys.size()); ++j) p[j] = phys[j];
    points->InsertNextPoint(p);
    trackIds->InsertNextValue(static_cast<int>(el.track_id));
    scalars->InsertNextValue(static_cast<float>(isovalue));
    if (mesh.get_total_dimension() > mesh.get_spatial_dimension())
      times->InsertNextValue(static_cast<float>(phys.back()));
    else
      times->InsertNextValue(0.0f);
  }

  output->SetPoints(points);
  output->GetPointData()->AddArray(trackIds);
  output->GetPointData()->AddArray(scalars);
  output->GetPointData()->AddArray(times);

  auto verts = vtkSmartPointer<vtkCellArray>::New();
  auto lines = vtkSmartPointer<vtkCellArray>::New();
  auto polys = vtkSmartPointer<vtkCellArray>::New();

  for (const auto& conn : complex.connectivity) {
    int npts = conn.dimension + 1;
    for (size_t i = 0; i + npts <= conn.indices.size(); i += npts) {
      std::vector<vtkIdType> ids(npts);
      for (int j = 0; j < npts; ++j) ids[j] = conn.indices[i + j];
      if (conn.dimension == 0) verts->InsertNextCell(1, ids.data());
      else if (conn.dimension == 1) lines->InsertNextCell(2, ids.data());
      else if (conn.dimension == 2) polys->InsertNextCell(3, ids.data());
    }
  }

  if (verts->GetNumberOfCells() > 0) output->SetVerts(verts);
  if (lines->GetNumberOfCells() > 0) output->SetLines(lines);
  if (polys->GetNumberOfCells() > 0) output->SetPolys(polys);

  // Fallback: if we have points but no cells, emit verts
  if (output->GetNumberOfCells() == 0 && complex.vertices.size() > 0) {
    for (vtkIdType i = 0; i < static_cast<vtkIdType>(complex.vertices.size()); ++i)
      verts->InsertNextCell(1, &i);
    output->SetVerts(verts);
  }
}

} // anonymous namespace

int vtkFTK2LevelSetFilter::ProcessImageData(vtkImageData* image, vtkPolyData* output)
{
  if (!image) return 0;

  int dims[3];
  image->GetDimensions(dims);
  double spacing[3], origin[3];
  image->GetSpacing(spacing);
  image->GetOrigin(origin);

  vtkPointData* pd = image->GetPointData();
  if (!pd) return 0;

  vtkDataArray* sArr = nullptr;
  if (this->ScalarArrayName)
    sArr = pd->GetArray(this->ScalarArrayName);
  if (!sArr)
    sArr = pd->GetScalars();
  if (!sArr) {
    vtkWarningMacro(<< "No scalar array found");
    return 0;
  }

  uint64_t nx = static_cast<uint64_t>(dims[0]);
  uint64_t ny = static_cast<uint64_t>(dims[1]);
  uint64_t nz = static_cast<uint64_t>(dims[2]);
  bool is2D = (nz == 1);

  std::vector<uint64_t> meshDims;
  if (is2D) meshDims = {nx, ny};
  else      meshDims = {nx, ny, nz};

  auto mesh = std::make_shared<ftk2::RegularSimplicialMesh>(meshDims);

  vtkIdType npts = image->GetNumberOfPoints();
  ftk::ndarray<double> sNd;
  if (is2D) {
    sNd.reshapef({static_cast<size_t>(nx), static_cast<size_t>(ny)});
    for (vtkIdType pid = 0; pid < npts; ++pid) {
      int x = pid % nx;
      int y = (pid / nx) % ny;
      sNd.f(x, y) = sArr->GetTuple1(pid);
    }
  } else {
    sNd.reshapef({static_cast<size_t>(nx), static_cast<size_t>(ny), static_cast<size_t>(nz)});
    for (vtkIdType pid = 0; pid < npts; ++pid) {
      int x = pid % nx;
      int y = (pid / nx) % ny;
      int z = static_cast<int>(pid / (nx * ny));
      sNd.f(x, y, z) = sArr->GetTuple1(pid);
    }
  }

  std::map<std::string, ftk::ndarray<double>> data;
  data["scalar"] = sNd;

  ftk2::ContourPredicate<double> pred;
  pred.var_name = "scalar";
  pred.threshold = this->Isovalue;
  pred.sos_q = this->SOSQuantization;

  ftk2::SimplicialEngine<double, ftk2::ContourPredicate<double>> engine(mesh, pred);
  engine.execute(data);
  auto complex = engine.get_complex();

  FillLevelSetOutput(complex, *mesh, this->Isovalue, output);

  vtkPoints* pts = output->GetPoints();
  for (vtkIdType i = 0; i < pts->GetNumberOfPoints(); ++i) {
    double p[3];
    pts->GetPoint(i, p);
    p[0] = origin[0] + p[0] * spacing[0];
    p[1] = origin[1] + p[1] * spacing[1];
    p[2] = origin[2] + p[2] * spacing[2];
    pts->SetPoint(i, p);
  }

  vtkDebugMacro(<< "FTK2 level set (" << this->Isovalue << "): " << complex.vertices.size() << " points");
  return 1;
}

int vtkFTK2LevelSetFilter::ProcessUnstructuredGrid(vtkUnstructuredGrid* ug, vtkPolyData* output)
{
  if (!ug) return 0;

  vtkPointData* pd = ug->GetPointData();
  if (!pd) return 0;

  vtkDataArray* sArr = nullptr;
  if (this->ScalarArrayName) sArr = pd->GetArray(this->ScalarArrayName);
  if (!sArr) sArr = pd->GetScalars();
  if (!sArr) {
    vtkWarningMacro(<< "No scalar array found");
    return 0;
  }

  vtkIdType npts = ug->GetNumberOfPoints();
  std::vector<double> coords(npts * 3);
  for (vtkIdType i = 0; i < npts; ++i) {
    double p[3]; ug->GetPoint(i, p);
    coords[i * 3 + 0] = p[0];
    coords[i * 3 + 1] = p[1];
    coords[i * 3 + 2] = p[2];
  }

  int cellDim = 0;
  for (vtkIdType cid = 0; cid < ug->GetNumberOfCells(); ++cid) {
    int ct = ug->GetCell(cid)->GetCellType();
    if (ct == VTK_TRIANGLE) cellDim = std::max(cellDim, 2);
    else if (ct == VTK_TETRA) cellDim = std::max(cellDim, 3);
  }
  if (cellDim == 0) {
    vtkWarningMacro(<< "No tri/tet cells");
    return 0;
  }
  std::vector<uint64_t> cells;
  for (vtkIdType cid = 0; cid < ug->GetNumberOfCells(); ++cid) {
    vtkCell* cell = ug->GetCell(cid);
    int ct = cell->GetCellType();
    if ((cellDim == 2 && ct != VTK_TRIANGLE) || (cellDim == 3 && ct != VTK_TETRA)) continue;
    for (int j = 0; j < cell->GetNumberOfPoints(); ++j)
      cells.push_back(static_cast<uint64_t>(cell->GetPointId(j)));
  }

  int spatialDim = (cellDim == 2) ? 2 : 3;
  auto mesh = std::make_shared<ftk2::UnstructuredSimplicialMesh>(spatialDim, cellDim, coords, cells);

  ftk::ndarray<double> sNd(std::vector<size_t>{static_cast<size_t>(npts)});
  for (vtkIdType pid = 0; pid < npts; ++pid) sNd.f(pid) = sArr->GetTuple1(pid);

  std::map<std::string, ftk::ndarray<double>> data;
  data["scalar"] = sNd;

  ftk2::ContourPredicate<double> pred;
  pred.var_name = "scalar";
  pred.threshold = this->Isovalue;
  pred.sos_q = this->SOSQuantization;

  ftk2::SimplicialEngine<double, ftk2::ContourPredicate<double>> engine(mesh, pred);
  engine.execute(data);
  auto complex = engine.get_complex();

  FillLevelSetOutput(complex, *mesh, this->Isovalue, output);
  vtkDebugMacro(<< "FTK2 level set (unstructured, isovalue=" << this->Isovalue << "): " << complex.vertices.size() << " points");
  return 1;
}

int vtkFTK2LevelSetFilter::RequestData(vtkInformation*,
                                       vtkInformationVector** inputVector,
                                       vtkInformationVector* outputVector)
{
  vtkInformation* inInfo = inputVector[0]->GetInformationObject(0);
  vtkInformation* outInfo = outputVector->GetInformationObject(0);

  vtkDataSet* input = vtkDataSet::SafeDownCast(inInfo->Get(vtkDataObject::DATA_OBJECT()));
  vtkPolyData* output = vtkPolyData::SafeDownCast(outInfo->Get(vtkDataObject::DATA_OBJECT()));

  if (!input || !output) {
    vtkErrorMacro(<< "Missing input or output");
    return 0;
  }

  if (auto* img = vtkImageData::SafeDownCast(input))
    return ProcessImageData(img, output);
  if (auto* ug = vtkUnstructuredGrid::SafeDownCast(input))
    return ProcessUnstructuredGrid(ug, output);

  vtkWarningMacro(<< "Unsupported input type " << input->GetClassName());
  return 0;
}
