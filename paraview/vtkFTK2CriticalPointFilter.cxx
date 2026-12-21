#include "vtkFTK2CriticalPointFilter.h"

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
#include <vtkDoubleArray.h>
#include <vtkIntArray.h>
#include <vtkSmartPointer.h>
#include <vtkStreamingDemandDrivenPipeline.h>

#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/unstructured_mesh.hpp>
#include <ndarray/ndarray.hh>

#include <map>
#include <vector>
#include <string>

vtkStandardNewMacro(vtkFTK2CriticalPointFilter);

// ---------------------------------------------------------------------------
vtkFTK2CriticalPointFilter::vtkFTK2CriticalPointFilter()
{
  this->SetNumberOfInputPorts(1);
  this->SetNumberOfOutputPorts(1);
}

vtkFTK2CriticalPointFilter::~vtkFTK2CriticalPointFilter()
{
  this->SetVectorArrayName(nullptr);
  this->SetScalarArrayName(nullptr);
}

void vtkFTK2CriticalPointFilter::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
  os << indent << "VectorArrayName: " << (this->VectorArrayName ? this->VectorArrayName : "(none)") << "\n";
  os << indent << "ScalarArrayName: " << (this->ScalarArrayName ? this->ScalarArrayName : "(none)") << "\n";
  os << indent << "SOSQuantization: " << this->SOSQuantization << "\n";
  os << indent << "EnableTracking: " << this->EnableTracking << "\n";
}

int vtkFTK2CriticalPointFilter::FillInputPortInformation(int port, vtkInformation* info)
{
  if (port == 0) {
    info->Set(vtkAlgorithm::INPUT_REQUIRED_DATA_TYPE(), "vtkDataSet");
    return 1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Helpers: convert vtkPolyData output from FTK2 FeatureComplex
// ---------------------------------------------------------------------------
namespace {

void FillOutputPolyData(const ftk2::FeatureComplex& complex,
                        const ftk2::Mesh& mesh,
                        vtkPolyData* output)
{
  auto points = vtkSmartPointer<vtkPoints>::New();
  auto trackIds = vtkSmartPointer<vtkIntArray>::New();
  auto types = vtkSmartPointer<vtkIntArray>::New();
  auto scalars = vtkSmartPointer<vtkFloatArray>::New();
  auto times = vtkSmartPointer<vtkFloatArray>::New();

  trackIds->SetName("TrackID");
  types->SetName("Type");
  scalars->SetName("Scalar");
  times->SetName("Time");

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
    types->InsertNextValue(static_cast<int>(el.type));
    scalars->InsertNextValue(el.scalar);
    if (mesh.get_total_dimension() > mesh.get_spatial_dimension())
      times->InsertNextValue(static_cast<float>(phys.back()));
    else
      times->InsertNextValue(0.0f);
  }

  output->SetPoints(points);
  output->GetPointData()->AddArray(trackIds);
  output->GetPointData()->AddArray(types);
  output->GetPointData()->AddArray(scalars);
  output->GetPointData()->AddArray(times);

  // Connectivity -> lines/triangles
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

  // Always set verts (single-point features)
  if (verts->GetNumberOfCells() > 0 || complex.vertices.size() > 0) {
    // If there are no line/polys connectivity but we have vertices,
    // create vertex cells so points are visible.
    if (lines->GetNumberOfCells() == 0 && polys->GetNumberOfCells() == 0) {
      for (vtkIdType i = 0; i < static_cast<vtkIdType>(complex.vertices.size()); ++i) {
        verts->InsertNextCell(1, &i);
      }
    }
    output->SetVerts(verts);
  }
  if (lines->GetNumberOfCells() > 0) output->SetLines(lines);
  if (polys->GetNumberOfCells() > 0) output->SetPolys(polys);
}

} // anonymous namespace

// ---------------------------------------------------------------------------
int vtkFTK2CriticalPointFilter::ProcessImageData(vtkImageData* image, vtkPolyData* output)
{
  if (!image) return 0;

  int dims[3];
  image->GetDimensions(dims);
  double spacing[3], origin[3];
  image->GetSpacing(spacing);
  image->GetOrigin(origin);

  vtkPointData* pd = image->GetPointData();
  if (!pd) return 0;

  vtkDataArray* vecArr = nullptr;
  if (this->VectorArrayName)
    vecArr = pd->GetArray(this->VectorArrayName);
  if (!vecArr)
    vecArr = pd->GetVectors();
  if (!vecArr) {
    vtkWarningMacro(<< "No vector array found (tried '" << (this->VectorArrayName ? this->VectorArrayName : "active vectors") << "')");
    return 0;
  }
  int ncomp = vecArr->GetNumberOfComponents();
  if (ncomp < 2 || ncomp > 3) {
    vtkWarningMacro(<< "Vector array must have 2 or 3 components, got " << ncomp);
    return 0;
  }

  vtkDataArray* scalarArr = nullptr;
  if (this->ScalarArrayName)
    scalarArr = pd->GetArray(this->ScalarArrayName);

  // Build regular mesh
  uint64_t nx = static_cast<uint64_t>(dims[0]);
  uint64_t ny = static_cast<uint64_t>(dims[1]);
  uint64_t nz = static_cast<uint64_t>(dims[2]);

  // Determine spatial dims: 2-D if nz==1
  std::vector<uint64_t> meshDims;
  bool is2D = (nz == 1);
  if (is2D) meshDims = {nx, ny};
  else      meshDims = {nx, ny, nz};

  auto mesh = std::make_shared<ftk2::RegularSimplicialMesh>(meshDims);

  // Convert VTK point data -> ndarray. VTK ordering is x-fastest.
  vtkIdType npts = image->GetNumberOfPoints();

  auto buildArray = [&](vtkDataArray* arr) -> ftk::ndarray<double> {
    int nc = arr->GetNumberOfComponents();
    // For regular mesh we store as [x, y, z] (no explicit component dim for legacy
    // separate-component mode). SimplicialEngine will index via mesh coordinates.
    // Instead we use multi-component array [nc, x, y, (z)].
    std::vector<size_t> shape;
    shape.push_back(static_cast<size_t>(nc));
    shape.push_back(static_cast<size_t>(nx));
    shape.push_back(static_cast<size_t>(ny));
    if (!is2D) shape.push_back(static_cast<size_t>(nz));
    ftk::ndarray<double> a(shape);
    for (vtkIdType pid = 0; pid < npts; ++pid) {
      int x = pid % nx;
      int y = (pid / nx) % ny;
      int z = is2D ? 0 : static_cast<int>(pid / (nx * ny));
      double* tuple = arr->GetTuple(pid);
      for (int c = 0; c < nc; ++c) {
        if (is2D) a.f(c, x, y) = tuple[c];
        else      a.f(c, x, y, z) = tuple[c];
      }
    }
    return a;
  };

  ftk::ndarray<double> vecNd = buildArray(vecArr);
  std::map<std::string, ftk::ndarray<double>> data;
  data["vec"] = vecNd;

  bool hasScalar = false;
  if (scalarArr) {
    ftk::ndarray<double> sNd;
    // scalar: 1-component, shape [1, nx, ny, (nz)]
    std::vector<size_t> sShape;
    sShape.push_back(1);
    sShape.push_back(static_cast<size_t>(nx));
    sShape.push_back(static_cast<size_t>(ny));
    if (!is2D) sShape.push_back(static_cast<size_t>(nz));
    sNd.reshapef(sShape);
    // scalar array is 1-component
    for (vtkIdType pid = 0; pid < npts; ++pid) {
      int x = pid % nx;
      int y = (pid / nx) % ny;
      int z = is2D ? 0 : static_cast<int>(pid / (nx * ny));
      double v = scalarArr->GetTuple1(pid);
      if (is2D) sNd.f(0, x, y) = v;
      else      sNd.f(0, x, y, z) = v;
    }
    data["scalar"] = sNd;
    hasScalar = true;
  }

  // Run engine
  ftk2::FeatureComplex complex;

  if (is2D) {
    ftk2::CriticalPointPredicate<2, double> pred;
    pred.vector_var_name = "vec";
    pred.use_multicomponent = true;
    if (hasScalar) pred.scalar_var_name = "scalar";
    pred.sos_q = this->SOSQuantization;
    ftk2::SimplicialEngine<double, ftk2::CriticalPointPredicate<2, double>> engine(mesh, pred);
    engine.execute(data);
    complex = engine.get_complex();
  } else {
    ftk2::CriticalPointPredicate<3, double> pred;
    pred.vector_var_name = "vec";
    pred.use_multicomponent = true;
    if (hasScalar) pred.scalar_var_name = "scalar";
    pred.sos_q = this->SOSQuantization;
    ftk2::SimplicialEngine<double, ftk2::CriticalPointPredicate<3, double>> engine(mesh, pred);
    engine.execute(data);
    complex = engine.get_complex();
  }

  // Apply spacing/origin transform to mesh coordinates when filling output.
  // We do it by post-transforming points after FillOutputPolyData.
  FillOutputPolyData(complex, *mesh, output);

  // Transform points from index space to world space
  vtkPoints* pts = output->GetPoints();
  for (vtkIdType i = 0; i < pts->GetNumberOfPoints(); ++i) {
    double p[3];
    pts->GetPoint(i, p);
    p[0] = origin[0] + p[0] * spacing[0];
    p[1] = origin[1] + p[1] * spacing[1];
    p[2] = origin[2] + p[2] * spacing[2];
    pts->SetPoint(i, p);
  }

  vtkDebugMacro(<< "FTK2 critical points: " << complex.vertices.size() << " features found");
  return 1;
}

int vtkFTK2CriticalPointFilter::ProcessUnstructuredGrid(vtkUnstructuredGrid* ug, vtkPolyData* output)
{
  if (!ug) return 0;

  vtkPointData* pd = ug->GetPointData();
  if (!pd) return 0;

  vtkDataArray* vecArr = nullptr;
  if (this->VectorArrayName)
    vecArr = pd->GetArray(this->VectorArrayName);
  if (!vecArr)
    vecArr = pd->GetVectors();
  if (!vecArr) {
    vtkWarningMacro(<< "No vector array found");
    return 0;
  }
  int ncomp = vecArr->GetNumberOfComponents();
  if (ncomp < 2 || ncomp > 3) {
    vtkWarningMacro(<< "Vector array must have 2 or 3 components");
    return 0;
  }

  vtkDataArray* scalarArr = nullptr;
  if (this->ScalarArrayName)
    scalarArr = pd->GetArray(this->ScalarArrayName);

  // Build unstructured mesh from VTK cells
  vtkIdType npts = ug->GetNumberOfPoints();
  std::vector<double> coords(npts * 3);
  for (vtkIdType i = 0; i < npts; ++i) {
    double p[3];
    ug->GetPoint(i, p);
    coords[i * 3 + 0] = p[0];
    coords[i * 3 + 1] = p[1];
    coords[i * 3 + 2] = p[2];
  }

  int cellDim = 0;
  std::vector<uint64_t> cells;
  for (vtkIdType cid = 0; cid < ug->GetNumberOfCells(); ++cid) {
    vtkCell* cell = ug->GetCell(cid);
    int ct = cell->GetCellType();
    if (ct == VTK_TRIANGLE) cellDim = std::max(cellDim, 2);
    else if (ct == VTK_TETRA) cellDim = std::max(cellDim, 3);
  }
  if (cellDim == 0) {
    vtkWarningMacro(<< "No simplicial cells (tri/tet) found");
    return 0;
  }
  // Only keep cells matching top dimension
  for (vtkIdType cid = 0; cid < ug->GetNumberOfCells(); ++cid) {
    vtkCell* cell = ug->GetCell(cid);
    int ct = cell->GetCellType();
    if ((cellDim == 2 && ct != VTK_TRIANGLE) || (cellDim == 3 && ct != VTK_TETRA))
      continue;
    for (int j = 0; j < cell->GetNumberOfPoints(); ++j)
      cells.push_back(static_cast<uint64_t>(cell->GetPointId(j)));
  }

  int spatialDim = (cellDim == 2) ? 2 : 3;
  auto mesh = std::make_shared<ftk2::UnstructuredSimplicialMesh>(spatialDim, cellDim, coords, cells);

  // Point data -> ndarray (flat indexing for unstructured)
  auto buildFlatArray = [&](vtkDataArray* arr) -> ftk::ndarray<double> {
    int nc = arr->GetNumberOfComponents();
    // shape [nc, npts] for multi-component access; engine for unstructured
    // indexes via vertex ID -> coords -> array lookup (handled via scalar mode fallback).
    // For unstructured we store flat arrays per component variable.
    // Simpler: create one array per tuple but pack as [npts] per component name.
    // We create a single array [nc, npts] to use multi-component predicate.
    ftk::ndarray<double> a({static_cast<size_t>(nc), static_cast<size_t>(npts)});
    for (vtkIdType pid = 0; pid < npts; ++pid) {
      double* tup = arr->GetTuple(pid);
      for (int c = 0; c < nc; ++c) a.f(c, pid) = tup[c];
    }
    return a;
  };

  std::map<std::string, ftk::ndarray<double>> data;
  data["vec"] = buildFlatArray(vecArr);
  bool hasScalar = false;
  if (scalarArr) {
    ftk::ndarray<double> s(std::vector<size_t>{static_cast<size_t>(npts)});
    for (vtkIdType pid = 0; pid < npts; ++pid) s.f(pid) = scalarArr->GetTuple1(pid);
    data["scalar"] = s;
    hasScalar = true;
  }

  ftk2::FeatureComplex complex;
  if (spatialDim == 2) {
    ftk2::CriticalPointPredicate<2, double> pred;
    pred.vector_var_name = "vec";
    pred.use_multicomponent = true;
    if (hasScalar) pred.scalar_var_name = "scalar";
    pred.sos_q = this->SOSQuantization;
    ftk2::SimplicialEngine<double, ftk2::CriticalPointPredicate<2, double>> engine(mesh, pred);
    engine.execute(data);
    complex = engine.get_complex();
  } else {
    ftk2::CriticalPointPredicate<3, double> pred;
    pred.vector_var_name = "vec";
    pred.use_multicomponent = true;
    if (hasScalar) pred.scalar_var_name = "scalar";
    pred.sos_q = this->SOSQuantization;
    ftk2::SimplicialEngine<double, ftk2::CriticalPointPredicate<3, double>> engine(mesh, pred);
    engine.execute(data);
    complex = engine.get_complex();
  }

  FillOutputPolyData(complex, *mesh, output);
  vtkDebugMacro(<< "FTK2 critical points (unstructured): " << complex.vertices.size() << " features");
  return 1;
}

// ---------------------------------------------------------------------------
int vtkFTK2CriticalPointFilter::RequestData(vtkInformation*,
                                            vtkInformationVector** inputVector,
                                            vtkInformationVector* outputVector)
{
  vtkInformation* inInfo = inputVector[0]->GetInformationObject(0);
  vtkInformation* outInfo = outputVector->GetInformationObject(0);

  vtkDataSet* input = vtkDataSet::SafeDownCast(inInfo->Get(vtkDataObject::DATA_OBJECT()));
  vtkPolyData* output = vtkPolyData::SafeDownCast(outInfo->Get(vtkDataObject::DATA_OBJECT()));

  if (!input) {
    vtkErrorMacro(<< "No input dataset");
    return 0;
  }
  if (!output) {
    vtkErrorMacro(<< "No output polydata");
    return 0;
  }

  if (auto* img = vtkImageData::SafeDownCast(input))
    return ProcessImageData(img, output);

  if (auto* ug = vtkUnstructuredGrid::SafeDownCast(input))
    return ProcessUnstructuredGrid(ug, output);

  // Generic dataset fallback: try to convert to unstructured
  vtkWarningMacro(<< "Input type " << input->GetClassName() << " not directly supported; attempting generic path");
  // For now, report no output rather than crash
  return 0;
}
