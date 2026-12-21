#pragma once

#include <vtkPolyDataAlgorithm.h>
#include <vtkSmartPointer.h>
#include <vtkInformation.h>
#include <vtkInformationVector.h>
#include <string>

// Forward-declare VTK classes to keep header lightweight.
class vtkDataSet;
class vtkImageData;
class vtkUnstructuredGrid;
class vtkPolyData;

/**
 * vtkFTK2CriticalPointFilter
 *
 * VTK filter that detects critical points (zeros of a vector field) using
 * FTK2's SimplicialEngine + CriticalPointPredicate.
 *
 * Input : vtkImageData (regular grid) or vtkUnstructuredGrid (tet/tri mesh).
 * Output: vtkPolyData with one point per critical point, connected into
 *         trajectories (lines) by the FTK2 manifold stitching.
 *
 * Point data arrays on output:
 *   - "TrackID" : trajectory identifier (int)
 *   - "Type"    : critical-point type code (int)
 *   - "Scalar"  : interpolated scalar value if a scalar array was supplied
 *   - "Time"    : temporal coordinate (float)
 */
class vtkFTK2CriticalPointFilter : public vtkPolyDataAlgorithm
{
public:
  static vtkFTK2CriticalPointFilter* New();
  vtkTypeMacro(vtkFTK2CriticalPointFilter, vtkPolyDataAlgorithm);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  /// Name of the vector array to track (3-component for 3-D).
  vtkSetStringMacro(VectorArrayName);
  vtkGetStringMacro(VectorArrayName);

  /// Optional scalar array for classification (interpolated to CP location).
  vtkSetStringMacro(ScalarArrayName);
  vtkGetStringMacro(ScalarArrayName);

  /// SoS quantisation factor (default 1e6). Larger => finer SoS tie-breaking.
  vtkSetMacro(SOSQuantization, double);
  vtkGetMacro(SOSQuantization, double);

  /// When true, treat the last dimension as time and track across timesteps.
  vtkSetMacro(EnableTracking, bool);
  vtkGetMacro(EnableTracking, bool);

protected:
  vtkFTK2CriticalPointFilter();
  ~vtkFTK2CriticalPointFilter() override;

  int FillInputPortInformation(int port, vtkInformation* info) override;
  int RequestData(vtkInformation* request,
                  vtkInformationVector** inputVector,
                  vtkInformationVector* outputVector) override;

private:
  char* VectorArrayName = nullptr;
  char* ScalarArrayName = nullptr;
  double SOSQuantization = 1e6;
  bool EnableTracking = true;

  // Helpers
  int ProcessImageData(vtkImageData* image, vtkPolyData* output);
  int ProcessUnstructuredGrid(vtkUnstructuredGrid* ug, vtkPolyData* output);

  vtkFTK2CriticalPointFilter(const vtkFTK2CriticalPointFilter&) = delete;
  void operator=(const vtkFTK2CriticalPointFilter&) = delete;
};
