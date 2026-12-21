#pragma once

#include <vtkPolyDataAlgorithm.h>
#include <string>

class vtkImageData;
class vtkUnstructuredGrid;
class vtkPolyData;
class vtkInformation;
class vtkInformationVector;

/**
 * vtkFTK2LevelSetFilter
 *
 * Extracts isocontours / isosurfaces using FTK2's ContourPredicate.
 *
 * Input : vtkImageData or vtkUnstructuredGrid with a scalar array.
 * Output: vtkPolyData (contour lines in 2-D, triangle mesh in 3-D) or
 *         tracking complex (if EnableTracking is on, time is present).
 *
 * Point data on output: "Scalar" (= Isovalue), "TrackID", "Time".
 */
class vtkFTK2LevelSetFilter : public vtkPolyDataAlgorithm
{
public:
  static vtkFTK2LevelSetFilter* New();
  vtkTypeMacro(vtkFTK2LevelSetFilter, vtkPolyDataAlgorithm);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  /// Scalar array to contour.
  vtkSetStringMacro(ScalarArrayName);
  vtkGetStringMacro(ScalarArrayName);

  /// Isovalue to extract.
  vtkSetMacro(Isovalue, double);
  vtkGetMacro(Isovalue, double);

  vtkSetMacro(SOSQuantization, double);
  vtkGetMacro(SOSQuantization, double);

  vtkSetMacro(EnableTracking, bool);
  vtkGetMacro(EnableTracking, bool);

protected:
  vtkFTK2LevelSetFilter();
  ~vtkFTK2LevelSetFilter() override;

  int FillInputPortInformation(int port, vtkInformation* info) override;
  int RequestData(vtkInformation* request,
                  vtkInformationVector** inputVector,
                  vtkInformationVector* outputVector) override;

private:
  char* ScalarArrayName = nullptr;
  double Isovalue = 0.0;
  double SOSQuantization = 1e6;
  bool EnableTracking = true;

  int ProcessImageData(vtkImageData* image, vtkPolyData* output);
  int ProcessUnstructuredGrid(vtkUnstructuredGrid* ug, vtkPolyData* output);

  vtkFTK2LevelSetFilter(const vtkFTK2LevelSetFilter&) = delete;
  void operator=(const vtkFTK2LevelSetFilter&) = delete;
};
