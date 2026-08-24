#pragma once

#include "psProcessParams.hpp"

#include <lsPointData.hpp>
#include <vcSmartPointer.hpp>

#include <vector>

namespace viennaps {

using namespace viennacore;

template <typename NumericType> class SurfaceModel {
protected:
  SmartPointer<viennals::PointData<NumericType>> coverages = nullptr;
  SmartPointer<viennals::PointData<NumericType>> surfaceData = nullptr;
  SmartPointer<ProcessParams<NumericType>> processParams = nullptr;

public:
  virtual ~SurfaceModel() = default;

  virtual void initializeCoverages(unsigned numGeometryPoints) {
    // if no coverages get initialized here, they won't be used at all
  }

  virtual void initializeSurfaceData(unsigned numGeometryPoints) {
    // if no surface data get initialized here, they won't be used at all
  }

  // Coordinate-aware variant, called by the process strategies. Models whose
  // surface data is attached to positions rather than point indices (e.g. a
  // field that must survive re-meshing between pulses) override this one; the
  // default forwards to the count-only overload above.
  virtual void
  initializeSurfaceData(unsigned numGeometryPoints,
                        const std::vector<Vec3D<NumericType>> &coordinates) {
    initializeSurfaceData(numGeometryPoints);
  }

  virtual void initializeProcessParameters() {
    // if no process parameters get initialized here, they won't be used at all
  }

  virtual void setTimeStep(NumericType dt) {}

  // Called once by the ALP strategy at the start of each chemistry pulse,
  // before initializeSurfaceData. `step` is the number of ALD cycles
  // represented by this pulse (AtomicLayerProcessParameters::numCycles).
  // Models that carry cycle-discretised state override this; models that are
  // cycle-unaware leave it as a no-op.
  virtual void advanceCycle(unsigned step = 1) {}

  virtual void
  updateCoverages(SmartPointer<viennals::PointData<NumericType>> rates,
                  const std::vector<NumericType> &materialIds) {}

  virtual SmartPointer<std::vector<NumericType>>
  calculateVelocities(SmartPointer<viennals::PointData<NumericType>> rates,
                      const std::vector<Vec3D<NumericType>> &coordinates,
                      const std::vector<NumericType> &materialIds) {
    return nullptr;
  }

  // non-virtual functions
  auto getCoverages() const { return coverages; }

  auto getProcessParameters() const { return processParams; }

  auto getSurfaceData() const { return surfaceData; }
};

} // namespace viennaps
