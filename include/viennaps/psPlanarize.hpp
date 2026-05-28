#pragma once

#include "psDomain.hpp"
#include "psPreCompileMacros.hpp"
#include <lsToSurfaceMesh.hpp>

#include <fstream>
#include <lsBooleanOperation.hpp>
#include <lsMakeGeometry.hpp>

namespace viennaps {

using namespace viennacore;

VIENNAPS_TEMPLATE_ND(NumericType, D) class Planarize {
  SmartPointer<Domain<NumericType, D>> pDomain_;
  NumericType cutoffPosition_ = 0.;

public:
  Planarize() = default;
  Planarize(SmartPointer<Domain<NumericType, D>> domain,
            const NumericType passedCutoff)
      : pDomain_(domain), cutoffPosition_(passedCutoff) {}

  void setDomain(SmartPointer<Domain<NumericType, D>> domain) {
    pDomain_ = domain;
  }

  void setCutoffPosition(const NumericType passedCutoff) {
    cutoffPosition_ = passedCutoff;
  }

  void apply() {
    NumericType origin[D] = {0.};
    origin[D - 1] = cutoffPosition_;
    NumericType normal[D] = {0.};
    normal[D - 1] = -1.;
    auto plane = viennals::Domain<NumericType, D>::New(pDomain_->getGrid());
    viennals::MakeGeometry<NumericType, D>(
        plane, viennals::Plane<NumericType, D>::New(origin, normal))
        .apply();
    pDomain_->applyBooleanOperation(
        plane, viennals::BooleanOperationEnum::RELATIVE_COMPLEMENT);
  }
};

PS_PRECOMPILE_PRECISION_DIMENSION(Planarize)

VIENNAPS_TEMPLATE_ND(NumericType, D) class MeasureProfile {
  SmartPointer<Domain<NumericType, D>> pDomain_;
  NumericType cutoffPosition_ = 0.;
  bool planarize_ = false; // only cut when a cutoff was explicitly supplied
  std::vector<NumericType> positions_;
  std::vector<NumericType> heights_;

public:
  MeasureProfile() = default;

  // Measure the full surface as-is (no planarization). Use this for an
  // upward-growing deposition front, where cutting at a fixed plane would
  // delete the very material being measured.
  explicit MeasureProfile(SmartPointer<Domain<NumericType, D>> domain)
      : pDomain_(domain) {}

  // Planarize at the given cutoff height before measuring.
  MeasureProfile(SmartPointer<Domain<NumericType, D>> domain,
                 const NumericType passedCutoff)
      : pDomain_(domain), cutoffPosition_(passedCutoff), planarize_(true) {}

  void setDomain(SmartPointer<Domain<NumericType, D>> domain) {
    pDomain_ = domain;
  }

  void setCutoffPosition(const NumericType passedCutoff) {
    cutoffPosition_ = passedCutoff;
    planarize_ = true;
  }

  void apply() {
    auto domain = SmartPointer<Domain<NumericType, D>>::New();
    domain->deepCopy(pDomain_);

    if (planarize_)
      Planarize<NumericType, D>(domain, cutoffPosition_).apply();
    auto mesh = viennals::Mesh<NumericType>::New();
    viennals::ToSurfaceMesh<NumericType, D>(domain->getSurface(), mesh).apply();

    positions_.clear();
    heights_.clear();
    positions_.reserve(mesh->nodes.size());
    heights_.reserve(mesh->nodes.size());
    for (const auto &node : mesh->nodes) {
      positions_.push_back(node[0]);
      heights_.push_back(node[1]);
    }
  }

  [[nodiscard]] const std::vector<NumericType> &getPositions() const {
    return positions_;
  }

  [[nodiscard]] const std::vector<NumericType> &getHeights() const {
    return heights_;
  }

  void save(const std::string &filename) {
    apply();
    std::ofstream file(filename);
    for (size_t i = 0; i < positions_.size(); ++i) {
      file << positions_[i] << " " << heights_[i] << "\n";
    }
  }
};

PS_PRECOMPILE_PRECISION_DIMENSION(MeasureProfile)

} // namespace viennaps
