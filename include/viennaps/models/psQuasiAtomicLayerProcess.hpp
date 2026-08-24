#pragma once

#include "../process/psProcessModel.hpp"

namespace viennaps {

using namespace viennacore;

namespace impl {

template <typename NumericType>
class QuasiAtomicLayerProcessSurfaceModel : public SurfaceModel<NumericType> {
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;

  const NumericType dt_;

  const NumericType HFConc_;
  const NumericType NH3Conc_;
  const std::vector<NumericType> evFlux_;

  const std::vector<NumericType> D_;
  const std::vector<NumericType> weightDensity_;
  // packing factor for etchant
  // from literature 0.55 for calcite structures
  // from literature 0.74 for hexagonal close packing
  const NumericType packing_ = 0.55;
  const std::vector<NumericType> surfaceRates_; // surface reaction rate
  const std::vector<NumericType> interfaceRates_;
  const std::vector<NumericType>
      directEtchRates_; // um/s etch rate of silicon in absence of salt layer
  const NumericType criticalHeight_; // critical height for AFS salt layer
  const NumericType delta_ = 3.3e-3; // delta for activation function

public:
  QuasiAtomicLayerProcessSurfaceModel(NumericType dt, NumericType etchantConc, 
                               NumericType neutralConc,
                               std::vector<NumericType> factors,
                               std::vector<NumericType> weights,
                               std::vector<NumericType> surfaceRates,
                               std::vector<NumericType> directRates,
                               std::vector<NumericType> evFlux,
                               NumericType criticalHeight, NumericType delta)
      : dt_(dt), HFConc_(etchantConc), NH3Conc_(neutralConc), D_(factors),
        weightDensity_(weights), surfaceRates_(surfaceRates),
        directEtchRates_(directRates), evFlux_(evFlux),
        criticalHeight_(criticalHeight), delta_(delta) {}
  void initializeCoverages(unsigned numPoints) override {
    if (coverages == nullptr) {
      coverages = viennals::PointData<NumericType>::New();
    } else {
      coverages->clear();
    }
    std::vector<NumericType> cov(numPoints, 0.);
    coverages->insertNextScalarData(cov, "Coverage");
  }

  void initializeSurfaceData(unsigned numPoints) override {
    if (surfaceData == nullptr) {
      surfaceData = viennals::PointData<NumericType>::New();
    } else {
      surfaceData->clear();
    }

    std::vector<NumericType> zero(numPoints, 0.);
    surfaceData->insertNextScalarData(zero, "Thickness");
    surfaceData->insertNextScalarData(zero, "totalRate");
    surfaceData->insertNextScalarData(zero, "concentrationHF");
    surfaceData->insertNextScalarData(zero, "concentrationNH3");
    surfaceData->insertNextScalarData(zero, "surfaceRate");
    surfaceData->insertNextScalarData(zero, "interfaceRateHF");
    surfaceData->insertNextScalarData(zero, "interfaceRateNH3");
    surfaceData->insertNextScalarData(zero, "directEtchRate");
  }

  void updateCoverages(SmartPointer<viennals::PointData<NumericType>> rates,
                   const std::vector<NumericType> &materialIds) override {

    const auto numPoints = materialIds.size();
    const auto HF_Flux = rates->getScalarData("etchantFlux");
    const auto NH3_Flux = rates->getScalarData("neutralFlux");

    assert(rates->getScalarData("neutralFlux")->size() == numPoints &&
           "NH3_Flux size mismatch");
    assert(rates->getScalarData("etchantFlux")->size() == numPoints &&
           "HF_Flux size mismatch");

    // surface properties
    // Coverage lives in `coverages` (not `surfaceData`): this is the array the
    // ray tracer reads as global data, so the (1 - phi) sticking term in the
    // particles sees the updated value each sub-step.
    auto coverage = coverages->getScalarData("Coverage");
    auto thickness = surfaceData->getScalarData("Thickness");
    // concentrations
    auto concentrationHF = surfaceData->getScalarData("concentrationHF");
    auto concentrationNH3 = surfaceData->getScalarData("concentrationNH3");
    // rates
    auto totalRate = surfaceData->getScalarData("totalRate");
    auto surfaceRate = surfaceData->getScalarData("surfaceRate");
    auto interfaceRateHF = surfaceData->getScalarData("interfaceRateHF");
    auto interfaceRateNH3 = surfaceData->getScalarData("interfaceRateNH3");
    // direct etch rate
    auto directEtchRate = surfaceData->getScalarData("directEtchRate");

    for (size_t i = 0; i < numPoints; ++i) {
      if (MaterialMap::isMaterial(materialIds[i], Material::Mask)) {
        totalRate->at(i) = 0.;
        concentrationHF->at(i) = 0.;
        concentrationNH3->at(i) = 0.;
        surfaceRate->at(i) = 0.;
        interfaceRateHF->at(i) = 0.;
        interfaceRateNH3->at(i) = 0.;
        continue;
      }

      // calculate concentrations at interface
      // Floor away from 0 so the resistance denominators below stay finite
      // where the flux vanishes (deep/shadowed points) or smoothing produces
      // tiny negative values. The physical limit there is zero salt growth and
      // zero direct etch, which max(.., eps) reproduces without inf/blow-up.
      constexpr NumericType eps = std::numeric_limits<NumericType>::epsilon();
      concentrationHF->at(i) = std::max(HF_Flux->at(i) * HFConc_, eps);
      concentrationNH3->at(i) = std::max(NH3_Flux->at(i) * NH3Conc_, eps);

      // calculate rates
      if (MaterialMap::isMaterial(materialIds[i], Material::SiO2)) {

        surfaceRate->at(i) = 6.0 / (concentrationHF->at(i) * surfaceRates_[0]) +
                             2.0 / (concentrationNH3->at(i) * surfaceRates_[0]);
        interfaceRateHF->at(i) =
            6.0 * thickness->at(i) * thickness->at(i) /
            (criticalHeight_ * concentrationHF->at(i) * D_[0]);
        interfaceRateNH3->at(i) =
            2.0 * thickness->at(i) * thickness->at(i) /
            (criticalHeight_ * concentrationNH3->at(i) * D_[1]);

        totalRate->at(i) = surfaceRate->at(i) + interfaceRateHF->at(i) +
                           interfaceRateNH3->at(i);
      } else if (MaterialMap::isMaterial(materialIds[i], Material::Si3N4)) {
        surfaceRate->at(i) = 6.0 / (concentrationHF->at(i) * surfaceRates_[1]) +
                             2.0 / (concentrationNH3->at(i) * surfaceRates_[1]);
        interfaceRateHF->at(i) =
            6.0 * thickness->at(i) * thickness->at(i) /
            (criticalHeight_ * concentrationHF->at(i) * D_[0]);
        interfaceRateNH3->at(i) =
            2.0 * thickness->at(i) * thickness->at(i) /
            (criticalHeight_ * concentrationNH3->at(i) * D_[1]);
        totalRate->at(i) = surfaceRate->at(i) + interfaceRateHF->at(i) +
                           interfaceRateNH3->at(i);
      } else {
        Logger::getInstance().addError("Unknown material type");
      }

      // calculate thickness increase due to salt formation
      // update coverage based on thickness of salt layer (critical height)
      thickness->at(i) += weightDensity_[0] * packing_ / totalRate->at(i) * dt_;

      coverage->at(i) =
          0.5 * (1 + std::tanh((thickness->at(i) - criticalHeight_) / delta_));

      // calculate direct etch rate on non-covered surfaces
      if (MaterialMap::isMaterial(materialIds[i], Material::SiO2)) {
        directEtchRate->at(i) = weightDensity_[1] * (1 - coverage->at(i)) *
                                concentrationHF->at(i) * directEtchRates_[0];
      } else if (MaterialMap::isMaterial(materialIds[i], Material::Si3N4)) {
        directEtchRate->at(i) = weightDensity_[1] * (1 - coverage->at(i)) *
                                concentrationHF->at(i) * directEtchRates_[1];
      } else {
        Logger::getInstance().addError("Unknown material type");
      }
    }
  }

  SmartPointer<std::vector<NumericType>>
  calculateVelocities(SmartPointer<viennals::PointData<NumericType>> rates,
                        const std::vector<Vec3D<NumericType>> &coordinates,
                        const std::vector<NumericType> &materialIds) override {

    const auto numPoints = rates->getScalarData(0)->size();
    const auto thickness = surfaceData->getScalarData("Thickness");
    const auto directEtch = surfaceData->getScalarData("directEtchRate");

    assert(rates->getScalarData("neutralFlux")->size() == numPoints &&
           "NH3_Flux size mismatch");
    assert(rates->getScalarData("etchantFlux")->size() == numPoints &&
           "HF_Flux size mismatch");

    std::vector<NumericType> surfaceDisplacement(numPoints, 0.);

    for (size_t i = 0; i < numPoints; ++i) {
      if (MaterialMap::isMaterial(materialIds[i], Material::Mask)) {
        surfaceDisplacement[i] = 0.;
        continue;
      } else if (MaterialMap::isMaterial(materialIds[i], Material::Si3N4)) {
        surfaceDisplacement[i] =
            -0.1 * (0.31 * thickness->at(i) + directEtch->at(i));
      } else {
        // negative displacement as surface grows outwards and etches inwards
        surfaceDisplacement[i] = -(0.31 * thickness->at(i) + directEtch->at(i));
      }
    }

    return SmartPointer<std::vector<NumericType>>::New(
        std::move(surfaceDisplacement));
  }
};

template <typename NumericType, int D>
class QuasiAtomicLayerProcessEtchant
    : public viennaray::Particle<QuasiAtomicLayerProcessEtchant<NumericType, D>,
                                 NumericType> {
  const NumericType beta;
  const NumericType lambda;

public:
  QuasiAtomicLayerProcessEtchant(const NumericType sticking,
                                 const NumericType gasMFP)
      : beta(sticking), lambda(gasMFP) {}

  void surfaceCollision(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                        const Vec3D<NumericType> &geomNormal,
                        const unsigned int primID, const int materialId,
                        viennaray::TracingData<NumericType> &localData,
                        const viennaray::TracingData<NumericType> *globalData,
                        RNG &Rng) override final {

    localData.getVectorData(0)[primID] += rayWeight;
  }
  std::pair<NumericType, Vec3D<NumericType>>
  surfaceReflection(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                    const Vec3D<NumericType> &geomNormal,
                    const unsigned int primID, const int materialId,
                    const viennaray::TracingData<NumericType> *globalData,
                    RNG &Rng) override final {
    assert(primID < globalData->getVectorData(0).size() &&
           "PrimID out of bounds");

    // // Get species surface coverage
    const auto &phi = globalData->getVectorData(0)[primID];

    // Obtain the sticking probability
    NumericType S_eff = beta * (1 - phi);
    if (MaterialMap::isMaterial(materialId, Material::Mask)) {
      S_eff = 0;
    }

    auto direction =
        viennaray::ReflectionDiffuse<NumericType, D>(geomNormal, Rng);
    return std::pair<NumericType, Vec3D<NumericType>>{S_eff, direction};
  }

  NumericType getSourceDistributionPower() const override final { return 1.; }
  std::vector<std::string> getLocalDataLabels() const override final {
    return {"etchantFlux"};
  }
  NumericType getMeanFreePath() const override final { return lambda; }
};

template <typename NumericType, int D>
class QuasiAtomicLayerProcessNeutral
    : public viennaray::Particle<QuasiAtomicLayerProcessNeutral<NumericType, D>,
                                 NumericType> {
  const NumericType beta;
  const NumericType lambda;

public:
  QuasiAtomicLayerProcessNeutral(const NumericType sticking,
                                 const NumericType gasMFP)
      : beta(sticking), lambda(gasMFP) {}

  void surfaceCollision(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                        const Vec3D<NumericType> &geomNormal,
                        const unsigned int primID, const int materialId,
                        viennaray::TracingData<NumericType> &localData,
                        const viennaray::TracingData<NumericType> *globalData,
                        RNG &Rng) override final {

    localData.getVectorData(0)[primID] += rayWeight;
  }
  std::pair<NumericType, Vec3D<NumericType>>
  surfaceReflection(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                    const Vec3D<NumericType> &geomNormal,
                    const unsigned int primID, const int materialId,
                    const viennaray::TracingData<NumericType> *globalData,
                    RNG &Rng) override final {
    assert(primID < globalData->getVectorData(0).size() &&
           "PrimID out of bounds");

    // Get species surface coverage
    const auto &phi = globalData->getVectorData(0)[primID];

    // Obtain the sticking probability
    NumericType S_eff = beta * (1 - phi);
    if (MaterialMap::isMaterial(materialId, Material::Mask)) {
      S_eff = 0;
    }

    auto direction =
        viennaray::ReflectionDiffuse<NumericType, D>(geomNormal, Rng);
    return std::pair<NumericType, Vec3D<NumericType>>{S_eff, direction};
  }
  NumericType getSourceDistributionPower() const override final { return 1.; }
  std::vector<std::string> getLocalDataLabels() const override final {
    return {"neutralFlux"};
  }
  NumericType getMeanFreePath() const override final { return lambda; }
};
} // namespace impl

template <typename NumericType, int D>
class QuasiAtomicLayerProcess : public ProcessModelCPU<NumericType, D> {
public:
  QuasiAtomicLayerProcess(
      const NumericType
          neutralSticking, // neutral particle sticking probability
      const NumericType
          etchantSticking, // etchant particle sticking probability
      const NumericType
          coverageTimeStep, // time step for solving the coverage equation
      const NumericType etchantConcentration, // incoming etchant concentration
      const NumericType neutralConcentration, // incoming neutral concentration

      const std::vector<NumericType> dFactors, // D0 factor  for diffusion
                                               // through surface modified layer
      const std::vector<NumericType>
          weights, // weight density for salt and silicon
      const std::vector<NumericType>
          meanFreePath, // mean free paths for particles
      const std::vector<NumericType> surfaceRates,    // surface reaction rates
      const std::vector<NumericType> directEtchRates, // direct etch rates
      const std::vector<NumericType> evFlux,          // evaporation flux
      const NumericType criticalHeight, // critical height for AFS salt layer
      const NumericType delta) {        // delta for activation function

    auto etchant =
        std::make_unique<impl::QuasiAtomicLayerProcessEtchant<NumericType, D>>(
            etchantSticking, meanFreePath[0]);

    auto neutral =
        std::make_unique<impl::QuasiAtomicLayerProcessNeutral<NumericType, D>>(
            neutralSticking, meanFreePath[1]);

    // surface model
    auto surfModel = SmartPointer<
        impl::QuasiAtomicLayerProcessSurfaceModel<NumericType>>::New(
        coverageTimeStep, etchantConcentration, neutralConcentration,
        dFactors, weights, surfaceRates, directEtchRates, evFlux,
        criticalHeight, delta);
    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(neutral);
    this->insertNextParticleType(etchant);
    this->setProcessName("QuasiAtomicLayerProcess");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["etchantSticking"] =
        std::vector<NumericType>{etchantSticking};
    this->processMetaData["neutralSticking"] =
        std::vector<NumericType>{neutralSticking};
    this->processMetaData["coverageTimeStep"] =
        std::vector<NumericType>{coverageTimeStep};
    this->processMetaData["incomingEtchantConcentration"] =
        std::vector<NumericType>{etchantConcentration};
    this->processMetaData["incomingNeutralConcentration"] =
        std::vector<NumericType>{neutralConcentration};
    this->processMetaData["evaporationFlux"] = std::vector<NumericType>{evFlux};
    this->processMetaData["criticalHeight"] =
        std::vector<NumericType>{criticalHeight};
    this->processMetaData["delta"] = std::vector<NumericType>{delta};
  }
};

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
template <typename NumericType, int D>
class QuasiAtomicLayerProcess : public ProcessModelGPU<NumericType, D> {
public:
  QuasiAtomicLayerProcess(
      const NumericType
          neutralSticking, // neutral particle sticking probability
      const NumericType
          etchantSticking, // etchant particle sticking probability
      const NumericType
          coverageTimeStep, // time step for solving the coverage equation
      const NumericType etchantConcentration, // incoming etchant concentration
      const NumericType neutralConcentration, // incoming neutral concentration

      const std::vector<NumericType> dFactors, // D0 factor  for diffusion
                                               // through surface modified layer
      const std::vector<NumericType>
          weights, // weight density for salt and silicon
      const std::vector<NumericType>
          meanFreePath, // mean free paths for particles
      const std::vector<NumericType> surfaceRates,    // surface reaction rates
      const std::vector<NumericType> directEtchRates, // direct etch rates
      const std::vector<NumericType> evFlux,          // evaporation flux
      const NumericType criticalHeight, // critical height for AFS salt layer
      const NumericType delta) {        // delta for activation function

    // particle types
    viennaray::gpu::Particle<NumericType> etchant;
    etchant.name = "QuasiAtomicLayerProcessEtchant";
    etchant.sticking = etchantSticking;
    etchant.dataLabels.push_back("etchantFlux");

    viennaray::gpu::Particle<NumericType> neutral;
    neutral.name = "QuasiAtomicLayerProcessNeutral";
    neutral.sticking = neutralSticking;
    neutral.dataLabels.push_back("neutralFlux");

    std::unordered_map<std::string, unsigned> pMap = {
        {"QuasiAtomicLayerProcessEtchant", 0},
        {"QuasiAtomicLayerProcessNeutral", 1}};
    std::vector<viennaray::gpu::CallableConfig> cMap = {
        {0, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__quasiAtomicLayerProcessCollision"},
        {0, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__quasiAtomicLayerProcessReflection"},
        {1, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__quasiAtomicLayerProcessCollision"},
        {1, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__quasiAtomicLayerProcessReflection"}};
    this->setParticleCallableMap(pMap, cMap);

    // surface model
    auto surfModel = SmartPointer<
        impl::QuasiAtomicLayerProcessSurfaceModel<NumericType>>::New(
        coverageTimeStep, etchantConcentration, neutralConcentration,
        dFactors, weights, surfaceRates, directEtchRates, evFlux,
        criticalHeight, delta);

    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(etchant);
    this->insertNextParticleType(neutral);
    this->setProcessName("QuasiAtomicLayerProcess");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["etchantSticking"] =
        std::vector<NumericType>{etchantSticking};
    this->processMetaData["neutralSticking"] =
        std::vector<NumericType>{neutralSticking};
    this->processMetaData["coverageTimeStep"] =
        std::vector<NumericType>{coverageTimeStep};
    this->processMetaData["incomingEtchantConcentration"] =
        std::vector<NumericType>{etchantConcentration};
    this->processMetaData["incomingNeutralConcentration"] =
        std::vector<NumericType>{neutralConcentration};
    this->processMetaData["evaporationFlux"] = std::vector<NumericType>{evFlux};
    this->processMetaData["criticalHeight"] =
        std::vector<NumericType>{criticalHeight};
    this->processMetaData["delta"] = std::vector<NumericType>{delta};
  }
};
} // namespace gpu
#endif
} // namespace viennaps
