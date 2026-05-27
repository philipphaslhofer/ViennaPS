#pragma once

#include "../process/psProcessModel.hpp"

namespace viennaps {

using namespace viennacore;

namespace impl {

template <typename NumericType>
class SingleParticleALDSurfaceModel : public SurfaceModel<NumericType> {
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;

  NumericType dt_;
  const NumericType gpc_;
  const NumericType s0_;

  const NumericType ev_;
  const NumericType flux_;
  const NumericType sticking_;

public:
  SingleParticleALDSurfaceModel(NumericType dt, NumericType gpc, NumericType ev,
                                NumericType flux, NumericType sticking,
                                NumericType s0)
      : dt_(dt), gpc_(gpc), s0_(s0), ev_(ev), flux_(flux), sticking_(sticking) {
  }

  void setTimeStep(NumericType dt) override { dt_ = dt; }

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
    std::vector<NumericType> zeros(numPoints, 0.);
    surfaceData->insertNextScalarData(zeros, "Adsorption");
    surfaceData->insertNextScalarData(zeros, "Evaporation");
  }

  SmartPointer<std::vector<NumericType>>
  calculateVelocities(SmartPointer<viennals::PointData<NumericType>> rates,
                      const std::vector<Vec3D<NumericType>> &coordinates,
                      const std::vector<NumericType> &materialIds) override {

    const auto numPoints = rates->getScalarData(0)->size();
    std::vector<NumericType> depoRate(numPoints, 0.);

    auto coverage = coverages->getScalarData("Coverage");
    assert(coverage && coverage->size() == numPoints);

    for (size_t i = 0; i < numPoints; ++i) {
      depoRate[i] = gpc_ * coverage->at(i);
    }

    return SmartPointer<std::vector<NumericType>>::New(std::move(depoRate));
  }

  void updateCoverages(SmartPointer<viennals::PointData<NumericType>> rates,
                       const std::vector<NumericType> &materialIds) override {
    // update coverages based on fluxes
    const auto numPoints = materialIds.size();
    const auto particleFlux = rates->getScalarData("ParticleFlux");
    auto coverage = coverages->getScalarData("Coverage");

    assert(rates->getScalarData("ParticleFlux")->size() == numPoints &&
           "ParticleFlux size mismatch");
    assert(coverages->getScalarData("Coverage")->size() == numPoints &&
           "Coverage size mismatch");

    auto adsorption = surfaceData->getScalarData("Adsorption");
    auto evaporation = surfaceData->getScalarData("Evaporation");

    for (size_t i = 0; i < numPoints; ++i) {
      const auto ads =
          flux_ * sticking_ * particleFlux->at(i) * (1 - coverage->at(i));
      const auto evap = ev_ * coverage->at(i);

      adsorption->at(i) = ads;
      evaporation->at(i) = evap;

      coverage->at(i) += (ads - evap) * dt_ / s0_;

      if (coverage->at(i) < NumericType(0.0)) {
        VIENNACORE_LOG_INFO("PlasmaALD: Coverage underflow at point " +
                            std::to_string(i) + " (value: " +
                            std::to_string(coverage->at(i)) +
                            "), clamping to 0.");
        coverage->at(i) = NumericType(0.0);
      }
      coverage->at(i) = std::min(coverage->at(i), NumericType(1.0));
    }
  }
};

template <typename NumericType, int D>
class SingleParticleALDParticle
    : public viennaray::Particle<SingleParticleALDParticle<NumericType, D>,
                                 NumericType> {
  const NumericType beta_;
  const NumericType lambda_;

public:
  SingleParticleALDParticle(const NumericType sticking,
                            const NumericType gasMFP)
      : beta_(sticking), lambda_(gasMFP) {}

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
    assert(primID < globalData->getVectorData(1).size() &&
           "PrimID out of bounds");

    // H2O surface coverage
    const auto &phi = globalData->getVectorData(0)[primID];
    // Obtain the sticking probability
    NumericType sEff = beta_ * std::max(NumericType(1.) - phi, NumericType(0.));

    auto direction =
        viennaray::ReflectionDiffuse<NumericType, D>(geomNormal, Rng);
    return std::pair<NumericType, Vec3D<NumericType>>{sEff, direction};
  }
  NumericType getSourceDistributionPower() const override final { return 1.; }
  std::vector<std::string> getLocalDataLabels() const override final {
    return {"ParticleFlux"};
  }
  NumericType getMeanFreePath() const override final { return lambda_; }
};
} // namespace impl

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
template <typename NumericType, int D>
class SingleParticleALD : public ProcessModelGPU<NumericType, D> {
public:
  SingleParticleALD(
      NumericType stickingProbability, // particle sticking probability
      NumericType gpc,                 // pre-computed growth per cycle
      NumericType
          coverageTimeStep, // time step for solving the coverage equation
      NumericType evFlux,   // evaporation flux
      NumericType inFlux,   // incoming flux
      NumericType s0,       // saturation coverage
      NumericType gasMFP    // mean free path of the particles in the gas
  ) {
    if (gasMFP > 0) {
      VIENNACORE_LOG_WARNING(
          "Mean free path > 0 specified for GPU SingleParticleALD model. "
          "Currently only ballistic transport is supported.");
      gasMFP = -1;
    }

    // particles
    viennaray::gpu::Particle<NumericType> particle{
        .name = "SingleParticle", .sticking = stickingProbability};
    particle.dataLabels.push_back("ParticleFlux");

    std::unordered_map<std::string, unsigned> pMap = {{"SingleParticle", 0}};
    std::vector<viennaray::gpu::CallableConfig> cMap = {
        {0, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__singleNeutralCollision"},
        {0, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__singleALDNeutralReflection"}};
    this->setParticleCallableMap(pMap, cMap);

    // surface model
    auto surfModel =
        SmartPointer<::viennaps::impl::SingleParticleALDSurfaceModel<
            NumericType>>::New(coverageTimeStep, gpc, evFlux, inFlux,
                               stickingProbability, s0);

    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticleALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{stickingProbability};
    this->processMetaData["gpc"] = std::vector<double>{gpc};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux};
    this->processMetaData["s0"] = std::vector<double>{s0};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP};
  }
};
} // namespace gpu
#endif

template <typename NumericType, int D>
class SingleParticleALD : public ProcessModelCPU<NumericType, D> {
public:
  SingleParticleALD(
      NumericType stickingProbability, // particle sticking probability
      NumericType gpc,                 // pre-computed growth per cycle
      NumericType
          coverageTimeStep, // time step for solving the coverage equation
      NumericType evFlux,   // evaporation flux
      NumericType inFlux,   // incoming flux
      NumericType s0,       // saturation coverage
      NumericType gasMFP    // mean free path of the particles in the gas
  ) {
    auto particle =
        std::make_unique<impl::SingleParticleALDParticle<NumericType, D>>(
            stickingProbability, gasMFP);

    // surface model
    auto surfModel =
        SmartPointer<impl::SingleParticleALDSurfaceModel<NumericType>>::New(
            coverageTimeStep, gpc, evFlux, inFlux, stickingProbability, s0);

    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticleALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{stickingProbability};
    this->processMetaData["gpc"] = std::vector<double>{gpc};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux};
    this->processMetaData["s0"] = std::vector<double>{s0};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP};
  }

#ifdef VIENNACORE_COMPILE_GPU
  SmartPointer<ProcessModelBase<NumericType, D>> getGPUModel() override {
    auto model = SmartPointer<gpu::SingleParticleALD<NumericType, D>>::New(
        this->processMetaData["stickingProbability"][0],
        this->processMetaData["gpc"][0],
        this->processMetaData["coverageTimeStep"][0],
        this->processMetaData["evaporationFlux"][0],
        this->processMetaData["incomingFlux"][0],
        this->processMetaData["s0"][0],
        this->processMetaData["gasMeanFreePath"][0]);
    model->setProcessName(this->getProcessName().value());
    return model;
  }
#endif
};

PS_PRECOMPILE_PRECISION_DIMENSION(SingleParticleALD)

} // namespace viennaps
