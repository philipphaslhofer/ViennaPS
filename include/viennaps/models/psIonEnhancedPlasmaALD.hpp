#pragma once

#include "../process/psProcessModel.hpp"
#include "psIonModelUtil.hpp"

#include <rayParticle.hpp>
#include <rayReflection.hpp>

#ifdef VIENNACORE_COMPILE_GPU
#include <gpu/raygCallableConfig.hpp>
#endif

namespace viennaps {

using namespace viennacore;

namespace impl {

// Surface model: same adsorption + thermal desorption as
// SingleParticlePlasmaALD, plus a new ion-driven desorption sink. The ion
// flux Γ_ion(r) is produced by a directional ion particle and therefore has a
// different depth dependence than the diffuse radical flux, so the new sink
// does not cancel in the steady-state profile (see
// PlasmaALD-Coverage-Model-Issue note).
template <typename NumericType>
class IonEnhancedPlasmaALDSurfaceModel : public SurfaceModel<NumericType> {
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;

  NumericType dt_;
  const NumericType gpc_;
  const NumericType s0_;

  const NumericType ev_;
  const NumericType flux_;
  const NumericType sticking_;
  const NumericType recombination_;

  const NumericType ionFlux_;
  const NumericType ionYield_;

public:
  IonEnhancedPlasmaALDSurfaceModel(NumericType dt, NumericType gpc,
                                   NumericType ev, NumericType flux,
                                   NumericType sticking,
                                   NumericType recombination, NumericType s0,
                                   NumericType ionFlux, NumericType ionYield)
      : dt_(dt), gpc_(gpc), s0_(s0), ev_(ev), flux_(flux), sticking_(sticking),
        recombination_(recombination), ionFlux_(ionFlux), ionYield_(ionYield) {}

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
    surfaceData->insertNextScalarData(zeros, "Recombination");
    surfaceData->insertNextScalarData(zeros, "Evaporation");
    surfaceData->insertNextScalarData(zeros, "IonDesorption");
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
    const auto numPoints = materialIds.size();
    const auto particleFlux = rates->getScalarData("ParticleFlux");
    const auto ionFluxField = rates->getScalarData("IonFlux");
    auto coverage = coverages->getScalarData("Coverage");

    assert(particleFlux && particleFlux->size() == numPoints &&
           "ParticleFlux size mismatch");
    assert(ionFluxField && ionFluxField->size() == numPoints &&
           "IonFlux size mismatch");
    assert(coverage && coverage->size() == numPoints &&
           "Coverage size mismatch");

    auto adsorption = surfaceData->getScalarData("Adsorption");
    auto evaporation = surfaceData->getScalarData("Evaporation");
    auto ionDesorption = surfaceData->getScalarData("IonDesorption");

    for (size_t i = 0; i < numPoints; ++i) {
      const auto ads =
          flux_ * particleFlux->at(i) * sticking_ * (1 - coverage->at(i));
      const auto evap = ev_ * coverage->at(i);
      const auto ionDes =
          ionFlux_ * ionYield_ * ionFluxField->at(i) * coverage->at(i);

      adsorption->at(i) = ads;
      evaporation->at(i) = evap;
      ionDesorption->at(i) = ionDes;

      coverage->at(i) += (ads - evap - ionDes) * dt_ / s0_;

      if (coverage->at(i) < NumericType(0.0)) {
        VIENNACORE_LOG_INFO(
            "IonEnhancedPlasmaALD: Coverage underflow at point " +
            std::to_string(i) +
            " (value: " + std::to_string(coverage->at(i)) + "), clamping to 0.");
        coverage->at(i) = NumericType(0.0);
      }
      coverage->at(i) = std::min(coverage->at(i), NumericType(1.0));
    }
  }
};

// Radical particle: identical behavior to SingleParticlePlasmaALDParticle —
// adsorption on uncovered sites, recombination on covered sites, diffuse
// reflection. Duplicated here so the ion-enhanced model is self-contained and
// the original header is untouched.
template <typename NumericType, int D>
class IonEnhancedPlasmaALDRadicalParticle
    : public viennaray::Particle<
          IonEnhancedPlasmaALDRadicalParticle<NumericType, D>, NumericType> {
  const NumericType stickingProbability_;
  const NumericType recombinationProbability_;
  const NumericType lambda_;

public:
  IonEnhancedPlasmaALDRadicalParticle(const NumericType sticking,
                                      const NumericType recombination,
                                      const NumericType gasMFP)
      : stickingProbability_(sticking), recombinationProbability_(recombination),
        lambda_(gasMFP) {}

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

    const auto &phi = globalData->getVectorData(0)[primID];
    NumericType ads =
        stickingProbability_ * std::max(NumericType(1.) - phi, NumericType(0.));
    NumericType rec = recombinationProbability_ * phi * (1 - ads);
    NumericType sEff = ads + rec;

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

// Ion particle: adapted from IonParticle in psMultiParticleProcess.hpp.
// Low-energy ions with Yamamura-like yield √(E-Eth) and (1+B_sp·(1-cos²θ))·cosθ
// angular factor. Ions stick on first hit (no reflection) — depth dependence
// comes from the directional source distribution alone.
template <typename NumericType, int D>
class IonEnhancedPlasmaALDIonParticle
    : public viennaray::Particle<
          IonEnhancedPlasmaALDIonParticle<NumericType, D>, NumericType> {
  const NumericType sourcePower_;
  const NumericType meanEnergy_;
  const NumericType sigmaEnergy_;
  const NumericType thresholdEnergy_;
  const NumericType B_sp_;
  NumericType energy_ = 0.;

public:
  IonEnhancedPlasmaALDIonParticle(NumericType sourcePower,
                                  NumericType meanEnergy,
                                  NumericType sigmaEnergy,
                                  NumericType thresholdEnergy, NumericType B_sp)
      : sourcePower_(sourcePower), meanEnergy_(meanEnergy),
        sigmaEnergy_(sigmaEnergy), thresholdEnergy_(thresholdEnergy),
        B_sp_(B_sp) {}

  void surfaceCollision(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                        const Vec3D<NumericType> &geomNormal,
                        const unsigned int primID, const int,
                        viennaray::TracingData<NumericType> &localData,
                        const viennaray::TracingData<NumericType> *,
                        RNG &) override final {
    NumericType flux = rayWeight;

    if (B_sp_ >= 0.) {
      NumericType cosTheta = -DotProduct(rayDir, geomNormal);
      flux *= (1 + B_sp_ * (1 - cosTheta * cosTheta)) * cosTheta;
    }

    if (energy_ > 0.) {
      flux *= std::max(std::sqrt(energy_) - std::sqrt(thresholdEnergy_),
                       NumericType(0.));
    }

    localData.getVectorData(0)[primID] += flux;
  }
  std::pair<NumericType, Vec3D<NumericType>>
  surfaceReflection(NumericType, const Vec3D<NumericType> &,
                    const Vec3D<NumericType> &, const unsigned int, const int,
                    const viennaray::TracingData<NumericType> *,
                    RNG &) override final {
    return VIENNARAY_PARTICLE_STOP;
  }
  void initNew(RNG &rngState) override final {
    if (meanEnergy_ > 0.) {
      energy_ = initNormalDistEnergy(rngState, meanEnergy_, sigmaEnergy_);
    }
  }
  NumericType getSourceDistributionPower() const override final {
    return sourcePower_;
  }
  std::vector<std::string> getLocalDataLabels() const override final {
    return {"IonFlux"};
  }
};

} // namespace impl

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
template <typename NumericType, int D>
class IonEnhancedPlasmaALD : public ProcessModelGPU<NumericType, D> {
public:
  IonEnhancedPlasmaALD(NumericType stickingProbability,
                       NumericType recombinationProbability, NumericType gpc,
                       NumericType coverageTimeStep, NumericType evFlux,
                       NumericType inFlux, NumericType s0, NumericType gasMFP,
                       NumericType ionFlux, NumericType ionSourcePower,
                       NumericType ionMeanEnergy, NumericType ionSigmaEnergy,
                       NumericType ionThresholdEnergy, NumericType ionB_sp,
                       NumericType ionYieldCoefficient) {
    if (gasMFP > 0) {
      VIENNACORE_LOG_WARNING(
          "Mean free path > 0 specified for GPU IonEnhancedPlasmaALD model. "
          "Currently only ballistic transport is supported.");
      gasMFP = -1;
    }

    viennaray::gpu::Particle<NumericType> radical{
        .name = "SingleParticle", .sticking = stickingProbability};
    radical.dataLabels.push_back("ParticleFlux");

    viennaray::gpu::Particle<NumericType> ion;
    ion.name = "Ion";
    ion.dataLabels.push_back("IonFlux");
    ion.sticking = 1.f;
    ion.cosineExponent = ionSourcePower;

    std::unordered_map<std::string, unsigned> pMap = {{"SingleParticle", 0},
                                                      {"Ion", 1}};
    std::vector<viennaray::gpu::CallableConfig> cMap = {
        {0, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__singleNeutralCollision"},
        {0, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__singleALDNeutralReflection"},
        {1, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__plasmaIonCollision"},
        {1, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__plasmaIonReflection"},
        {1, viennaray::gpu::CallableSlot::INIT,
         "__direct_callable__plasmaIonInit"}};
    this->setParticleCallableMap(pMap, cMap);

    auto surfModel =
        SmartPointer<::viennaps::impl::IonEnhancedPlasmaALDSurfaceModel<
            NumericType>>::New(coverageTimeStep, gpc, evFlux, inFlux,
                               stickingProbability, recombinationProbability,
                               s0, ionFlux, ionYieldCoefficient);

    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(radical);
    this->insertNextParticleType(ion);
    this->setProcessName("IonEnhancedPlasmaALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{stickingProbability};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability};
    this->processMetaData["gpc"] = std::vector<double>{gpc};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux};
    this->processMetaData["s0"] = std::vector<double>{s0};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP};
    this->processMetaData["ionFlux"] = std::vector<double>{ionFlux};
    this->processMetaData["ionSourcePower"] =
        std::vector<double>{ionSourcePower};
    this->processMetaData["ionMeanEnergy"] = std::vector<double>{ionMeanEnergy};
    this->processMetaData["ionSigmaEnergy"] =
        std::vector<double>{ionSigmaEnergy};
    this->processMetaData["ionThresholdEnergy"] =
        std::vector<double>{ionThresholdEnergy};
    this->processMetaData["ionB_sp"] = std::vector<double>{ionB_sp};
    this->processMetaData["ionYieldCoefficient"] =
        std::vector<double>{ionYieldCoefficient};
  }
};
} // namespace gpu
#endif

template <typename NumericType, int D>
class IonEnhancedPlasmaALD : public ProcessModelCPU<NumericType, D> {
public:
  IonEnhancedPlasmaALD(NumericType stickingProbability,
                       NumericType recombinationProbability, NumericType gpc,
                       NumericType coverageTimeStep, NumericType evFlux,
                       NumericType inFlux, NumericType s0, NumericType gasMFP,
                       NumericType ionFlux, NumericType ionSourcePower,
                       NumericType ionMeanEnergy, NumericType ionSigmaEnergy,
                       NumericType ionThresholdEnergy, NumericType ionB_sp,
                       NumericType ionYieldCoefficient) {
    auto radical = std::make_unique<
        impl::IonEnhancedPlasmaALDRadicalParticle<NumericType, D>>(
        stickingProbability, recombinationProbability, gasMFP);

    auto ion = std::make_unique<
        impl::IonEnhancedPlasmaALDIonParticle<NumericType, D>>(
        ionSourcePower, ionMeanEnergy, ionSigmaEnergy, ionThresholdEnergy,
        ionB_sp);

    auto surfModel =
        SmartPointer<impl::IonEnhancedPlasmaALDSurfaceModel<NumericType>>::New(
            coverageTimeStep, gpc, evFlux, inFlux, stickingProbability,
            recombinationProbability, s0, ionFlux, ionYieldCoefficient);

    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(radical);
    this->insertNextParticleType(ion);
    this->setProcessName("IonEnhancedPlasmaALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{stickingProbability};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability};
    this->processMetaData["gpc"] = std::vector<double>{gpc};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux};
    this->processMetaData["s0"] = std::vector<double>{s0};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP};
    this->processMetaData["ionFlux"] = std::vector<double>{ionFlux};
    this->processMetaData["ionSourcePower"] =
        std::vector<double>{ionSourcePower};
    this->processMetaData["ionMeanEnergy"] = std::vector<double>{ionMeanEnergy};
    this->processMetaData["ionSigmaEnergy"] =
        std::vector<double>{ionSigmaEnergy};
    this->processMetaData["ionThresholdEnergy"] =
        std::vector<double>{ionThresholdEnergy};
    this->processMetaData["ionB_sp"] = std::vector<double>{ionB_sp};
    this->processMetaData["ionYieldCoefficient"] =
        std::vector<double>{ionYieldCoefficient};
  }

#ifdef VIENNACORE_COMPILE_GPU
  SmartPointer<ProcessModelBase<NumericType, D>> getGPUModel() override {
    auto model =
        SmartPointer<gpu::IonEnhancedPlasmaALD<NumericType, D>>::New(
            this->processMetaData["stickingProbability"][0],
            this->processMetaData["recombinationProbability"][0],
            this->processMetaData["gpc"][0],
            this->processMetaData["coverageTimeStep"][0],
            this->processMetaData["evaporationFlux"][0],
            this->processMetaData["incomingFlux"][0],
            this->processMetaData["s0"][0],
            this->processMetaData["gasMeanFreePath"][0],
            this->processMetaData["ionFlux"][0],
            this->processMetaData["ionSourcePower"][0],
            this->processMetaData["ionMeanEnergy"][0],
            this->processMetaData["ionSigmaEnergy"][0],
            this->processMetaData["ionThresholdEnergy"][0],
            this->processMetaData["ionB_sp"][0],
            this->processMetaData["ionYieldCoefficient"][0]);
    model->setProcessName(this->getProcessName().value());
    return model;
  }
#endif
};

PS_PRECOMPILE_PRECISION_DIMENSION(IonEnhancedPlasmaALD)

} // namespace viennaps
