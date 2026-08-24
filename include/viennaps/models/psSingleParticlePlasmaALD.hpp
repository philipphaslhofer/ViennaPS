#pragma once

#include "../process/psProcessModel.hpp"
#include "../process/psInhibitorField.hpp"
#include "../materials/psMaterialMap.hpp"
#include "../materials/psMaterialValueMap.hpp"

namespace viennaps {

using namespace viennacore;

namespace impl {

template <typename NumericType>
class SingleParticlePlasmaALDSurfaceModel : public SurfaceModel<NumericType> {
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;

  NumericType dt_;
  const MaterialValueMap<NumericType> gpc_;
  const MaterialValueMap<NumericType> s0_;

  const NumericType ev_;
  const NumericType flux_;
  const MaterialValueMap<NumericType> sticking_;
  const NumericType recombination_;

  InhibitorField<NumericType> inhibitor_;

public:
  SingleParticlePlasmaALDSurfaceModel(NumericType dt,
                                      MaterialValueMap<NumericType> gpc,
                                      NumericType ev, NumericType flux,
                                      MaterialValueMap<NumericType> sticking,
                                      NumericType recombination,
                                      MaterialValueMap<NumericType> s0)
      : dt_(dt), gpc_(std::move(gpc)), s0_(std::move(s0)), ev_(ev), flux_(flux),
        sticking_(std::move(sticking)), recombination_(recombination) {}

  void setTimeStep(NumericType dt) override { dt_ = dt; }

  void advanceCycle(unsigned step = 1) override {
    inhibitor_.advanceCycle(step);
  }

  InhibitorField<NumericType> &getInhibitorField() { return inhibitor_; }
  const InhibitorField<NumericType> &getInhibitorField() const {
    return inhibitor_;
  }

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
    initializeSurfaceData(numPoints, {});
  }

  void initializeSurfaceData(
      unsigned numPoints,
      const std::vector<Vec3D<NumericType>> &coordinates) override {
    if (surfaceData == nullptr) {
      surfaceData = viennals::PointData<NumericType>::New();
    } else {
      surfaceData->clear();
    }
    std::vector<NumericType> zeros(numPoints, 0.);
    surfaceData->insertNextScalarData(zeros, "Adsorption");
    surfaceData->insertNextScalarData(zeros, "Recombination");
    surfaceData->insertNextScalarData(zeros, "Evaporation");

    // Resamples the inhibitor onto the current mesh and appends the
    // "Inhibitor" channel. No-op - and no channel - when none is set.
    inhibitor_.seed(coordinates, surfaceData);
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
      depoRate[i] = gpc_.get(MaterialMap::mapToMaterial(materialIds[i])) *
                    coverage->at(i);
    }

    return SmartPointer<std::vector<NumericType>>::New(std::move(depoRate));
  }

  void updateCoverages(SmartPointer<viennals::PointData<NumericType>> rates,
                   const std::vector<NumericType> &materialIds) override {
    // update coverages based on fluxes
    const auto numPoints = materialIds.size();
    const auto particleFlux = rates->getScalarData("ParticleFlux");
    auto coverage = coverages->getScalarData("Coverage");
    auto adsorption = surfaceData->getScalarData("Adsorption");
    // auto recombination = surfaceData->getScalarData("Recombination");
    auto evaporation = surfaceData->getScalarData("Evaporation");

    assert(rates->getScalarData("ParticleFlux")->size() == numPoints &&
           "ParticleFlux size mismatch");
    assert(coverages->getScalarData("Coverage")->size() == numPoints &&
           "Coverage size mismatch");

    // First updateCoverages of the pulse: apply the JMAK degradation to the
    // seeded field. No-op unless degradation parameters were configured.
    inhibitor_.refresh(materialIds, surfaceData);

    for (size_t i = 0; i < numPoints; ++i) {
      const auto mat = MaterialMap::mapToMaterial(materialIds[i]);
      // Site balance on the adsorbed precursor. θ is the adsorbed density n
      // expressed as a fraction of the TOTAL surface site density s0, so
      // n = θ·s0 and the deposition rate below stays gpc·θ.
      //
      //   s0·dθ/dt = β·Γ·(free available sites)/s0 − k_ev·θ
      //
      // A site-blocking inhibitor acts by reducing the site density the
      // precursor can reach,
      //
      //   s_eff = s0·(1 − θ_inh),
      //
      // and both inhibitor terms in this loop are consequences of that single
      // statement: freeSiteFraction() returns (s_eff − n)/s0 and the ceiling
      // below is s_eff/s0. With no inhibitor set s_eff = s0, the free fraction
      // is the plain Langmuir (1 − θ), and this is exactly the uninhibited
      // model.
      //
      // Note that s_eff does NOT replace s0 in the dt/s0 normalisation. That
      // s0 converts an areal flux into a coverage fraction; it is not a site
      // count. Scaling it would rescale time, filling coverage faster the more
      // sites are blocked — backwards, because blocking reduces the site count
      // and the molecules landing on available sites in equal measure and the
      // two cancel. Evaporation likewise takes no inhibitor factor: k_ev·θ
      // acts on the adsorbed population, which the reduced ceiling already
      // suppresses.
      const auto ads = flux_ * particleFlux->at(i) * sticking_.get(mat) *
                       inhibitor_.freeSiteFraction(i, coverage->at(i));
      const auto evap = ev_ * coverage->at(i);

      adsorption->at(i) = ads;
      evaporation->at(i) = evap;

      coverage->at(i) += (ads - evap) * dt_ / s0_.get(mat);

      if (coverage->at(i) < NumericType(0.0)) {
        VIENNACORE_LOG_INFO("PlasmaALD: Coverage underflow at point " +
                            std::to_string(i) +
                            " (value: " + std::to_string(coverage->at(i)) +
                            "), clamping to 0.");
        coverage->at(i) = NumericType(0.0);
      }
      // Physical ceiling: the adsorbed density cannot exceed the available
      // site density, so θ_max = s_eff/s0 = 1 − θ_inh under site exclusion.
      coverage->at(i) =
          std::min(coverage->at(i), inhibitor_.coverageCeiling(i));
    }
  }
};

template <typename NumericType, int D>
class SingleParticlePlasmaALDParticle
    : public viennaray::Particle<
          SingleParticlePlasmaALDParticle<NumericType, D>, NumericType> {
  const NumericType stickingProbability_;
  const NumericType recombinationProbability_;
  const NumericType lambda_;

public:
  SingleParticlePlasmaALDParticle(const NumericType sticking,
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

    // Surface coverage
    const auto &phi = globalData->getVectorData(0)[primID];
    // Adsorption probability on uncovered sites
    NumericType ads =
        stickingProbability_ * std::max(NumericType(1.) - phi, NumericType(0.));
    // Recombination on sites where adsorption does not occur
    NumericType rec = recombinationProbability_ * phi * (1 - ads);

    // Total sticking coefficient (adsorption + recombination)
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
} // namespace impl

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
template <typename NumericType, int D>
class SingleParticlePlasmaALD : public ProcessModelGPU<NumericType, D> {
public:
  // rayStickingProbability is the scalar adsorption coefficient used by the
  // ray tracer (independent of the per-material surface adsorption stored in
  // the surface model).
  SingleParticlePlasmaALD(MaterialValueMap<NumericType> sticking,
                          NumericType recombinationProbability,
                          MaterialValueMap<NumericType> gpc,
                          NumericType coverageTimeStep, NumericType evFlux,
                          NumericType inFlux,
                          MaterialValueMap<NumericType> s0, NumericType gasMFP,
                          NumericType rayStickingProbability) {
    if (gasMFP > 0) {
      VIENNACORE_LOG_WARNING(
          "Mean free path > 0 specified for GPU SingleParticlePlasmaALD model. "
          "Currently only ballistic transport is supported.");
      gasMFP = -1;
    }

    // particles
    viennaray::gpu::Particle<NumericType> particle{
        .name = "SingleParticle", .sticking = rayStickingProbability};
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
        SmartPointer<::viennaps::impl::SingleParticlePlasmaALDSurfaceModel<
            NumericType>>::New(coverageTimeStep, gpc, evFlux, inFlux, sticking,
                               recombinationProbability, s0);

    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticlePlasmaALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{rayStickingProbability};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP};

    auto emitMap = [this](const std::string &suffix,
                          const MaterialValueMap<NumericType> &m) {
      this->processMetaData[std::string("default ") + suffix] =
          std::vector<double>{double(m.getDefault())};
      for (auto entry : m) {
        this->processMetaData[MaterialMap::toString(entry.material) + " " +
                              suffix] =
            std::vector<double>{double(entry.value)};
      }
    };
    emitMap("gpc", gpc);
    emitMap("s0", s0);
    emitMap("materialSticking", sticking);

    surfModel_ = surfModel;
  }

  /// Inhibitor coverage and its optional JMAK degradation. Leaving the
  /// degradation parameters untouched keeps the field static.
  InhibitorField<NumericType> &getInhibitorField() {
    return surfModel_->getInhibitorField();
  }
  const InhibitorField<NumericType> &getInhibitorField() const {
    return surfModel_->getInhibitorField();
  }

  std::unordered_map<std::string, std::vector<double>>
  getProcessMetaData() const override {
    auto metaData = this->processMetaData;
    auto inhibitorData = surfModel_->getInhibitorField().toMetaData();
    metaData.insert(inhibitorData.begin(), inhibitorData.end());
    return metaData;
  }

private:
  SmartPointer<::viennaps::impl::SingleParticlePlasmaALDSurfaceModel<
      NumericType>>
      surfModel_;
};
} // namespace gpu
#endif

template <typename NumericType, int D>
class SingleParticlePlasmaALD : public ProcessModelCPU<NumericType, D> {
public:
  // rayStickingProbability is the scalar adsorption coefficient used by the
  // ray tracer (independent of the per-material surface adsorption stored in
  // the surface model).
  SingleParticlePlasmaALD(MaterialValueMap<NumericType> sticking,
                          NumericType recombinationProbability,
                          MaterialValueMap<NumericType> gpc,
                          NumericType coverageTimeStep, NumericType evFlux,
                          NumericType inFlux,
                          MaterialValueMap<NumericType> s0, NumericType gasMFP,
                          NumericType rayStickingProbability)
      : sticking_(std::move(sticking)),
        recombinationProbability_(recombinationProbability),
        gpc_(std::move(gpc)), coverageTimeStep_(coverageTimeStep),
        evFlux_(evFlux), inFlux_(inFlux), s0_(std::move(s0)), gasMFP_(gasMFP),
        rayStickingProbability_(rayStickingProbability) {
    auto particle =
        std::make_unique<impl::SingleParticlePlasmaALDParticle<NumericType, D>>(
            rayStickingProbability_, recombinationProbability_, gasMFP_);

    auto surfModel =
        SmartPointer<impl::SingleParticlePlasmaALDSurfaceModel<NumericType>>::
            New(coverageTimeStep_, gpc_, evFlux_, inFlux_, sticking_,
                recombinationProbability_, s0_);
    surfModel_ = surfModel;

    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticlePlasmaALD");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{rayStickingProbability_};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability_};
    this->processMetaData["coverageTimeStep"] =
        std::vector<double>{coverageTimeStep_};
    this->processMetaData["evaporationFlux"] = std::vector<double>{evFlux_};
    this->processMetaData["incomingFlux"] = std::vector<double>{inFlux_};
    this->processMetaData["gasMeanFreePath"] = std::vector<double>{gasMFP_};

    auto emitMap = [this](const std::string &suffix,
                          const MaterialValueMap<NumericType> &m) {
      this->processMetaData[std::string("default ") + suffix] =
          std::vector<double>{double(m.getDefault())};
      for (auto entry : m) {
        this->processMetaData[MaterialMap::toString(entry.material) + " " +
                              suffix] =
            std::vector<double>{double(entry.value)};
      }
    };
    emitMap("gpc", gpc_);
    emitMap("s0", s0_);
    emitMap("materialSticking", sticking_);
  }

  /// Inhibitor coverage and its optional JMAK degradation. Leaving the
  /// degradation parameters untouched keeps the field static.
  InhibitorField<NumericType> &getInhibitorField() {
    return surfModel_->getInhibitorField();
  }
  const InhibitorField<NumericType> &getInhibitorField() const {
    return surfModel_->getInhibitorField();
  }

  std::unordered_map<std::string, std::vector<double>>
  getProcessMetaData() const override {
    auto metaData = this->processMetaData;
    auto inhibitorData = surfModel_->getInhibitorField().toMetaData();
    metaData.insert(inhibitorData.begin(), inhibitorData.end());
    return metaData;
  }

#ifdef VIENNACORE_COMPILE_GPU
  SmartPointer<ProcessModelBase<NumericType, D>> getGPUModel() override {
    auto model =
        SmartPointer<gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
            sticking_, recombinationProbability_, gpc_, coverageTimeStep_,
            evFlux_, inFlux_, s0_, gasMFP_, rayStickingProbability_);
    // Copy the whole inhibitor field in one go - source values, KD-tree,
    // degradation parameters and cycle counter alike.
    model->getInhibitorField() = surfModel_->getInhibitorField();
    model->setProcessName(this->getProcessName().value());
    return model;
  }
#endif

private:
  MaterialValueMap<NumericType> sticking_;
  NumericType recombinationProbability_;
  MaterialValueMap<NumericType> gpc_;
  NumericType coverageTimeStep_;
  NumericType evFlux_;
  NumericType inFlux_;
  MaterialValueMap<NumericType> s0_;
  NumericType gasMFP_;
  NumericType rayStickingProbability_;

  SmartPointer<impl::SingleParticlePlasmaALDSurfaceModel<NumericType>>
      surfModel_;
};

PS_PRECOMPILE_PRECISION_DIMENSION(SingleParticlePlasmaALD)

} // namespace viennaps
