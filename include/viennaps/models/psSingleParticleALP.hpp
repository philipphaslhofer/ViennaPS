#pragma once

#include "../materials/psMaterialMap.hpp"
#include "../materials/psMaterialValueMap.hpp"
#include "../process/psInhibitorField.hpp"
#include "../process/psProcessModel.hpp"

#include <optional>

namespace viennaps {

using namespace viennacore;

namespace impl {

/// Surface model for a single-precursor atomic layer process.
///
/// One neutral precursor adsorbs onto a finite inventory of surface sites and
/// desorbs thermally; the saturated coverage at the end of a pulse sets the
/// surface displacement for that cycle. Whether that displacement adds or
/// removes material is decided purely by the sign of `gpc` - the coverage
/// balance below is identical either way - which is why this is an atomic
/// layer *process* model rather than a deposition or an etch model.
template <typename NumericType>
class SingleParticleALPSurfaceModel : public SurfaceModel<NumericType> {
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
  SingleParticleALPSurfaceModel(NumericType dt,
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
    std::vector<NumericType> displacement(numPoints, 0.);

    auto coverage = coverages->getScalarData("Coverage");
    assert(coverage && coverage->size() == numPoints);

    // Signed surface displacement per cycle. gpc > 0 grows the surface
    // outwards, gpc < 0 moves it inwards; the saturating coverage that scales
    // it is the same in both cases, so a negative gpc gives a self-limiting
    // removal rather than a self-limiting growth. Materials left at gpc = 0
    // (a mask, typically) do not move at all - which is the only way to
    // protect them, since the default velocity field is material-blind.
    for (size_t i = 0; i < numPoints; ++i) {
      displacement[i] = gpc_.get(MaterialMap::mapToMaterial(materialIds[i])) *
                        coverage->at(i);
    }

    return SmartPointer<std::vector<NumericType>>::New(std::move(displacement));
  }

  void updateCoverages(SmartPointer<viennals::PointData<NumericType>> rates,
                       const std::vector<NumericType> &materialIds) override {
    // update coverages based on fluxes
    const auto numPoints = materialIds.size();
    const auto particleFlux = rates->getScalarData("ParticleFlux");
    auto coverage = coverages->getScalarData("Coverage");
    auto adsorption = surfaceData->getScalarData("Adsorption");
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
      // n = θ·s0 and the surface displacement above stays gpc·θ.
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
        VIENNACORE_LOG_INFO("SingleParticleALP: Coverage underflow at point " +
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

/// Neutral precursor particle. The reflection law carries a recombination
/// channel that vanishes identically at recombinationProbability = 0, which is
/// what makes a single particle class cover both the thermal and the plasma
/// regime.
template <typename NumericType, int D>
class SingleParticleALPParticle
    : public viennaray::Particle<SingleParticleALPParticle<NumericType, D>,
                                 NumericType> {
  const NumericType stickingProbability_;
  const NumericType recombinationProbability_;
  const NumericType lambda_;

public:
  SingleParticleALPParticle(const NumericType sticking,
                            const NumericType recombination,
                            const NumericType gasMFP)
      : stickingProbability_(sticking),
        recombinationProbability_(recombination), lambda_(gasMFP) {}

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
    // Recombination on sites where adsorption does not occur. Exactly zero in
    // the thermal regime, so no branch is needed here.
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

/// Shared by the CPU and GPU wrappers: the regime is decided by whether a
/// recombination probability was supplied, in the same "was it set?" spirit as
/// the inhibitor field's mode detection.
template <typename NumericType>
inline void logALPRegime(NumericType recombinationProbability) {
  if (recombinationProbability != NumericType(0)) {
    VIENNACORE_LOG_INFO(
        "SingleParticleALP: plasma regime (recombination probability = " +
        std::to_string(recombinationProbability) + ").");
  } else {
    VIENNACORE_LOG_INFO("SingleParticleALP: thermal regime (no recombination "
                        "probability set).");
  }
}
} // namespace impl

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
template <typename NumericType, int D>
class SingleParticleALP : public ProcessModelGPU<NumericType, D> {
public:
  /// `sticking`, `gpc` and `s0` may vary per material. `gpc` is signed: a
  /// positive value grows the surface, a negative one removes material, and
  /// zero pins it (use that to protect a mask).
  ///
  /// Leaving `recombinationProbability` at its default selects the thermal
  /// regime; supplying a non-zero value selects the plasma regime.
  ///
  /// `rayStickingProbability` overrides the scalar adsorption coefficient used
  /// by the ray tracer; it defaults to sticking.getDefault().
  SingleParticleALP(
      MaterialValueMap<NumericType> sticking, MaterialValueMap<NumericType> gpc,
      NumericType coverageTimeStep, NumericType evFlux, NumericType inFlux,
      MaterialValueMap<NumericType> s0, NumericType gasMFP,
      NumericType recombinationProbability = 0,
      std::optional<NumericType> rayStickingProbability = std::nullopt) {
    if (gasMFP > 0) {
      VIENNACORE_LOG_WARNING(
          "Mean free path > 0 specified for GPU SingleParticleALP model. "
          "Currently only ballistic transport is supported.");
      gasMFP = -1;
    }

    impl::logALPRegime(recombinationProbability);
    if (recombinationProbability != NumericType(0)) {
      // The GPU reflection callable implements only
      // Seff = sticking * max(1 - coverage, 0); there is no recombination
      // term in it. Warn rather than silently diverge from the CPU model.
      VIENNACORE_LOG_WARNING(
          "SingleParticleALP: recombination is not implemented in the GPU "
          "reflection callable; this run will behave as if "
          "recombinationProbability = 0. Use the CPU flux engine for the "
          "plasma regime.");
    }

    const NumericType rayStick =
        rayStickingProbability.value_or(sticking.getDefault());

    // particles
    viennaray::gpu::Particle<NumericType> particle{.name = "SingleParticle",
                                                   .sticking = rayStick};
    particle.dataLabels.push_back("ParticleFlux");

    std::unordered_map<std::string, unsigned> pMap = {{"SingleParticle", 0}};
    std::vector<viennaray::gpu::CallableConfig> cMap = {
        {0, viennaray::gpu::CallableSlot::COLLISION,
         "__direct_callable__singleNeutralCollision"},
        {0, viennaray::gpu::CallableSlot::REFLECTION,
         "__direct_callable__singleALPNeutralReflection"}};
    this->setParticleCallableMap(pMap, cMap);

    // surface model
    auto surfModel =
        SmartPointer<::viennaps::impl::SingleParticleALPSurfaceModel<
            NumericType>>::New(coverageTimeStep, gpc, evFlux, inFlux, sticking,
                               recombinationProbability, s0);

    // velocity field
    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticleALP");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{rayStick};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability};
    this->processMetaData["plasmaRegime"] = std::vector<double>{
        recombinationProbability != NumericType(0) ? 1.0 : 0.0};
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

  /// Convenience overload for values that are uniform across all materials.
  SingleParticleALP(NumericType sticking, NumericType gpc,
                    NumericType coverageTimeStep, NumericType evFlux,
                    NumericType inFlux, NumericType s0, NumericType gasMFP,
                    NumericType recombinationProbability = 0)
      : SingleParticleALP(MaterialValueMap<NumericType>::fromDefault(sticking),
                          MaterialValueMap<NumericType>::fromDefault(gpc),
                          coverageTimeStep, evFlux, inFlux,
                          MaterialValueMap<NumericType>::fromDefault(s0),
                          gasMFP, recombinationProbability) {}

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
  SmartPointer<::viennaps::impl::SingleParticleALPSurfaceModel<NumericType>>
      surfModel_;
};
} // namespace gpu
#endif

/// Single-precursor atomic layer process.
///
/// A saturating pulse of one neutral precursor sets a coverage, and the
/// coverage scales a per-cycle surface displacement `gpc`. The sign of `gpc`
/// decides whether the surface grows or recedes; nothing else in the model
/// changes, so this single model covers atomic layer deposition and
/// coverage-limited atomic layer removal alike.
///
/// Thermal and plasma regimes are likewise one model: the recombination
/// channel in the reflection law vanishes identically at
/// recombinationProbability = 0, so omitting that argument *is* the thermal
/// selection. The active regime is logged at construction.
template <typename NumericType, int D>
class SingleParticleALP : public ProcessModelCPU<NumericType, D> {
public:
  /// `sticking`, `gpc` and `s0` may vary per material. `gpc` is signed: a
  /// positive value grows the surface, a negative one removes material, and
  /// zero pins it (use that to protect a mask).
  ///
  /// Leaving `recombinationProbability` at its default selects the thermal
  /// regime; supplying a non-zero value selects the plasma regime.
  ///
  /// `rayStickingProbability` overrides the scalar adsorption coefficient used
  /// by the ray tracer (independent of the per-material surface adsorption
  /// stored in the surface model); it defaults to sticking.getDefault().
  SingleParticleALP(
      MaterialValueMap<NumericType> sticking, MaterialValueMap<NumericType> gpc,
      NumericType coverageTimeStep, NumericType evFlux, NumericType inFlux,
      MaterialValueMap<NumericType> s0, NumericType gasMFP,
      NumericType recombinationProbability = 0,
      std::optional<NumericType> rayStickingProbability = std::nullopt)
      : sticking_(std::move(sticking)),
        recombinationProbability_(recombinationProbability),
        gpc_(std::move(gpc)), coverageTimeStep_(coverageTimeStep),
        evFlux_(evFlux), inFlux_(inFlux), s0_(std::move(s0)), gasMFP_(gasMFP),
        rayStickingProbability_(
            rayStickingProbability.value_or(sticking_.getDefault())) {
    impl::logALPRegime(recombinationProbability_);

    auto particle =
        std::make_unique<impl::SingleParticleALPParticle<NumericType, D>>(
            rayStickingProbability_, recombinationProbability_, gasMFP_);

    auto surfModel =
        SmartPointer<impl::SingleParticleALPSurfaceModel<NumericType>>::New(
            coverageTimeStep_, gpc_, evFlux_, inFlux_, sticking_,
            recombinationProbability_, s0_);
    surfModel_ = surfModel;

    auto velField = SmartPointer<DefaultVelocityField<NumericType, D>>::New();

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->insertNextParticleType(particle);
    this->setProcessName("SingleParticleALP");
    this->isALP = true;
    this->hasGPU = true;

    this->processMetaData["stickingProbability"] =
        std::vector<double>{rayStickingProbability_};
    this->processMetaData["recombinationProbability"] =
        std::vector<double>{recombinationProbability_};
    this->processMetaData["plasmaRegime"] = std::vector<double>{
        recombinationProbability_ != NumericType(0) ? 1.0 : 0.0};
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

  /// Convenience overload for values that are uniform across all materials.
  SingleParticleALP(NumericType sticking, NumericType gpc,
                    NumericType coverageTimeStep, NumericType evFlux,
                    NumericType inFlux, NumericType s0, NumericType gasMFP,
                    NumericType recombinationProbability = 0)
      : SingleParticleALP(MaterialValueMap<NumericType>::fromDefault(sticking),
                          MaterialValueMap<NumericType>::fromDefault(gpc),
                          coverageTimeStep, evFlux, inFlux,
                          MaterialValueMap<NumericType>::fromDefault(s0),
                          gasMFP, recombinationProbability) {}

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
    auto model = SmartPointer<gpu::SingleParticleALP<NumericType, D>>::New(
        sticking_, gpc_, coverageTimeStep_, evFlux_, inFlux_, s0_, gasMFP_,
        recombinationProbability_, rayStickingProbability_);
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

  SmartPointer<impl::SingleParticleALPSurfaceModel<NumericType>> surfModel_;
};

PS_PRECOMPILE_PRECISION_DIMENSION(SingleParticleALP)

} // namespace viennaps
