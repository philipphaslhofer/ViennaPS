#pragma once

#include "../process/psProcessModel.hpp"
#include "../materials/psMaterialMap.hpp"

#include <unordered_map>

namespace viennaps {

using namespace viennacore;

namespace impl {

template <typename NumericType>
class SingleParticlePlasmaALDSurfaceModel : public SurfaceModel<NumericType> {
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;

  NumericType dt_;
  const std::unordered_map<Material, NumericType> gpc_;
  const std::unordered_map<Material, NumericType> s0_;

  const NumericType ev_;
  const NumericType flux_;
  const std::unordered_map<Material, NumericType> sticking_;
  const NumericType recombination_;

  std::vector<NumericType> persistentInhibitor_;
  NumericType K_default_ = NumericType(0); // JMAK rate constant (fallback)
  NumericType n0_        = NumericType(0); // nucleation-delay offset (cycles)
  NumericType mExp_      = NumericType(2); // Avrami exponent
  std::unordered_map<Material, NumericType> kByMaterial_; // per-material K override
  unsigned currentCycle_       = 0;       // advanced by ALPStrategy::advanceCycle
  bool inhibitorNeedsRefresh_ = false;    // recompute damped channel next updateCoverages

public:
  SingleParticlePlasmaALDSurfaceModel(NumericType dt, std::unordered_map<Material, NumericType> gpc,
                                      NumericType ev, NumericType flux,
                                      std::unordered_map<Material, NumericType> sticking,
                                      NumericType recombination, std::unordered_map<Material, NumericType> s0)
      : dt_(dt), gpc_(gpc), s0_(s0), ev_(ev), flux_(flux), sticking_(sticking),
        recombination_(recombination) {}

  void setTimeStep(NumericType dt) override { dt_ = dt; }

  void advanceCycle() override { ++currentCycle_; }

  void setK(NumericType K) { K_default_ = K; }
  void setJMAKParams(NumericType K, NumericType n0, NumericType m) {
    K_default_ = K;
    n0_ = n0;
    mExp_ = m;
  }
  void setMaterialK(Material m, NumericType K) { kByMaterial_[m] = K; }
  void clearMaterialK() { kByMaterial_.clear(); }
  void resetInhibitor() { currentCycle_ = 0; }

  NumericType getJMAKK() const { return K_default_; }
  NumericType getJMAKN0() const { return n0_; }
  NumericType getJMAKM() const { return mExp_; }
  unsigned getCurrentCycle() const { return currentCycle_; }
  const std::unordered_map<Material, NumericType> &getMaterialK() const {
    return kByMaterial_;
  }

  NumericType lookupK(NumericType matId) const {
    auto it = kByMaterial_.find(MaterialMap::mapToMaterial(matId));
    return it != kByMaterial_.end() ? it->second : K_default_;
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
    if (surfaceData == nullptr) {
      surfaceData = viennals::PointData<NumericType>::New();
    } else {
      surfaceData->clear();
    }
    std::vector<NumericType> zeros(numPoints, 0.);
    surfaceData->insertNextScalarData(zeros, "Adsorption");
    surfaceData->insertNextScalarData(zeros, "Recombination");
    surfaceData->insertNextScalarData(zeros, "Evaporation");

    // Seed the Inhibitor channel with raw θ_inh⁰. The per-material JMAK
    // damping is applied on the first updateCoverages() call of this pulse,
    // when materialIds become available.
    std::vector<NumericType> inh(numPoints, 0.);
    if (!persistentInhibitor_.empty()) {
      if (persistentInhibitor_.size() == numPoints) {
        inh = persistentInhibitor_;
      } else {
        VIENNACORE_LOG_WARNING(
            "PlasmaALD: persistent inhibitor size (" +
            std::to_string(persistentInhibitor_.size()) +
            ") does not match surface point count (" +
            std::to_string(numPoints) +
            "); ignoring and using zeros for this pulse.");
      }
    }
    surfaceData->insertNextScalarData(inh, "Inhibitor");
    inhibitorNeedsRefresh_ = !persistentInhibitor_.empty();
  }

  void setInhibitor(const std::vector<NumericType> &inhibitor) {
    persistentInhibitor_ = inhibitor;
  }

  void clearInhibitor() { persistentInhibitor_.clear(); }

  const std::vector<NumericType> &getInhibitor() const {
    return persistentInhibitor_;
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
      depoRate[i] = gpc_.at(MaterialMap::mapToMaterial(materialIds[i])) * coverage->at(i);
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
    auto inhibitor = surfaceData->getScalarData("Inhibitor");

    assert(rates->getScalarData("ParticleFlux")->size() == numPoints &&
           "ParticleFlux size mismatch");
    assert(coverages->getScalarData("Coverage")->size() == numPoints &&
           "Coverage size mismatch");

    // First updateCoverages of the pulse: apply per-material JMAK damping
    //   θ_inh(r, n) = θ_inh⁰(r) · exp(-K(material) · max(n - n0, 0)^m)
    // to the Inhibitor channel that initializeSurfaceData seeded with θ_inh⁰.
    if (inhibitorNeedsRefresh_) {
      const double age =
          std::max(double(currentCycle_) - double(n0_), 0.0);
      const double agePowM = std::pow(age, double(mExp_));
      for (size_t i = 0; i < numPoints; ++i) {
        const double Ki = double(lookupK(materialIds[i]));
        inhibitor->at(i) = persistentInhibitor_[i] *
                           NumericType(std::exp(-Ki * agePowM));
      }
      inhibitorNeedsRefresh_ = false;
    }

    for (size_t i = 0; i < numPoints; ++i) {
      const auto ads =
          flux_ * particleFlux->at(i) * sticking_.at(MaterialMap::mapToMaterial(materialIds[i])) * (1 - coverage->at(i));
      const auto evap = ev_ * coverage->at(i);

      adsorption->at(i) = ads;
      evaporation->at(i) = evap;

      // Inhibitor gates the source term per InhibitorASALD-CoverageModel §2:
      //   dθ/dt = s0·β·Γ·(1-θ)·(1-θ_inh) − k_ev·θ
      // Evaporation acts on already-adsorbed coverage 
      const NumericType gate = persistentInhibitor_.empty()
                                   ? NumericType(1.0)
                                   : (NumericType(1.0) - inhibitor->at(i));
      coverage->at(i) += (ads * gate - evap) * dt_ / s0_.at(MaterialMap::mapToMaterial(materialIds[i]));

      if (coverage->at(i) < NumericType(0.0)) {
        VIENNACORE_LOG_INFO("PlasmaALD: Coverage underflow at point " +
                            std::to_string(i) +
                            " (value: " + std::to_string(coverage->at(i)) +
                            "), clamping to 0.");
        coverage->at(i) = NumericType(0.0);
      }
      coverage->at(i) = std::min(coverage->at(i), NumericType(1.0));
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
  // Scalar ctor: broadcasts gpc/s0/sticking to single-entry maps keyed by
  // Material::Undefined so the surface-model lookup transparently falls back.
  SingleParticlePlasmaALD(
      NumericType stickingProbability,      // particle sticking probability
      NumericType recombinationProbability, // recombination probability
      NumericType gpc,                      // pre-computed growth per cycle
      NumericType
          coverageTimeStep,    // time step for solving the coverage equation
      NumericType evFlux,      // evaporation flux
      NumericType inFlux,      // incoming flux
      NumericType s0,          // saturation coverage
      NumericType gasMFP // mean free path of the particles in the gas
  )
      : SingleParticlePlasmaALD(
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, stickingProbability}},
            recombinationProbability,
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, gpc}},
            coverageTimeStep, evFlux, inFlux,
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, s0}},
            gasMFP, stickingProbability) {}

  // Map ctor. rayStickingProbability is the single scalar adsorption
  // coefficient used by the ray tracer (independent of the per-material
  // surface adsorption stored in the surface model).
  SingleParticlePlasmaALD(
      std::unordered_map<Material, NumericType> sticking,
      NumericType recombinationProbability,
      std::unordered_map<Material, NumericType> gpc,
      NumericType coverageTimeStep, NumericType evFlux, NumericType inFlux,
      std::unordered_map<Material, NumericType> s0, NumericType gasMFP,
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
                          const std::unordered_map<Material, NumericType> &m) {
      auto itU = m.find(Material::Undefined);
      if (itU != m.end())
        this->processMetaData[suffix] = std::vector<double>{double(itU->second)};
      for (const auto &p : m) {
        if (p.first == Material::Undefined)
          continue;
        this->processMetaData[MaterialMap::toString(p.first) + " " + suffix] =
            std::vector<double>{double(p.second)};
      }
    };
    emitMap("gpc", gpc);
    emitMap("s0", s0);
    emitMap("materialSticking", sticking);

    surfModel_ = surfModel;
  }

  void setInhibitor(const std::vector<NumericType> &inhibitor) {
    surfModel_->setInhibitor(inhibitor);
  }

  void clearInhibitor() { surfModel_->clearInhibitor(); }

  void setJMAKParams(NumericType K, NumericType n0, NumericType m) {
    surfModel_->setJMAKParams(K, n0, m);
  }
  void setMaterialK(Material m, NumericType K) {
    surfModel_->setMaterialK(m, K);
  }
  void clearMaterialK() { surfModel_->clearMaterialK(); }
  void resetInhibitor() { surfModel_->resetInhibitor(); }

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
  // Scalar ctor: broadcasts gpc/s0/sticking to single-entry maps keyed by
  // Material::Undefined so the surface-model lookup transparently falls back.
  SingleParticlePlasmaALD(
      NumericType stickingProbability,      // particle sticking probability
      NumericType recombinationProbability, // recombination probability
      NumericType gpc,                      // pre-computed growth per cycle
      NumericType
          coverageTimeStep,    // time step for solving the coverage equation
      NumericType evFlux,      // evaporation flux
      NumericType inFlux,      // incoming flux
      NumericType s0,          // saturation coverage
      NumericType gasMFP // mean free path of the particles in the gas
  )
      : SingleParticlePlasmaALD(
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, stickingProbability}},
            recombinationProbability,
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, gpc}},
            coverageTimeStep, evFlux, inFlux,
            std::unordered_map<Material, NumericType>{
                {Material::Undefined, s0}},
            gasMFP, stickingProbability) {}

  // Map ctor. rayStickingProbability is the scalar adsorption coefficient
  // used by the ray tracer (independent of the per-material surface
  // adsorption stored in the surface model).
  SingleParticlePlasmaALD(
      std::unordered_map<Material, NumericType> sticking,
      NumericType recombinationProbability,
      std::unordered_map<Material, NumericType> gpc,
      NumericType coverageTimeStep, NumericType evFlux, NumericType inFlux,
      std::unordered_map<Material, NumericType> s0, NumericType gasMFP,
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
                          const std::unordered_map<Material, NumericType> &m) {
      auto itU = m.find(Material::Undefined);
      if (itU != m.end())
        this->processMetaData[suffix] = std::vector<double>{double(itU->second)};
      for (const auto &p : m) {
        if (p.first == Material::Undefined)
          continue;
        this->processMetaData[MaterialMap::toString(p.first) + " " + suffix] =
            std::vector<double>{double(p.second)};
      }
    };
    emitMap("gpc", gpc_);
    emitMap("s0", s0_);
    emitMap("materialSticking", sticking_);
  }

  void setInhibitor(const std::vector<NumericType> &inhibitor) {
    surfModel_->setInhibitor(inhibitor);
  }

  void clearInhibitor() { surfModel_->clearInhibitor(); }

  void setJMAKParams(NumericType K, NumericType n0, NumericType m) {
    surfModel_->setJMAKParams(K, n0, m);
  }
  void setMaterialK(Material m, NumericType K) {
    surfModel_->setMaterialK(m, K);
  }
  void clearMaterialK() { surfModel_->clearMaterialK(); }
  void resetInhibitor() { surfModel_->resetInhibitor(); }

#ifdef VIENNACORE_COMPILE_GPU
  SmartPointer<ProcessModelBase<NumericType, D>> getGPUModel() override {
    auto model =
        SmartPointer<gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
            sticking_, recombinationProbability_, gpc_, coverageTimeStep_,
            evFlux_, inFlux_, s0_, gasMFP_, rayStickingProbability_);
    if (!surfModel_->getInhibitor().empty())
      model->setInhibitor(surfModel_->getInhibitor());
    model->setJMAKParams(surfModel_->getJMAKK(), surfModel_->getJMAKN0(),
                         surfModel_->getJMAKM());
    for (const auto &[mat, K] : surfModel_->getMaterialK())
      model->setMaterialK(mat, K);
    model->setProcessName(this->getProcessName().value());
    return model;
  }
#endif

private:
  std::unordered_map<Material, NumericType> sticking_;
  NumericType recombinationProbability_;
  std::unordered_map<Material, NumericType> gpc_;
  NumericType coverageTimeStep_;
  NumericType evFlux_;
  NumericType inFlux_;
  std::unordered_map<Material, NumericType> s0_;
  NumericType gasMFP_;
  NumericType rayStickingProbability_;

  SmartPointer<impl::SingleParticlePlasmaALDSurfaceModel<NumericType>>
      surfModel_;
};

PS_PRECOMPILE_PRECISION_DIMENSION(SingleParticlePlasmaALD)

} // namespace viennaps
