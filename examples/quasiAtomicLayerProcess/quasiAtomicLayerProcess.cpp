#include <geometries/psMakeHole.hpp>
#include <geometries/psMakePlane.hpp>
#include <geometries/psMakeStack.hpp>
#include <geometries/psMakeTrench.hpp>
#include <models/psQuasiAtomicLayerProcess.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>

namespace ps = viennaps;

int main(int argc, char **argv) {
  constexpr int D = 2;
  using NumericType = double;

  ps::util::Parameters params;
  if (argc > 1) {
    params.readConfigFile(argv[1]);
  } else {
    std::cout << "Usage: " << argv[0] << " <config file>" << std::endl;
    return 1;
  }

  ps::Logger::setLogLevel(ps::LogLevel::INFO);

#ifdef NDEBUG
  if (ps::Logger::getLogLevel() >= 5) {
    ps::Logger::getInstance()
        .addDebug("Using 1 thread for computation.")
        .print();
    omp_set_num_threads(1);
  } else {
    omp_set_num_threads(omp_get_max_threads());
  }
#else
  omp_set_num_threads(1);
#endif

  if (ps::Logger::hasIntermediate()) {
    ps::Logger::getInstance()
        .addInfo("Running with " + std::to_string(omp_get_max_threads()) +
                         " threads.")
        .print();
    ps::Logger::getInstance().addInfo("Initializing domain.").print();
  }

  auto domain = ps::SmartPointer<ps::Domain<NumericType, D>>::New(
      params.get("gridDelta"), params.get("diameter"), params.get("baseHeight"),
      ps::BoundaryType::REFLECTIVE_BOUNDARY);

  const auto structure = params.get("structure");

  if (structure == 0) {
    ps::Logger::getInstance().addInfo("Structure: PLANE.").print();
    ps::MakePlane<NumericType, D>(domain, params.get("baseHeight"),
                                  ps::Material::SiO2)
        .apply();
  } else if (structure == 1) {
    ps::Logger::getInstance().addInfo("Structure: TRENCH.").print();
    ps::MakeTrench<NumericType, D>(
        domain, params.get("trenchWidth"), params.get("trenchDepth"), 0.,
        params.get("maskHeight"), 0., false, ps::Material::SiO2)
        .apply();
  } else if (structure == 2) {
    ps::Logger::getInstance().addInfo("Structure: HOLE.").print();
    ps::MakeHole<NumericType, D>(domain, params.get("holeRadius"),
                                 params.get("holeDepth"), 0.,
                                 params.get("maskHeight"))
        .apply();
  } else if (structure == 3) {
    ps::Logger::getInstance().addInfo("Structure: STACK.").print();
    ps::MakeStack<NumericType, D>(
        domain, params.get("numLayer"), params.get("layerHeight"),
        params.get("substrateHeight"), params.get("holeRadius"),
        params.get("trenchWidth"), params.get("maskHeight"))
        .apply();
  } else {
    ps::Logger::getInstance()
        .addError("Invalid structure type!\n"
                  "Supported types: PLANE, TRENCH, HOLE, STACK.")
        .print();
    return 1;
  }

  domain->saveVolumeMesh("QuasiAtomicLayerProcess_initial");
  domain->duplicateTopLevelSet(ps::Material::SiO2);

  // temperature in K and Arrhenius factor for surface diffusion
  const NumericType temperatureK =
      ps::constants::celsiusToKelvin(params.get("temperature"));
  const NumericType thermalEnergy = std::exp(
      -params.get("activationEnergy") / (ps::constants::kB * temperatureK));

  // mean free paths (um) for neutral (NH3) and etchant (HF)
  const std::vector<NumericType> meanFreePaths = {
      ps::constants::gasMeanFreePath(params.get("neutralPressure"),
                                     params.get("temperature"),
                                     params.get("neutralDiameter")),
      ps::constants::gasMeanFreePath(params.get("etchantPressure"),
                                     params.get("temperature"),
                                     params.get("etchantDiameter"))};

  // mean thermal velocities (um/s)
  const std::vector<NumericType> meanThermalVelocities = {
      ps::constants::gasMeanThermalVelocity(params.get("temperature"),
                                            params.get("neutralMass")),
      ps::constants::gasMeanThermalVelocity(params.get("temperature"),
                                            params.get("etchantMass"))};

  // diffusion factors (um^2/s), scaled by Arrhenius term
  const std::vector<NumericType> diffusionFactors = {
      params.get("neutralD0") * thermalEnergy,
      params.get("etchantD0") * thermalEnergy};

  // weight densities (um^3): AFS salt and silicon
  const std::vector<NumericType> weightDensity = {
      (178.15 * 1e-8) / (2.01 * ps::constants::N_A), // salt
      (60.08 * 1e-8) / (2.21 * ps::constants::N_A)   // silicon
  };

  // etch rates for surface and volatile etching
  const std::vector<NumericType> surfaceRates = {params.get("surfaceRateSiO2"),
                                                 params.get("surfaceRateSiNx")};
  const std::vector<NumericType> directEtchRates = {
      params.get("directRateSiO2"), params.get("directRateSiNx")};
  const std::vector<NumericType> evFlux = {params.get("evFluxSiO2"), params.get("evFluxSiNx")};

  // concentrations (1/um^3), using torr->Pa conversion and kB*eV
  const NumericType neutralConcentration =
      1e-18 * ps::constants::torrToPascal(params.get("neutralPressure")) /
      (ps::constants::kB * ps::constants::eV * temperatureK);
  const NumericType etchantConcentration =
      1e-18 * ps::constants::torrToPascal(params.get("etchantPressure")) /
      (ps::constants::kB * ps::constants::eV * temperatureK);

  if (ps::Logger::hasIntermediate()) {
    ps::Logger::getInstance()
        .addInfo("Initializing model with parameters:")
        .print();
  }

  if (ps::Logger::getLogLevel() >= 3) {
    using InfoT = std::tuple<std::string, NumericType, std::string>;
    std::vector<InfoT> info = {
        {"Mean free path (NH3)", meanFreePaths[0], "um"},
        {"Mean free path (HF)", meanFreePaths[1], "um"},
        {"Mean thermal velocity (NH3)", meanThermalVelocities[0], "um/s"},
        {"Mean thermal velocity (HF)", meanThermalVelocities[1], "um/s"},
        {"Weight density (salt)", weightDensity[0], "um^3"},
        {"Weight density (silicon)", weightDensity[1], "um^3"},
        {"Arrhenius factor", thermalEnergy, ""},
        {"Diffusion factor (NH3)", diffusionFactors[0], "um^2/s"},
        {"Diffusion factor (HF)", diffusionFactors[1], "um^2/s"},
        {"Critical height", params.get("critHeight"), "um"},
        {"Delta", params.get("delta"), "um"},
        {"Surface reaction rates", surfaceRates[0], "1/s"},
        {"Surface reaction rates", surfaceRates[1], "1/s"},
        {"Direct etch rates", directEtchRates[0], "um/s"},
        {"Direct etch rates", directEtchRates[1], "um/s"},
        {"Neutral concentration", neutralConcentration, "1/um^3"},
        {"Etchant concentration", etchantConcentration, "1/um^3"},
        {"Cycles per pulse", params.get("numCycles"), ""}};

    for (const auto &e : info) {
      std::cout << std::get<0>(e) << ":\t" << std::get<1>(e);
      if (!std::get<2>(e).empty())
        std::cout << " " << std::get<2>(e);
      std::cout << std::endl;
    }
  }

// m_NH3/m_HF = 0.8515
#ifdef VIENNACORE_COMPILE_GPU
  auto model =
      ps::SmartPointer<ps::gpu::QuasiAtomicLayerProcess<NumericType, D>>::New(
      params.get("neutralSticking"), params.get("etchantSticking"),
      params.get("timeStep"),neutralConcentration,
      etchantConcentration, diffusionFactors, weightDensity, meanFreePaths,
      surfaceRates, directEtchRates, evFlux, params.get("critHeight"),
      params.get("delta"));
#else
  auto model =
      ps::SmartPointer<ps::QuasiAtomicLayerProcess<NumericType, D>>::New(
      params.get("neutralSticking"), params.get("etchantSticking"),
      params.get("timeStep"), neutralConcentration,
      etchantConcentration, diffusionFactors, weightDensity, meanFreePaths,
      surfaceRates, directEtchRates, evFlux, params.get("critHeight"),
      params.get("delta"));
#endif

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysPerPoint");
  rayParams.smoothingNeighbors = 2;
  rayParams.useRandomSeeds = false;

  ps::AdvectionParameters advParams;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::LAX_FRIEDRICHS_2ND_ORDER;

  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("timeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgeTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = params.get<unsigned>("numCycles");

  if (ps::Logger::hasIntermediate()) {
    ps::Logger::getInstance().addInfo("Running Process.").print();
  }
#ifdef VIENNACORE_COMPILE_GPU
  ps::Process<NumericType, D> ALP(domain, model);
  ALP.setParameters(rayParams);
  ALP.setParameters(advParams);
  ALP.setParameters(alpParams);
  ALP.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);
#else
  ps::Process<NumericType, D> ALP(domain, model);
  ALP.setParameters(rayParams);
  ALP.setParameters(advParams);
  ALP.setParameters(alpParams);
  ALP.setFluxEngineType(ps::FluxEngineType::CPU_TRIANGLE);
#endif
  ALP.apply();

  ps::MeasureProfile<NumericType, D>(domain, 0.)
      .save(params.get<std::string>("outputFile"));

  domain->saveVolumeMesh("QuasiAtomicLayerProcess_final");

  return 0;
}