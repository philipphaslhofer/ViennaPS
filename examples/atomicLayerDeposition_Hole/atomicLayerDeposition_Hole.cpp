#include <geometries/psMakeHole.hpp>
#include <models/psSingleParticleALD.hpp>
#include <models/psSingleParticlePlasmaALD.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>
#include <psToDiskMesh.hpp>

namespace ps = viennaps;

int main(int argc, char **argv) {
  constexpr int D = 3;
  using NumericType = double;

  // Parse the parameters
  ps::util::Parameters params;
  if (argc > 1) {
    params.readConfigFile(argv[1]);
  } else {
    // Try default config file
    params.readConfigFile("config.txt");
    if (params.m.empty()) {
      std::cout << "No configuration file provided!" << std::endl;
      std::cout << "Usage: " << argv[0] << " <config file>" << std::endl;
      return 1;
    }
  }

  // Set log level
  ps::Logger::setLogLevel(ps::LogLevel::INTERMEDIATE);

// Debug: force single-threaded execution for reproducibility and easier
// debugging. In release mode, use max threads unless log level is set to debug.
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

  auto domain = ps::SmartPointer<ps::Domain<NumericType, D>>::New(
      params.get("gridDelta"), params.get("xExtent"), params.get("yExtent"),
      ps::BoundaryType::REFLECTIVE_BOUNDARY);

  ps::MakeHole<NumericType, D>(
      domain, params.get("holeRadius"), params.get("holeDepth"),
      params.get("holeTaperAngle"), params.get("maskHeight"), 0.,
      ps::HoleShape::QUARTER, ps::Material::SiO2)
      .apply();

  domain->duplicateTopLevelSet(ps::Material::Al2O3);

  auto gasMFP = ps::constants::gasMeanFreePath(params.get("pressure"),
                                               params.get("temperature"),
                                               params.get("diameter"));
  std::cout << "Mean free path: " << gasMFP << " um" << std::endl;

  auto &logger = ps::Logger::getInstance();

  std::string modelName;
  NumericType gpc = params.get("growthPerCycle");

#ifdef VIENNACORE_COMPILE_GPU
  ps::SmartPointer<ps::ProcessModelBase<NumericType, D>> model;
  if (!params.m.count("recombinationProbability") ||
      !params.get("recombinationProbability")) {
    logger.addInfo("Using SingleParticleALD thermal GPU model.").print();
    modelName = "SingleParticleALD_Thermal";

    model = ps::SmartPointer<ps::gpu::SingleParticleALD<NumericType, D>>::New(
        params.get("stickingProbability"), gpc, params.get("timeStep"),
        params.get("evFlux"), params.get("inFlux"), params.get("s0"), gasMFP);
  } else {
    logger.addInfo("Using SingleParticleALD plasma GPU model.").print();
    modelName = "SingleParticleALD_Plasma";

    using ValueMap = ps::MaterialValueMap<NumericType>;
    const auto sticking = params.get("stickingProbability");
    model =
        ps::SmartPointer<ps::gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
            ValueMap::fromDefault(sticking),
            params.get("recombinationProbability"),
            ValueMap::fromDefault(gpc), params.get("timeStep"),
            params.get("evFlux"), params.get("inFlux"),
            ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
  }
#else
  ps::SmartPointer<ps::ProcessModelBase<NumericType, D>> model;
  if (!params.m.count("recombinationProbability") ||
      !params.get("recombinationProbability")) {
    logger.addInfo("Using SingleParticleALD thermal CPU model.").print();
    modelName = "SingleParticleALD_Thermal";

    model = ps::SmartPointer<ps::SingleParticleALD<NumericType, D>>::New(
        params.get("stickingProbability"), gpc, params.get("timeStep"),
        params.get("evFlux"), params.get("inFlux"), params.get("s0"), gasMFP);
  } else {
    logger.addInfo("Using SingleParticleALD plasma CPU model.").print();
    modelName = "SingleParticleALD_Plasma";

    using ValueMap = ps::MaterialValueMap<NumericType>;
    const auto sticking = params.get("stickingProbability");
    model = ps::SmartPointer<ps::SingleParticlePlasmaALD<NumericType, D>>::New(
        ValueMap::fromDefault(sticking),
        params.get("recombinationProbability"),
        ValueMap::fromDefault(gpc), params.get("timeStep"),
        params.get("evFlux"), params.get("inFlux"),
        ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
  }
#endif

  domain->saveVolumeMesh(modelName + "_initial");

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysPerPoint");
  rayParams.smoothingNeighbors = 1;
  rayParams.useRandomSeeds = false;

  ps::AdvectionParameters advParams;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::LAX_FRIEDRICHS_2ND_ORDER;
  // advParams.spatialScheme =
  //     viennals::SpatialSchemeEnum::ENGQUIST_OSHER_1ST_ORDER;

  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("timeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgeTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = params.get<unsigned>("numCycles");

  ps::Logger::getInstance().addIntermediate("Running Process.").print();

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
  ALP.setFluxEngineType(ps::FluxEngineType::CPU_DISK);
  // ALP.setFluxEngineType(ps::FluxEngineType::CPU_TRIANGLE);
#endif
  ALP.apply();

  domain->saveVolumeMesh(modelName + "_final");

  return 0;
}
