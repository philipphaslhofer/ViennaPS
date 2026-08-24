#include <geometries/psMakeTrench.hpp>
#include <models/psSingleParticlePlasmaALD.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>
#include <psToDiskMesh.hpp>

namespace ps = viennaps;

int main(int argc, char **argv) {
  constexpr int D = 2;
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
      params.get("gridDelta"), params.get("diameter"), params.get("baseHeight"),
      ps::BoundaryType::REFLECTIVE_BOUNDARY);

  ps::MakeTrench<NumericType, D>(
      domain, params.get("trenchWidth"), params.get("trenchDepth"), params.get("trenchTaperAngle"),
      params.get("maskHeight"), 0., false, ps::Material::SiO2)
      .apply();

  domain->duplicateTopLevelSet(ps::Material::Al2O3);

  auto gasMFP = ps::constants::gasMeanFreePath(params.get("pressure"),
                                               params.get("temperature"),
                                               params.get("diameter"));
  std::cout << "Mean free path: " << gasMFP << " um" << std::endl;

  auto &logger = ps::Logger::getInstance();

  NumericType gpc = params.get("growthPerCycle");

  // Force the inhibitor-capable plasma model. JMAK degradation is left off:
  // the degradation parameters are never touched, so the field stays in static
  // mode and the seeded coverage holds constant across all cycles.
  const std::string modelName = "SingleParticlePlasmaALD";
  logger
      .addInfo("Using SingleParticlePlasmaALD model "
               "(hardcoded inhibitor, no degradation).")
      .print();

  using ValueMap = ps::MaterialValueMap<NumericType>;
  const auto sticking = params.get("stickingProbability");
#ifdef VIENNACORE_COMPILE_GPU
  auto model =
      ps::SmartPointer<ps::gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
          ValueMap::fromDefault(sticking),
          params.get("recombinationProbability"), ValueMap::fromDefault(gpc),
          params.get("timeStep"), params.get("evFlux"), params.get("inFlux"),
          ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
#else
  auto model =
      ps::SmartPointer<ps::SingleParticlePlasmaALD<NumericType, D>>::New(
          ValueMap::fromDefault(sticking),
          params.get("recombinationProbability"), ValueMap::fromDefault(gpc),
          params.get("timeStep"), params.get("evFlux"), params.get("inFlux"),
          ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
#endif

  // Uniform inhibitor coverage seeded on every surface point of the trench.
  // The field is keyed by position, so this disk mesh only supplies
  // coordinates - the ALP strategy resamples onto whatever mesh each pulse
  // produces. Leaving the degradation parameters untouched keeps the field
  // static across all cycles.
  auto diskMesh = ps::SmartPointer<viennals::Mesh<NumericType>>::New();
  ps::ToDiskMesh<NumericType, D>(domain, diskMesh).apply();
  const auto &inhibitorCoords = diskMesh->getNodes();
  const auto inhibitorCoverage = params.get("inhibitorCoverage");
  model->getInhibitorField().setField(
      inhibitorCoords,
      std::vector<NumericType>(inhibitorCoords.size(), inhibitorCoverage));
  logger
      .addInfo("Seeded inhibitor = " + std::to_string(inhibitorCoverage) +
               " on " + std::to_string(inhibitorCoords.size()) +
               " surface points.")
      .print();

  domain->saveVolumeMesh(modelName + "_initial");

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysPerPoint");
  rayParams.smoothingNeighbors = 1;
  rayParams.useRandomSeeds = false;

  ps::AdvectionParameters advParams;
  // advParams.spatialScheme =
  //     viennals::SpatialSchemeEnum::LAX_FRIEDRICHS_1ST_ORDER;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::ENGQUIST_OSHER_1ST_ORDER;

  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("timeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgeTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = params.get<unsigned>("numCycles");

  ps::Logger::getInstance().addInfo("Running Process.").print();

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