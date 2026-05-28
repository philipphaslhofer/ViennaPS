// Minimal JMAK-degradation test for SingleParticlePlasmaALD.
//
// Geometry is a flat wafer; the inhibitor coverage is hardcoded to 1.0 on
// every surface point, bypassing the PECVD half of the inhibitor pipeline.
// With jmakK > 0 the inhibitor decays as
//     theta_inh(n) = exp(-jmakK * max(n - jmakN0, 0)^jmakM)
// gating growth via (1 - theta_inh). Per-pulse VTPs containing the Coverage
// and Inhibitor scalars are dumped automatically when the log level is set to
// INTERMEDIATE.

#include <geometries/psMakePlane.hpp>
#include <models/psSingleParticlePlasmaALD.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psToDiskMesh.hpp>

namespace ps = viennaps;

int main(int argc, char **argv) {
  constexpr int D = 2;
  using NumericType = double;

  ps::Logger::setLogLevel(ps::LogLevel::INTERMEDIATE);
  ps::Logger &logger = ps::Logger::getInstance();

  ps::util::Parameters params;
  if (argc > 1) {
    params.readConfigFile(argv[1]);
  } else {
    params.readConfigFile("config.txt");
    if (params.m.empty()) {
      std::cout << "No configuration file provided!" << std::endl;
      std::cout << "Usage: " << argv[0] << " <config file>" << std::endl;
      return 1;
    }
  }

  // ----- Geometry: flat wafer + duplicated top layer to capture growth -----
  auto domain = ps::Domain<NumericType, D>::New(
      params.get("gridDelta"), params.get("xExtent"), params.get("yExtent"));
  ps::MakePlane<NumericType, D>(domain, params.get("gridDelta"),
                                params.get("xExtent"), params.get("yExtent"),
                                params.get("baseHeight"), false,
                                ps::Material::Si)
      .apply();
  domain->duplicateTopLevelSet(ps::Material::TiO2);

  // ----- Model: CPU SingleParticlePlasmaALD -----
  auto gasMFP = ps::constants::gasMeanFreePath(params.get("pressure"),
                                               params.get("temperature"),
                                               params.get("diameter"));
  logger.addInfo("Mean free path: " + std::to_string(gasMFP) + " um").print();

  using MatValMap = ps::MaterialValueMap<NumericType>;
  const auto sticking = params.get("stickingProbability");
  auto peald =
      ps::SmartPointer<ps::SingleParticlePlasmaALD<NumericType, D>>::New(
          MatValMap::fromDefault(sticking),
          params.get("recombinationProbability"),
          MatValMap::fromDefault(params.get("gpc")),
          params.get("coverageTimeStep"), params.get("evFlux"),
          params.get("inFlux"),
          MatValMap::fromDefault(params.get("s0")), gasMFP, sticking);

  // --- GPU alternative (requires VIENNAPS_USE_GPU; the GPU wrapper lives
  //     in the same header, namespace ps::gpu). Swap the lines above and the
  //     setFluxEngineType call below to switch.
  // auto peald =
  //     ps::SmartPointer<ps::gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
  //         MatValMap::fromDefault(sticking),
  //         params.get("recombinationProbability"),
  //         MatValMap::fromDefault(params.get("gpc")),
  //         params.get("coverageTimeStep"), params.get("evFlux"),
  //         params.get("inFlux"),
  //         MatValMap::fromDefault(params.get("s0")), gasMFP, sticking);
  // ALP.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);

  // ----- Hardcoded inhibitor coverage = 1.0 on every surface point -----
  auto diskMesh = ps::SmartPointer<viennals::Mesh<NumericType>>::New();
  ps::ToDiskMesh<NumericType, D>(domain, diskMesh).apply();
  const auto numPoints = diskMesh->getNodes().size();
  std::vector<NumericType> inhibitor(numPoints, NumericType(1.0));
  peald->setInhibitor(inhibitor);
  peald->setJMAKParams(params.get("jmakK"), params.get("jmakN0"),
                       params.get("jmakM"));
  logger.addInfo("Seeded inhibitor = 1.0 on " + std::to_string(numPoints) +
                 " surface points.")
      .print();

  // ----- Analytical JMAK echo for direct comparison with the simulated
  //       "Inhibitor" channel in the per-pulse VTPs -----
  const auto numCycles = params.get<unsigned>("numCycles");
  const auto jmakK = params.get("jmakK");
  const auto jmakN0 = params.get("jmakN0");
  const auto jmakM = params.get("jmakM");
  for (unsigned n = 1; n <= numCycles; ++n) {
    const double age = std::max(double(n) - double(jmakN0), 0.0);
    const double theta = std::exp(-jmakK * std::pow(age, jmakM));
    logger
        .addInfo("cycle " + std::to_string(n) +
                 "  theta_inh=" + std::to_string(theta) +
                 "  active=" + std::to_string(1.0 - theta))
        .print();
  }

  // ----- Process -----
  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("coverageTimeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgePulseTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = numCycles;

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRays");

  ps::AdvectionParameters advParams;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::ENGQUIST_OSHER_1ST_ORDER;

  ps::Process<NumericType, D> ALP(domain, peald);
  ALP.setParameters(rayParams);
  ALP.setParameters(advParams);
  ALP.setParameters(alpParams);
  ALP.setFluxEngineType(ps::FluxEngineType::CPU_DISK);
  ALP.setIntermediateOutputPath("./inhibitorWafer_");

  domain->saveVolumeMesh("inhibitorWafer_initial");
  ALP.apply();
  domain->saveVolumeMesh("inhibitorWafer_final");

  return 0;
}
