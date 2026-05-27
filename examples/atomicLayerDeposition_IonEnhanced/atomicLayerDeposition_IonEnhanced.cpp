#include <geometries/psMakeTrench.hpp>
#include <models/psIonEnhancedPlasmaALD.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>
#include <psToDiskMesh.hpp>
#include "geometry.hpp"

namespace ps = viennaps;

int main(int argc, char **argv) {
  constexpr int D = 2;
  using NumericType = double;

  ps::util::Parameters params;
  if (argc > 1) {
    params.readConfigFile(argv[1]);
  } else {
    params.readConfigFile("config_IonEnhanced.txt");
    if (params.m.empty()) {
      std::cout << "No configuration file provided!" << std::endl;
      std::cout << "Usage: " << argv[0] << " <config file>" << std::endl;
      return 1;
    }
  }

  ps::Logger::setLogLevel(ps::LogLevel::INTERMEDIATE);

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
  auto domain = ps::SmartPointer<ps::Domain<NumericType, D>>::New();

  ps::Logger::getInstance().addInfo("Using LHAR geometry.").print();
  makeT(domain, params.get("gridDelta"), params.get("openingDepth"),
        params.get("openingWidth"), params.get("gapLength"),
        params.get("gapHeight"), params.get("xPad"), ps::Material::Si,
        params.get("gapWidth"));

  domain->duplicateTopLevelSet(ps::Material::Al2O3);

  auto gasMFP = ps::constants::gasMeanFreePath(params.get("pressure"),
                                               params.get("temperature"),
                                               params.get("diameter"));
  std::cout << "Mean free path: " << gasMFP << " um" << std::endl;

  auto &logger = ps::Logger::getInstance();

  NumericType gpc = static_cast<NumericType>(params.get("totalCycles")) /
                    params.get("numPulses") * params.get("growthPerCycle");

  std::string modelName = "IonEnhancedPlasmaALD";
  logger.addInfo("Using IonEnhancedPlasmaALD model.").print();

#ifdef USE_GPU
  auto model =
      ps::SmartPointer<ps::gpu::IonEnhancedPlasmaALD<NumericType, D>>::New(
          params.get("stickingProbability"),
          params.get("recombinationProbability"), gpc, params.get("timeStep"),
          params.get("evFlux"), params.get("inFlux"), params.get("s0"), gasMFP,
          params.get("ionFlux"), params.get("ionSourcePower"),
          params.get("ionMeanEnergy"), params.get("ionSigmaEnergy"),
          params.get("ionThresholdEnergy"), params.get("ionB_sp"),
          params.get("ionYieldCoefficient"));
#else
  auto model =
      ps::SmartPointer<ps::IonEnhancedPlasmaALD<NumericType, D>>::New(
          params.get("stickingProbability"),
          params.get("recombinationProbability"), gpc, params.get("timeStep"),
          params.get("evFlux"), params.get("inFlux"), params.get("s0"), gasMFP,
          params.get("ionFlux"), params.get("ionSourcePower"),
          params.get("ionMeanEnergy"), params.get("ionSigmaEnergy"),
          params.get("ionThresholdEnergy"), params.get("ionB_sp"),
          params.get("ionYieldCoefficient"));
#endif

  domain->saveVolumeMesh(modelName + "_initial");

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysPerPoint");
  rayParams.smoothingNeighbors = 1;
  rayParams.useRandomSeeds = false;

  ps::AdvectionParameters advParams;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::ENGQUIST_OSHER_1ST_ORDER;

  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("timeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgeTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = params.get<unsigned>("numCycles");

  ps::Logger::getInstance().addIntermediate("Running Process.").print();

#ifdef USE_GPU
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
#endif
  ALP.apply();

  domain->saveVolumeMesh(modelName + "_final");

  return 0;
}
