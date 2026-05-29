#include <geometries/psMakeTrench.hpp>
#include <models/psSingleParticleALD.hpp>
#include <models/psSingleParticlePlasmaALD.hpp>
#include <models/psTEOSPECVD.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>
#include <psToDiskMesh.hpp>

#include <lsToDiskMesh.hpp>
#include <vcKDTree.hpp>

namespace ps = viennaps;

// Maps a value v through a logistic sigmoid centered at x0 with slope k,
// producing an inhibitor coverage in [0, 1].
template <typename NumericType>
inline NumericType inhibitorSigmoid(NumericType v, NumericType k,
                                    NumericType x0) {
  return NumericType(1.0) / (NumericType(1.0) + std::exp(-k * (v - x0)));
}

// Build an inhibitor field from the AdvectionVelocities stored on the
// post-CVD top level set, mapped through the sigmoid above.
template <typename NumericType, int D>
std::vector<NumericType> buildInhibitorFromCVDVelocities(
    ps::SmartPointer<ps::Domain<NumericType, D>> domain, NumericType k,
    NumericType x0) {
  auto cvdTopLS = domain->getLevelSets().back();
  const auto velPtr =
      cvdTopLS->getPointData().getScalarData("AdvectionVelocities");
  if (!velPtr) {
    ps::Logger::getInstance()
        .addError("AdvectionVelocities not found on post-CVD top level set.")
        .print();
    return {};
  }

  std::vector<NumericType> inhibitor(velPtr->size());
  for (size_t i = 0; i < velPtr->size(); ++i)
    inhibitor[i] = inhibitorSigmoid<NumericType>((*velPtr)[i], k, x0);
  return inhibitor;
}

// Build a linearly-ramped inhibitor field over the current ALD disk-mesh:
// 0 at the deepest surface point, 1 at zMax - topPadding*(zMax - zMin) and
// above. topPadding is given as a fraction of the vertical extent.
template <typename NumericType, int D>
std::vector<NumericType>
buildInhibitorLinearRamp(ps::SmartPointer<ps::Domain<NumericType, D>> domain,
                         NumericType topPadding) {
  auto diskMesh = ps::SmartPointer<viennals::Mesh<NumericType>>::New();
  ps::ToDiskMesh<NumericType, D>(domain, diskMesh).apply();
  const auto &nodes = diskMesh->getNodes();
  const auto numPoints = nodes.size();

  constexpr int vAxis = D - 1; // z in 3D, y in 2D
  NumericType zMin = std::numeric_limits<NumericType>::infinity();
  NumericType zMax = -std::numeric_limits<NumericType>::infinity();
  for (const auto &n : nodes) {
    zMin = std::min(zMin, n[vAxis]);
    zMax = std::max(zMax, n[vAxis]);
  }
  const NumericType zHigh = zMax - topPadding * (zMax - zMin);
  const NumericType range = zHigh - zMin;

  std::vector<NumericType> inhibitor(numPoints, NumericType(0.0));
  if (range > NumericType(0.0)) {
    for (size_t i = 0; i < numPoints; ++i) {
      NumericType v = (nodes[i][vAxis] - zMin) / range;
      inhibitor[i] = std::clamp(v, NumericType(0.0), NumericType(1.0));
    }
  }
  return inhibitor;
}

int main(int argc, char **argv) {
  constexpr int D = 3;
  using NumericType = double;

  // Set log level
  ps::Logger::setLogLevel(ps::LogLevel::DEBUG);
  ps::Logger &logger = ps::Logger::getInstance();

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

  auto domain = ps::Domain<NumericType, D>::New(
      params.get("gridDelta"), params.get("xExtent"), params.get("yExtent"));
  ps::MakeTrench<NumericType, D>(
      domain, params.get("trenchWidth"), params.get("trenchDepth"),
      params.get("trenchTaperAngle"), params.get("maskHeight"),
      params.get("maskTaperAngle"), false, ps::Material::SiO2)
      .apply();

  // copy top layer to capture deposition
  domain->duplicateTopLevelSet(ps::Material::Undefined);

  auto gasMFP = ps::constants::gasMeanFreePath(params.get("pressure"),
                                               params.get("temperature"),
                                               params.get("diameter"));
  logger.addInfo("Mean free path: " + std::to_string(gasMFP) + " um").print();

  NumericType gpc = params.get("growthPerCycle");

  logger.addInfo("Now applying SingleParticleCVD plasma model.").print();

  // process pecvd encompasses surface model and particle types
  auto pecvd = ps::SmartPointer<ps::TEOSPECVD<NumericType, D>>::New(
      params.get("radicalSticking"), params.get("radicalRate"),
      params.get("ionRate"), params.get("ionExponent"),
      params.get("ionSticking"), params.get("radicalOrder"),
      params.get("ionOrder"), params.get("ionMinAngle"));

  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysCVD");

  ps::Process<NumericType, D> CVD(domain, pecvd);
  CVD.setParameters(rayParams);
  ps::AdvectionParameters cvdAdvParams;
  cvdAdvParams.velocityOutput = true; // persist AdvectionVelocities on top LS
  CVD.setParameters(cvdAdvParams);
  CVD.setProcessDuration(params.get("processTime"));
#ifdef VIENNACORE_COMPILE_GPU
  CVD.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);
#else
  CVD.setFluxEngineType(ps::FluxEngineType::CPU_DISK);
#endif

  domain->saveVolumeMesh("PECVD_initial");
  CVD.apply();
  domain->saveVolumeMesh("PECVD_final");

  // Capture the post-CVD top-LS surface velocities and convert to a
  // normalized inhibitor field via a sigmoid. Done now because the
  // following level-set surgery (removeTopLevelSet / duplicateTopLevelSet)
  // discards the CVD-deposited level set.
  auto cvdInhibitor = buildInhibitorFromCVDVelocities<NumericType, D>(
      domain, params.get("inhibitorK"), params.get("inhibitorX0"));
  if (cvdInhibitor.empty())
    return 1;
  logger
      .addInfo("Computed inhibitor field on " +
               std::to_string(cvdInhibitor.size()) + " post-CVD points.")
      .print();

  // Level-set surgery: drop the CVD-deposited layer and add a fresh top LS
  // to capture ALD deposition as its own material.
  domain->removeTopLevelSet();
  domain->saveVolumeMesh("PEALD_initial");
  domain->duplicateTopLevelSet(ps::Material::TiO2);

  logger.addInfo("Now applying SingleParticleALD plasma model.").print();
  logger.addDebug("Creating Model.").print();
  using ValueMap = ps::MaterialValueMap<NumericType>;
  const auto sticking = params.get("stickingProbability");
#ifdef VIENNACORE_COMPILE_GPU
  auto peald =
      ps::SmartPointer<ps::gpu::SingleParticlePlasmaALD<NumericType, D>>::New(
          ValueMap::fromDefault(sticking),
          params.get("recombinationProbability"),
          ValueMap::fromDefault(gpc), params.get("timeStep"),
          params.get("evFlux"), params.get("inFlux"),
          ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
#else
  auto peald =
      ps::SmartPointer<ps::SingleParticlePlasmaALD<NumericType, D>>::New(
          ValueMap::fromDefault(sticking),
          params.get("recombinationProbability"),
          ValueMap::fromDefault(gpc), params.get("timeStep"),
          params.get("evFlux"), params.get("inFlux"),
          ValueMap::fromDefault(params.get("s0")), gasMFP, sticking);
#endif

  // Configure the surface model against the final ALD geometry. Must come
  // after the LS surgery above so the disk-mesh point count matches what
  // ALPStrategy will see at apply() time.
  logger.addDebug("Configuring ALD Surface Model.").print();
  auto inhibitorVec =
      buildInhibitorLinearRamp<NumericType, D>(domain, NumericType(0.2));
  peald->setInhibitor(inhibitorVec);
  peald->setJMAKParams(params.get("jmakK"), params.get("jmakN0"),
                       params.get("jmakM"));

  rayParams.raysPerPoint = params.get<unsigned>("numRaysALD");
  rayParams.smoothingNeighbors = 1;
  rayParams.useRandomSeeds = false;

  logger.addDebug("Setting Process Parameters.").print();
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

  logger.addDebug("Creating Process.").print();
  ps::Process<NumericType, D> ALP(domain, peald);
  ALP.setParameters(rayParams);
  ALP.setParameters(advParams);
  ALP.setParameters(alpParams);
#ifdef VIENNACORE_COMPILE_GPU
  ALP.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);
#else
  ALP.setFluxEngineType(ps::FluxEngineType::CPU_DISK);
#endif

  logger.addInfo("Running Process.").print();
  ALP.apply();

  // auto topLayer = domain->getLevelSets().back();
  // domain->removeTopLevelSet();
  // domain->insertNextLevelSetAsMaterial(topLayer, ps::Material::SiO2);
  domain->saveVolumeMesh("PEALD_final");

  return 0;
}