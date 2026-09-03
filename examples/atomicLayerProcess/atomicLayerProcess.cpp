// Single-particle atomic layer process in a high-aspect-ratio trench, driven
// by a depth-graded inhibitor that degrades over the run.
//
// The geometry is a 100 nm opening, 2.5 um deep - aspect ratio 25. Precursor
// flux into such a feature is strongly top-heavy, so an inhibitor that is
// strongest at the opening counteracts the top-heavy growth. The JMAK
// degradation then releases that suppression cycle by cycle.
//
// Nothing here is specific to deposition. `growthPerCycle` is a signed surface
// displacement: flip its sign in the config and the same saturating coverage
// drives a self-limiting removal instead.

#include <geometries/psMakeTrench.hpp>
#include <models/psSingleParticleALP.hpp>
#include <process/psProcess.hpp>
#include <psConstants.hpp>
#include <psDomain.hpp>
#include <psPlanarize.hpp>
#include <psToDiskMesh.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace ps = viennaps;

// Linear ramp over the surface points: 0 at the deepest point, rising to 1 at
// `topPadding` (a fraction of the vertical extent) below the highest point and
// holding at 1 above that.
template <typename NumericType, int D>
std::vector<NumericType>
buildInhibitorLinearRamp(
    const std::vector<viennacore::Vec3D<NumericType>> &nodes,
    NumericType topPadding) {
  constexpr int vAxis = D - 1; // y in 2D, z in 3D

  NumericType vMin = std::numeric_limits<NumericType>::infinity();
  NumericType vMax = -std::numeric_limits<NumericType>::infinity();
  for (const auto &n : nodes) {
    vMin = std::min(vMin, n[vAxis]);
    vMax = std::max(vMax, n[vAxis]);
  }

  const NumericType vHigh = vMax - topPadding * (vMax - vMin);
  const NumericType range = vHigh - vMin;

  std::vector<NumericType> inhibitor(nodes.size(), NumericType(0));
  if (range <= NumericType(0))
    return inhibitor;

  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const NumericType v = (nodes[i][vAxis] - vMin) / range;
    inhibitor[i] = std::clamp(v, NumericType(0), NumericType(1));
  }
  return inhibitor;
}

int main(int argc, char **argv) {
  constexpr int D = 2;
  using NumericType = double;
  using ValueMap = ps::MaterialValueMap<NumericType>;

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

  // INTERMEDIATE is what makes the ALP strategy write a pulse_N.vtp per pulse.
  // Those carry the "Inhibitor" surface-data channel, which is how the JMAK
  // decay is inspected.
  ps::Logger::setLogLevel(ps::LogLevel::INTERMEDIATE);
  auto &logger = ps::Logger::getInstance();

// Debug: force single-threaded execution for reproducibility and easier
// debugging. In release mode, use max threads unless log level is set to debug.
#ifdef NDEBUG
  if (ps::Logger::getLogLevel() >= 5) {
    logger.addDebug("Using 1 thread for computation.").print();
    omp_set_num_threads(1);
  } else {
    omp_set_num_threads(omp_get_max_threads());
  }
#else
  omp_set_num_threads(1);
#endif

  // ---------------------------------------------------------------- Geometry
  auto domain = ps::Domain<NumericType, D>::New(
      params.get("gridDelta"), params.get("xExtent"),
      ps::BoundaryType::REFLECTIVE_BOUNDARY);

  ps::MakeTrench<NumericType, D>(
      domain, params.get("trenchWidth"), params.get("trenchDepth"),
      params.get("trenchTaperAngle"), params.get("maskHeight"),
      params.get("maskTaperAngle"), false, ps::Material::SiO2)
      .apply();

  // Capture the processed layer as its own material.
  domain->duplicateTopLevelSet(ps::Material::Al2O3);

  const auto aspectRatio =
      params.get("trenchDepth") / params.get("trenchWidth");
  logger
      .addInfo("Trench: " + std::to_string(params.get("trenchWidth")) +
               " um opening, " + std::to_string(params.get("trenchDepth")) +
               " um deep (AR " + std::to_string(int(aspectRatio + 0.5)) + ").")
      .print();

  // ------------------------------------------------------------------- Model
  auto gasMFP = ps::constants::gasMeanFreePath(
      params.get("pressure"), params.get("temperature"),
      params.get("molecularDiameter"));
  logger.addInfo("Mean free path: " + std::to_string(gasMFP) + " um").print();

  // gpc is signed and per-material. Pinning the mask at 0 is the only way to
  // protect it: the default velocity field is material-blind, so selectivity
  // has to come from the surface model. It costs nothing while gpc > 0, and it
  // is what keeps the mask intact if the sign is flipped to a removal process.
  auto gpc = ValueMap::fromDefault(params.get("growthPerCycle"));
  gpc.set(ps::Material::Mask, NumericType(0));

  // Omitting recombinationProbability (or leaving it at 0) selects the thermal
  // regime; a non-zero value selects the plasma regime. The model reports
  // which one it took.
  auto model = ps::SmartPointer<ps::SingleParticleALP<NumericType, D>>::New(
      ValueMap::fromDefault(params.get("stickingProbability")), gpc,
      params.get("coverageTimeStep"), params.get("evFlux"),
      params.get("inFlux"), ValueMap::fromDefault(params.get("s0")), gasMFP,
      params.get("recombinationProbability"));

  // --------------------------------------------------------------- Inhibitor
  // The field is keyed by position, so this disk mesh only supplies
  // coordinates - the ALP strategy resamples onto whatever mesh each pulse
  // produces, which is what lets the field survive the re-meshing between
  // pulses.
  auto diskMesh = ps::SmartPointer<viennals::Mesh<NumericType>>::New();
  ps::ToDiskMesh<NumericType, D>(domain, diskMesh).apply();
  const auto &nodes = diskMesh->getNodes();

  auto &inhibitor = model->getInhibitorField();
  inhibitor.setField(nodes, buildInhibitorLinearRamp<NumericType, D>(
                                nodes, params.get("inhibitorTopPadding")));

  // Touching the degradation parameters is what promotes the field from
  // STATIC to DEGRADING - there is no mode to set. Leave jmakK at 0 in the
  // config and the mechanism skips degradation on its own. Either way the
  // active mode is logged on the first pulse.
  auto &degradation = inhibitor.degradation();
  degradation.K = ValueMap::fromDefault(params.get("jmakK"));
  degradation.n0 = params.get("jmakN0");
  degradation.m = params.get("jmakM");

  logger
      .addInfo("Seeded depth-graded inhibitor on " +
               std::to_string(nodes.size()) + " surface points.")
      .print();

  // ------------------------------------------------------------- Process run
  ps::RayTracingParameters rayParams;
  rayParams.raysPerPoint = params.get<unsigned>("numRaysPerPoint");
  // rayParams.diskRadius = params.get("gridDelta") * 4.2;
  rayParams.smoothingNeighbors = 1;
  rayParams.useRandomSeeds = false;
  rayParams.rngSeed = params.get<unsigned>("rngSeed");

  ps::AdvectionParameters advParams;
  advParams.spatialScheme =
      viennals::SpatialSchemeEnum::ENGQUIST_OSHER_1ST_ORDER;

  // Total cycles = numPulses * numCycles. The cycle counter advances once per
  // pulse (by numCycles), so numPulses sets how finely the JMAK decay is
  // sampled while each pulse still costs only one advection.
  ps::AtomicLayerProcessParameters alpParams;
  alpParams.coverageTimeStep = params.get("coverageTimeStep");
  alpParams.pulseTime = params.get("pulseTime");
  alpParams.purgePulseTime = params.get("purgeTime");
  alpParams.numPulses = params.get<unsigned>("numPulses");
  alpParams.numCycles = params.get<unsigned>("numCycles");

  logger
      .addInfo("Running " +
               std::to_string(alpParams.numPulses * alpParams.numCycles) +
               " cycles over " + std::to_string(alpParams.numPulses) +
               " pulses.")
      .print();

  const std::string modelName = "atomicLayerProcess";
  domain->saveVolumeMesh(modelName + "_initial");

  ps::Process<NumericType, D> process(domain, model);
  process.setParameters(rayParams);
  process.setParameters(advParams);
  process.setParameters(alpParams);
#ifdef VIENNACORE_COMPILE_GPU
  process.setFluxEngineType(ps::FluxEngineType::GPU_TRIANGLE);
#else
  process.setFluxEngineType(ps::FluxEngineType::CPU_DISK);
#endif
  process.apply();

  // No cutoff: the surface is measured as-is, since planarizing at a fixed
  // height would cut away the very material being measured.
  // ps::MeasureProfile<NumericType, D>(domain).save(
  //     modelName + "_" + params.get<std::string>("outputFile"));

  domain->saveVolumeMesh(modelName + "_final");

  return 0;
}
