import viennaps2d as vps
import viennals2d as vls  

vps.Logger.setLogLevel(vps.LogLevel.INTERMEDIATE)


params = vps.ReadConfigFile("config.txt")
desorptionRates = [1e-5]
geometry = vps.Domain()

# Create geometry
boundaryCons = [vls.BoundaryConditionEnum.REFLECTIVE_BOUNDARY, vls.BoundaryConditionEnum.INFINITE_BOUNDARY]
gridDelta = params["gridDelta"]
bounds = [0., params["waferDia"], 
          0., params["waferDia"]]

substrate = vls.Domain(bounds, boundaryCons, gridDelta)
normal = [0., 1.]
origin = [0.5, 0.]
vls.MakeGeometry(substrate, vls.Plane(origin, normal)).apply()

geometry.insertNextLevelSetAsMaterial(substrate, vps.Material.SiO2)

geometry.saveVolumeMesh("SingleParticleALE_initial.vtu")

#geometry.duplicateTopLevelSet(vps.Material.SiO2)

gasMFP = vps.constants.gasMeanFreePath(params["partialPressure"], params["temperature"], params["diameter"])
print("Mean free path: ", gasMFP, " um")

model = vps.SingleParticleALE(params["stickingProbability"], params["numCycles"],
                                params["growthPerCycle"], params["totalCycles"],
                                params["coverageTimeStep"], params["evFlux"],
                                params["inFlux"], params["s0"], gasMFP, params["partialPressure"])

ALP = vps.AtomicLayerProcess(geometry, model)
ALP.setCoverageTimeStep(params["coverageTimeStep"])
ALP.setPulseTime(params["pulseTime"])
ALP.setPurgePulseTime(params["purgeTime"])
ALP.setDesorptionRates(desorptionRates)
ALP.setNumCycles(int(params["numCycles"]))
ALP.setNumberOfRaysPerPoint(int(params["numRaysPerPoint"]))
ALP.disableRandomSeeds()
ALP.apply()

geometry.saveVolumeMesh("SingleParticleALE_final.vtu")
