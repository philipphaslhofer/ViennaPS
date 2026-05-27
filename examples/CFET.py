import viennaps as ps

ps.setDimension(3)
ps.Logger.setLogLevel(ps.LogLevel.ERROR)
ps.StencilLocalLaxFriedrichsScalar.setMaxDissipation(100)

# units in nm
gridDelta = 0.43  # nm
bounds = [0, 42, 0, 40, -1, 1]
xExtent = bounds[1] - bounds[0]
yExtent = bounds[3] - bounds[2]

dummy_gate_height = 90
channel_width = 12
gate_length = 12
gate_HM_height = 70

ISP_thickness = 5
ISP_add = 0.5

oxide_thickness_HfO2 = 1.2
oxide_thickness_SiO2 = 0.6
metal_fill_thickness = 10

CSP_thickness = 1.5
GSP_thickness = 5

MDI_layer_thickness = 5
MDI_layer_count = 3

SiGe_layer_thickness = 5
channel_thickness = 5

STI_depth = 20
STI_offset = -1
SD_recess_overetch = 15

ISO_height = 15
stack_keep = 30

gate_HM = "SiO2_HM"
bottom_SD = "P_SD"
top_SD = "N_SD"

bottom_SD_time = 15
top_SD_time = 10

outCount = 0


def save(domain: ps.d3.Domain):
    global outCount
    print(f"Saving output {outCount}...")
    domain.saveSurfaceMesh(f"CFET_{outCount}", addInterfaces=True)
    outCount += 1


def isotropicDeposition(domain: ps.d3.Domain, material, thickness: float):
    if material is not None:
        domain.duplicateTopLevelSet(material)
    isoDep = ps.IsotropicProcess()
    ps.Process(domain, isoDep, thickness).apply()


def addLayer(domain: ps.d3.Domain, height: float, material: ps.Material):
    ps.MakePlane(domain, height, material, addToExisting=True).apply()


domain = ps.Domain(
    gridDelta=gridDelta,
    bounds=bounds,
    boundaryConditions=[
        ps.BoundaryType.REFLECTIVE_BOUNDARY,
        ps.BoundaryType.REFLECTIVE_BOUNDARY,
        ps.BoundaryType.INFINITE_BOUNDARY,
    ],
)

# 1. Si epi layer growth
height = gridDelta / 2
ps.MakePlane(domain, height, ps.Material.Si).apply()
height += SiGe_layer_thickness
addLayer(domain, height, ps.Material.SiGe)
height += channel_thickness
addLayer(domain, height, ps.Material.Si)
height += SiGe_layer_thickness
addLayer(domain, height, ps.Material.SiGe)

for i in range(MDI_layer_count):
    height += MDI_layer_thickness
    addLayer(domain, height, ps.Material.Dielectric)
    height += SiGe_layer_thickness
    addLayer(domain, height, ps.Material.SiGe)

height += channel_thickness
addLayer(domain, height, ps.Material.Si)
height += SiGe_layer_thickness
addLayer(domain, height, ps.Material.SiGe)

stack_height = height
save(domain)

# 2. NSH patterning
mask = ps.ls.Domain(domain.getGrid())
minp = [xExtent / 2 - channel_width / 2, -gridDelta, stack_height]
maxp = [xExtent / 2 + channel_width / 2, yExtent + gridDelta, stack_height + 5]
ps.ls.MakeGeometry(mask, ps.ls.Box(minp, maxp)).apply()
domain.insertMask(mask)

dp = ps.BoxDistribution(
    [-gridDelta, -gridDelta, -stack_height - STI_depth], domain.getLevelSets()[0]
)
ps.Process(domain, dp).apply()

domain.removeMaterial(ps.Material.Mask)
addLayer(domain, STI_offset, ps.Material.SiO2)  # STI fill
save(domain)

# 3. Dummy gate patterning
addLayer(domain, stack_height + dummy_gate_height, ps.Material.PolySi)
mask = ps.ls.Domain(domain.getGrid())
top_height = stack_height + dummy_gate_height
minp = [-gridDelta, yExtent / 2 - gate_length / 2, top_height]
maxp = [xExtent + gridDelta, yExtent / 2 + gate_length / 2, top_height + gate_HM_height]
ps.ls.MakeGeometry(mask, ps.ls.Box(minp, maxp)).apply()
gate_HM_mat = ps.MaterialMap.fromString(gate_HM)
domain.insertMask(mask, gate_HM_mat)

dp = ps.BoxDistribution(
    [-gridDelta, -gridDelta, -top_height - 10], domain.getLevelSets()[-2]
)
ps.Process(domain, dp).apply()
save(domain)

# 4. MDI etch
domain.removeMaterial(ps.Material.Dielectric)
save(domain)

# 5. Deposit gate spacer (GSP)
isotropicDeposition(domain, ps.Material.SiN, GSP_thickness)
save(domain)

# 6. GSP etch back
dp = ps.DirectionalProcess(
    direction=[0, 0, -1], materialRates={ps.Material.SiN: [1, 0.0]}
)
ps.Process(domain, dp, GSP_thickness + gridDelta).apply()
save(domain)

# 7. SD recess etch
rates = {
    gate_HM_mat: [0.4, 0.0],  # mask
    ps.Material.SiO2: [0.01, 0.0],  # STI
    ps.Material.SiN: [1.0, -0.005],
}
etch = ps.DirectionalProcess(
    direction=[0, 0, -1], materialRates=rates, defaultDirectionalRate=1.0
)
ps.Process(domain, etch, stack_height + SD_recess_overetch).apply()
save(domain)

# 8. SiGe etch inner spacer (ISP)
isoEtch = ps.SphereDistribution(-ISP_thickness)
isoEtch.applyToSingleMaterial(ps.Material.SiGe)
ps.Process(domain, isoEtch).apply()
save(domain)

# 9. ISP deposition
isotropicDeposition(domain, ps.Material.SiN, ISP_thickness + ISP_add)
save(domain)

# 10. ISP etch back
rates = {ps.Material.SiN: [1.0, -1.0], ps.Material.SiO2: [0.1, 0.0]}
p = ps.DirectionalProcess(direction=[0, 0, -1], materialRates=rates)
ps.Process(domain, p, ISP_thickness + ISP_add).apply()

topLayer = domain.getMaterialLevelSet(ps.Material.SiN)

tmp = ps.Domain()
tmp.insertNextLevelSetAsMaterial(topLayer, ps.Material.SiN)
tmp.removeStrayPoints()

domain.removeTopLevelSet()
domain.insertNextLevelSetAsMaterial(topLayer, ps.Material.SiN)
save(domain)

# 11. SoC coat and EB
addLayer(domain, stack_height / 2, ps.Material.SOC)
save(domain)

# 12. CSP deposition and EB
isotropicDeposition(domain, ps.Material.Si3N4, CSP_thickness)

dp = ps.DirectionalProcess(
    direction=[0, 0, -1], materialRates={ps.Material.Si3N4: [1, 0.0]}
)
ps.Process(domain, dp, CSP_thickness + gridDelta).apply()
save(domain)

# 13. SoC strip
domain.removeMaterial(ps.Material.SOC)
save(domain)

# 14. Bottom SD epitaxy
bottomMat = ps.MaterialMap.fromString(bottom_SD)
domain.duplicateTopLevelSet(bottomMat)

advectionParams = ps.AdvectionParameters()
advectionParams.spatialScheme = ps.SpatialScheme.STENCIL_LOCAL_LAX_FRIEDRICHS_1ST_ORDER
model = ps.SelectiveEpitaxy(nvFactors=[0.3, 1.0, 0.3], rate111=0.5, rate100=1.0)  # top
model.setMaterialRate(ps.Material.Si, 1.0)
model.setMaterialRate(ps.Material.BulkSi, 1.0)
model.setMaterialRate(bottomMat, 2.0)

ps.Process(domain, model, bottom_SD_time, advectionParams).apply()

fixDep = ps.IsotropicProcess(0.0)
fixDep.setMaterialRate(bottomMat, 1.0)
ps.Process(domain, fixDep, 0.5).apply()
save(domain)

# 15. Remove CSP
P_SD_layer = domain.getMaterialLevelSet(bottomMat)
domain.removeTopLevelSet()  # P_S/D
domain.removeTopLevelSet()  # CSP
domain.insertNextLevelSetAsMaterial(P_SD_layer, bottomMat)
save(domain)

# 16. contact and isolation fill
addLayer(domain, stack_height / 2 - ISO_height / 2, ps.Material.W)
addLayer(domain, stack_height / 2 + ISO_height / 2, ps.Material.SiN)
save(domain)

# 17. Top SD epitaxy
topMat = ps.MaterialMap.fromString(top_SD)
domain.duplicateTopLevelSet(topMat)

model = ps.SelectiveEpitaxy(nvFactors=[0.3, 1.0, 0.5], rate111=0.5, rate100=1.0)
model.setMaterialRate(ps.Material.Si, 1.0)
model.setMaterialRate(topMat, 2.0)

ps.Process(domain, model, top_SD_time, advectionParams).apply()

fixDep = ps.IsotropicProcess(0.0)
fixDep.setMaterialRate(topMat, 1.0)
ps.Process(domain, fixDep, 0.5).apply()
save(domain)

# 18. Isolation fill and planarize
domain.removeMaterial(gate_HM_mat)
addLayer(domain, stack_height + stack_keep / 2, ps.Material.W)
addLayer(domain, stack_height + stack_keep + gridDelta, ps.Material.SiN)
ps.Planarize(domain, stack_height + stack_keep).apply()
save(domain)

# 19. Remove dummy gate
domain.removeMaterial(ps.Material.PolySi)
save(domain)

# 20. SiGe release etch
domain.removeMaterial(ps.Material.SiGe)
save(domain)

# 21. Deposit gate oxides
isotropicDeposition(domain, ps.Material.SiO2, oxide_thickness_SiO2)
isotropicDeposition(domain, ps.Material.HfO2, oxide_thickness_HfO2)
save(domain)

# 22. Gate metal fill
isotropicDeposition(domain, ps.Material.W, metal_fill_thickness)
save(domain)

# planarization
ps.Planarize(domain, stack_height + stack_keep - gridDelta).apply()
save(domain)
