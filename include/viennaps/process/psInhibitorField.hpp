#pragma once

#include "../materials/psMaterialMap.hpp"
#include "../materials/psMaterialValueMap.hpp"

// viennacore first: lsPointData.hpp uses Vec3D unqualified and relies on the
// includer having pulled the viennacore vector types in already.
#include <vcKDTree.hpp>
#include <vcLogger.hpp>
#include <vcSmartPointer.hpp>
#include <vcVectorType.hpp>

#include <lsPointData.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace viennaps {

using namespace viennacore;

/// Label of the scalar surface-data channel holding the effective (possibly
/// degraded) inhibitor coverage.
inline constexpr const char *kInhibitorLabel = "Inhibitor";

/// How theta_inh evolves in time. This is one of the two independent axes of
/// an InhibitorField; the other is InhibitorBlocking, which says how theta_inh
/// couples to the surface. They are deliberately kept separate: a static field
/// can block sites and a degrading field can be steric, so every combination
/// is meaningful and merging them would be a cartesian product.
///
/// The mode is always *derived* from what the user set - there is no setter.
/// That is what guarantees it cannot drift out of sync with the configuration:
/// a state like "degrading, but no rate constant configured" is not
/// expressible. InhibitorBlocking, by contrast, is configured directly.
enum class InhibitorMode {
  DISABLED,  ///< no coverage field set; the mechanism is inert
  STATIC,    ///< field set, no degradation parameters; constant across cycles
  DEGRADING  ///< field set and degradation configured; full JMAK decay
};

/// How an inhibitor couples to the precursor coverage balance - the second,
/// independent axis alongside InhibitorMode. Configured by the user.
///
/// SITE_EXCLUSION treats the inhibitor as occupying binding sites. Its
/// physical action is to reduce the surface site density available to the
/// precursor:
///
///     s_eff = s0 * (1 - theta_inh)
///
/// Everything else follows from that one statement: the free-site term becomes
/// (s_eff - n)/s0 = (1 - theta_inh) - theta, and coverage saturates at
/// s_eff/s0 = 1 - theta_inh. This is the behaviour of a chemisorbed
/// area-selective-ALD inhibitor and the only law that produces selectivity in
/// a self-limiting pulse.
///
/// STERIC treats the inhibitor as hindering approach without occupying the
/// site, so the site density is untouched (s_eff = s0) and the coupling is the
/// mean-field product (1 - theta)*(1 - theta_inh). Saturation stays at 1, so
/// in a saturating pulse the inhibitor only slows the approach and barely
/// affects the deposited amount. Appropriate for pure steric hindrance, and
/// for reproducing results calibrated against it.
enum class InhibitorBlocking {
  SITE_EXCLUSION, ///< reduces the site density to s0*(1 - theta_inh)
  STERIC          ///< hinders approach; site density untouched
};

/// JMAK degradation parameters for an inhibitor coverage field:
///   theta(r, n) = theta_0(r) * exp(-K(material) * max(n - n0, 0)^m)
/// `K` doubles as the "was degradation configured" flag: an untouched
/// MaterialValueMap reports empty() with a zero default, which is exactly the
/// state in which degradation must be skipped.
template <typename NumericType> struct InhibitorDegradationParameters {
  /// Per-material JMAK rate constant. Materials without an explicit entry use
  /// getDefault().
  MaterialValueMap<NumericType> K;
  /// Nucleation-delay offset, in ALD cycles.
  NumericType n0 = 0;
  /// Avrami exponent.
  NumericType m = 2;

  /// True once the user has touched the rate constant at all: any per-material
  /// entry, or a non-zero default. An explicitly set per-material zero counts
  /// too and selects DEGRADING mode - its decay factor is then just exp(0) = 1.
  [[nodiscard]] bool isConfigured() const {
    return !K.empty() || K.getDefault() != NumericType(0);
  }

  [[nodiscard]] std::unordered_map<std::string, std::vector<double>>
  toMetaData() const {
    std::unordered_map<std::string, std::vector<double>> metaData;
    metaData["inhibitorJMAK_K"] = {static_cast<double>(K.getDefault())};
    metaData["inhibitorJMAK_n0"] = {static_cast<double>(n0)};
    metaData["inhibitorJMAK_m"] = {static_cast<double>(m)};
    for (auto entry : K) {
      metaData["inhibitorJMAK_K " + MaterialMap::toString(entry.material)] = {
          static_cast<double>(entry.value)};
    }
    return metaData;
  }
};

/// Model-agnostic inhibitor coverage field.
///
/// Holds a surface-attached coverage in [0, 1] together with optional JMAK
/// degradation, and exposes it to a surface model through the site inventory
/// of the adsorption balance:
///
///   s0 * dtheta/dt = beta * Gamma * freeSiteFraction(i, theta) - k_ev * theta
///   theta <= coverageCeiling(i)
///
/// Under the default SITE_EXCLUSION those are (1 - theta_inh) - theta and
/// 1 - theta_inh; under STERIC they are (1 - theta) * (1 - theta_inh) and 1.
/// See freeSiteFraction() for why the inhibitor enters the site inventory -
/// these two terms - and nowhere else in the balance.
///
/// The field is stored with its own coordinates and resampled onto the current
/// surface mesh on every pulse, so it survives the re-meshing that the ALP
/// strategy performs between pulses. A host surface model owns one of these
/// and forwards five calls to it: advanceCycle(), seed() and refresh() once
/// per pulse, freeSiteFraction() and coverageCeiling() per surface point. When
/// no field is set the first three are no-ops, freeSiteFraction() reduces to
/// the plain Langmuir (1 - theta) and coverageCeiling() returns 1, so an
/// inhibitor-aware model needs no branch and costs nothing when unused.
///
/// Lifetime: installing a coverage with setField() starts a new film at age 0.
/// Re-running a process on an already-advected surface physically means
/// re-deriving how the inhibitor covers that new surface, i.e. another
/// setField() - so there is no way, and no need, to carry a field's age across
/// two apply() calls.
template <typename NumericType> class InhibitorField {
public:
  using CoordType = Vec3D<NumericType>;

  // ------------------------------------------------------------------
  // Configuration
  // ------------------------------------------------------------------

  /// Set the inhibitor coverage field. `coordinates` are the surface positions
  /// the values were sampled at; they need not match the mesh the process will
  /// run on. Values outside [0, 1] are clamped.
  void setField(const std::vector<CoordType> &coordinates,
                const std::vector<NumericType> &values) {
    if (coordinates.size() != values.size()) {
      VIENNACORE_LOG_ERROR("InhibitorField: coordinate count (" +
                           std::to_string(coordinates.size()) +
                           ") does not match value count (" +
                           std::to_string(values.size()) + "). Field not set.");
      return;
    }
    if (values.empty()) {
      VIENNACORE_LOG_WARNING(
          "InhibitorField: empty field passed; inhibitor disabled.");
      clearField();
      return;
    }

    values_.resize(values.size());
    bool clamped = false;
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (values[i] < NumericType(0) || values[i] > NumericType(1))
        clamped = true;
      values_[i] = std::clamp(values[i], NumericType(0), NumericType(1));
    }
    if (clamped) {
      VIENNACORE_LOG_WARNING("InhibitorField: values outside [0, 1] were "
                             "clamped. A coverage above 1 would turn "
                             "adsorption into desorption.");
    }

    tree_ = SmartPointer<KDTree<NumericType, CoordType>>::New();
    tree_->setPoints(coordinates);
    tree_->build();

    resampled_.clear();
    effective_.clear();
    needsRefresh_ = false;
    resetCycles();
  }

  /// Drop the field. The mechanism becomes inert: freeSiteFraction() reduces
  /// to (1 - theta) and coverageCeiling() returns 1.
  void clearField() {
    values_.clear();
    tree_ = nullptr;
    resampled_.clear();
    effective_.clear();
    needsRefresh_ = false;
    resetCycles();
  }

  [[nodiscard]] bool hasField() const { return !values_.empty() && tree_; }

  /// Mutable access to the JMAK parameters. Leaving these untouched keeps the
  /// field in STATIC mode, i.e. degradation is skipped.
  InhibitorDegradationParameters<NumericType> &degradation() {
    return degradation_;
  }
  const InhibitorDegradationParameters<NumericType> &degradation() const {
    return degradation_;
  }

  /// How the inhibitor couples to the coverage balance. Defaults to
  /// SITE_EXCLUSION.
  void setBlocking(InhibitorBlocking blocking) { blocking_ = blocking; }
  [[nodiscard]] InhibitorBlocking getBlocking() const { return blocking_; }

  // ------------------------------------------------------------------
  // Derived state
  // ------------------------------------------------------------------

  [[nodiscard]] InhibitorMode mode() const {
    if (!hasField())
      return InhibitorMode::DISABLED;
    return degradation_.isConfigured() ? InhibitorMode::DEGRADING
                                       : InhibitorMode::STATIC;
  }

  [[nodiscard]] std::string blockingString() const {
    return blocking_ == InhibitorBlocking::SITE_EXCLUSION
               ? "site exclusion"
               : "steric hindrance";
  }

  [[nodiscard]] std::string modeString() const {
    switch (mode()) {
    case InhibitorMode::DISABLED:
      return "disabled";
    case InhibitorMode::STATIC:
      return "static (no degradation parameters set - degradation skipped), " +
             blockingString();
    case InhibitorMode::DEGRADING: {
      std::stringstream ss;
      ss << "degrading (JMAK K=" << degradation_.K.getDefault()
         << ", n0=" << degradation_.n0 << ", m=" << degradation_.m;
      if (!degradation_.K.empty()) {
        ss << "; per-material K for ";
        bool first = true;
        for (auto entry : degradation_.K) {
          if (!first)
            ss << ", ";
          ss << MaterialMap::toString(entry.material);
          first = false;
        }
      }
      ss << "), " << blockingString();
      return ss.str();
    }
    }
    return "unknown";
  }

  [[nodiscard]] std::unordered_map<std::string, std::vector<double>>
  toMetaData() const {
    std::unordered_map<std::string, std::vector<double>> metaData;
    metaData["inhibitorPoints"] = {static_cast<double>(values_.size())};
    // 0 = site exclusion, 1 = steric hindrance
    metaData["inhibitorBlocking"] = {
        blocking_ == InhibitorBlocking::SITE_EXCLUSION ? 0.0 : 1.0};
    if (mode() == InhibitorMode::DEGRADING) {
      auto jmak = degradation_.toMetaData();
      metaData.insert(jmak.begin(), jmak.end());
    }
    return metaData;
  }

  /// Emit a one-line summary of the active mode. Called automatically on the
  /// first seed() of a run; safe to call directly.
  void logConfiguration() const {
    VIENNACORE_LOG_INFO("Inhibitor: " + modeString());
  }

  // ------------------------------------------------------------------
  // Cycle bookkeeping
  // ------------------------------------------------------------------

  /// Advance the ALD cycle counter by `step` cycles. Records the cycle index
  /// at which the upcoming pulse *begins*, so the first pulse is evaluated at
  /// age 0 rather than already aged by a full pulse.
  void advanceCycle(unsigned step) {
    pulseStartCycle_ = cycle_;
    cycle_ += step;
  }

  [[nodiscard]] unsigned currentCycle() const { return cycle_; }
  [[nodiscard]] unsigned pulseStartCycle() const { return pulseStartCycle_; }

  // ------------------------------------------------------------------
  // Per-pulse lifecycle
  // ------------------------------------------------------------------

  /// Resample the field onto `meshCoordinates` and append the resulting
  /// channel to `surfaceData`. No-op when no field is set: no channel is
  /// emitted and no work is done.
  void seed(const std::vector<CoordType> &meshCoordinates,
            SmartPointer<viennals::PointData<NumericType>> surfaceData) {
    if (!hasField())
      return;

    if (meshCoordinates.empty()) {
      VIENNACORE_LOG_WARNING(
          "InhibitorField: no mesh coordinates supplied; the inhibitor cannot "
          "be resampled and is inactive for this pulse. The process strategy "
          "must call the coordinate-aware initializeSurfaceData overload.");
      resampled_.clear();
      effective_.clear();
      needsRefresh_ = false;
      return;
    }

    if (!logged_) {
      logConfiguration();
      logged_ = true;
    }

    resample(meshCoordinates);

    // In STATIC mode the resampled field is already final. In DEGRADING mode
    // the decay needs materialIds, which only become available in refresh().
    effective_ = resampled_;
    needsRefresh_ = mode() == InhibitorMode::DEGRADING;

    if (surfaceData)
      surfaceData->insertNextScalarData(effective_, kInhibitorLabel);
  }

  /// Apply the JMAK decay for the current pulse and write the result back into
  /// the surface-data channel. Cheap no-op on every call but the first of a
  /// pulse, and on every call at all in DISABLED or STATIC mode.
  void refresh(const std::vector<NumericType> &materialIds,
               SmartPointer<viennals::PointData<NumericType>> surfaceData) {
    if (!needsRefresh_)
      return;
    needsRefresh_ = false;

    if (materialIds.size() != resampled_.size()) {
      // Recoverable: keep running with the undegraded field rather than
      // aborting the simulation over an internal inconsistency.
      VIENNACORE_LOG_WARNING(
          "InhibitorField: material id count (" +
          std::to_string(materialIds.size()) +
          ") does not match the resampled field (" +
          std::to_string(resampled_.size()) +
          "). Skipping degradation for this pulse.");
      return;
    }

    const double age =
        std::max(double(pulseStartCycle_) - double(degradation_.n0), 0.0);
    const double agePowM = std::pow(age, double(degradation_.m));

    for (std::size_t i = 0; i < resampled_.size(); ++i) {
      const auto material = MaterialMap::mapToMaterial(materialIds[i]);
      const double k = static_cast<double>(degradation_.K.get(material));
      effective_[i] =
          resampled_[i] * static_cast<NumericType>(std::exp(-k * agePowM));
    }

    if (surfaceData) {
      if (auto *channel = surfaceData->getScalarData(kInhibitorLabel))
        *channel = effective_;
    }
  }

  /// Fraction of the *total* site density s0 that is still free to adsorb
  /// precursor at point `i`, given the coverage `theta` already there. This is
  /// the factor multiplying the impinging flux in the adsorption source term.
  ///
  /// Under SITE_EXCLUSION this is the free part of the reduced site
  /// inventory. Writing the available site density as
  ///
  ///     s_eff = s0 * (1 - theta_inh)
  ///
  /// and the adsorbed density as n = theta * s0, the free available sites are
  /// (s_eff - n), and this returns that as a fraction of s0:
  ///
  ///     (s_eff - n) / s0 = (1 - theta_inh) - theta
  ///
  /// Note where the inhibitor does *not* belong. s0 also appears as the
  /// normalisation in the host's `dtheta = (ads - evap) * dt / s0`, but that
  /// occurrence converts an areal flux into a coverage fraction - it is not a
  /// site count. Scaling it by (1 - theta_inh) would rescale time rather than
  /// block sites, making coverage fill *faster* the more sites are blocked
  /// (tau proportional to 1 - theta_inh). Blocking sites reduces the site
  /// count and the molecules landing on available sites in equal measure, and
  /// the two cancel: the fractional filling rate of the remaining sites is
  /// unchanged. The inhibitor therefore enters the site *inventory* - this
  /// term and `coverageCeiling()` - and nowhere else.
  ///
  /// With no inhibitor it reduces to the plain Langmuir (1 - theta), so a
  /// host model needs no branch and behaves exactly as it would without the
  /// mechanism.
  [[nodiscard]] NumericType freeSiteFraction(std::size_t i,
                                             NumericType theta) const {
    const NumericType free = NumericType(1) - theta;
    if (i >= effective_.size())
      return free;

    const NumericType blocked = effective_[i];
    if (blocking_ == InhibitorBlocking::STERIC) {
      // Mean-field: precursor and inhibitor assumed to sample sites
      // independently. Saturation is unaffected by the inhibitor.
      return free * (NumericType(1) - blocked);
    }
    // Site exclusion: a blocked site is simply not in the inventory, so the
    // free fraction is (s_eff - n)/s0 with s_eff = s0*(1 - theta_inh) and
    // n = theta*s0. Clamped because theta + theta_inh can exceed 1 if the
    // inhibitor grows onto an already-covered surface.
    return std::max(NumericType(1) - blocked - theta, NumericType(0));
  }

  /// Highest precursor coverage attainable at point `i`, as a fraction of the
  /// total site density s0.
  ///
  /// Under SITE_EXCLUSION the inhibitor reduces the available site density to
  /// s_eff = s0 * (1 - theta_inh), and coverage cannot exceed what those sites
  /// hold:
  ///
  ///     theta_max = s_eff / s0 = 1 - theta_inh
  ///
  /// Under STERIC the inhibitor occupies no sites, so the full inventory
  /// remains reachable and the ceiling is the usual 1.
  [[nodiscard]] NumericType coverageCeiling(std::size_t i) const {
    if (blocking_ == InhibitorBlocking::STERIC || i >= effective_.size())
      return NumericType(1);
    return NumericType(1) - effective_[i];
  }

  /// The effective (post-degradation) coverage on the current mesh.
  [[nodiscard]] const std::vector<NumericType> &getEffectiveField() const {
    return effective_;
  }

private:
  /// Return the field to its unaged state. Called by setField()/clearField():
  /// installing a coverage means the film is new, so its age restarts and the
  /// mode line is logged again on the next pulse.
  void resetCycles() {
    cycle_ = 0;
    pulseStartCycle_ = 0;
    logged_ = false;
  }

  /// Nearest-neighbour lookup of the source field onto the given mesh.
  void resample(const std::vector<CoordType> &meshCoordinates) {
    resampled_.assign(meshCoordinates.size(), NumericType(0));
#pragma omp parallel for
    for (std::int64_t i = 0; i < std::int64_t(meshCoordinates.size()); ++i) {
      if (auto nearest = tree_->findNearest(meshCoordinates[i]))
        resampled_[i] = values_[nearest->first];
    }
  }

  std::vector<NumericType> values_; ///< source values, clamped to [0, 1]
  SmartPointer<KDTree<NumericType, CoordType>> tree_ = nullptr;
  InhibitorDegradationParameters<NumericType> degradation_;
  InhibitorBlocking blocking_ = InhibitorBlocking::SITE_EXCLUSION;

  std::vector<NumericType> resampled_; ///< source field on the current mesh
  std::vector<NumericType> effective_; ///< resampled field after degradation

  unsigned cycle_ = 0;
  unsigned pulseStartCycle_ = 0;
  bool needsRefresh_ = false;
  bool logged_ = false;
};

} // namespace viennaps
