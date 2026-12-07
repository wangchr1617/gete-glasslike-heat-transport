// SPDX-License-Identifier: GPL-2.0-or-later
#include "pair_zipoli_curioni.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "math_const.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

using namespace LAMMPS_NS;

namespace {

using Vector = std::array<double, 3>;
using MathConst::MY_PI;

struct BondParameters {
  double a, b, lambda, mu, inner, outer;
};

struct SpeciesParameters {
  double beta, n, c, angle_origin, core_energy, ideal_coordination, c1, c2;
};

struct AngleParameters {
  double d, h;
};

// Zipoli & Curioni, New J. Phys. 15, 123006 (2013), Table 1.
// DOI: 10.1088/1367-2630/15/12/123006. Element order: Ge=0, Te=1.
constexpr BondParameters bonds[] = {
    {6216.387, 417.086, 3.37634, 2.11859, 2.83633, 3.78306},
    {5368.015, 900.597, 2.84763, 2.03009, 2.74930, 4.44433},
    {4237.566, 1001.053, 2.58006, 1.91781, 2.66494, 4.08355},
};
constexpr SpeciesParameters species[] = {
    {6.4361e-7, 1.20657, 1.0832e6, -0.9, -105.56237, 4.41569, 0.01877, 0.09932},
    {0.34202, 0.91154, 1.2028e3, -0.9, -221.62927, 3.45086, 0.10449, 0.22749},
};
constexpr AngleParameters angles[2][3] = {
    {{25.61910, -0.44982}, {28.18170, -0.35175}, {28.07053, -0.34448}},
    {{27.86151, -0.33105}, {27.88612, -0.37131}, {35.75317, -0.46333}},
};

struct ValueSlope {
  double value, slope;
};

struct NeighborBond {
  int index, element;
  Vector displacement, unit;
  double length;
  ValueSlope cutoff;
  double repulsion, attraction;
};

ValueSlope cutoff(const BondParameters &p, double length)
{
  if (length <= p.inner) return {1.0, 0.0};
  const double width = p.outer - p.inner;
  // Near the outer cutoff this form avoids cancellation in 1 + cos(x).
  const double phase = MY_PI * (p.outer - length) / width;
  const double half_sine = std::sin(0.5 * phase);
  return {half_sine * half_sine, -0.5 * MY_PI * std::sin(phase) / width};
}

ValueSlope penalty(const SpeciesParameters &p, double coordination, bool capped)
{
  const double delta = coordination - p.ideal_coordination;
  const double magnitude = std::abs(delta);
  const double whole = std::floor(magnitude);
  const double phase = MY_PI * (magnitude - whole);
  const double half_sine = std::sin(0.5 * phase);
  // Both cases use a signed linear term. Cap the quadratic term only for the
  // interpretation of the prose below Eq. (10) used in Quigley's PyGeTe.
  // The uncapped option reproduces the published curves in Figure 1.
  const double smooth = std::copysign(whole + half_sine * half_sine, delta);
  constexpr double z_cut = 3.0;
  const bool limit_quadratic = capped && std::abs(smooth) >= z_cut;
  const double square = limit_quadratic ? z_cut * z_cut : smooth * smooth;
  const double slope = p.c1 + (limit_quadratic ? 0.0 : 2.0 * p.c2 * smooth);
  return {p.c1 * smooth + p.c2 * square, slope * (0.5 * MY_PI * std::sin(phase))};
}

struct Triplet {
  double value, radial_j, radial_k, angle_slope;
  double cos_angle, sin_angle;
};

Triplet triplet(int center, const NeighborBond &j, const NeighborBond &k)
{
  const auto &p = species[center];
  const auto &angular = angles[center][j.element + k.element];
  const auto &u = j.unit;
  const auto &v = k.unit;
  const double cos_angle = std::clamp(u[0] * v[0] + u[1] * v[1] + u[2] * v[2], -1.0, 1.0);
  const double sin_angle = std::hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                      u[0] * v[1] - u[1] * v[0]);
  const double scale = MY_PI / (MY_PI - p.angle_origin);
  // Eq. (11) remaps the angle itself, with pi outside the numerator.
  const double angle = scale * (std::atan2(sin_angle, cos_angle) - p.angle_origin);
  const double diff = angular.h - std::cos(angle);
  const double d2 = angular.d * angular.d;
  const double denom = d2 + diff * diff;
  const double c2 = p.c * p.c;
  const double g = 1.0 + (c2 / d2) * diff * diff / denom;
  const double g_slope = 2.0 * c2 * diff * std::sin(angle) * scale / (denom * denom);
  const double mu_j = bonds[center + j.element].mu;
  const double mu_k = bonds[center + k.element].mu;
  const double exponential = std::exp(mu_j * j.length - mu_k * k.length);
  const double value = k.cutoff.value * exponential * g;
  return {value, mu_j * value, k.cutoff.slope * exponential * g - mu_k * value,
          k.cutoff.value * exponential * g_slope, cos_angle, sin_angle};
}

}  // namespace

PairZipoliCurioni::PairZipoliCurioni(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  no_virial_fdotr_compute = 1;
}

PairZipoliCurioni::~PairZipoliCurioni()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairZipoliCurioni::settings(int narg, char **arg)
{
  cap_coordination = true;
  if (narg == 0) return;
  if (narg == 1 && std::strcmp(arg[0], "cap3") == 0) return;
  if (narg == 1 && std::strcmp(arg[0], "figure1") == 0) {
    cap_coordination = false;
    return;
  }
  error->all(FLERR, "Pair style zipoli/curioni accepts cap3 or figure1");
}

void PairZipoliCurioni::coeff(int narg, char **arg)
{
  const int ntypes = atom->ntypes;
  if (narg != ntypes + 2 || std::strcmp(arg[0], "*") || std::strcmp(arg[1], "*"))
    error->all(FLERR, "Pair style zipoli/curioni expects pair_coeff * * and one Ge or Te per atom type");
  if (!allocated) {
    allocated = 1;
    memory->create(setflag, ntypes + 1, ntypes + 1, "zipoli/curioni:setflag");
    memory->create(cutsq, ntypes + 1, ntypes + 1, "zipoli/curioni:cutsq");
    map = new int[ntypes + 1]{};
  }
  for (int i = 1; i <= ntypes; ++i) {
    if (std::strcmp(arg[i + 1], "Ge") == 0)
      map[i] = 0;
    else if (std::strcmp(arg[i + 1], "Te") == 0)
      map[i] = 1;
    else
      error->all(FLERR, "Pair style zipoli/curioni supports Ge and Te only");
    for (int j = i; j <= ntypes; ++j) setflag[i][j] = 1;
  }
}

void PairZipoliCurioni::init_style()
{
  if (std::strcmp(update->unit_style, "metal"))
    error->all(FLERR, "Pair style zipoli/curioni requires units metal");
  if (!force->newton_pair) error->all(FLERR, "Pair style zipoli/curioni requires newton pair on");
  if (atom->molecular)
    error->all(FLERR, "Pair style zipoli/curioni requires an atom style without bonded topology");
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

double PairZipoliCurioni::init_one(int i, int j)
{
  return bonds[map[i] + map[j]].outer;
}

void PairZipoliCurioni::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  const auto x = atom->x;
  const auto f = atom->f;
  const auto type = atom->type;
  const int nlocal = atom->nlocal;
  std::vector<NeighborBond> shell;
  std::vector<ValueSlope> order;
  for (int ii = 0; ii < list->inum; ++ii) {
    const int i = list->ilist[ii];
    const int center = map[type[i]];
    const auto &p = species[center];
    shell.clear();
    for (int jn = 0; jn < list->numneigh[i]; ++jn) {
      const int j = list->firstneigh[i][jn] & NEIGHMASK;
      const int element = map[type[j]];
      const auto &bond = bonds[center + element];
      const Vector d{x[j][0] - x[i][0], x[j][1] - x[i][1], x[j][2] - x[i][2]};
      const double rsq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (rsq >= bond.outer * bond.outer) continue;
      if (rsq == 0.0) error->one(FLERR, "Overlapping atoms in pair style zipoli/curioni");
      const double r = std::sqrt(rsq);
      shell.push_back({j, element, d, {d[0] / r, d[1] / r, d[2] / r}, r, cutoff(bond, r),
                       bond.a * std::exp(-bond.lambda * r), bond.b * std::exp(-bond.mu * r)});
    }

    order.resize(shell.size());
    double coordination = 0.0;
    double energy = p.core_energy;
    for (std::size_t j = 0; j < shell.size(); ++j) {
      const auto &bond = shell[j];
      double xi = 0.0;
      for (std::size_t k = 0; k < shell.size(); ++k)
        if (k != j) xi += triplet(center, bond, shell[k]).value;
      const double power = std::pow(p.beta * xi, p.n);
      const double b = std::exp(-0.5 * std::log1p(power) / p.n);
      const double db = xi > 0.0 ? -0.5 * b * (power / (1.0 + power)) / xi : 0.0;
      order[j] = {b, db};
      coordination += bond.cutoff.value * b;
      energy += 0.5 * bond.cutoff.value * (bond.repulsion - b * bond.attraction);
    }
    const auto correction = penalty(p, coordination, cap_coordination);
    energy += correction.value;
    if (eflag_global) eng_vdwl += energy;
    if (eflag_atom) eatom[i] += energy;

    for (std::size_t j = 0; j < shell.size(); ++j) {
      auto &a = shell[j];
      const auto &b = order[j];
      const auto &param = bonds[center + a.element];
      // Differentiate the directed half bond and the central coordination penalty.
      const double radial = 0.5 * (a.cutoff.slope * (a.repulsion - b.value * a.attraction) +
          a.cutoff.value * (-param.lambda * a.repulsion + b.value * param.mu * a.attraction)) +
          correction.slope * a.cutoff.slope * b.value;
      const double dE_dxi = a.cutoff.value * (correction.slope - 0.5 * a.attraction) * b.slope;
      Vector direct;
      for (int dim = 0; dim < 3; ++dim) {
        direct[dim] = -radial * a.unit[dim];
        f[a.index][dim] += direct[dim];
        f[i][dim] -= direct[dim];
      }
      if (vflag_either)
        ev_tally_xyz(a.index, i, nlocal, 1, 0.0, 0.0, direct[0], direct[1], direct[2],
                     a.displacement[0], a.displacement[1], a.displacement[2]);

      if (dE_dxi == 0.0) continue;
      for (std::size_t k = 0; k < shell.size(); ++k) {
        if (j == k) continue;
        auto &c = shell[k];
        const auto term = triplet(center, a, c);
        // At an exactly collinear triplet use the symmetric angular subgradient.
        const double angular = term.sin_angle > 1e-14 ? term.angle_slope / term.sin_angle : 0.0;
        Vector fj, fk;
        for (int dim = 0; dim < 3; ++dim) {
          fj[dim] = -dE_dxi * (term.radial_j * a.unit[dim] -
              angular * (c.unit[dim] - term.cos_angle * a.unit[dim]) / a.length);
          fk[dim] = -dE_dxi * (term.radial_k * c.unit[dim] -
              angular * (a.unit[dim] - term.cos_angle * c.unit[dim]) / c.length);
          f[a.index][dim] += fj[dim];
          f[c.index][dim] += fk[dim];
          f[i][dim] -= fj[dim] + fk[dim];
        }
        if (vflag_either)
          ev_tally3(i, a.index, c.index, 0.0, 0.0, fj.data(), fk.data(),
                    a.displacement.data(), c.displacement.data());
      }
    }
  }
}
