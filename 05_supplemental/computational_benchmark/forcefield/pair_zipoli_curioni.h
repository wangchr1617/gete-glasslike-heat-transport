// SPDX-License-Identifier: GPL-2.0-or-later
#ifdef PAIR_CLASS
// clang-format off
PairStyle(zipoli/curioni,PairZipoliCurioni);
// clang-format on
#else
#ifndef LMP_PAIR_ZIPOLI_CURIONI_H
#define LMP_PAIR_ZIPOLI_CURIONI_H

#include "pair.h"

namespace LAMMPS_NS {

class PairZipoliCurioni : public Pair {
 public:
  explicit PairZipoliCurioni(class LAMMPS *);
  ~PairZipoliCurioni() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

 private:
  bool cap_coordination = true;
};

}  // namespace LAMMPS_NS

#endif
#endif
