// SPDX-License-Identifier: GPL-2.0-or-later
#include "lammpsplugin.h"
#include "pair_zipoli_curioni.h"
#include "version.h"

using namespace LAMMPS_NS;

static Pair *create_zipoli(LAMMPS *lmp)
{
  return new PairZipoliCurioni(lmp);
}

extern "C" void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  auto register_plugin = reinterpret_cast<lammpsplugin_regfunc>(regfunc);
  lammpsplugin_t plugin{};
  plugin.version = LAMMPS_VERSION;
  plugin.style = "pair";
  plugin.name = "zipoli/curioni";
  plugin.info = "Extended Tersoff force field for GeTe by Zipoli and Curioni";
  plugin.author = "GeTe reproducibility contributors";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_zipoli);
  plugin.handle = handle;
  register_plugin(&plugin, lmp);
}
