#include "types.cuh"
#include "stream.cuh"
#include "fft.cuh"
#include "input_multislice.cuh"
#include "output_multislice.hpp"
#include "tem_simulation.cuh"
#include "incident_wave.cuh"

#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

template <class TVec>
static void write_pgm_u16(const std::string &path, int nx, int ny, const TVec &img)
{
  std::ofstream out(path, std::ios::binary);
  if(!out) throw std::runtime_error("cannot open output file: " + path);

  // PGM (P5) 16-bit big-endian
  out << "P5\n" << nx << " " << ny << "\n" << 65535 << "\n";

  float vmin = std::numeric_limits<float>::infinity();
  float vmax = 0.0f;
  for(const auto &v : img)
  {
    if(std::isfinite(v))
    {
      vmin = std::min(vmin, v);
      vmax = std::max(vmax, v);
    }
  }
  if(!std::isfinite(vmin) || vmax <= vmin)
  {
    vmin = 0.0f;
    vmax = 1.0f;
  }

  for(const auto &v : img)
  {
    float t = (v - vmin) / (vmax - vmin);
    if(!std::isfinite(t)) t = 0.0f;
    t = std::min(1.0f, std::max(0.0f, t));
    uint16_t u = static_cast<uint16_t>(std::lround(t * 65535.0f));
    // big-endian
    char hi = static_cast<char>((u >> 8) & 0xFF);
    char lo = static_cast<char>(u & 0xFF);
    out.write(&hi, 1);
    out.write(&lo, 1);
  }
}

template <class TVec>
static void print_basic_stats(const char *name, const TVec &img)
{
  double sum = 0.0;
  double sum2 = 0.0;
  float vmin = std::numeric_limits<float>::infinity();
  float vmax = -std::numeric_limits<float>::infinity();
  size_t nfinite = 0;

  std::vector<float> vals;
  vals.reserve(img.size());

  for(const auto &v : img)
  {
    if(std::isfinite(v))
    {
      nfinite++;
      vmin = std::min(vmin, v);
      vmax = std::max(vmax, v);
      sum += v;
      sum2 += double(v) * double(v);
      vals.push_back(v);
    }
  }

  std::cout << name << ": n=" << img.size() << " finite=" << nfinite;
  if(nfinite == 0)
  {
    std::cout << " (no finite values)\n";
    return;
  }
  const double mean = sum / double(nfinite);
  const double var = std::max(0.0, sum2 / double(nfinite) - mean * mean);
  const double stddev = std::sqrt(var);

  auto percentile = [&](double p)->float {
    if(vals.empty()) return 0.0f;
    size_t k = static_cast<size_t>(std::lround((p/100.0) * double(vals.size()-1)));
    std::nth_element(vals.begin(), vals.begin()+k, vals.end());
    return vals[k];
  };

  const float p50 = percentile(50.0);
  const float p90 = percentile(90.0);
  const float p99 = percentile(99.0);
  const float p999 = percentile(99.9);

  std::cout
    << " min=" << vmin
    << " p50=" << p50
    << " p90=" << p90
    << " p99=" << p99
    << " p99.9=" << p999
    << " max=" << vmax
    << " mean=" << mean
    << " std=" << stddev
    << "\n";
}

static mt::Atom_Data<float> make_au_table1_specimen()
{
  // Based on the example specimen text in the MULTEM worksheet (Table 1).
  // Box: Lx=10 Å, Ly=10 Å, dz=2 Å. Z=79 (Au).
  mt::Atom_Data<float> atoms;
  atoms.l_x = 10.0f;
  atoms.l_y = 10.0f;
  atoms.dz  = 2.0f;

  struct Row { float Z,x,y,z,sigma,occ,region,charge; };
  const Row rows[] = {
    {79, 0.000f, 0.000f, 0.000f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 2.039f, 2.039f, 0.000f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 4.078f, 0.000f, 0.000f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 0.000f, 4.078f, 0.000f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 4.078f, 4.078f, 0.000f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 0.000f, 2.039f, 2.039f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 2.039f, 0.000f, 2.039f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 4.078f, 2.039f, 2.039f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 2.039f, 4.078f, 2.039f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 0.000f, 0.000f, 4.078f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 2.039f, 2.039f, 4.078f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 4.078f, 0.000f, 4.078f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 0.000f, 4.078f, 4.078f, 0.085f, 1.0f, 0.0f, 0.0f},
    {79, 4.078f, 4.078f, 4.078f, 0.085f, 1.0f, 0.0f, 0.0f},
  };

  const size_t base_n = sizeof(rows)/sizeof(rows[0]);
  const int nz_repeat = 10; // increase specimen thickness by 10x
  const float z_period = 4.078f;

  atoms.resize(base_n * nz_repeat);
  for(int iz = 0; iz < nz_repeat; iz++)
  {
    for(size_t i = 0; i < base_n; i++)
    {
      const size_t k = static_cast<size_t>(iz) * base_n + i;
      atoms.Z[k] = rows[i].Z;
      atoms.x[k] = rows[i].x;
      atoms.y[k] = rows[i].y;
      atoms.z[k] = rows[i].z + iz * z_period;
      atoms.sigma[k] = rows[i].sigma;
      atoms.occ[k] = rows[i].occ;
      atoms.region[k] = rows[i].region;
      atoms.charge[k] = rows[i].charge;
    }
  }

  atoms.get_statistic();
  atoms.l_z = atoms.z_max; // approximate box thickness for whole-spec runs
  return atoms;
}

int main()
{
  try
  {
    mt::Input_Multislice<float> input;

    // System config (match Matlab examples: float + GPU).
    input.system_conf.precision = mt::eP_float;
    input.system_conf.device = mt::e_device;
    input.system_conf.cpu_nthread = 1;
    input.system_conf.gpu_device = 0;
    input.system_conf.gpu_nstream = 4;
    input.system_conf.validate_parameters();
    input.system_conf.set_device();

    // CBED setup (tutorial / Matlab example_MULTEM_CBED.m).
    input.simulation_type = mt::eTEMST_CBED;
    input.interaction_model = mt::eESIM_Multislice;
    input.potential_type = mt::ePT_Lobato_0_12;
    input.potential_slicing = mt::ePS_Planes;

    // Frozen-phonon mode (average over multiple configurations).
    input.pn_model = mt::ePM_Frozen_Phonon;
    input.pn_coh_contrib = false;
    input.pn_single_conf = false;
    input.pn_nconf = 10;

    {
      auto atoms_raw = make_au_table1_specimen();
      // Match GUI behavior: copy atoms through Atom_Data::set_atoms so derived
      // fields (Z_unique, stats, PBC filtering) are consistent.
      input.atoms.set_atoms(atoms_raw, /*pbc_xy_i=*/true);
    }
    input.is_crystal = true;

    input.thick_type = mt::eTT_Whole_Spec;
    input.thick.clear(); // let validate_parameters decide from slicing/specimen

    // Sampling: keep moderate to avoid huge runtimes.
    const int nx = 512;
    const int ny = 512;
    input.grid_2d.set_input_data(nx, ny, input.atoms.l_x, input.atoms.l_y, input.atoms.dz, false, true);
    input.output_area = mt::Range_2d(input.grid_2d);

    input.E_0 = 300.0f; // keV
    input.theta = 0.0f;
    input.phi = 0.0f;

    // Convergent illumination for CBED (Auto resolves based on simulation_type).
    input.set_incident_wave_type(mt::eIWT_Auto);
    input.iw_x.clear();
    input.iw_y.clear();
    input.iw_x.push_back(input.atoms.l_x * 0.5f);
    input.iw_y.push_back(input.atoms.l_y * 0.5f);

    // Condenser lens: set outer aperture in mrad (typical CBED control).
    // Units follow GUI: aperture in mrad->rad; Cs in mm->Å.
    input.cond_lens.outer_aper_ang = 7.0f * mt::c_mrad_2_rad;
    input.cond_lens.inner_aper_ang = 0.0f;
    input.cond_lens.c_10 = 1100.0f;     // defocus Å
    input.cond_lens.c_30 = 3.3f * mt::c_mm_2_Angs;    // 0.01 mm
    input.cond_lens.c_50 = 0.0f * mt::c_mm_2_Angs;     // mm

    // Validate all derived parameters (lambda, slicing/thickness, lens grids, etc).
    input.validate_parameters();
    std::cout
      << "cond_lens: outer_aper_ang(rad)=" << input.cond_lens.outer_aper_ang
      << " lambda(A)=" << input.cond_lens.lambda
      << " g2_max=" << input.cond_lens.g2_max
      << " grid_g2_max=" << input.grid_2d.g2_max()
      << " iw_type=" << int(input.iw_type)
      << "\n";

    mt::Output_Multislice<float> output;
    output.set_input_data(&input);

    // Run multislice (based on gui_multem/multem.cu logic).
    mt::Stream<mt::e_device> stream(input.system_conf.nstream);
    mt::FFT<float, mt::e_device> fft_2d;
    fft_2d.create_plan_2d(input.grid_2d.ny, input.grid_2d.nx, input.system_conf.nstream);

    // Debug: make sure incident probe is non-zero.
    {
      mt::Incident_Wave<float, mt::e_device> iw;
      iw.set_input_data(&input, &stream, &fft_2d);
      mt::Vector<complex<float>, mt::e_device> psi(input.grid_2d.nxy());
      iw(psi, input.gx_0(), input.gy_0(), input.iw_x, input.iw_y);
      mt::Vector<float, mt::e_device> m2(input.grid_2d.nxy());
      mt::square(stream, psi, m2);
      host_vector<float> m2h(input.grid_2d.nxy());
      thrust::copy(m2.begin(), m2.end(), m2h.begin());
      print_basic_stats("incident_probe_m2 (real space)", m2h);
    }

    mt::Multislice<float, mt::e_device>::ext_stop_sim = false;
    mt::Multislice<float, mt::e_device> tem_simulation;
    tem_simulation.set_input_data(&input, &stream, &fft_2d);
    tem_simulation(output);

    stream.synchronize();
    output.gather();
    fft_2d.cleanup();

    if(output.m2psi_tot.empty())
      throw std::runtime_error("CBED produced empty m2psi_tot output");

    const auto &dp = output.m2psi_tot[0];
    std::cout << "CBED done. Output grid: " << output.nx << " x " << output.ny << "\n";
    print_basic_stats("m2psi_tot", dp);

    // Save the diffraction pattern as a viewable image.
    write_pgm_u16("cbed_m2psi_tot.pgm", output.nx, output.ny, dp);
    std::cout << "Wrote cbed_m2psi_tot.pgm" << std::endl;

    // Also write a log-stretched view (matches Matlab example scripts).
    float vmax = 0.0f;
    for(const auto &v : dp) if(std::isfinite(v)) vmax = std::max(vmax, v);
    if(vmax <= 0.0f) vmax = 1.0f;

    host_vector<float> dp_log(dp.size());
    const float C = 1e5f;
    for(size_t i = 0; i < dp.size(); i++)
    {
      float I = dp[i];
      if(!std::isfinite(I) || I < 0.0f) I = 0.0f;
      dp_log[i] = std::log(1.0f + C * I / vmax);
    }
    print_basic_stats("m2psi_tot_log1p", dp_log);
    write_pgm_u16("cbed_m2psi_tot_log.pgm", output.nx, output.ny, dp_log);
    std::cout << "Wrote cbed_m2psi_tot_log.pgm" << std::endl;
    return 0;
  }
  catch(const std::exception &e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}

