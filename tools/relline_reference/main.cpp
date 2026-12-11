#include "LocalModel.h"
#include "XspecSpectrum.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 11) {
            throw std::runtime_error("usage: relline_reference OUTPUT SPIN INCL RIN ROUT Q E0 EMIN EMAX NBINS");
        }
        if (std::filesystem::exists(argv[1])) {
            throw std::runtime_error("output already exists");
        }
        const double spin = std::stod(argv[2]), inclination = std::stod(argv[3]);
        const double rin = std::stod(argv[4]), rout = std::stod(argv[5]);
        const double q = std::stod(argv[6]), e0 = std::stod(argv[7]);
        const double emin = std::stod(argv[8]), emax = std::stod(argv[9]);
        const int bins = std::stoi(argv[10]);
        for (double value : {spin, inclination, rin, rout, q, e0, emin, emax}) {
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite argument");
        }
        if (spin < 0 || spin > 0.98 || inclination < 5 || inclination > 80 ||
            rin != -1 || rout <= 6 || e0 <= 0 || emin <= 0 || emax <= emin ||
            bins < 2 || bins > 1000000) {
            throw std::runtime_error("unsupported benchmark parameters");
        }
        double parameters[] = {e0, q, q, 15.0, spin, inclination, rin, rout, 0.0, 0.0};
        std::vector<double> edges(bins + 1), flux(bins, 0.0);
        for (int j = 0; j <= bins; ++j) edges[j] = emin + (emax - emin) * j / bins;
        LocalModel model(parameters, ModelName::relline);
        XspecSpectrum spectrum(edges.data(), flux.data(), bins);
        model.eval_model(spectrum);
        double total = 0;
        for (double value : flux) {
            if (!std::isfinite(value) || value < 0) throw std::runtime_error("invalid reference flux");
            total += value;
        }
        if (!(total > 0)) throw std::runtime_error("zero reference flux");
        std::ofstream output(argv[1]);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << "energy_lo_keV,energy_hi_keV,photon_flux\n" << std::setprecision(17);
        for (int j = 0; j < bins; ++j) {
            output << edges[j] << ',' << edges[j + 1] << ',' << flux[j] << '\n';
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
