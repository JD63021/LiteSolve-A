// SPDX-License-Identifier: GPL-3.0-or-later
// Decode using the same format, mesh identity, checksum and sanity checks as restart.
#include "modules/coupling/stage31_restart.hpp"
int main(int argc, char** argv) {
    if (argc != 7) return 2;
    try {
        stage31_restart::Fields<double> state;
        double prev;
        const int it=stage31_restart::read<double>(argv[1],std::stoi(argv[2]),
            std::stoi(argv[3]),std::stoi(argv[4]),argv[5],state,prev);
        if (it!=std::stoi(argv[6])) throw std::runtime_error("Iteration mismatch");
        for(auto v : {&state.u0,&state.u1,&state.u2})
            if(std::fwrite(v->data(),sizeof(double),v->size(),stdout)!=v->size()) return 3;
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());return 1;
    }
}
