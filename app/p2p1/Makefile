ARCH ?= sm_86
NVCC ?= nvcc
CXX ?= g++
SRC = device.cu common.hpp assembly.hpp sst.hpp simple.hpp mg.hpp pcg.hpp stages.hpp
all: setup.so device_fp32_$(ARCH).so
device_fp32_$(ARCH).so: $(SRC)
	$(NVCC) -std=c++17 -O3 -DFP32_INNER -arch=$(ARCH) --shared -Xcompiler -fPIC device.cu -o $@
host_fp32.so: $(SRC)
	$(CXX) -std=c++17 -O3 -march=native -DFP32_INNER -fopenmp -fPIC -shared -x c++ device.cu -o $@
setup.so: setup.cpp wall_distance.cpp tet_element.hpp degree8.hpp common.hpp pressure.hpp
	$(CXX) -std=c++17 -O3 -fopenmp -fPIC -shared setup.cpp wall_distance.cpp -o $@
clean:
	rm -f setup.so host.so host_fp32.so device_*.so
.PHONY: all clean
.DELETE_ON_ERROR:
