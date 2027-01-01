ARCH ?= sm_86
NVCC ?= nvcc
CXX ?= g++
SRC = device.cu common.hpp assembly.hpp linear.hpp resident_amg.hpp warp.hpp
all: setup.so device_$(ARCH).so
device_$(ARCH).so: $(SRC)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --shared -Xcompiler -fPIC device.cu -o $@
audit_$(ARCH).so: $(SRC)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --shared -Xcompiler -fPIC -DAUDIT64 device.cu -o $@
host.so: $(SRC)
	$(CXX) -std=c++17 -O3 -march=native -fopenmp -x c++ -shared -fPIC device.cu -o $@
host64.so: $(SRC)
	$(CXX) -std=c++17 -O3 -march=native -fopenmp -x c++ -DAUDIT64 -shared -fPIC device.cu -o $@
setup.so: setup.cpp distance.hpp pressure.hpp tet_element.hpp
	$(CXX) -std=c++17 -O3 -fopenmp -shared -fPIC setup.cpp -o $@
clean:
	rm -f host.so host64.so device_*.so audit_*.so setup.so
.PHONY: all clean
