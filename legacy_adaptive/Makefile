CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -fPIC -Wall -Wextra
all: build/libdistance.so build/legacy.so build/invariant.so
build:
	mkdir -p $@
build/libdistance.so: wall_distance.cpp distance_element.hpp | build
	$(CXX) $(CXXFLAGS) -shared $< -o $@
build/legacy.so: solver.cpp tet_element.hpp | build
	$(CXX) $(CXXFLAGS) -shared $< -o $@
build/invariant.so: solver.cpp tet_element.hpp | build
	$(CXX) $(CXXFLAGS) -DINVARIANT_METRIC -shared $< -o $@
