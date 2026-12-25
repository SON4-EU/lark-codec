#!/bin/sh
# Builds ./lark. Set CXX / CXXFLAGS to override.
set -e
cd "$(dirname "$0")"
F=${CXXFLAGS:-"-O3 -march=native -fno-math-errno -fno-trapping-math"}
${CXX:-g++} -std=c++17 $F -pthread -o ${OUT:-lark} main.cpp common.cpp decoder.cpp encoder.cpp
