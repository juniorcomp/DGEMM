# Makefile for Compiling Matrix Multiplication Examples

# Compiler and common flags
CC = gcc
CFLAGS = -O3 -Wall -Wno-unknown-pragmas

# Specific flags for different versions
AVX_NOFMA_FLAGS = -mavx2 -mno-fma -ffp-contract=off
AVX_FLAGS = -mavx2 -mfma
OMP_FLAGS = -fopenmp

# Windows/MinGW: configure oneAPI with setvars.bat or override these variables.
# MKLROOT and CMPLR_ROOT are supplied by the Intel environment (no fixed version).
MKL_INCLUDE = -I"$(MKLROOT)/include"
MKL_LIB_PATH = -L"$(MKLROOT)/lib"
INTEL_COMPILER_LIB_PATH = -L"$(CMPLR_ROOT)/lib"
MKL_LIBS = -lmkl_rt -liomp5md -lpthread -m64

# Define all targets
all: ch2 ch3 ch4 ch5 ch6 mkl

# --- Chapter-specific rules ---

# Chapter 2: Basic implementation
ch2: Chapter2/program.exe
Chapter2/program.exe: Chapter2/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) -o "$@" "$<"

# Chapter 3: AVX2 implementation (strictly without FMA)
ch3: Chapter3/program.exe
Chapter3/program.exe: Chapter3/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) $(AVX_NOFMA_FLAGS) -o "$@" "$<"

# Chapter 4: AVX with loop unrolling
ch4: Chapter4/program.exe
Chapter4/program.exe: Chapter4/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) $(AVX_FLAGS) -o "$@" "$<"

# Chapter 5: AVX with cache blocking
ch5: Chapter5/program.exe
Chapter5/program.exe: Chapter5/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) $(AVX_FLAGS) -o "$@" "$<"

# Chapter 6: AVX with cache blocking and OpenMP
ch6: Chapter6/program.exe
Chapter6/program.exe: Chapter6/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) $(AVX_FLAGS) $(OMP_FLAGS) -o "$@" "$<"

# MKL
mkl: MKL/program.exe
MKL/program.exe: MKL/main_algorithm.c validate_numeric.h
	$(CC) $(CFLAGS) $(MKL_INCLUDE) -o "$@" "$<" $(MKL_LIB_PATH) $(INTEL_COMPILER_LIB_PATH) $(MKL_LIBS)


# --- Housekeeping rules ---

# Clean up all generated executables
clean:
	-del /Q Chapter2\\program.exe
	-del /Q Chapter3\\program.exe
	-del /Q Chapter4\\program.exe
	-del /Q Chapter5\\program.exe
	-del /Q Chapter6\\program.exe
	-del /Q MKL\\program.exe

# Phony targets that don't represent files
.PHONY: all clean ch2 ch3 ch4 ch5 ch6 mkl
