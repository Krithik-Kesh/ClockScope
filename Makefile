CXXFLAGS = -O3 -std=c++17 -Ibuild
.PHONY: check rtl train
check: build/test build/scope rtl
	build/test
	build/scope < build/examples.txt

train:
	.venv/bin/python train.py

build/model.h: train.py
	.venv/bin/python train.py

build/test: scope.cpp build/model.h
	$(CXX) $(CXXFLAGS) -DTEST scope.cpp -o $@

build/scope: scope.cpp build/model.h
	$(CXX) $(CXXFLAGS) scope.cpp -o $@

rtl: build/model.h
	iverilog -g2012 -o build/replay neuron.sv replay.sv
	vvp build/replay
